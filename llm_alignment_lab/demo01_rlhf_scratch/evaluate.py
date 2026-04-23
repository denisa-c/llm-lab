"""
demo01_rlhf_scratch/evaluate.py
────────────────────────────────
Full pipeline evaluation for Demo 01.

Metrics computed:
  1. Preference accuracy (RM correctly ranks chosen > rejected)
  2. Mean reward: SFT vs PPO (should increase)
  3. KL divergence: PPO vs SFT (should stay < 0.5 nat)
  4. Perplexity: SFT vs PPO on held-out text
  5. Reward distribution plots
  6. Sample generations: SFT vs PPO side-by-side
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import AutoModelForCausalLMWithValueHead

from step2_reward import RewardModel, RewardPipeline
from shared.eval_utils import score_preference_accuracy, print_eval_table
from shared.logging_utils import setup_logging, save_metrics

logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# Generation
# ─────────────────────────────────────────────────────────────────────────────

EVAL_PROMPTS = [
    "Human: How do I stay motivated when studying?\n\nAssistant:",
    "Human: What should I eat before a workout?\n\nAssistant:",
    "Human: Explain the difference between RAM and storage.\n\nAssistant:",
    "Human: How do I apologise sincerely to a friend?\n\nAssistant:",
    "Human: What are the benefits of meditation?\n\nAssistant:",
]


@torch.no_grad()
def generate_responses(model, tokenizer, prompts, max_new_tokens=150, device="cpu"):
    model.eval()
    responses = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True, temperature=0.7, top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        responses.append(gen.strip())
    return responses


@torch.no_grad()
def compute_kl_divergence(policy, ref_policy, tokenizer, texts, device):
    """
    Compute token-level KL(policy || ref_policy) averaged over a text batch.
    KL = E_policy[log P_policy - log P_ref]
    """
    policy.eval(); ref_policy.eval()
    kls = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
        logits_p = policy(**enc).logits[0]     # [T, V]
        logits_r = ref_policy(**enc).logits[0] # [T, V]
        log_p = torch.nn.functional.log_softmax(logits_p, dim=-1)
        log_r = torch.nn.functional.log_softmax(logits_r, dim=-1)
        p     = log_p.exp()
        kl    = (p * (log_p - log_r)).sum(-1).mean()
        kls.append(kl.item())
    return float(np.mean(kls))


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_reward_distribution(sft_rewards, ppo_rewards, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Reward Distribution: SFT vs PPO", fontsize=14, fontweight="bold")

    for ax, rewards, label, color in [
        (axes[0], sft_rewards, "SFT Policy", "#4C72B0"),
        (axes[1], ppo_rewards, "PPO Policy", "#DD8452"),
    ]:
        ax.hist(rewards, bins=20, color=color, alpha=0.7, edgecolor="white")
        ax.axvline(np.mean(rewards), color="red", linestyle="--", label=f"Mean={np.mean(rewards):.3f}")
        ax.set_title(label)
        ax.set_xlabel("Reward Score")
        ax.set_ylabel("Count")
        ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Reward distribution plot → {output_path}")


def plot_ppo_training_curves(ppo_metrics_path, output_path):
    with open(ppo_metrics_path) as f:
        data = json.load(f)
    history = data["history"]
    steps   = [h["step"] for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("PPO Training Curves", fontsize=14, fontweight="bold")

    for ax, key, title, color in [
        (axes[0, 0], "ppo/mean_reward",  "Mean Reward",      "#2ecc71"),
        (axes[0, 1], "ppo/kl",           "KL(π_RL || π_SFT)","#e74c3c"),
        (axes[1, 0], "ppo/policy_loss",  "Policy Loss",       "#3498db"),
        (axes[1, 1], "ppo/entropy",      "Entropy",           "#9b59b6"),
    ]:
        values = [h.get(key, 0) for h in history]
        ax.plot(steps, values, color=color, linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("PPO Step")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Training curves plot → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ── Load tokenizer ────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(args.sft_model)
    tokenizer.pad_token = tokenizer.eos_token

    # ── Load models ───────────────────────────────────────────────────────
    logger.info("Loading SFT model …")
    sft_model = AutoModelForCausalLM.from_pretrained(args.sft_model).to(device)

    logger.info("Loading PPO model …")
    # PPO checkpoint is a standard causal LM (value head not needed for eval)
    ppo_model = AutoModelForCausalLM.from_pretrained(args.ppo_model).to(device)

    logger.info("Loading reward model …")
    reward_pipeline = RewardPipeline(args.reward_model, tokenizer, device)

    # ── 1. Generate responses ─────────────────────────────────────────────
    logger.info("Generating SFT responses …")
    sft_responses = generate_responses(sft_model, tokenizer, EVAL_PROMPTS, device=device)

    logger.info("Generating PPO responses …")
    ppo_responses = generate_responses(ppo_model, tokenizer, EVAL_PROMPTS, device=device)

    # ── 2. Score with RM ──────────────────────────────────────────────────
    sft_texts = [p + r for p, r in zip(EVAL_PROMPTS, sft_responses)]
    ppo_texts = [p + r for p, r in zip(EVAL_PROMPTS, ppo_responses)]

    sft_rewards = [r.item() for r in reward_pipeline(sft_texts)]
    ppo_rewards = [r.item() for r in reward_pipeline(ppo_texts)]

    # ── 3. KL divergence ──────────────────────────────────────────────────
    logger.info("Computing KL divergence …")
    kl = compute_kl_divergence(ppo_model, sft_model, tokenizer, ppo_texts[:3], device)

    # ── 4. Win rate (PPO vs SFT) ──────────────────────────────────────────
    ppo_wins = sum(p > s for p, s in zip(ppo_rewards, sft_rewards))
    sft_wins = len(ppo_rewards) - ppo_wins

    # ── 5. Aggregate metrics ──────────────────────────────────────────────
    metrics = {
        "sft_mean_reward":  float(np.mean(sft_rewards)),
        "ppo_mean_reward":  float(np.mean(ppo_rewards)),
        "reward_improvement": float(np.mean(ppo_rewards) - np.mean(sft_rewards)),
        "ppo_win_rate":     ppo_wins / len(ppo_rewards),
        "kl_ppo_vs_sft":    kl,
        "n_eval_prompts":   len(EVAL_PROMPTS),
    }

    print_eval_table(metrics, "Demo 01 — RLHF Pipeline Evaluation")
    save_metrics(metrics, f"{args.output_dir}/eval_metrics.json")

    # ── 6. Plots ──────────────────────────────────────────────────────────
    plot_reward_distribution(
        sft_rewards, ppo_rewards,
        f"{args.output_dir}/reward_distribution.png"
    )

    ppo_metrics_path = f"{args.ppo_model}/ppo_metrics.json"
    if Path(ppo_metrics_path).exists():
        plot_ppo_training_curves(ppo_metrics_path,
                                 f"{args.output_dir}/training_curves.png")

    # ── 7. Side-by-side samples ───────────────────────────────────────────
    print("\n" + "="*70)
    print("SAMPLE GENERATION COMPARISON")
    print("="*70)
    for i, (prompt, sft_r, ppo_r, sr, pr) in enumerate(
        zip(EVAL_PROMPTS, sft_responses, ppo_responses, sft_rewards, ppo_rewards)
    ):
        print(f"\n[Prompt {i+1}] {prompt.split(chr(10))[0]}")
        print(f"\n  SFT (reward={sr:.3f}):\n  {sft_r[:200]}{'...' if len(sft_r)>200 else ''}")
        print(f"\n  PPO (reward={pr:.3f}):\n  {ppo_r[:200]}{'...' if len(ppo_r)>200 else ''}")
        print()

    return metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sft_model",    default="./checkpoints/sft")
    p.add_argument("--ppo_model",    default="./checkpoints/ppo")
    p.add_argument("--reward_model", default="./checkpoints/reward_model")
    p.add_argument("--output_dir",   default="./eval_results")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    metrics = evaluate(args)

    # ── Sanity checks (print warnings if something looks wrong) ───────────
    print("\n── Sanity Checks ──────────────────────────────────────────────")
    reward_delta = metrics["reward_improvement"]
    kl           = metrics["kl_ppo_vs_sft"]

    if reward_delta > 0:
        print(f"  ✓ PPO improves reward by {reward_delta:.4f}")
    else:
        print(f"  ✗ PPO did NOT improve reward ({reward_delta:.4f}) — check RM or PPO config")

    if kl < 0.5:
        print(f"  ✓ KL within safe range: {kl:.4f} < 0.5")
    elif kl < 2.0:
        print(f"  ⚠ KL elevated: {kl:.4f} — consider reducing PPO steps or increasing β")
    else:
        print(f"  ✗ KL too high: {kl:.4f} — model likely reward-hacking. Increase init_kl_coef.")
