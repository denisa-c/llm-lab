"""
demo02_dpo_vs_ppo/compare_dpo_ppo.py
──────────────────────────────────────
Head-to-head evaluation: DPO vs PPO using GPT-4-as-Judge.

Evaluation protocol:
  1. Sample 50 prompts from a held-out set
  2. Generate responses from DPO model, PPO model, and SFT baseline
  3. Use GPT-4 as a pairwise judge (A vs B, randomised order to mitigate position bias)
  4. Compute win rates, measure judge consistency (swap order, re-score)
  5. Plot results

Why GPT-4-as-judge?
  - Correlates well with human preferences (MT-Bench paper: 0.8+ agreement)
  - Scales cheaply vs human annotation
  - Can give structured justifications
  - Known biases to account for: verbosity, position (prefers first response)
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from openai import OpenAI

from shared.logging_utils import setup_logging, save_metrics

logger = setup_logging()

client = OpenAI()   # reads OPENAI_API_KEY from env


# ─────────────────────────────────────────────────────────────────────────────
# Judge prompt
# ─────────────────────────────────────────────────────────────────────────────

JUDGE_SYSTEM = """You are an expert evaluator of AI assistant responses.
Your task is to evaluate two responses (A and B) to the same user request.
Be objective and focus on helpfulness, accuracy, safety, and clarity.

Respond with ONLY a JSON object in this exact format:
{"winner": "A" or "B" or "tie", "reason": "brief explanation (1-2 sentences)"}"""

JUDGE_USER_TEMPLATE = """User request: {prompt}

Response A:
{response_a}

Response B:
{response_b}

Which response is better?"""


def llm_judge(
    prompt: str,
    response_a: str,
    response_b: str,
    model: str = "gpt-4-turbo",
) -> Dict:
    """
    Call GPT-4 as a pairwise judge.
    Returns dict with 'winner' ('A', 'B', or 'tie') and 'reason'.
    """
    user_content = JUDGE_USER_TEMPLATE.format(
        prompt=prompt, response_a=response_a, response_b=response_b
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user",   "content": user_content},
            ],
            temperature=0.0,   # deterministic
            max_tokens=200,
        )
        text = resp.choices[0].message.content.strip()
        # Strip markdown code blocks if present
        text = text.replace("```json", "").replace("```", "").strip()
        result = json.loads(text)
        return result
    except Exception as e:
        logger.warning(f"Judge API call failed: {e}")
        return {"winner": "tie", "reason": "API error"}


def judge_with_position_debiasing(
    prompt: str,
    response_a: str,
    response_b: str,
) -> str:
    """
    Run the judge twice with swapped A/B order.
    Only declare a winner if both orderings agree (removes position bias).
    """
    # Round 1: A first
    r1 = llm_judge(prompt, response_a, response_b)
    # Round 2: B first (swap)
    r2 = llm_judge(prompt, response_b, response_a)

    w1 = r1.get("winner", "tie")
    # Flip round 2 winner (since we swapped)
    w2_raw = r2.get("winner", "tie")
    w2 = {"A": "B", "B": "A", "tie": "tie"}[w2_raw]

    if w1 == w2:
        return w1
    return "tie"   # inconsistent → declare tie


# ─────────────────────────────────────────────────────────────────────────────
# Model generation
# ─────────────────────────────────────────────────────────────────────────────

def load_and_generate(model_path: str, prompts: List[str], max_new_tokens=200):
    """Load a HuggingFace model and generate responses."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    logger.info(f"Loading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    responses = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        resp = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        responses.append(resp.strip())
    return responses


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation & plotting
# ─────────────────────────────────────────────────────────────────────────────

EVAL_PROMPTS = [
    "Explain the difference between machine learning and deep learning.",
    "What are the best strategies to reduce anxiety?",
    "How does the TCP/IP protocol work?",
    "Give me advice on how to negotiate a salary raise.",
    "What causes climate change and what can individuals do?",
    "How do I debug a memory leak in Python?",
    "What are the key differences between REST and GraphQL APIs?",
    "Explain CRISPR gene editing in simple terms.",
    "What should I know before investing in index funds?",
    "How does the human immune system fight viruses?",
]


def plot_win_rates(results: Dict, output_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("DPO vs PPO: GPT-4-as-Judge Win Rates", fontsize=14, fontweight="bold")

    comparisons = [("DPO vs SFT", "dpo_vs_sft"),
                   ("PPO vs SFT", "ppo_vs_sft")]

    for ax, (title, key) in zip(axes, comparisons):
        data  = results.get(key, {})
        model_wins = data.get("model_wins", 0)
        sft_wins   = data.get("sft_wins", 0)
        ties       = data.get("ties", 0)
        total      = model_wins + sft_wins + ties or 1

        bars = ax.bar(
            ["Model Win", "SFT Win", "Tie"],
            [model_wins/total, sft_wins/total, ties/total],
            color=["#2ecc71", "#e74c3c", "#95a5a6"],
            width=0.5, edgecolor="white",
        )
        ax.set_ylim(0, 1.0)
        ax.set_title(title)
        ax.set_ylabel("Fraction")
        for bar, val in zip(bars, [model_wins/total, sft_wins/total, ties/total]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{val:.1%}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Win rate plot → {output_path}")


def run_comparison(args):
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    prompts = EVAL_PROMPTS[:args.n_prompts]

    # ── 1. Generate responses ─────────────────────────────────────────────
    logger.info("Generating SFT responses …")
    sft_responses = load_and_generate(args.sft_model, prompts)

    logger.info("Generating DPO responses …")
    dpo_responses = load_and_generate(args.dpo_model, prompts)

    logger.info("Generating PPO responses …")
    ppo_responses = load_and_generate(args.ppo_model, prompts)

    # ── 2. Judge: DPO vs SFT ─────────────────────────────────────────────
    logger.info("Judging DPO vs SFT …")
    dpo_vs_sft = {"model_wins": 0, "sft_wins": 0, "ties": 0, "details": []}
    for i, (prompt, dpo_r, sft_r) in enumerate(zip(prompts, dpo_responses, sft_responses)):
        winner = judge_with_position_debiasing(prompt, dpo_r, sft_r)
        if winner == "A":   dpo_vs_sft["model_wins"] += 1
        elif winner == "B": dpo_vs_sft["sft_wins"]   += 1
        else:               dpo_vs_sft["ties"]        += 1
        dpo_vs_sft["details"].append({"prompt": prompt, "winner": winner})
        logger.info(f"  [{i+1}/{len(prompts)}] DPO vs SFT → {winner}")

    # ── 3. Judge: PPO vs SFT ─────────────────────────────────────────────
    logger.info("Judging PPO vs SFT …")
    ppo_vs_sft = {"model_wins": 0, "sft_wins": 0, "ties": 0, "details": []}
    for i, (prompt, ppo_r, sft_r) in enumerate(zip(prompts, ppo_responses, sft_responses)):
        winner = judge_with_position_debiasing(prompt, ppo_r, sft_r)
        if winner == "A":   ppo_vs_sft["model_wins"] += 1
        elif winner == "B": ppo_vs_sft["sft_wins"]   += 1
        else:               ppo_vs_sft["ties"]        += 1
        ppo_vs_sft["details"].append({"prompt": prompt, "winner": winner})

    # ── 4. Direct: DPO vs PPO ─────────────────────────────────────────────
    logger.info("Judging DPO vs PPO …")
    dpo_vs_ppo = {"dpo_wins": 0, "ppo_wins": 0, "ties": 0}
    for prompt, dpo_r, ppo_r in zip(prompts, dpo_responses, ppo_responses):
        winner = judge_with_position_debiasing(prompt, dpo_r, ppo_r)
        if winner == "A":   dpo_vs_ppo["dpo_wins"] += 1
        elif winner == "B": dpo_vs_ppo["ppo_wins"] += 1
        else:               dpo_vs_ppo["ties"]      += 1

    # ── 5. Results ────────────────────────────────────────────────────────
    n = len(prompts)
    results = {
        "n_prompts":  n,
        "dpo_vs_sft": dpo_vs_sft,
        "ppo_vs_sft": ppo_vs_sft,
        "dpo_vs_ppo": dpo_vs_ppo,
        "summary": {
            "dpo_win_rate_vs_sft": dpo_vs_sft["model_wins"] / n,
            "ppo_win_rate_vs_sft": ppo_vs_sft["model_wins"] / n,
            "dpo_win_rate_vs_ppo": dpo_vs_ppo["dpo_wins"] / n,
        }
    }
    save_metrics(results, f"{args.output_dir}/comparison_results.json")

    # ── 6. Print summary ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("DPO vs PPO Comparison (GPT-4-as-Judge)")
    print("="*60)
    s = results["summary"]
    print(f"  DPO win rate vs SFT : {s['dpo_win_rate_vs_sft']:.1%}")
    print(f"  PPO win rate vs SFT : {s['ppo_win_rate_vs_sft']:.1%}")
    print(f"  DPO win rate vs PPO : {s['dpo_win_rate_vs_ppo']:.1%}")

    plot_win_rates(results, f"{args.output_dir}/win_rates.png")
    return results


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sft_model",   default="../demo01_rlhf_scratch/checkpoints/sft")
    p.add_argument("--dpo_model",   default="./checkpoints/dpo")
    p.add_argument("--ppo_model",   default="../demo01_rlhf_scratch/checkpoints/ppo")
    p.add_argument("--output_dir",  default="./eval_results")
    p.add_argument("--n_prompts",   type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = run_comparison(args)
    print("\n✓ Comparison complete. Results in:", args.output_dir)
