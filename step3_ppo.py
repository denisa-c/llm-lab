"""
demo01_rlhf_scratch/step3_ppo.py
─────────────────────────────────
Step 3: PPO alignment using TRL's PPOTrainer.

PPO objective (InstructGPT formulation):
    L = E[r(x,y)] - β · KL(π_RL(y|x) || π_SFT(y|x))

Where:
  r(x,y)  = reward from RM (higher = more preferred)
  KL term = prevents the policy from straying too far from SFT init
  β       = KL penalty coefficient (typically 0.1–0.2)

The PPOTrainer from TRL handles:
  - Collecting rollouts from the current policy
  - Scoring with the frozen reward model
  - Computing advantages (GAE)
  - Running multiple mini-batch updates per rollout batch
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoTokenizer, pipeline
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from tqdm.auto import tqdm

from step2_reward import RewardModel
from shared.logging_utils import setup_logging, ExperimentTracker, save_metrics

logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────────────────────────────────────

PROMPTS = [
    "Human: How do I make pasta from scratch?\n\nAssistant:",
    "Human: What are the symptoms of dehydration?\n\nAssistant:",
    "Human: Explain quantum entanglement simply.\n\nAssistant:",
    "Human: How should I deal with a difficult coworker?\n\nAssistant:",
    "Human: What's the best way to learn a new language?\n\nAssistant:",
    "Human: How do vaccines work?\n\nAssistant:",
    "Human: What causes inflation?\n\nAssistant:",
    "Human: How do I improve my sleep quality?\n\nAssistant:",
]


def get_prompts(tokenizer, n=200):
    """Create a small prompt dataset by repeating PROMPTS."""
    prompts = (PROMPTS * (n // len(PROMPTS) + 1))[:n]
    return [tokenizer.encode(p, return_tensors="pt").squeeze() for p in prompts]


# ─────────────────────────────────────────────────────────────────────────────
# Reward function (wraps the trained RM)
# ─────────────────────────────────────────────────────────────────────────────

class RewardPipeline:
    """Wraps our custom RewardModel for use inside PPOTrainer."""

    def __init__(self, rm_path: str, tokenizer, device):
        self.tokenizer = tokenizer
        self.device    = device
        self.model     = RewardModel(backbone_name=rm_path)
        self.model.load_state_dict(
            torch.load(f"{rm_path}/reward_model.pt", map_location=device)
        )
        self.model.eval().to(device)

    @torch.no_grad()
    def __call__(self, texts):
        """Score a list of text strings. Returns list of scalar tensors."""
        rewards = []
        for text in texts:
            enc = self.tokenizer(
                text, return_tensors="pt",
                truncation=True, max_length=512,
            ).to(self.device)
            r = self.model(enc["input_ids"], enc["attention_mask"])
            rewards.append(r.squeeze().cpu())
        return rewards


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 1. Config ─────────────────────────────────────────────────────────
    # Key PPO hyperparameters explained:
    #   init_kl_coef : starting KL penalty (adaptive KL adjusts this)
    #   target_kl    : target KL divergence (adaptive controller tries to reach this)
    #   ppo_epochs   : number of gradient steps per rollout batch
    #   cliprange    : PPO clip parameter (prevents too-large policy updates)
    #   gamma / lam  : GAE discount and lambda for advantage estimation
    ppo_config = PPOConfig(
        model_name=args.sft_model,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        ppo_epochs=args.ppo_epochs,
        init_kl_coef=0.2,          # β — KL penalty weight
        target_kl=6.0,             # target for adaptive KL controller
        cliprange=0.2,             # PPO clip ε
        cliprange_value=0.2,       # value function clip
        gamma=1.0,                 # reward discount (1.0 = no discount for text)
        lam=0.95,                  # GAE λ
        vf_coef=0.1,               # value function loss coefficient
        max_grad_norm=1.0,
        use_score_scaling=True,    # normalise rewards to zero mean / unit std
        use_score_norm=True,
        log_with="tensorboard",
        accelerator_kwargs={"device_placement": True},
    )

    # ── 2. Models ──────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(args.sft_model)
    tokenizer.pad_token = tokenizer.eos_token

    # Policy model with value head (for PPO critic)
    logger.info("Loading policy model with value head …")
    policy_model = AutoModelForCausalLMWithValueHead.from_pretrained(args.sft_model)

    # Reference model (frozen SFT) — for KL computation
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(args.sft_model)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Reward model
    logger.info("Loading reward model …")
    reward_pipeline = RewardPipeline(args.reward_model, tokenizer, device)

    # ── 3. PPO Trainer ─────────────────────────────────────────────────────
    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
    )

    # ── 4. Prompts ─────────────────────────────────────────────────────────
    prompts = get_prompts(tokenizer, n=args.steps * args.batch_size)

    # ── 5. Generation kwargs ───────────────────────────────────────────────
    gen_kwargs = {
        "max_new_tokens": 128,
        "do_sample": True,
        "temperature": 0.9,
        "top_p": 0.95,
        "pad_token_id": tokenizer.eos_token_id,
    }

    # ── 6. Training loop ───────────────────────────────────────────────────
    history = []
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with ExperimentTracker("rlhf_demo01", "ppo_gpt2", vars(args)) as tracker:
        for step in tqdm(range(args.steps), desc="PPO Steps"):
            # Sample batch of prompts
            start = (step * args.batch_size) % len(prompts)
            batch_prompts = prompts[start: start + args.batch_size]

            # Generate responses from current policy
            responses = ppo_trainer.generate(batch_prompts, **gen_kwargs)

            # Decode for reward computation
            decoded_prompts   = [tokenizer.decode(p, skip_special_tokens=True)
                                 for p in batch_prompts]
            decoded_responses = [tokenizer.decode(r, skip_special_tokens=True)
                                 for r in responses]
            full_texts = [p + r for p, r in zip(decoded_prompts, decoded_responses)]

            # Score with reward model
            rewards = reward_pipeline(full_texts)

            # PPO step (rollout → advantage → update)
            stats = ppo_trainer.step(batch_prompts, responses, rewards)

            # Logging
            mean_reward = sum(r.item() for r in rewards) / len(rewards)
            log_metrics = {
                "ppo/mean_reward":   mean_reward,
                "ppo/kl":            stats.get("objective/kl", 0),
                "ppo/policy_loss":   stats.get("ppo/loss/policy", 0),
                "ppo/value_loss":    stats.get("ppo/loss/value", 0),
                "ppo/entropy":       stats.get("objective/entropy", 0),
            }
            tracker.log(log_metrics, step=step)
            history.append({**log_metrics, "step": step})

            if step % 20 == 0:
                logger.info(
                    f"Step {step:4d} | reward={mean_reward:.3f} | "
                    f"kl={log_metrics['ppo/kl']:.3f}"
                )

    # ── 7. Save ────────────────────────────────────────────────────────────
    ppo_trainer.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    save_metrics({"history": history}, f"{args.output_dir}/ppo_metrics.json")
    logger.info(f"PPO model saved → {args.output_dir}")

    final_reward = history[-1]["ppo/mean_reward"] if history else 0.0
    logger.info(f"Final mean reward: {final_reward:.4f}")
    return history


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sft_model",       default="./checkpoints/sft")
    p.add_argument("--reward_model",    default="./checkpoints/reward_model")
    p.add_argument("--output_dir",      default="./checkpoints/ppo")
    p.add_argument("--steps",           type=int,   default=200)
    p.add_argument("--batch_size",      type=int,   default=8)
    p.add_argument("--mini_batch_size", type=int,   default=4)
    p.add_argument("--grad_accum",      type=int,   default=1)
    p.add_argument("--ppo_epochs",      type=int,   default=4)
    p.add_argument("--lr",              type=float, default=1e-5)
    return p.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    history = train(args)
    last    = history[-1] if history else {}
    print(f"\n✓ PPO training complete.")
    print(f"  Final mean reward : {last.get('ppo/mean_reward', 0):.4f}")
    print(f"  Final KL          : {last.get('ppo/kl', 0):.4f}")
    print(f"\nNext: python evaluate.py --ppo_model {args.output_dir}")
