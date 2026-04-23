"""
demo02_dpo_vs_ppo/train_dpo.py
───────────────────────────────
Demo 02: DPO (Direct Preference Optimisation) on Mistral-7B.

DPO eliminates the explicit reward model training step.
Instead it directly optimises the policy using the closed-form solution:

    L_DPO = -E[log σ(β · log π_θ(y_w|x)/π_ref(y_w|x)
                    - β · log π_θ(y_l|x)/π_ref(y_l|x))]

Where:
  y_w  = chosen (winning) response
  y_l  = rejected (losing) response
  β    = temperature controlling divergence from reference (default 0.1)
  π_ref = frozen reference policy (SFT model)

Advantages over PPO:
  ✓ No reward model needed
  ✓ Single training phase
  ✓ Stable (no RL variance)
  ✓ Much simpler to implement

Disadvantages:
  ✗ Requires a fixed preference dataset (no online exploration)
  ✗ Can over-optimise for paired comparisons vs general helpfulness
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig

from shared.model_utils import load_causal_lm
from shared.logging_utils import setup_logging, ExperimentTracker, save_metrics
from shared.eval_utils import print_eval_table

logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset preparation
# ─────────────────────────────────────────────────────────────────────────────

def prepare_dpo_dataset(tokenizer, split="train", max_samples=5000):
    """
    DPOTrainer expects columns: prompt, chosen, rejected.
    We extract these from HH-RLHF by parsing the conversation format.
    """
    ds = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base",
                      split=split, trust_remote_code=True)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    def parse_hh(row):
        """Split HH conversation into (prompt, response)."""
        chosen   = row["chosen"]
        rejected = row["rejected"]

        # The last "\n\nAssistant:" marks the start of the response
        split_marker = "\n\nAssistant:"
        if split_marker in chosen:
            parts         = chosen.rsplit(split_marker, 1)
            prompt        = parts[0] + split_marker
            chosen_resp   = parts[1].strip()
        else:
            prompt = ""; chosen_resp = chosen

        if split_marker in rejected:
            rejected_resp = rejected.rsplit(split_marker, 1)[1].strip()
        else:
            rejected_resp = rejected

        return {
            "prompt":   prompt,
            "chosen":   chosen_resp,
            "rejected": rejected_resp,
        }

    ds = ds.map(parse_hh, remove_columns=ds.column_names)
    # Remove empty or very short examples
    ds = ds.filter(lambda x: len(x["chosen"]) > 20 and len(x["rejected"]) > 20)
    logger.info(f"DPO dataset ({split}): {len(ds)} rows")
    return ds


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    # ── 1. Model (with QLoRA) ─────────────────────────────────────────────
    model, tokenizer = load_causal_lm(
        args.model_name,
        use_qlora=True,
        lora_preset="medium",
    )

    # ── 2. Dataset ────────────────────────────────────────────────────────
    train_ds = prepare_dpo_dataset(tokenizer, "train", args.max_train_samples)
    eval_ds  = prepare_dpo_dataset(tokenizer, "test",  args.max_train_samples // 10)

    # ── 3. DPO Config ─────────────────────────────────────────────────────
    # β controls how closely the policy stays to the reference:
    #   β=0.1  → more exploration, higher risk of distribution shift
    #   β=0.5  → more conservative, closer to reference SFT behaviour
    dpo_config = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,                # DPO temperature
        max_length=args.max_length,
        max_prompt_length=args.max_length // 2,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        evaluation_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        load_best_model_at_end=True,
        logging_steps=20,
        report_to="tensorboard",
        fp16=False,
        bf16=True,
    )

    # ── 4. DPO Trainer ────────────────────────────────────────────────────
    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
    )

    # ── 5. Train ──────────────────────────────────────────────────────────
    with ExperimentTracker("rlhf_demo02", "dpo_mistral7b", vars(args)) as tracker:
        logger.info("▶ Starting DPO training …")
        result = trainer.train()

        metrics = trainer.evaluate()
        metrics["train_loss"] = result.training_loss
        # DPO-specific metrics tracked by TRL:
        # - rewards/chosen  : mean implicit reward on chosen responses
        # - rewards/rejected: mean implicit reward on rejected responses
        # - rewards/margins : chosen - rejected (should be positive and growing)
        # - logps/chosen    : log probs under current policy for chosen
        save_metrics(metrics, f"{args.output_dir}/dpo_metrics.json")
        print_eval_table(metrics, "DPO Training Results")
        tracker.log(metrics, step=result.global_step)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info(f"DPO model saved → {args.output_dir}")
    return metrics


def parse_args():
    p = argparse.ArgumentParser(description="DPO fine-tuning on Mistral-7B")
    p.add_argument("--model_name",         default="mistralai/Mistral-7B-v0.1")
    p.add_argument("--output_dir",         default="./checkpoints/dpo")
    p.add_argument("--epochs",             type=int,   default=1)
    p.add_argument("--max_steps",          type=int,   default=500)
    p.add_argument("--max_train_samples",  type=int,   default=5000)
    p.add_argument("--batch_size",         type=int,   default=2)
    p.add_argument("--grad_accum",         type=int,   default=8)
    p.add_argument("--max_length",         type=int,   default=1024)
    p.add_argument("--lr",                 type=float, default=5e-5)
    p.add_argument("--beta",               type=float, default=0.1)
    p.add_argument("--eval_steps",         type=int,   default=100)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    metrics = train(args)
    print(f"\n✓ DPO training complete.")
    print(f"  Eval loss : {metrics.get('eval_loss', 'N/A')}")
    print(f"\nNext: python compare_dpo_ppo.py to run the win-rate comparison")
