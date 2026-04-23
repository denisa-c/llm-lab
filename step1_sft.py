"""
demo01_rlhf_scratch/step1_sft.py
─────────────────────────────────
Step 1 of RLHF: Supervised Fine-Tuning (SFT) on GPT-2.

We train on the *chosen* sides of HH-RLHF preference pairs.
The SFT model is the starting policy for PPO in Step 3.

Key design choices:
  - We only supervise on the *assistant* turn (prompt tokens → label=-100)
  - We log train loss, val loss, and perplexity every eval_steps
  - We save the best checkpoint by val loss
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
)

from shared.logging_utils import setup_logging, ExperimentTracker, save_metrics
from shared.eval_utils import compute_perplexity

logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset preparation
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = "You are a helpful, harmless, and honest assistant."

def build_sft_dataset(tokenizer, max_length=512, max_samples=None):
    """
    Load HH-RLHF and extract the *chosen* (preferred) side.
    Format: <system>\n\nHuman: ...\n\nAssistant: ...
    Mask everything up to 'Assistant:' so we only supervise the response.
    """
    logger.info("Loading HH-RLHF dataset …")
    ds = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base",
                      split="train", trust_remote_code=True)
    val_ds = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base",
                           split="test", trust_remote_code=True)

    if max_samples:
        ds     = ds.select(range(min(max_samples, len(ds))))
        val_ds = val_ds.select(range(min(max_samples // 10, len(val_ds))))

    def tokenize(example):
        text = example["chosen"]   # full conversation with preferred response
        enc  = tokenizer(
            text, truncation=True, max_length=max_length,
            padding="max_length",
        )
        labels = enc["input_ids"].copy()
        # ── Mask prompt tokens ────────────────────────────────────────────
        # Find the LAST occurrence of "\n\nAssistant:" — supervise from there
        decoded = tokenizer.decode(enc["input_ids"])
        marker  = "\n\nAssistant:"
        idx     = decoded.rfind(marker)
        if idx > 0:
            prefix_ids = tokenizer(decoded[:idx + len(marker)],
                                   return_tensors="pt")["input_ids"]
            prompt_len = min(prefix_ids.shape[1], max_length)
            for i in range(prompt_len):
                labels[i] = -100
        # Mask padding
        for i, tok in enumerate(enc["input_ids"]):
            if tok == tokenizer.pad_token_id:
                labels[i] = -100
        enc["labels"] = labels
        return enc

    logger.info("Tokenising train …")
    train_tok = ds.map(tokenize, remove_columns=ds.column_names, num_proc=4)
    logger.info("Tokenising val …")
    val_tok   = val_ds.map(tokenize, remove_columns=val_ds.column_names, num_proc=4)
    train_tok.set_format("torch")
    val_tok.set_format("torch")
    return train_tok, val_tok


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    # 1. Tokenizer & model
    logger.info(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float32 if args.model_name == "gpt2" else torch.bfloat16,
    )
    logger.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 2. Data
    train_ds, val_ds = build_sft_dataset(
        tokenizer,
        max_length=args.max_length,
        max_samples=args.max_train_samples,
    )
    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # 3. Training arguments
    # ── Explanation of key hyperparameters ────────────────────────────────
    # learning_rate = 2e-5 : standard for fine-tuning pre-trained LMs
    # weight_decay  = 0.01 : L2 regularisation prevents overfitting
    # warmup_ratio  = 0.05 : linear warmup avoids early divergence
    # gradient_accumulation: simulate larger batch on limited GPU
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        evaluation_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=50,
        fp16=False,  # GPT-2 small → float32 is fine
        report_to="tensorboard",
        run_name="sft_gpt2",
        dataloader_num_workers=2,
        push_to_hub=False,
    )

    # 4. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # 5. Train
    with ExperimentTracker(
        project="rlhf_demo01",
        run_name="sft_gpt2",
        config=vars(args),
    ) as tracker:
        logger.info("▶ Starting SFT training …")
        result = trainer.train()
        logger.info(f"Training complete. Steps: {result.global_step}")

        # 6. Save
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        logger.info(f"Model saved → {args.output_dir}")

        # 7. Final eval
        metrics = trainer.evaluate()
        metrics["train_loss"] = result.training_loss
        save_metrics(metrics, f"{args.output_dir}/sft_metrics.json")
        logger.info(f"Final val loss: {metrics['eval_loss']:.4f}")
        tracker.log(metrics, step=result.global_step)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SFT fine-tuning on HH-RLHF")
    p.add_argument("--model_name",       default="gpt2")
    p.add_argument("--output_dir",       default="./checkpoints/sft")
    p.add_argument("--epochs",           type=int,   default=1)
    p.add_argument("--max_steps",        type=int,   default=1000)
    p.add_argument("--max_train_samples",type=int,   default=10000)
    p.add_argument("--batch_size",       type=int,   default=8)
    p.add_argument("--grad_accum",       type=int,   default=4)
    p.add_argument("--max_length",       type=int,   default=512)
    p.add_argument("--lr",               type=float, default=2e-5)
    p.add_argument("--eval_steps",       type=int,   default=200)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    metrics = train(args)
    print("\n✓ SFT training complete.")
    print(f"  Val loss : {metrics.get('eval_loss', 'N/A'):.4f}")
    print(f"  Checkpoint → {args.output_dir}")
    print("\nNext: python step2_reward.py --sft_checkpoint", args.output_dir)
