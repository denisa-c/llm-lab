"""
demo04_deepspeed_finetuning/train.py
─────────────────────────────────────
Multi-GPU fine-tuning with DeepSpeed ZeRO-3 + LoRA (QLoRA).

DeepSpeed ZeRO (Zero Redundancy Optimizer) stages:
  ZeRO-1: Shard optimiser states across GPUs
  ZeRO-2: Shard gradients + optimiser states
  ZeRO-3: Shard model parameters + gradients + optimiser states
           → enables training models larger than any single GPU's VRAM

With ZeRO-3 + QLoRA on 4×A100-40GB:
  LLaMA-3-8B   → fits comfortably (needs ~10GB per GPU)
  LLaMA-3-70B  → fits with 4-bit quantisation (~17GB per GPU)

Launch command:
  deepspeed --num_gpus=4 train.py --config ../configs/demo04.yaml

Or with SLURM (see slurm_job.sh):
  sbatch slurm_job.sh
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig

from shared.logging_utils import setup_logging, ExperimentTracker, save_metrics
from shared.eval_utils import print_eval_table

logger = setup_logging()

# ── DeepSpeed ZeRO-3 config (inline JSON) ────────────────────────────────────
# Explanation of key settings:
#   stage: 3             → full ZeRO-3 (parameter + gradient + optimiser sharding)
#   overlap_comm: true   → overlap gradient communication with computation
#   reduce_scatter: true → use reduce-scatter for gradient aggregation
#   allgather_partitions: true → all-gather model params when needed
#   contiguous_gradients: true → store gradients contiguously (memory efficiency)

DEEPSPEED_CONFIG = {
    "zero_optimization": {
        "stage": 3,
        "overlap_comm": True,
        "contiguous_gradients": True,
        "reduce_scatter": True,
        "reduce_bucket_size": 5e8,
        "allgather_partitions": True,
        "allgather_bucket_size": 5e8,
        "stage3_prefetch_bucket_size": 5e8,
        "stage3_param_persistence_threshold": 1e6,
        "sub_group_size": 1e9,
        "stage3_max_live_parameters": 1e9,
        "stage3_max_reuse_distance": 1e9,
    },
    "bf16": {"enabled": True},
    "gradient_clipping": 1.0,
    "train_micro_batch_size_per_gpu": 2,
    "gradient_accumulation_steps": 8,
    "steps_per_print": 50,
    "wall_clock_breakdown": False,
}

import json

def save_ds_config(path: str) -> str:
    """Write DeepSpeed config JSON to disk and return the path."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(DEEPSPEED_CONFIG, f, indent=2)
    return path


def build_dataset(tokenizer, max_length=1024, max_samples=5000):
    """Simple SFT dataset from Alpaca-cleaned."""
    try:
        ds = load_dataset("yahma/alpaca-cleaned", split="train", trust_remote_code=True)
    except Exception:
        # Fallback to HH-RLHF if Alpaca unavailable
        ds = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base",
                          split="train", trust_remote_code=True)

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    def tokenize(example):
        # Handle both Alpaca and HH-RLHF format
        if "instruction" in example:
            text = f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example.get('output', '')}"
        else:
            text = example.get("chosen", "")
        enc = tokenizer(text, truncation=True, max_length=max_length,
                        padding="max_length")
        enc["labels"] = enc["input_ids"].copy()
        return enc

    return ds.map(tokenize, remove_columns=ds.column_names, num_proc=4)


def train(args):
    # ── 1. Save DeepSpeed config ──────────────────────────────────────────
    ds_config_path = f"{args.output_dir}/ds_config.json"
    save_ds_config(ds_config_path)

    # ── 2. QLoRA model ────────────────────────────────────────────────────
    logger.info(f"Loading model: {args.model_name}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    # Note: with DeepSpeed ZeRO-3, device_map must NOT be "auto"
    # DeepSpeed handles device placement itself
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map=None,     # ← required for DeepSpeed
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # ── 3. LoRA adapters ──────────────────────────────────────────────────
    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        bias="none", task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── 4. Tokenizer ──────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── 5. Dataset ────────────────────────────────────────────────────────
    train_ds = build_dataset(tokenizer, args.max_length, args.max_train_samples)
    train_ds.set_format("torch")

    # ── 6. Training args with DeepSpeed ──────────────────────────────────
    # Key settings for multi-GPU ZeRO-3:
    #   deepspeed = config path
    #   gradient_checkpointing = True  → save activation memory
    #   bf16 = True                    → bfloat16 mixed precision
    #   local_rank set by deepspeed launcher
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        deepspeed=ds_config_path,
        logging_steps=20,
        save_strategy="steps",
        save_steps=100,
        report_to="tensorboard",
        local_rank=int(os.environ.get("LOCAL_RANK", -1)),
        dataloader_num_workers=4,
        remove_unused_columns=True,
    )

    # ── 7. Trainer ────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    # ── 8. Profile memory before training ─────────────────────────────────
    if torch.cuda.is_available():
        logger.info(f"GPU memory before training: "
                    f"{torch.cuda.memory_allocated()/1e9:.2f} GB allocated, "
                    f"{torch.cuda.memory_reserved()/1e9:.2f} GB reserved")

    # ── 9. Train ──────────────────────────────────────────────────────────
    logger.info("▶ Starting DeepSpeed ZeRO-3 training …")
    result = trainer.train()

    # ── 10. Memory profiling after training ───────────────────────────────
    mem_metrics = {}
    if torch.cuda.is_available():
        mem_metrics = {
            "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
            "reserved_memory_gb": torch.cuda.memory_reserved() / 1e9,
        }
        logger.info(f"Peak GPU memory: {mem_metrics['peak_gpu_memory_gb']:.2f} GB")

    # ── 11. Save ──────────────────────────────────────────────────────────
    # With ZeRO-3, only save on rank 0 to avoid duplicate writes
    if training_args.local_rank in [-1, 0]:
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        metrics = {
            "train_loss":   result.training_loss,
            "train_steps":  result.global_step,
            **mem_metrics,
        }
        save_metrics(metrics, f"{args.output_dir}/train_metrics.json")
        print_eval_table(metrics, "DeepSpeed Training Metrics")

    return result


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name",         default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--output_dir",         default="./checkpoints/deepspeed_lora")
    p.add_argument("--epochs",             type=int,   default=1)
    p.add_argument("--max_steps",          type=int,   default=200)
    p.add_argument("--max_train_samples",  type=int,   default=2000)
    p.add_argument("--max_length",         type=int,   default=1024)
    p.add_argument("--lr",                 type=float, default=2e-4)
    p.add_argument("--local_rank",         type=int,   default=-1)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = train(args)
    print(f"\n✓ DeepSpeed training complete.")
    print(f"  Loss: {result.training_loss:.4f}")
    print(f"\nTip: Profile further with:")
    print(f"  deepspeed --num_gpus=4 train.py 2>&1 | grep 'throughput'")
