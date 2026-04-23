"""
shared/model_utils.py
─────────────────────
Reusable helpers for loading models, applying LoRA, and managing checkpoints.
Used by all demos.
"""

from __future__ import annotations
import os
import logging
from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    PeftModel,
    prepare_model_for_kbit_training,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Quantisation configs
# ─────────────────────────────────────────────────────────────────────────────

def get_bnb_config(load_in_4bit: bool = True) -> BitsAndBytesConfig:
    """Return a BitsAndBytes quantisation config for QLoRA."""
    if load_in_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    return BitsAndBytesConfig(load_in_8bit=True)


# ─────────────────────────────────────────────────────────────────────────────
# LoRA configs
# ─────────────────────────────────────────────────────────────────────────────

LORA_PRESETS = {
    # (r, alpha, dropout)  — balance between capacity and memory
    "light":   LoraConfig(r=8,  lora_alpha=16,  lora_dropout=0.05, bias="none",
                          task_type=TaskType.CAUSAL_LM,
                          target_modules=["q_proj", "v_proj"]),
    "medium":  LoraConfig(r=16, lora_alpha=32,  lora_dropout=0.05, bias="none",
                          task_type=TaskType.CAUSAL_LM,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    "heavy":   LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, bias="none",
                          task_type=TaskType.CAUSAL_LM,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"]),
    "reward":  LoraConfig(r=16, lora_alpha=32,  lora_dropout=0.05, bias="none",
                          task_type=TaskType.SEQ_CLS,
                          target_modules=["q_proj", "v_proj"]),
}


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_causal_lm(
    model_name: str,
    use_qlora: bool = True,
    lora_preset: str = "medium",
    device_map: str = "auto",
    trust_remote_code: bool = False,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load a causal LM with optional QLoRA.

    Steps:
      1. Load tokenizer (set pad_token if missing).
      2. Load model with BnB quant if use_qlora=True.
      3. Prepare for k-bit training (gradient checkpointing, cast norms).
      4. Wrap with PEFT LoRA adapters.

    Returns:
        (model, tokenizer)
    """
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote_code
    )
    # Many models (LLaMA, Mistral) lack a pad token — use EOS as fallback
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info(f"Loading model: {model_name}  |  QLoRA={use_qlora}")
    kwargs: dict = {
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
        "torch_dtype": torch.bfloat16,
    }
    if use_qlora:
        kwargs["quantization_config"] = get_bnb_config(load_in_4bit=True)

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if use_qlora:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )

    lora_cfg = LORA_PRESETS[lora_preset]
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    return model, tokenizer


def load_reward_model(
    model_name: str,
    num_labels: int = 1,
    use_qlora: bool = True,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    """
    Load a sequence-classification model for reward modeling.

    num_labels=1  → scalar reward output (standard for RLHF reward models).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict = {"torch_dtype": torch.bfloat16, "device_map": "auto",
                    "num_labels": num_labels}
    if use_qlora:
        kwargs["quantization_config"] = get_bnb_config()

    model = AutoModelForSequenceClassification.from_pretrained(model_name, **kwargs)
    if use_qlora:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LORA_PRESETS["reward"]
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    return model, tokenizer


def load_peft_checkpoint(
    base_model_name: str,
    checkpoint_path: str,
    device_map: str = "auto",
) -> Tuple[PeftModel, AutoTokenizer]:
    """Load a base model and merge saved LoRA adapters."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )
    model = PeftModel.from_pretrained(base, checkpoint_path)
    return model, tokenizer


def count_parameters(model) -> dict:
    """Return total vs trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "pct_trainable": 100 * trainable / total,
    }
