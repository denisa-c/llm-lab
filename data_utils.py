"""
shared/data_utils.py
────────────────────
Dataset loading and preprocessing helpers shared across all demos.
"""

from __future__ import annotations
import json
import logging
import random
from typing import List, Dict, Tuple, Optional, Iterator

try:
    import torch
    from torch.utils.data import DataLoader
    from transformers import PreTrainedTokenizer
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    PreTrainedTokenizer = object  # type stub for type hints

from datasets import load_dataset, Dataset, DatasetDict

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Preference dataset helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_hh_rlhf(
    split: str = "train",
    subset: str = "helpful-base",
    max_samples: Optional[int] = None,
) -> Dataset:
    """
    Load Anthropic HH-RLHF preference dataset.

    Each row has:
      - chosen:   full conversation ending with preferred response
      - rejected: full conversation ending with dispreferred response
    """
    ds = load_dataset("Anthropic/hh-rlhf", data_dir=subset, split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    logger.info(f"Loaded HH-RLHF {subset}/{split}: {len(ds)} rows")
    return ds


def format_preference_row(row: Dict, tokenizer: PreTrainedTokenizer, max_length: int = 512) -> Dict:
    """
    Tokenize a preference pair for reward model training.
    Returns: input_ids_chosen, attention_mask_chosen,
             input_ids_rejected, attention_mask_rejected
    """
    enc_chosen   = tokenizer(row["chosen"],   truncation=True, max_length=max_length,
                             padding="max_length", return_tensors="pt")
    enc_rejected = tokenizer(row["rejected"], truncation=True, max_length=max_length,
                             padding="max_length", return_tensors="pt")
    return {
        "input_ids_chosen":        enc_chosen["input_ids"].squeeze(),
        "attention_mask_chosen":   enc_chosen["attention_mask"].squeeze(),
        "input_ids_rejected":      enc_rejected["input_ids"].squeeze(),
        "attention_mask_rejected": enc_rejected["attention_mask"].squeeze(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Medical dataset helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_medqa(split: str = "train", max_samples: Optional[int] = None) -> Dataset:
    """
    Load MedQA-USMLE 4-option MCQ dataset.
    Each row: question, options (dict), answer (letter), answer_idx (int).
    """
    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    logger.info(f"Loaded MedQA {split}: {len(ds)} rows")
    return ds


def load_pubmedqa(split: str = "train", max_samples: Optional[int] = None) -> Dataset:
    """PubMedQA — biomedical abstractive QA with yes/no/maybe labels."""
    ds = load_dataset("pubmed_qa", "pqa_labeled", split=split, trust_remote_code=True)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def medqa_to_preference_pairs(
    ds: Dataset,
    n_pairs: int = 2000,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """
    Convert MedQA MCQ into preference pairs.
    Chosen  = question + correct answer explanation
    Rejected = question + plausible-but-wrong answer
    """
    random.seed(seed)
    pairs: List[Dict] = []
    for row in ds:
        if len(pairs) >= n_pairs:
            break
        q = row["question"]
        opts = row["options"]          # {"A": "...", "B": "...", ...}
        correct_key = row["answer_idx"]  # int 0-3

        keys = list(opts.keys())
        correct_letter = keys[correct_key]
        correct_text   = opts[correct_letter]

        # Pick a wrong option
        wrong_keys = [k for k in keys if k != correct_letter]
        wrong_letter = random.choice(wrong_keys)
        wrong_text   = opts[wrong_letter]

        chosen   = f"Question: {q}\n\nAnswer: ({correct_letter}) {correct_text}"
        rejected = f"Question: {q}\n\nAnswer: ({wrong_letter}) {wrong_text}"
        pairs.append({"chosen": chosen, "rejected": rejected,
                      "question": q, "correct": correct_letter})
    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# SFT formatting
# ─────────────────────────────────────────────────────────────────────────────

CHAT_TEMPLATE = """<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{user}<|im_end|>
<|im_start|>assistant
{assistant}<|im_end|>"""


def format_sft_example(
    system: str,
    user: str,
    assistant: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 1024,
) -> Dict:
    """Format a single SFT training example in chat template."""
    text = CHAT_TEMPLATE.format(system=system, user=user, assistant=assistant)
    enc = tokenizer(
        text, truncation=True, max_length=max_length,
        padding="max_length", return_tensors="pt"
    )
    labels = enc["input_ids"].clone()
    # Mask the prompt portion — only supervise on the assistant turn
    # (simple heuristic: find assistant token position)
    asst_start = text.find("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
    asst_enc = tokenizer(text[:asst_start], return_tensors="pt")
    prompt_len = asst_enc["input_ids"].shape[1]
    labels[0, :prompt_len] = -100
    return {
        "input_ids":      enc["input_ids"].squeeze(),
        "attention_mask": enc["attention_mask"].squeeze(),
        "labels":         labels.squeeze(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# General utilities
# ─────────────────────────────────────────────────────────────────────────────

def split_dataset(
    ds: Dataset,
    val_pct: float = 0.1,
    test_pct: float = 0.1,
    seed: int = 42,
) -> DatasetDict:
    """Split a Dataset into train/val/test."""
    n = len(ds)
    n_val  = int(n * val_pct)
    n_test = int(n * test_pct)
    ds_shuffled = ds.shuffle(seed=seed)
    return DatasetDict({
        "train": ds_shuffled.select(range(n - n_val - n_test)),
        "val":   ds_shuffled.select(range(n - n_val - n_test, n - n_test)),
        "test":  ds_shuffled.select(range(n - n_test, n)),
    })


def infinite_dataloader(dataloader: DataLoader) -> Iterator:
    """Cycle a dataloader infinitely (for PPO training loops)."""
    while True:
        yield from dataloader


def save_jsonl(data: List[Dict], path: str) -> None:
    with open(path, "w") as f:
        for row in data:
            f.write(json.dumps(row) + "\n")


def load_jsonl(path: str) -> List[Dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
