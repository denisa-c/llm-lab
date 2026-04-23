"""
shared/eval_utils.py
────────────────────
Shared evaluation helpers used across all demos.
Includes: reward scoring, win-rate calculation, ROUGE/BLEU,
calibration (ECE), and hallucination proxies.
"""

from __future__ import annotations
import json
import math
import logging
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Reward model evaluation
# ─────────────────────────────────────────────────────────────────────────────

def score_preference_accuracy(
    chosen_rewards: List[float],
    rejected_rewards: List[float],
) -> Dict[str, float]:
    """
    Compute accuracy with which reward model ranks chosen > rejected.

    Args:
        chosen_rewards:   scalar rewards for preferred responses
        rejected_rewards: scalar rewards for dispreferred responses

    Returns:
        dict with accuracy, mean_margin, and std_margin
    """
    assert len(chosen_rewards) == len(rejected_rewards)
    margins = [c - r for c, r in zip(chosen_rewards, rejected_rewards)]
    correct = sum(m > 0 for m in margins)
    return {
        "preference_accuracy": correct / len(margins),
        "mean_margin": float(np.mean(margins)),
        "std_margin":  float(np.std(margins)),
        "pct_ties":    sum(m == 0 for m in margins) / len(margins),
    }


def spearman_with_human(
    model_scores: List[float],
    human_scores: List[float],
) -> Dict[str, float]:
    """Spearman ρ and Pearson r vs human judgements."""
    rho, p_spearman = spearmanr(model_scores, human_scores)
    r,   p_pearson  = pearsonr(model_scores, human_scores)
    return {
        "spearman_rho": float(rho),
        "spearman_p":   float(p_spearman),
        "pearson_r":    float(r),
        "pearson_p":    float(p_pearson),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Win-rate (pairwise)
# ─────────────────────────────────────────────────────────────────────────────

def compute_win_rate(
    system_a_wins: int,
    system_b_wins: int,
    ties: int = 0,
) -> Dict[str, float]:
    """Compute win-rates for a pairwise A-vs-B evaluation."""
    total = system_a_wins + system_b_wins + ties
    return {
        "win_rate_a":   system_a_wins / total,
        "win_rate_b":   system_b_wins / total,
        "tie_rate":     ties / total,
        "net_win_a":    (system_a_wins - system_b_wins) / total,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Generation quality
# ─────────────────────────────────────────────────────────────────────────────

def compute_rouge(
    predictions: List[str],
    references:  List[str],
) -> Dict[str, float]:
    """Compute ROUGE-1/2/L using the `evaluate` library."""
    try:
        import evaluate as hf_eval
        rouge = hf_eval.load("rouge")
        result = rouge.compute(predictions=predictions, references=references)
        return {k: float(v) for k, v in result.items()}
    except Exception as e:
        logger.warning(f"ROUGE failed: {e}")
        return {}


def compute_bleu(
    predictions: List[str],
    references:  List[List[str]],
) -> Dict[str, float]:
    """Corpus-level BLEU score."""
    try:
        import evaluate as hf_eval
        bleu = hf_eval.load("bleu")
        result = bleu.compute(predictions=predictions, references=references)
        return {"bleu": float(result["bleu"]), "precisions": result["precisions"]}
    except Exception as e:
        logger.warning(f"BLEU failed: {e}")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Calibration: Expected Calibration Error (ECE)
# ─────────────────────────────────────────────────────────────────────────────

def expected_calibration_error(
    confidences: List[float],
    correct:     List[bool],
    n_bins:      int = 10,
) -> float:
    """
    ECE: measures how well model confidence tracks empirical accuracy.
    Lower is better. Perfectly calibrated → ECE = 0.
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n   = len(confidences)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = [(lo <= c < hi) for c in confidences]
        if not any(mask):
            continue
        bin_conf = np.mean([c for c, m in zip(confidences, mask) if m])
        bin_acc  = np.mean([int(a) for a, m in zip(correct, mask) if m])
        bin_n    = sum(mask)
        ece += (bin_n / n) * abs(bin_acc - bin_conf)
    return float(ece)


# ─────────────────────────────────────────────────────────────────────────────
# Hallucination proxy metrics
# ─────────────────────────────────────────────────────────────────────────────

def factual_consistency_score(
    generated: str,
    reference: str,
    method: str = "token_overlap",
) -> float:
    """
    Lightweight proxy for factual consistency.
    method='token_overlap': unigram precision of generated vs reference.
    For a stronger signal use NLI-based approaches (see demo10).
    """
    if method == "token_overlap":
        gen_toks = set(generated.lower().split())
        ref_toks = set(reference.lower().split())
        if not gen_toks:
            return 0.0
        return len(gen_toks & ref_toks) / len(gen_toks)
    raise ValueError(f"Unknown method: {method}")


def abstention_rate(responses: List[str], abstention_phrases: Optional[List[str]] = None) -> float:
    """Fraction of responses that express uncertainty / refusal."""
    if abstention_phrases is None:
        abstention_phrases = [
            "i don't know", "i dont know", "i am not sure", "i cannot",
            "i'm not certain", "im not certain", "as an ai",
            "i don't have information", "i dont have information",
            "i cannot confirm",
        ]
    count = 0
    for r in responses:
        if any(p in r.lower() for p in abstention_phrases):
            count += 1
    return count / len(responses)


# ─────────────────────────────────────────────────────────────────────────────
# Inter-rater agreement
# ─────────────────────────────────────────────────────────────────────────────

def cohens_kappa(rater_a: List[int], rater_b: List[int]) -> float:
    """
    Cohen's κ for two raters with integer labels.
    κ = (P_o - P_e) / (1 - P_e)
    """
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(rater_a, rater_b))


# ─────────────────────────────────────────────────────────────────────────────
# Perplexity
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_perplexity(
    model,
    tokenizer,
    texts: List[str],
    stride:    int = 512,
    max_length: int = 1024,
    device:    str = "cuda",
) -> float:
    """
    Sliding-window perplexity for long texts.
    Lower perplexity → model finds text more probable.
    """
    model.eval()
    nlls = []
    for text in texts:
        encodings = tokenizer(text, return_tensors="pt")
        seq_len = encodings.input_ids.size(1)
        prev_end_loc = 0
        for begin_loc in range(0, seq_len, stride):
            end_loc   = min(begin_loc + max_length, seq_len)
            trg_len   = end_loc - prev_end_loc
            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100
            outputs = model(input_ids, labels=target_ids)
            nlls.append(outputs.loss.item() * trg_len)
            prev_end_loc = end_loc
            if end_loc == seq_len:
                break
    return math.exp(sum(nlls) / sum(
        min(max_length, enc.input_ids.size(1))
        for enc in [tokenizer(t, return_tensors="pt") for t in texts]
    ))


# ─────────────────────────────────────────────────────────────────────────────
# Summary printer
# ─────────────────────────────────────────────────────────────────────────────

def print_eval_table(metrics: Dict[str, float], title: str = "Evaluation Results") -> None:
    """Pretty-print evaluation metrics to stdout."""
    try:
        from rich.table import Table
        from rich.console import Console
        console = Console()
        table = Table(title=title, show_header=True, header_style="bold cyan")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")
        for k, v in sorted(metrics.items()):
            table.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
        console.print(table)
    except ImportError:
        print(f"\n{'─'*40}\n{title}\n{'─'*40}")
        for k, v in sorted(metrics.items()):
            print(f"  {k:<35} {v:.4f}" if isinstance(v, float) else f"  {k:<35} {v}")
