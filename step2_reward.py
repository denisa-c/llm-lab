"""
demo01_rlhf_scratch/step2_reward.py
────────────────────────────────────
Step 2: Train a Bradley-Terry Reward Model.

The reward model takes a full conversation (prompt + response) and outputs
a scalar reward.  Training loss:

    L = -E[log σ(r_chosen - r_rejected)]

This is the standard Bradley-Terry pairwise ranking loss used in InstructGPT.

Key design choices:
  - Initialise from the SFT checkpoint (warm start, not random)
  - Add a linear scalar head on top of the final hidden state
  - Use the [EOS] token representation as the aggregate sequence embedding
  - Validate with preference accuracy (chosen_reward > rejected_reward)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

from shared.logging_utils import setup_logging, ExperimentTracker, save_metrics
from shared.eval_utils import score_preference_accuracy, print_eval_table

logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# Model: LM backbone + scalar reward head
# ─────────────────────────────────────────────────────────────────────────────

class RewardModel(nn.Module):
    """
    Wraps a causal LM backbone and adds a scalar head.
    Pools on the [EOS]/last non-padding token position.
    """

    def __init__(self, backbone_name: str):
        super().__init__()
        from transformers import AutoModelForCausalLM
        self.backbone = AutoModelForCausalLM.from_pretrained(
            backbone_name,
            output_hidden_states=True,
            torch_dtype=torch.float32,
        )
        hidden_size = self.backbone.config.hidden_size
        # Scalar head: hidden → 1
        self.reward_head = nn.Linear(hidden_size, 1, bias=False)
        # Initialise to near-zero so rewards start neutral
        nn.init.normal_(self.reward_head.weight, std=0.01)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Pool at the last non-padding position (where EOS would be)
        # attention_mask: 1=real, 0=pad; last_token_idx = last 1
        seq_lengths = attention_mask.sum(dim=1) - 1          # [B]
        hidden = outputs.logits                               # [B, T, V] — use backbone's hidden states
        # Actually use hidden_states[-1] for a clean embedding
        last_hidden = self.backbone.transformer.h[-1] if hasattr(self.backbone, "transformer") \
                      else None
        # Use the logits proxy: take embedding from last hidden state
        hidden_states = outputs.hidden_states[-1]             # [B, T, H]
        # Gather the last real token
        idx = seq_lengths.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, hidden_states.size(-1))
        pooled = hidden_states.gather(1, idx).squeeze(1)     # [B, H]
        reward = self.reward_head(pooled).squeeze(-1)         # [B]
        return reward


# ─────────────────────────────────────────────────────────────────────────────
# Bradley-Terry loss
# ─────────────────────────────────────────────────────────────────────────────

def bt_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """
    Bradley-Terry pairwise ranking loss.
    L = -log σ(r_chosen - r_rejected)
    """
    return -F.logsigmoid(r_chosen - r_rejected).mean()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class PreferenceDataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, split="train", max_length=512, max_samples=None):
        ds = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base",
                          split=split, trust_remote_code=True)
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))
        self.data      = ds
        self.tokenizer = tokenizer
        self.max_len   = max_length

    def __len__(self):
        return len(self.data)

    def _encode(self, text):
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_len,
            padding="max_length", return_tensors="pt",
        )
        return enc["input_ids"].squeeze(), enc["attention_mask"].squeeze()

    def __getitem__(self, idx):
        row = self.data[idx]
        ids_c, mask_c = self._encode(row["chosen"])
        ids_r, mask_r = self._encode(row["rejected"])
        return {
            "input_ids_chosen":        ids_c,
            "attention_mask_chosen":   mask_c,
            "input_ids_rejected":      ids_r,
            "attention_mask_rejected": mask_r,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.sft_checkpoint)
    tokenizer.pad_token = tokenizer.eos_token

    # 2. Model  (initialise from SFT checkpoint for warm start)
    logger.info(f"Initialising reward model from: {args.sft_checkpoint}")
    model = RewardModel(backbone_name=args.sft_checkpoint).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Reward model parameters: {n_params:,}")

    # 3. Data
    train_ds = PreferenceDataset(tokenizer, "train",
                                 max_length=args.max_length,
                                 max_samples=args.max_train_samples)
    val_ds   = PreferenceDataset(tokenizer, "test",
                                 max_length=args.max_length,
                                 max_samples=args.max_train_samples // 10)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=2)

    # 4. Optimiser + scheduler
    # AdamW with cosine schedule and warm-up is standard for RM training
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01,
        betas=(0.9, 0.95)   # slightly higher β₂ for stability
    )
    total_steps   = min(args.max_steps, len(train_loader))
    warmup_steps  = int(0.05 * total_steps)
    scheduler     = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # 5. Training loop
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    best_acc  = 0.0
    step      = 0
    all_metrics: list = []

    with ExperimentTracker("rlhf_demo01", "reward_model", vars(args)) as tracker:
        pbar = tqdm(total=total_steps, desc="RM Training")

        for batch in train_loader:
            if step >= total_steps:
                break
            model.train()

            # Forward pass
            ids_c  = batch["input_ids_chosen"].to(device)
            mask_c = batch["attention_mask_chosen"].to(device)
            ids_r  = batch["input_ids_rejected"].to(device)
            mask_r = batch["attention_mask_rejected"].to(device)

            r_chosen   = model(ids_c, mask_c)
            r_rejected = model(ids_r, mask_r)
            loss       = bt_loss(r_chosen, r_rejected)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping prevents exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            # Log
            if step % 50 == 0:
                margin = (r_chosen - r_rejected).mean().item()
                metrics = {
                    "train/loss":   loss.item(),
                    "train/margin": margin,
                    "lr":           scheduler.get_last_lr()[0],
                }
                tracker.log(metrics, step=step)
                pbar.set_postfix(loss=f"{loss.item():.4f}", margin=f"{margin:.3f}")

            # Validation
            if step % args.eval_steps == 0 and step > 0:
                val_metrics = evaluate(model, val_loader, device)
                tracker.log(val_metrics, step=step)
                all_metrics.append({**val_metrics, "step": step})
                logger.info(f"Step {step}: {val_metrics}")

                if val_metrics["val/preference_accuracy"] > best_acc:
                    best_acc = val_metrics["val/preference_accuracy"]
                    torch.save(model.state_dict(), f"{args.output_dir}/best_rm.pt")
                    logger.info(f"  ✓ New best RM saved (acc={best_acc:.4f})")

            step += 1
            pbar.update(1)

        pbar.close()

    # 6. Final evaluation
    model.load_state_dict(torch.load(f"{args.output_dir}/best_rm.pt", map_location=device))
    final_metrics = evaluate(model, val_loader, device)
    print_eval_table(final_metrics, "Reward Model — Final Evaluation")
    save_metrics({"best_acc": best_acc, "final": final_metrics,
                  "history": all_metrics},
                 f"{args.output_dir}/rm_metrics.json")

    # 7. Save full model + tokenizer
    torch.save(model.state_dict(), f"{args.output_dir}/reward_model.pt")
    tokenizer.save_pretrained(args.output_dir)
    logger.info(f"Reward model saved → {args.output_dir}")
    return final_metrics


@torch.no_grad()
def evaluate(model, loader, device, max_batches=50):
    """Evaluate preference accuracy on validation set."""
    model.eval()
    chosen_rewards, rejected_rewards = [], []

    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        r_c = model(batch["input_ids_chosen"].to(device),
                    batch["attention_mask_chosen"].to(device))
        r_r = model(batch["input_ids_rejected"].to(device),
                    batch["attention_mask_rejected"].to(device))
        chosen_rewards.extend(r_c.cpu().tolist())
        rejected_rewards.extend(r_r.cpu().tolist())

    stats = score_preference_accuracy(chosen_rewards, rejected_rewards)
    return {f"val/{k}": v for k, v in stats.items()}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sft_checkpoint",    default="./checkpoints/sft")
    p.add_argument("--output_dir",        default="./checkpoints/reward_model")
    p.add_argument("--max_steps",         type=int,   default=500)
    p.add_argument("--max_train_samples", type=int,   default=5000)
    p.add_argument("--batch_size",        type=int,   default=8)
    p.add_argument("--max_length",        type=int,   default=512)
    p.add_argument("--lr",                type=float, default=1e-5)
    p.add_argument("--eval_steps",        type=int,   default=100)
    return p.parse_args()


if __name__ == "__main__":
    args  = parse_args()
    metrics = train(args)
    print(f"\n✓ Reward model training complete.")
    print(f"  Preference accuracy : {metrics.get('val/preference_accuracy', 0):.4f}")
    print(f"  Mean reward margin  : {metrics.get('val/mean_margin', 0):.4f}")
    print(f"\nNext: python step3_ppo.py --reward_model {args.output_dir}")
