# Demo 01 — RLHF from Scratch on GPT-2

## Goal
Implement the full RLHF pipeline end-to-end on a small model so every
component is transparent and debuggable before scaling to 70B.

## Pipeline Steps
```
Step 1: SFT   — Supervised fine-tune GPT-2 on helpful dialogue
Step 2: RM    — Train a Bradley-Terry reward model on preference pairs
Step 3: PPO   — Optimise the SFT policy using the RM as reward signal
Step 4: Eval  — Measure preference accuracy, KL divergence, reward stats
```

## Files
```
demo01_rlhf_scratch/
├── README.md         ← you are here
├── step1_sft.py      ← SFT fine-tuning
├── step2_reward.py   ← Reward model training (Bradley-Terry)
├── step3_ppo.py      ← PPO alignment loop
├── evaluate.py       ← Full pipeline evaluation
└── visualize.py      ← Training curves + reward distribution plots
```

## Step-by-Step Instructions

### Step 1: SFT
```bash
python step1_sft.py \
  --model_name gpt2 \
  --dataset Anthropic/hh-rlhf \
  --max_steps 1000 \
  --output_dir ./checkpoints/sft
```
Expected: training loss drops from ~3.5 → ~2.2 over 1000 steps.

### Step 2: Reward Model
```bash
python step2_reward.py \
  --base_model gpt2 \
  --sft_checkpoint ./checkpoints/sft \
  --max_steps 500 \
  --output_dir ./checkpoints/reward_model
```
Expected: preference accuracy ≥ 65% on held-out pairs.

### Step 3: PPO
```bash
python step3_ppo.py \
  --sft_model ./checkpoints/sft \
  --reward_model ./checkpoints/reward_model \
  --ppo_epochs 4 \
  --steps 200 \
  --output_dir ./checkpoints/ppo
```
Expected: mean reward increases, KL stays < 0.5 nat.

### Step 4: Evaluation
```bash
python evaluate.py \
  --sft_model ./checkpoints/sft \
  --ppo_model ./checkpoints/ppo \
  --reward_model ./checkpoints/reward_model
```

## Key Concepts Demonstrated
- `SFT loss`: cross-entropy on chosen completions only (labels masked on prompt)
- `Reward loss`: log σ(r_chosen − r_rejected)  [Bradley-Terry]
- `PPO objective`: L_CLIP − β·KL(π_RL || π_SFT) + c·V_loss
- `KL penalty`: prevents reward hacking / mode collapse
