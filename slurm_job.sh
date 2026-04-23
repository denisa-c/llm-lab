#!/bin/bash
#SBATCH --job-name=llm_deepspeed
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --partition=gpu

# ── Environment ───────────────────────────────────────────────────────────────
module load cuda/12.1 python/3.10
source ~/.venv/bin/activate

export HF_TOKEN="${HF_TOKEN}"
export WANDB_API_KEY="${WANDB_API_KEY}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

# ── NCCL settings for multi-node (single-node safe too) ──────────────────────
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2

# ── Logging ───────────────────────────────────────────────────────────────────
mkdir -p logs
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -4)"

# ── DeepSpeed launch ──────────────────────────────────────────────────────────
# --num_gpus: number of GPUs on this node
# --master_port: must be unique per job (use SLURM job ID mod for safety)
MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

deepspeed \
  --num_gpus=4 \
  --master_port=${MASTER_PORT} \
  train.py \
  --model_name meta-llama/Meta-Llama-3-8B \
  --output_dir ./checkpoints/deepspeed_lora \
  --max_steps 500 \
  --max_train_samples 10000 \
  --lr 2e-4

echo "Job finished: $(date)"
