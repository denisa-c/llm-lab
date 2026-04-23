# LLM Alignment & Trustworthy AI — Hands-On Lab

A complete, runnable codebase covering all 10 demos from the expert roadmap.
Each demo includes step-by-step guidance, tests, validation, performance evaluation, and fine-tuning.

## Project Structure

```
llm_alignment_lab/
├── shared/                   # Utilities reused across demos
│   ├── data_utils.py         # Dataset loading, preprocessing
│   ├── eval_utils.py         # Shared evaluation helpers
│   ├── model_utils.py        # Model loading, LoRA setup
│   └── logging_utils.py      # Experiment tracking
├── configs/                  # YAML configs for each demo
├── tests/                    # Unit + integration tests
├── demo01_rlhf_scratch/      # RLHF: SFT → Reward Model → PPO on GPT-2
├── demo02_dpo_vs_ppo/        # DPO vs PPO on Mistral-7B
├── demo03_medical_reward_model/  # Medical preference dataset + RM
├── demo04_deepspeed_finetuning/  # Multi-GPU ZeRO-3 + LoRA
├── demo05_confidential_compute/  # SGX/Gramine confidential inference
├── demo06_medical_rag/       # Medical RAG with FAISS + MedCPT
├── demo07_cot_distillation/  # Chain-of-thought distillation
├── demo08_multilingual_rag/  # Multilingual RAG (EN/FR/DE/AR)
├── demo09_react_agent/       # ReAct agent with 5 tools
└── demo10_llm_judge/         # LLM-as-Judge evaluation framework
```

## Quick Start

```bash
# 1. Install base dependencies
pip install -r requirements.txt

# 2. Run any demo
cd demo01_rlhf_scratch
python train.py --config ../configs/demo01.yaml

# 3. Run tests
pytest tests/ -v

# 4. Run evaluation
python evaluate.py --checkpoint ./checkpoints/final
```

## Hardware Requirements

| Demo | Min GPU VRAM | Recommended |
|------|-------------|-------------|
| 01 RLHF GPT-2 | 4GB | Any GPU |
| 02 DPO/PPO | 24GB | A100 40GB |
| 03 Medical RM | 16GB | A100 40GB |
| 04 DeepSpeed | 4×24GB | 4×A100 |
| 05 Confidential | CPU only | CPU |
| 06 Medical RAG | 16GB | A100 40GB |
| 07 CoT Distillation | 16GB | A100 40GB |
| 08 Multilingual RAG | 16GB | A100 40GB |
| 09 ReAct Agent | 24GB | A100 40GB |
| 10 LLM Judge | API only | API |

## Environment Variables

```bash
export HF_TOKEN="your_huggingface_token"
export OPENAI_API_KEY="your_openai_key"       # for demo 10 judge
export WANDB_API_KEY="your_wandb_key"         # experiment tracking
export PUBMED_API_KEY="your_pubmed_key"       # for demo 09 agent
```
