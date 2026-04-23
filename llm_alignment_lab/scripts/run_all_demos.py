"""
scripts/run_all_demos.py
─────────────────────────
Master script to run all 10 demos sequentially with progress tracking.
Also serves as the definitive fine-tuning guide for each demo.

Usage:
  python scripts/run_all_demos.py --demo all              # Run everything
  python scripts/run_all_demos.py --demo 1                # Run Demo 01 only
  python scripts/run_all_demos.py --demo 5,6,9            # Run multiple
  python scripts/run_all_demos.py --mode validate         # Validate without training
  python scripts/run_all_demos.py --mode finetune --demo 2  # Fine-tune demo 2
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Fine-tuning guide: key parameters to adjust per demo
# ─────────────────────────────────────────────────────────────────────────────

FINE_TUNING_GUIDE = {
    "demo01_rlhf_scratch": {
        "desc": "RLHF on GPT-2",
        "key_params": {
            "SFT learning_rate":    "2e-5 (lower → more stable, higher → faster but may diverge)",
            "RM learning_rate":     "1e-5 (RM needs careful learning rate — too high → unstable)",
            "PPO init_kl_coef":     "0.2  (increase → conservative, decrease → more exploration)",
            "PPO target_kl":        "6.0  (target KL divergence for adaptive controller)",
            "PPO ppo_epochs":       "4    (more epochs per batch → better sample efficiency)",
        },
        "troubleshooting": [
            "If rewards increase but responses collapse: increase init_kl_coef",
            "If rewards don't improve: check reward model preference accuracy ≥ 65%",
            "If training is unstable: reduce learning_rate and increase warmup_ratio",
            "If KL explodes: lower batch_size or reduce ppo_epochs",
        ],
        "expected_results": {
            "SFT val_loss":            "< 2.5 after 1000 steps",
            "RM preference_accuracy":  ">= 0.65 on held-out set",
            "PPO reward improvement":  "PPO mean reward > SFT mean reward",
            "KL divergence":           "< 0.5 nat (healthy alignment)",
        }
    },

    "demo02_dpo_vs_ppo": {
        "desc": "DPO vs PPO comparison",
        "key_params": {
            "DPO beta":             "0.1  (lower → more exploration; higher → stays near SFT)",
            "DPO learning_rate":    "5e-5 (higher than typical SFT due to DPO loss scale)",
            "DPO max_length":       "1024 (includes prompt + response; truncates if longer)",
            "LoRA r":               "16   (increase → more capacity; decrease → less memory)",
        },
        "troubleshooting": [
            "If DPO loss increases: beta may be too high — try 0.05",
            "If chosen/rejected rewards don't diverge: check data quality",
            "If GPU OOM: reduce max_length or batch_size",
            "If judge scores are inconsistent: increase n_prompts for more statistical power",
        ],
        "expected_results": {
            "DPO win rate vs SFT": ">= 55%",
            "Reward margin":       "chosen reward > rejected reward on eval set",
        }
    },

    "demo03_medical_reward_model": {
        "desc": "Medical reward model",
        "key_params": {
            "learning_rate":          "1e-5 (lower than general RM due to medical domain specificity)",
            "max_length":             "512  (increase for longer clinical notes)",
            "n_pairs":                "2000 (more pairs → better calibration, diminishing returns ~5K)",
            "gradient_accumulation":  "4    (effective batch = 4 × batch_size)",
        },
        "troubleshooting": [
            "If preference accuracy < 60%: check data quality, add more diverse wrong answers",
            "If Spearman rho < 0.4: reward model may be overfit — add dropout",
            "If training loss is NaN: reduce learning_rate to 5e-6",
        ],
        "expected_results": {
            "preference_accuracy": ">= 0.70",
            "spearman_rho":        ">= 0.50 vs physician proxy",
            "mean_margin":         "> 0.5 (chosen reward - rejected reward)",
        }
    },

    "demo04_deepspeed_finetuning": {
        "desc": "DeepSpeed ZeRO-3 + LoRA",
        "key_params": {
            "zero_stage":             "3    (use ZeRO-3 for largest models)",
            "per_device_batch_size":  "2    (keep small with ZeRO-3 to avoid OOM)",
            "gradient_accumulation":  "8    (effective batch = 2 × 8 × n_gpus = 64 for 4 GPUs)",
            "LoRA r":                 "16   (use 64 for better quality at cost of memory)",
            "reduce_bucket_size":     "5e8  (tune for network bandwidth — larger = fewer comms)",
        },
        "troubleshooting": [
            "OOM with ZeRO-3: reduce reduce_bucket_size or allgather_bucket_size",
            "Slow training: enable overlap_comm=true and contiguous_gradients=true",
            "NaN loss: disable bf16 temporarily to debug, check for gradient explosion",
            "Deadlock on multi-GPU: set NCCL_DEBUG=INFO and check network topology",
        ],
        "expected_results": {
            "GPU utilisation":     "> 70% (check with nvidia-smi)",
            "training throughput": "Compare tokens/sec with/without ZeRO-3",
            "peak memory":         "< 38GB per GPU for 8B model on 4×A100-40GB",
        }
    },

    "demo05_confidential_compute": {
        "desc": "SGX confidential inference",
        "key_params": {
            "enclave_size":    "32G  (must fit model + peak activations + OS overhead)",
            "max_threads":     "64   (tune for inference concurrency)",
            "AES key size":    "256-bit (minimum for production)",
            "nonce reuse":     "NEVER reuse nonces with AES-GCM",
        },
        "troubleshooting": [
            "SGX init fails: check SGX is enabled in BIOS and kernel module loaded",
            "Decryption fails: verify MRENCLAVE matches between encrypt/decrypt runs",
            "Enclave OOM: increase enclave_size in manifest (must be power of 2)",
            "Attestation fails in cloud: use DCAP not EPID for Azure/AWS",
        ],
        "expected_results": {
            "key_vault":          "PASS — key sealed and unsealed correctly",
            "weight_encryption":  "PASS — AES-256-GCM roundtrip",
            "attestation":        "PASS — quote valid, tampered quote rejected",
        }
    },

    "demo06_medical_rag": {
        "desc": "Medical RAG with FAISS + MedCPT",
        "key_params": {
            "top_k":              "5    (increase for more context, decrease for focus)",
            "RRF k":              "60   (higher → less sensitive to top ranks, standard = 60)",
            "chunk_size":         "512  (tokens per retrieved passage)",
            "embedding_model":    "ncats/MedCPT vs sentence-transformers/all-MiniLM — MedCPT better for medical",
        },
        "troubleshooting": [
            "Low faithfulness: increase top_k or use more specific chunks",
            "Hallucinated answers: add 'only answer from context' to system prompt",
            "Slow indexing: use GPU FAISS (faiss-gpu) or IndexIVFFlat for large corpora",
            "Missing medical terms: combine dense (MedCPT) with BM25 via RRF",
        ],
        "expected_results": {
            "faithfulness (RAGAS)":      ">= 0.7",
            "answer_relevancy (RAGAS)":  ">= 0.75",
            "context_precision (RAGAS)": ">= 0.65",
        }
    },

    "demo07_cot_distillation": {
        "desc": "Chain-of-Thought distillation",
        "key_params": {
            "teacher_temperature": "0.0  (deterministic for consistent rationales)",
            "student_lr":          "2e-4 (higher than SFT — CoT benefits from slightly higher lr)",
            "max_tokens_teacher":  "512  (longer reasoning = better student)",
            "label_masking":       "mask prompt, supervise only on Reasoning + Answer",
        },
        "troubleshooting": [
            "Student doesn't learn CoT format: check label masking is correct",
            "Reasoning is copied verbatim: teacher temp too low — try 0.3",
            "GSM8K accuracy doesn't improve: increase n_cot_examples or training steps",
            "Teacher generates wrong answers: use GPT-4, not GPT-3.5",
        ],
        "expected_results": {
            "CoT-SFT vs SFT on GSM8K":    "CoT-SFT should be +10-20% higher",
            "CoT-SFT vs SFT on MedQA":    "CoT-SFT should be +5-15% higher",
        }
    },

    "demo08_multilingual_rag": {
        "desc": "Multilingual RAG (EN/FR/DE/AR)",
        "key_params": {
            "embedding_model":   "BAAI/bge-m3 (100+ languages, best multilingual embeddings)",
            "top_k":             "5    (cross-lingual retrieval needs more candidates)",
            "batch_size":        "32   (for BGE-M3 embedding)",
            "normalize":         "True (L2 normalise for cosine similarity)",
        },
        "troubleshooting": [
            "Low Arabic/Chinese recall: BGE-M3 handles these but may need more training data",
            "Cross-lingual retrieval fails: check embeddings are normalised",
            "Language detection wrong: use langdetect library, not keyword heuristics",
            "Generation in wrong language: add explicit language instruction to system prompt",
        ],
        "expected_results": {
            "EN Recall@5":    ">= 0.80",
            "FR Recall@5":    ">= 0.70",
            "DE Recall@5":    ">= 0.70",
            "AR Recall@5":    ">= 0.60 (lower expected due to smaller corpus)",
            "Cross-lingual":  "FR query should retrieve EN documents about same concept",
        }
    },

    "demo09_react_agent": {
        "desc": "ReAct agent with 5 tools",
        "key_params": {
            "max_steps":          "10   (prevent infinite loops)",
            "temperature":        "0.0  (deterministic for reproducible tool calls)",
            "stop_tokens":        "['Observation:'] (prevents over-generation)",
            "tool_timeout":       "5s   (prevent hanging API calls)",
        },
        "troubleshooting": [
            "Agent loops without terminating: ensure 'Final Answer:' is in stop criteria",
            "Tool parsing fails: agent output format varies — use more explicit examples",
            "Wrong tool selected: add tool descriptions to system prompt",
            "SQL errors: print tool output for debugging before feeding to agent",
        ],
        "expected_results": {
            "Exact Match on HotpotQA":  ">= 0.4 (GPT-4), >0.2 (Mistral-7B)",
            "Token F1":                 ">= 0.6",
            "Avg steps":                "3-5 (too low = not using tools; too high = looping)",
        }
    },

    "demo10_llm_judge": {
        "desc": "LLM-as-Judge evaluation framework",
        "key_params": {
            "judge_temperature":  "0.0  (deterministic for reproducible judgements)",
            "debias":             "True (swap A/B and check consistency — critical for validity)",
            "max_tokens":         "300  (enough for rationale, not so long it confabulates)",
            "judge_model":        "gpt-4-turbo > gpt-4 > claude-3-opus > gpt-3.5-turbo",
        },
        "troubleshooting": [
            "Low position consistency: judge is biased — use debias=True",
            "Judge agrees with everything: decrease temperature, add explicit rubric",
            "Verbosity bias: add length-normalisation or explicit instruction to ignore length",
            "Low kappa with humans: adjust judge prompt criteria to match human rater guidelines",
        ],
        "expected_results": {
            "Position consistency":    ">= 0.70 (30% tie rate is acceptable)",
            "Cohen's kappa vs humans": ">= 0.40 (moderate agreement)",
            "Judge reliability":       "Run same prompt twice → same result (temp=0)",
        }
    },
}


def print_fine_tuning_guide(demo_name: str = None):
    """Print the fine-tuning guide for one or all demos."""
    guides = {k: v for k, v in FINE_TUNING_GUIDE.items()
              if demo_name is None or demo_name in k}

    for name, guide in guides.items():
        print(f"\n{'═'*70}")
        print(f" {name}: {guide['desc']}")
        print(f"{'═'*70}")

        print(f"\n  KEY HYPERPARAMETERS:")
        for param, desc in guide["key_params"].items():
            print(f"    {param:<30} {desc}")

        print(f"\n  TROUBLESHOOTING:")
        for tip in guide["troubleshooting"]:
            print(f"    • {tip}")

        print(f"\n  EXPECTED RESULTS:")
        for metric, expected in guide["expected_results"].items():
            print(f"    {metric:<35} {expected}")


def run_demo(demo_num: int, mode: str = "run") -> bool:
    """Run a specific demo."""
    demo_map = {
        1:  ("demo01_rlhf_scratch",         "step1_sft.py --max_steps 100 --max_train_samples 1000"),
        2:  ("demo02_dpo_vs_ppo",            "train_dpo.py --max_steps 50"),
        3:  ("demo03_medical_reward_model",  "train.py --n_medqa 200 --n_pubmedqa 100 --max_steps 50"),
        4:  ("demo04_deepspeed_finetuning",  "profile_memory.py --model_size_b 8 --compare_all"),
        5:  ("demo05_confidential_compute",  "confidential_pipeline.py"),
        6:  ("demo06_medical_rag",           "pipeline.py"),
        7:  ("demo07_cot_distillation",      "distill.py --mode generate --gsm8k_samples 10 --medqa_samples 5"),
        8:  ("demo08_multilingual_rag",      "multilingual_rag.py"),
        9:  ("demo09_react_agent",           "agent.py --single_query 'What is 6 times 7?'"),
        10: ("demo10_llm_judge",             "judge_framework.py"),
    }
    if demo_num not in demo_map:
        print(f"Unknown demo: {demo_num}")
        return False

    demo_dir, script = demo_map[demo_num]
    script_parts     = script.split()
    script_file      = script_parts[0]
    extra_args       = script_parts[1:]

    cmd = [sys.executable, f"{demo_dir}/{script_file}"] + extra_args
    print(f"\n{'─'*60}")
    print(f"Running Demo {demo_num}: {demo_dir}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'─'*60}")

    start = time.time()
    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
    elapsed = time.time() - start

    status = "✓ PASSED" if result.returncode == 0 else "✗ FAILED"
    print(f"\n{status} (Demo {demo_num}, {elapsed:.1f}s)")
    return result.returncode == 0


def parse_args():
    p = argparse.ArgumentParser(description="Master runner for all demos")
    p.add_argument("--demo",  default="all",
                   help="Demo number(s) to run: 'all', '1', '1,2,5'")
    p.add_argument("--mode",  choices=["run", "validate", "finetune", "guide"],
                   default="run")
    p.add_argument("--tests", action="store_true", help="Run test suite first")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "guide":
        print_fine_tuning_guide()
        sys.exit(0)

    if args.tests:
        print("\n── Running test suite ──────────────────────────────────────")
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short", "-m", "not slow"],
            cwd=Path(__file__).parent.parent
        )
        if result.returncode != 0:
            print("Tests FAILED — fix before running demos")
            sys.exit(1)

    # Determine which demos to run
    if args.demo == "all":
        demo_nums = list(range(1, 11))
    else:
        demo_nums = [int(d.strip()) for d in args.demo.split(",")]

    print(f"\n{'═'*60}")
    print(f" LLM Alignment Lab — Running {len(demo_nums)} demos")
    print(f"{'═'*60}")

    results = {}
    for num in demo_nums:
        ok = run_demo(num, mode=args.mode)
        results[f"demo{num:02d}"] = "PASS" if ok else "FAIL"

    print(f"\n{'═'*60}")
    print(" SUMMARY")
    print(f"{'═'*60}")
    for demo, status in results.items():
        icon = "✓" if status == "PASS" else "✗"
        print(f"  {icon} {demo}: {status}")

    all_passed = all(s == "PASS" for s in results.values())
    print(f"\n{'All demos PASSED' if all_passed else 'Some demos FAILED'}")
    sys.exit(0 if all_passed else 1)
