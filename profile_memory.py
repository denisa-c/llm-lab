"""
demo04_deepspeed_finetuning/profile_memory.py
──────────────────────────────────────────────
GPU memory profiler for DeepSpeed/LoRA training.

Profiles:
  - Per-GPU memory allocation per training phase
  - Activation memory vs parameter memory
  - ZeRO-1 vs ZeRO-2 vs ZeRO-3 comparison
  - Theoretical vs measured memory usage

Run standalone BEFORE launching full training to estimate GPU requirements.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from shared.logging_utils import setup_logging

logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# Theoretical memory estimator
# ─────────────────────────────────────────────────────────────────────────────

def estimate_memory_requirements(
    n_params_billions: float,
    dtype: str = "bf16",
    zero_stage: int = 3,
    n_gpus: int = 4,
    use_lora: bool = True,
    lora_r: int = 16,
    batch_size: int = 2,
    seq_len: int = 1024,
    n_layers: int = 32,
    hidden_size: int = 4096,
) -> dict:
    """
    Estimate memory (GB) for training using ZeRO stages.

    Memory breakdown:
      - Parameters:     n_params × bytes_per_param
      - Gradients:      same as parameters (fp32 for mixed precision)
      - Optimiser:      2× parameters for Adam (momentum + variance)
      - Activations:    batch_size × seq_len × hidden_size × n_layers × 2 bytes
    """
    bytes_per_param = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}[dtype]
    n_params = n_params_billions * 1e9

    # Full model memory (no sharding)
    param_mem    = n_params * bytes_per_param / 1e9
    grad_mem     = n_params * 4 / 1e9           # gradients stored in fp32
    opt_mem      = n_params * 8 / 1e9           # Adam: 2× fp32

    # LoRA reduces trainable params
    if use_lora:
        # Approximate LoRA params: 2 × r × d_model × n_attention_layers
        n_lora = 2 * lora_r * hidden_size * n_layers * 4  # 4 attention matrices
        trainable_ratio = n_lora / n_params
        grad_mem = n_lora * 4 / 1e9
        opt_mem  = n_lora * 8 / 1e9
        lora_params_m = n_lora / 1e6
    else:
        trainable_ratio = 1.0
        lora_params_m = None

    # Activation memory (per GPU, no gradient checkpointing)
    act_mem = batch_size * seq_len * hidden_size * n_layers * 2 / 1e9

    # With gradient checkpointing: recompute activations, store O(sqrt) layers
    act_mem_gc = np.sqrt(n_layers) * seq_len * hidden_size * 2 / 1e9 * batch_size

    # ZeRO sharding factors
    zero_param_factor = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1/n_gpus}[zero_stage]
    zero_grad_factor  = {0: 1.0, 1: 1.0, 2: 1/n_gpus, 3: 1/n_gpus}[zero_stage]
    zero_opt_factor   = {0: 1.0, 1: 1/n_gpus, 2: 1/n_gpus, 3: 1/n_gpus}[zero_stage]

    per_gpu_params = param_mem * zero_param_factor
    per_gpu_grads  = grad_mem  * zero_grad_factor
    per_gpu_opt    = opt_mem   * zero_opt_factor
    per_gpu_act    = act_mem_gc

    total_per_gpu = per_gpu_params + per_gpu_grads + per_gpu_opt + per_gpu_act

    return {
        "n_params_B":          n_params_billions,
        "n_lora_params_M":     lora_params_m,
        "trainable_pct":       trainable_ratio * 100,
        "dtype":               dtype,
        "zero_stage":          zero_stage,
        "n_gpus":              n_gpus,
        # Full model (no sharding)
        "full_param_GB":       param_mem,
        "full_grad_GB":        grad_mem,
        "full_opt_GB":         opt_mem,
        "full_total_GB":       param_mem + grad_mem + opt_mem + act_mem,
        # Per GPU (with ZeRO + gradient checkpointing)
        "per_gpu_params_GB":   per_gpu_params,
        "per_gpu_grads_GB":    per_gpu_grads,
        "per_gpu_opt_GB":      per_gpu_opt,
        "per_gpu_act_GB":      per_gpu_act,
        "per_gpu_total_GB":    total_per_gpu,
        "fits_in_40GB":        total_per_gpu < 38.0,
        "fits_in_80GB":        total_per_gpu < 78.0,
    }


def print_memory_table(estimates: dict) -> None:
    """Print a formatted memory breakdown table."""
    e = estimates
    print(f"\n{'═'*60}")
    print(f" Memory Estimate: {e['n_params_B']:.1f}B params | ZeRO-{e['zero_stage']} | {e['n_gpus']} GPUs")
    print(f"{'═'*60}")
    print(f" Dtype:          {e['dtype']}")
    if e['n_lora_params_M']:
        print(f" LoRA params:    {e['n_lora_params_M']:.1f}M  ({e['trainable_pct']:.2f}% trainable)")
    print(f"\n {'Component':<25} {'Per GPU':>10} {'Total (no ZeRO)':>16}")
    print(f" {'─'*53}")
    print(f" {'Parameters':<25} {e['per_gpu_params_GB']:>8.2f}GB {e['full_param_GB']:>14.2f}GB")
    print(f" {'Gradients':<25} {e['per_gpu_grads_GB']:>8.2f}GB {e['full_grad_GB']:>14.2f}GB")
    print(f" {'Optimiser (Adam)':<25} {e['per_gpu_opt_GB']:>8.2f}GB {e['full_opt_GB']:>14.2f}GB")
    print(f" {'Activations (w/ GC)':<25} {e['per_gpu_act_GB']:>8.2f}GB {'':>14}")
    print(f" {'─'*53}")
    print(f" {'TOTAL PER GPU':<25} {e['per_gpu_total_GB']:>8.2f}GB {e['full_total_GB']:>14.2f}GB")
    fits40 = "✓" if e['fits_in_40GB'] else "✗"
    fits80 = "✓" if e['fits_in_80GB'] else "✗"
    print(f"\n Fits in 40GB GPU: {fits40}  |  Fits in 80GB GPU: {fits80}")
    print(f"{'═'*60}\n")


def compare_zero_stages(
    n_params_billions: float = 8.0,
    n_gpus: int = 4,
    use_lora: bool = True,
) -> None:
    """Compare ZeRO-1/2/3 memory usage side-by-side."""
    print(f"\n{'═'*70}")
    print(f" ZeRO Stage Comparison: {n_params_billions}B params | {n_gpus} GPUs")
    print(f"{'═'*70}")
    print(f" {'Stage':<12} {'Params/GPU':>12} {'Grads/GPU':>12} {'Opt/GPU':>12} {'Total/GPU':>12}")
    print(f" {'─'*64}")

    for stage in [0, 1, 2, 3]:
        e = estimate_memory_requirements(
            n_params_billions, zero_stage=stage, n_gpus=n_gpus, use_lora=use_lora
        )
        name = f"ZeRO-{stage}" if stage > 0 else "Baseline"
        fits = "✓ 40GB" if e['fits_in_40GB'] else ("✓ 80GB" if e['fits_in_80GB'] else "✗ OOM")
        print(f" {name:<12} {e['per_gpu_params_GB']:>10.2f}GB {e['per_gpu_grads_GB']:>10.2f}GB "
              f"{e['per_gpu_opt_GB']:>10.2f}GB {e['per_gpu_total_GB']:>10.2f}GB  {fits}")


def plot_memory_comparison(
    model_sizes: list = [7, 13, 34, 70],
    n_gpus: int = 4,
    output_path: str = "./memory_comparison.png",
) -> None:
    """Plot per-GPU memory for different model sizes across ZeRO stages."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"GPU Memory Estimates ({n_gpus} GPUs, QLoRA)", fontsize=13, fontweight="bold")

    colors  = {"ZeRO-1": "#3498db", "ZeRO-2": "#2ecc71", "ZeRO-3": "#e74c3c"}
    markers = {"ZeRO-1": "o",       "ZeRO-2": "s",       "ZeRO-3": "^"}

    # Left: memory vs model size for each ZeRO stage
    ax = axes[0]
    for stage, label in [(1, "ZeRO-1"), (2, "ZeRO-2"), (3, "ZeRO-3")]:
        mems = [estimate_memory_requirements(
            n, zero_stage=stage, n_gpus=n_gpus, use_lora=True
        )["per_gpu_total_GB"] for n in model_sizes]
        ax.plot(model_sizes, mems, label=label, color=colors[label],
                marker=markers[label], linewidth=2, markersize=8)

    ax.axhline(40, color="orange", linestyle="--", alpha=0.7, label="40GB GPU limit")
    ax.axhline(80, color="red",    linestyle="--", alpha=0.7, label="80GB GPU limit")
    ax.set_xlabel("Model Size (B params)")
    ax.set_ylabel("Memory per GPU (GB)")
    ax.set_title("Memory vs Model Size")
    ax.legend()
    ax.grid(alpha=0.3)

    # Right: stacked bar for 70B ZeRO-3
    ax2   = axes[1]
    e70   = estimate_memory_requirements(70, zero_stage=3, n_gpus=n_gpus, use_lora=True)
    cats  = ["Parameters", "Gradients", "Optimiser", "Activations"]
    vals  = [e70["per_gpu_params_GB"], e70["per_gpu_grads_GB"],
             e70["per_gpu_opt_GB"],    e70["per_gpu_act_GB"]]
    clrs  = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]
    bars  = ax2.bar(cats, vals, color=clrs, edgecolor="white", width=0.6)
    ax2.axhline(40, color="orange", linestyle="--", label="40GB limit")
    ax2.set_title("70B Model Memory Breakdown\n(ZeRO-3, 4 GPUs, QLoRA)")
    ax2.set_ylabel("GB per GPU")
    for bar, val in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{val:.1f}GB", ha="center", va="bottom", fontsize=10)
    ax2.legend()
    ax2.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Memory comparison plot → {output_path}")


def measure_actual_memory(model_name: str = "meta-llama/Meta-Llama-3-8B") -> None:
    """
    Actually load a model and measure real GPU memory usage.
    Use before committing to full training run.
    """
    if not torch.cuda.is_available():
        print("No GPU available. Run on a CUDA machine to measure actual memory.")
        return

    torch.cuda.reset_peak_memory_stats()

    print(f"Measuring actual memory for: {model_name}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_config,
        device_map="auto", torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(r=16, lora_alpha=32, task_type=TaskType.CAUSAL_LM,
                          target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora_cfg)

    alloc = torch.cuda.memory_allocated() / 1e9
    peak  = torch.cuda.max_memory_allocated() / 1e9

    print(f"\n  Allocated after load : {alloc:.2f} GB")
    print(f"  Peak memory          : {peak:.2f} GB")
    model.print_trainable_parameters()
    del model
    torch.cuda.empty_cache()


def parse_args():
    p = argparse.ArgumentParser(description="GPU memory profiler for DeepSpeed training")
    p.add_argument("--model_size_b",   type=float, default=8.0, help="Model size in billions")
    p.add_argument("--n_gpus",         type=int,   default=4)
    p.add_argument("--zero_stage",     type=int,   default=3, choices=[0,1,2,3])
    p.add_argument("--compare_all",    action="store_true", help="Compare all ZeRO stages")
    p.add_argument("--plot",           action="store_true", help="Generate memory plots")
    p.add_argument("--measure_actual", default=None, help="Model name for actual GPU measurement")
    p.add_argument("--output_dir",     default="./profiles")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Theoretical estimates
    estimates = estimate_memory_requirements(
        args.model_size_b, zero_stage=args.zero_stage, n_gpus=args.n_gpus
    )
    print_memory_table(estimates)

    if args.compare_all:
        compare_zero_stages(args.model_size_b, n_gpus=args.n_gpus)

    if args.plot:
        plot_memory_comparison(
            output_path=f"{args.output_dir}/memory_comparison.png"
        )

    if args.measure_actual:
        measure_actual_memory(args.measure_actual)
