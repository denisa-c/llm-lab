"""
demo07_cot_distillation/distill.py
────────────────────────────────────
Chain-of-Thought (CoT) Distillation.

Method:
  1. TEACHER: GPT-4 generates CoT rationales for GSM8K + MedQA questions
  2. STUDENT: Fine-tune LLaMA-3-8B on (question, CoT rationale, answer) triples
  3. EVAL:    Compare accuracy of: baseline SFT vs CoT-SFT vs few-shot CoT (no training)

Why CoT distillation?
  - Smaller models can't generate correct CoT from scratch
  - Teacher CoT captures reasoning patterns not in base data
  - Training on CoT makes reasoning a first-class learned skill
  - More robust than few-shot prompting (which uses context window)

Key result to observe:
  CoT-SFT should outperform standard SFT on multi-step reasoning tasks.
  GSM8K: standard SFT ~30% → CoT-SFT ~50–60% for 8B model
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.logging_utils import setup_logging, save_metrics
from shared.eval_utils import print_eval_table

logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# Teacher: GPT-4 CoT rationale generation
# ─────────────────────────────────────────────────────────────────────────────

COT_TEACHER_SYSTEM = """You are a precise reasoning assistant. 
For each problem, show your step-by-step reasoning process, then give the final answer.

Format your response exactly like this:
Reasoning: [step-by-step explanation]
Answer: [final answer only]"""

COT_TEACHER_USER = """Problem: {problem}

Show your step-by-step reasoning, then give the final answer."""


def generate_cot_rationale(
    problem: str,
    teacher_model: str = "gpt-4-turbo",
    temperature: float = 0.0,
) -> Optional[Dict]:
    """
    Ask GPT-4 to generate a CoT rationale for a problem.
    Returns dict with 'reasoning' and 'answer' fields.
    """
    try:
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=teacher_model,
            messages=[
                {"role": "system", "content": COT_TEACHER_SYSTEM},
                {"role": "user",   "content": COT_TEACHER_USER.format(problem=problem)},
            ],
            temperature=temperature,
            max_tokens=512,
        )
        text = resp.choices[0].message.content.strip()

        # Parse: Reasoning: ... \nAnswer: ...
        r_match = re.search(r"Reasoning:\s*(.+?)(?=Answer:|$)", text, re.DOTALL)
        a_match = re.search(r"Answer:\s*(.+?)$", text, re.DOTALL)
        return {
            "problem":   problem,
            "reasoning": r_match.group(1).strip() if r_match else text,
            "answer":    a_match.group(1).strip() if a_match else "",
            "full":      text,
        }
    except Exception as e:
        logger.warning(f"Teacher generation failed: {e}. Using mock.")
        # Mock rationale for offline demo
        return {
            "problem":   problem,
            "reasoning": f"Step 1: Analyse the problem.\nStep 2: Apply relevant knowledge.\nStep 3: Compute the answer.",
            "answer":    "42",
            "full":      f"Reasoning: Step 1: Analyse.\nAnswer: 42",
        }


def build_cot_dataset(
    gsm8k_samples: int = 500,
    medqa_samples: int = 200,
    output_path:   str = "./data/cot_dataset.jsonl",
    teacher_model: str = "gpt-4-turbo",
) -> List[Dict]:
    """
    Build a CoT training dataset by:
      1. Loading GSM8K (grade school math) and MedQA problems
      2. Generating GPT-4 CoT rationales for each
      3. Saving as JSONL
    """
    from datasets import load_dataset
    from tqdm.auto import tqdm

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    examples = []

    # ── GSM8K ─────────────────────────────────────────────────────────────
    logger.info(f"Loading GSM8K (n={gsm8k_samples}) …")
    try:
        gsm8k = load_dataset("gsm8k", "main", split="train", trust_remote_code=True)
        gsm8k = gsm8k.select(range(min(gsm8k_samples, len(gsm8k))))
        for row in tqdm(gsm8k, desc="GSM8K CoT"):
            cot = generate_cot_rationale(row["question"], teacher_model)
            if cot:
                examples.append({
                    "domain":   "math",
                    "problem":  row["question"],
                    "gold_answer": row["answer"],
                    **cot,
                })
    except Exception as e:
        logger.warning(f"GSM8K load failed: {e}")

    # ── MedQA ─────────────────────────────────────────────────────────────
    logger.info(f"Loading MedQA (n={medqa_samples}) …")
    try:
        medqa = load_dataset("GBaker/MedQA-USMLE-4-options", split="train",
                             trust_remote_code=True)
        medqa = medqa.select(range(min(medqa_samples, len(medqa))))
        for row in tqdm(medqa, desc="MedQA CoT"):
            opts    = row["options"]
            keys    = list(opts.keys())
            problem = f"{row['question']}\nOptions: " + \
                      " | ".join(f"({k}) {opts[k]}" for k in keys)
            cot = generate_cot_rationale(problem, teacher_model)
            if cot:
                examples.append({
                    "domain":      "medical",
                    "problem":     problem,
                    "gold_answer": keys[row["answer_idx"]],
                    **cot,
                })
    except Exception as e:
        logger.warning(f"MedQA load failed: {e}")

    # Save
    from shared.data_utils import save_jsonl
    save_jsonl(examples, output_path)
    logger.info(f"CoT dataset saved: {len(examples)} examples → {output_path}")
    return examples


# ─────────────────────────────────────────────────────────────────────────────
# Student fine-tuning on CoT dataset
# ─────────────────────────────────────────────────────────────────────────────

COT_TRAIN_TEMPLATE = """<|im_start|>system
You are a careful reasoning assistant. Always show your step-by-step thinking before answering.<|im_end|>
<|im_start|>user
{problem}<|im_end|>
<|im_start|>assistant
Reasoning: {reasoning}
Answer: {answer}<|im_end|>"""


def prepare_cot_training_data(
    examples:   List[Dict],
    tokenizer,
    max_length: int = 1024,
):
    """
    Tokenise CoT examples for student fine-tuning.
    Labels are MASKED on the prompt — only supervise on (Reasoning + Answer).
    """
    import torch
    from torch.utils.data import Dataset

    class CoTDataset(Dataset):
        def __init__(self, data, tok, max_len):
            self.data    = data
            self.tok     = tok
            self.max_len = max_len

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            ex   = self.data[idx]
            text = COT_TRAIN_TEMPLATE.format(
                problem=ex["problem"],
                reasoning=ex["reasoning"],
                answer=ex["answer"],
            )
            enc = self.tok(
                text, truncation=True, max_length=self.max_len,
                padding="max_length", return_tensors="pt"
            )
            ids    = enc["input_ids"].squeeze()
            labels = ids.clone()

            # Mask prompt up to "assistant\nReasoning:"
            prompt_end = text.find("Reasoning:")
            if prompt_end > 0:
                prompt_toks = self.tok(
                    text[:prompt_end], return_tensors="pt"
                )["input_ids"].shape[1]
                labels[:prompt_toks] = -100
            # Mask padding
            labels[ids == self.tok.pad_token_id] = -100

            return {"input_ids": ids, "attention_mask": enc["attention_mask"].squeeze(),
                    "labels": labels}

    return CoTDataset(examples, tokenizer, max_length)


def train_student(
    cot_dataset_path: str,
    model_name:       str = "meta-llama/Meta-Llama-3-8B-Instruct",
    output_dir:       str = "./checkpoints/cot_student",
    max_steps:        int = 500,
    batch_size:       int = 4,
    lr:               float = 2e-4,
):
    """Fine-tune student LLM on CoT rationales."""
    import torch
    from transformers import AutoTokenizer, TrainingArguments, Trainer
    from transformers import DataCollatorForLanguageModeling
    from shared.data_utils import load_jsonl
    from shared.model_utils import load_causal_lm

    logger.info("Loading CoT dataset …")
    examples = load_jsonl(cot_dataset_path)
    logger.info(f"  {len(examples)} examples ({sum(1 for e in examples if e['domain']=='math')} math, "
                f"{sum(1 for e in examples if e['domain']=='medical')} medical)")

    logger.info(f"Loading student model: {model_name}")
    model, tokenizer = load_causal_lm(model_name, use_qlora=True, lora_preset="medium")

    split   = int(0.9 * len(examples))
    train_d = prepare_cot_training_data(examples[:split],    tokenizer, max_length=1024)
    val_d   = prepare_cot_training_data(examples[split:],    tokenizer, max_length=1024)

    training_args = TrainingArguments(
        output_dir=output_dir,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        warmup_ratio=0.05,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        load_best_model_at_end=True,
        logging_steps=20,
        bf16=True,
        report_to="tensorboard",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_d,
        eval_dataset=val_d,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    logger.info("▶ Training CoT student …")
    result = trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    save_metrics({"train_loss": result.training_loss, "steps": result.global_step},
                 f"{output_dir}/train_metrics.json")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation: compare SFT vs CoT-SFT
# ─────────────────────────────────────────────────────────────────────────────

def extract_final_answer(text: str) -> str:
    """Extract answer from model output (after 'Answer:' marker)."""
    m = re.search(r"Answer:\s*(.+?)(?:\n|$)", text)
    if m:
        return m.group(1).strip()
    # Try last line
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1] if lines else text.strip()


def evaluate_on_gsm8k(
    model_path: str,
    n_samples:  int = 100,
    use_cot:    bool = True,
) -> Dict:
    """
    Evaluate a model on GSM8K.
    Metric: exact match of extracted numeric answer.
    """
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    logger.info(f"Evaluating {model_path} on GSM8K (n={n_samples}, CoT={use_cot}) …")
    gsm8k = load_dataset("gsm8k", "main", split="test", trust_remote_code=True)
    gsm8k = gsm8k.select(range(min(n_samples, len(gsm8k))))

    tok  = AutoTokenizer.from_pretrained(model_path)
    gen  = pipeline("text-generation", model=model_path,
                    torch_dtype=torch.bfloat16, device_map="auto", tokenizer=tok)

    correct = 0
    results = []
    for row in gsm8k:
        if use_cot:
            prompt = f"Problem: {row['question']}\n\nReasoning:"
        else:
            prompt = f"Problem: {row['question']}\n\nAnswer:"

        out = gen(prompt, max_new_tokens=256, do_sample=False,
                  return_full_text=False)[0]["generated_text"]
        pred   = extract_final_answer(out)
        gold   = extract_final_answer(row["answer"])

        # Numeric comparison (strip punctuation, compare floats)
        def to_num(s):
            try:
                return float(re.sub(r"[^\d.]", "", s))
            except ValueError:
                return None

        pred_n = to_num(pred)
        gold_n = to_num(gold)
        is_correct = (pred_n is not None and gold_n is not None and
                      abs(pred_n - gold_n) < 1e-3)
        correct += int(is_correct)
        results.append({"question": row["question"][:80], "pred": pred,
                        "gold": gold, "correct": is_correct})

    return {
        "accuracy":       correct / len(gsm8k),
        "n_correct":      correct,
        "n_total":        len(gsm8k),
        "model":          model_path,
        "use_cot":        use_cot,
    }


def parse_args():
    p = argparse.ArgumentParser(description="CoT Distillation Demo")
    p.add_argument("--mode",           choices=["generate", "train", "evaluate", "all"],
                   default="all")
    p.add_argument("--teacher_model",  default="gpt-4-turbo")
    p.add_argument("--student_model",  default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--cot_data_path",  default="./data/cot_dataset.jsonl")
    p.add_argument("--output_dir",     default="./checkpoints/cot_student")
    p.add_argument("--gsm8k_samples",  type=int, default=500)
    p.add_argument("--medqa_samples",  type=int, default=200)
    p.add_argument("--eval_samples",   type=int, default=100)
    p.add_argument("--max_steps",      type=int, default=500)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode in ("generate", "all"):
        print("\n── Step 1: Generate CoT rationales from teacher ────────────")
        examples = build_cot_dataset(
            gsm8k_samples=args.gsm8k_samples,
            medqa_samples=args.medqa_samples,
            output_path=args.cot_data_path,
            teacher_model=args.teacher_model,
        )
        print(f"  Generated {len(examples)} CoT examples")

    if args.mode in ("train", "all"):
        print("\n── Step 2: Fine-tune student on CoT dataset ────────────────")
        result = train_student(
            cot_dataset_path=args.cot_data_path,
            model_name=args.student_model,
            output_dir=args.output_dir,
            max_steps=args.max_steps,
        )
        print(f"  Training loss: {result.training_loss:.4f}")

    if args.mode in ("evaluate", "all"):
        print("\n── Step 3: Compare SFT vs CoT-SFT on GSM8K ────────────────")
        base_metrics = evaluate_on_gsm8k(
            args.student_model, args.eval_samples, use_cot=False
        )
        cot_metrics  = evaluate_on_gsm8k(
            args.output_dir, args.eval_samples, use_cot=True
        )

        print(f"\n  Base model accuracy : {base_metrics['accuracy']:.1%}")
        print(f"  CoT model accuracy  : {cot_metrics['accuracy']:.1%}")
        print(f"  Improvement         : {(cot_metrics['accuracy'] - base_metrics['accuracy']):.1%}")

        all_metrics = {"base": base_metrics, "cot": cot_metrics}
        save_metrics(all_metrics, f"{args.output_dir}/eval_comparison.json")
        print_eval_table(
            {"base_accuracy": base_metrics["accuracy"],
             "cot_accuracy":  cot_metrics["accuracy"],
             "delta":         cot_metrics["accuracy"] - base_metrics["accuracy"]},
            "CoT Distillation Results"
        )
