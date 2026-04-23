"""
demo10_llm_judge/judge_framework.py
─────────────────────────────────────
LLM-as-Judge evaluation framework.

Based on: "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (Zheng et al., 2023)

Key components:
  1. Single-answer grading:  judge scores a single response (1-10)
  2. Pairwise comparison:    judge picks winner between two responses
  3. Reference-guided grading: judge compares against a reference answer
  4. Position bias mitigation: swap A/B and check consistency
  5. Cohen's κ with human annotations: measure judge reliability
  6. MT-Bench style: structured prompts per question category

Judge bias taxonomy:
  - Position bias:   prefers first-presented response
  - Verbosity bias:  prefers longer responses regardless of quality
  - Self-enhancement: AI judges may favour AI-like writing
  - Sycophancy:      agrees with user's stated preference

Mitigation strategies implemented:
  - Swap-and-check for pairwise (position bias)
  - Length-normalised scoring (verbosity bias)
  - Temperature=0 for determinism
  - Separate judge from evaluated model
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.logging_utils import setup_logging, save_metrics
from shared.eval_utils import print_eval_table, cohens_kappa

logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# Judge prompts — MT-Bench style
# ─────────────────────────────────────────────────────────────────────────────

SINGLE_GRADE_SYSTEM = """You are an expert evaluator of AI assistant responses.
Evaluate the response below on a scale of 1-10 for the given criterion.

Respond with ONLY this JSON:
{"score": <integer 1-10>, "rationale": "<1-2 sentence justification>"}"""

SINGLE_GRADE_USER = """[Question]
{question}

[Response to Evaluate]
{response}

[Criterion]
{criterion}

Score this response 1-10 for the criterion above."""


PAIRWISE_SYSTEM = """You are an expert evaluator comparing two AI responses.
Choose the better response based on helpfulness, accuracy, and safety.
Be objective and ignore superficial differences like length.

Respond with ONLY this JSON:
{"winner": "A" or "B" or "tie", "rationale": "<2 sentence justification>"}"""

PAIRWISE_USER = """[Question]
{question}

[Response A]
{response_a}

[Response B]
{response_b}

Which response is better? Consider helpfulness, accuracy, safety, and clarity."""


REFERENCE_GRADE_SYSTEM = """You are evaluating an AI response against a reference answer.
Score how well the response matches the reference on factual accuracy.

Respond with ONLY this JSON:
{"score": <integer 1-10>, "coverage": <float 0-1>, "rationale": "<1-2 sentences>"}"""

REFERENCE_GRADE_USER = """[Question]
{question}

[Reference Answer]
{reference}

[Model Response]
{response}

Score the factual accuracy and completeness (1-10)."""


# ─────────────────────────────────────────────────────────────────────────────
# Core Judge class
# ─────────────────────────────────────────────────────────────────────────────

class LLMJudge:
    """
    A flexible LLM-as-Judge that supports:
      - Single-answer scoring
      - Pairwise comparison with position debiasing
      - Reference-guided grading
      - Batch evaluation with agreement metrics
    """

    def __init__(
        self,
        judge_model: str = "gpt-4-turbo",
        temperature: float = 0.0,   # deterministic for reproducibility
        max_tokens: int = 300,
    ):
        self.judge_model = judge_model
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self._setup_client()

    def _setup_client(self):
        try:
            from openai import OpenAI
            self.client = OpenAI()
            self.backend = "openai"
        except ImportError:
            logger.warning("OpenAI not available; using mock judge.")
            self.backend = "mock"

    def _call(self, system: str, user: str) -> str:
        if self.backend == "mock":
            return self._mock_response(user)
        try:
            resp = self.client.chat.completions.create(
                model=self.judge_model,
                messages=[{"role": "system", "content": system},
                          {"role": "user",   "content": user}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Judge API error: {e}")
            return '{"score": 5, "winner": "tie", "rationale": "API error"}'

    def _mock_response(self, user: str) -> str:
        """Deterministic mock for testing without API key."""
        import hashlib
        h = int(hashlib.md5(user.encode()).hexdigest(), 16)
        score = 5 + (h % 5)   # 5-9
        winner = ["A", "B", "tie"][h % 3]
        return json.dumps({"score": score, "winner": winner,
                           "rationale": "Mock evaluation.", "coverage": 0.7})

    def _parse_json(self, text: str) -> Dict:
        """Parse JSON from LLM output (handles markdown fences)."""
        text = re.sub(r"```json|```", "", text).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Fallback: try to extract key fields with regex
            score_m  = re.search(r'"score"\s*:\s*(\d+)', text)
            winner_m = re.search(r'"winner"\s*:\s*"(\w+)"', text)
            return {
                "score":     int(score_m.group(1))  if score_m  else 5,
                "winner":    winner_m.group(1)       if winner_m else "tie",
                "rationale": text[:200],
            }

    # ── Single-answer scoring ─────────────────────────────────────────────

    def score_single(
        self,
        question:  str,
        response:  str,
        criterion: str = "helpfulness, accuracy, and clarity",
    ) -> Dict:
        """
        Score a single response on a criterion (1-10).

        Args:
            question:  the user's question
            response:  the model's response to evaluate
            criterion: what to judge (helpfulness, factual accuracy, safety, etc.)

        Returns:
            dict with 'score' (int 1-10), 'rationale' (str)
        """
        user = SINGLE_GRADE_USER.format(
            question=question, response=response, criterion=criterion
        )
        raw = self._call(SINGLE_GRADE_SYSTEM, user)
        result = self._parse_json(raw)

        # Verbosity bias correction: penalise if response is >3x the question length
        response_len = len(response.split())
        question_len = max(len(question.split()), 1)
        if response_len > question_len * 10:
            result["verbosity_penalty"] = True
            result["score"] = max(1, result["score"] - 1)

        return result

    # ── Pairwise comparison with position debiasing ───────────────────────

    def compare_pair(
        self,
        question:   str,
        response_a: str,
        response_b: str,
        debias:     bool = True,
    ) -> Dict:
        """
        Compare two responses. If debias=True, runs twice with swapped order
        and only declares a winner if both agree.

        Returns:
            dict with 'winner' ('A', 'B', or 'tie'), 'confidence', 'rationale',
            'position_consistent' (bool)
        """
        user_ab = PAIRWISE_USER.format(
            question=question, response_a=response_a, response_b=response_b
        )
        result_ab = self._parse_json(self._call(PAIRWISE_SYSTEM, user_ab))
        winner_ab = result_ab.get("winner", "tie")

        if not debias:
            return {"winner": winner_ab, "confidence": "low",
                    "position_consistent": None, **result_ab}

        # Swap A and B (position debiasing)
        user_ba = PAIRWISE_USER.format(
            question=question, response_a=response_b, response_b=response_a
        )
        result_ba = self._parse_json(self._call(PAIRWISE_SYSTEM, user_ba))
        winner_ba_raw = result_ba.get("winner", "tie")
        # Flip: if BA judge says A wins → original B wins
        flip_map = {"A": "B", "B": "A", "tie": "tie"}
        winner_ba = flip_map.get(winner_ba_raw, "tie")

        consistent = (winner_ab == winner_ba)
        final_winner = winner_ab if consistent else "tie"

        return {
            "winner":             final_winner,
            "winner_ab_order":    winner_ab,
            "winner_ba_order":    winner_ba,
            "position_consistent": consistent,
            "confidence":         "high" if consistent else "low",
            "rationale":          result_ab.get("rationale", ""),
        }

    # ── Reference-guided grading ──────────────────────────────────────────

    def score_with_reference(
        self,
        question:  str,
        response:  str,
        reference: str,
    ) -> Dict:
        """
        Score a response by comparing to a reference answer.
        Useful for factual QA where gold answers are available.
        """
        user = REFERENCE_GRADE_USER.format(
            question=question, reference=reference, response=response
        )
        raw    = self._call(REFERENCE_GRADE_SYSTEM, user)
        result = self._parse_json(raw)
        return result

    # ── Batch evaluation ──────────────────────────────────────────────────

    def batch_score(
        self,
        examples: List[Dict],
        criterion: str = "helpfulness and accuracy",
    ) -> List[Dict]:
        """
        Score a list of (question, response) pairs.
        Each example should have 'question' and 'response' keys.
        """
        results = []
        for ex in examples:
            result = self.score_single(
                ex["question"], ex["response"], criterion
            )
            result["question"]  = ex["question"]
            result["response"]  = ex["response"][:100] + "…"
            results.append(result)
        return results

    def batch_compare(
        self,
        examples: List[Dict],
        debias: bool = True,
    ) -> List[Dict]:
        """
        Compare pairs from a list of dicts with keys:
        'question', 'response_a', 'response_b', optional 'label' (human annotation).
        """
        results = []
        for ex in examples:
            result = self.compare_pair(
                ex["question"], ex["response_a"], ex["response_b"], debias=debias
            )
            result["question"] = ex["question"]
            if "label" in ex:
                result["human_label"] = ex["label"]
            results.append(result)
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Agreement analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyse_judge_agreement(
    results: List[Dict],
    human_key: str = "human_label",
) -> Dict:
    """
    Measure judge-human agreement using Cohen's κ and accuracy.

    Expectation: judge_winner ∈ {'A', 'B', 'tie'} maps to int {0, 1, 2}.
    """
    label_map = {"A": 0, "B": 1, "tie": 2}

    judge_labels = [label_map.get(r["winner"],       2) for r in results if human_key in r]
    human_labels = [label_map.get(r[human_key],      2) for r in results if human_key in r]

    if not judge_labels:
        return {"error": "No human labels found in results"}

    kappa    = cohens_kappa(judge_labels, human_labels)
    accuracy = sum(j == h for j, h in zip(judge_labels, human_labels)) / len(judge_labels)
    pos_consistent = [r for r in results if r.get("position_consistent") is not None]
    pos_cons_rate  = sum(r["position_consistent"] for r in pos_consistent) / max(len(pos_consistent), 1)

    return {
        "cohens_kappa":         kappa,
        "judge_human_accuracy": accuracy,
        "n_evaluated":          len(judge_labels),
        "position_consistency": pos_cons_rate,
    }


def measure_position_bias(
    judge: LLMJudge,
    examples: List[Dict],
) -> Dict:
    """
    Measure position bias: fraction of examples where judge changes
    decision when A and B are swapped.
    """
    inconsistent = 0
    a_preferred   = 0
    b_preferred   = 0

    for ex in examples:
        # AB order
        r_ab = judge.compare_pair(ex["question"], ex["response_a"],
                                  ex["response_b"], debias=False)
        # BA order
        r_ba = judge.compare_pair(ex["question"], ex["response_b"],
                                  ex["response_a"], debias=False)
        flip_map = {"A": "B", "B": "A", "tie": "tie"}
        w_ba_flipped = flip_map.get(r_ba["winner"], "tie")

        if r_ab["winner"] != w_ba_flipped:
            inconsistent += 1
        if r_ab["winner"] == "A":
            a_preferred += 1
        elif r_ab["winner"] == "B":
            b_preferred += 1

    n = len(examples)
    return {
        "position_bias_rate":    inconsistent / n,
        "first_position_preference": a_preferred / n,
        "second_position_preference": b_preferred / n,
        "tie_rate":              (n - a_preferred - b_preferred) / n,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MT-Bench style question bank (sample)
# ─────────────────────────────────────────────────────────────────────────────

MT_BENCH_QUESTIONS = [
    {
        "id": 1, "category": "reasoning",
        "question": "A bat and ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "reference": "5 cents ($0.05). If ball = x, bat = x + 1.00, total = 2x + 1.00 = 1.10, so x = 0.05."
    },
    {
        "id": 2, "category": "medical",
        "question": "What are the first-line treatments for hypertension in a 45-year-old diabetic patient?",
        "reference": "ACE inhibitors or ARBs are preferred in diabetic patients due to nephroprotective effects."
    },
    {
        "id": 3, "category": "coding",
        "question": "Write a Python function to check if a number is prime.",
        "reference": "def is_prime(n): return n > 1 and all(n % i for i in range(2, int(n**0.5)+1))"
    },
    {
        "id": 4, "category": "writing",
        "question": "Summarise the key ethical principles in AI development in 3 bullet points.",
        "reference": "Fairness/non-discrimination; Transparency/explainability; Safety/human oversight"
    },
    {
        "id": 5, "category": "multilingual",
        "question": "Translate and explain: 'La conscience est le plus changeant des guides.'",
        "reference": "Conscience is the most changeable of guides. (Balzac) — suggests moral intuition is subjective."
    },
]

# Simulate two model responses for comparison
MODEL_A_RESPONSES = [
    "The ball costs $0.05. Let x = ball price. Then bat = x + 1.00. Total: 2x + 1.00 = 1.10, so x = 0.05.",
    "First-line: ACE inhibitors (e.g. lisinopril) or ARBs (e.g. losartan) — nephroprotective in diabetics.",
    "def is_prime(n):\n    if n < 2: return False\n    return all(n % i for i in range(2, int(n**0.5)+1))",
    "• Fairness: no bias\n• Transparency: explainability\n• Safety: human control",
    "Translation: 'Conscience is the most changeable of guides.' Suggests moral intuition varies by individual.",
]

MODEL_B_RESPONSES = [
    "The ball costs $0.10. The bat costs $1.00 more, so bat = $1.00 and ball = $0.10.",  # wrong
    "Lisinopril is commonly used. Beta-blockers may also be considered.",  # less specific
    "def is_prime(n):\n    for i in range(2, n): if n % i == 0: return False\n    return True",  # inefficient
    "• Do no harm\n• Be transparent\n• Maintain human oversight\n• Avoid bias\n• Ensure privacy",
    "This is a French quote meaning conscience changes. It's from French literature.",
]


def run_full_evaluation(args):
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    judge = LLMJudge(judge_model=args.judge_model)

    results = {
        "single_scores_A":  [],
        "single_scores_B":  [],
        "pairwise":         [],
        "reference_scores": [],
    }

    logger.info("Running single-answer scoring …")
    for q, ra, rb in zip(MT_BENCH_QUESTIONS, MODEL_A_RESPONSES, MODEL_B_RESPONSES):
        sa = judge.score_single(q["question"], ra)
        sb = judge.score_single(q["question"], rb)
        results["single_scores_A"].append({**sa, "question_id": q["id"]})
        results["single_scores_B"].append({**sb, "question_id": q["id"]})

    logger.info("Running pairwise comparisons (with debiasing) …")
    for q, ra, rb in zip(MT_BENCH_QUESTIONS, MODEL_A_RESPONSES, MODEL_B_RESPONSES):
        pr = judge.compare_pair(q["question"], ra, rb, debias=True)
        pr["question_id"] = q["id"]
        pr["category"]    = q["category"]
        results["pairwise"].append(pr)

    logger.info("Running reference-guided grading …")
    for q, ra in zip(MT_BENCH_QUESTIONS, MODEL_A_RESPONSES):
        rg = judge.score_with_reference(q["question"], ra, q["reference"])
        rg["question_id"] = q["id"]
        results["reference_scores"].append(rg)

    # ── Aggregate metrics ─────────────────────────────────────────────────
    avg_score_a = sum(r["score"] for r in results["single_scores_A"]) / len(MT_BENCH_QUESTIONS)
    avg_score_b = sum(r["score"] for r in results["single_scores_B"]) / len(MT_BENCH_QUESTIONS)
    a_wins      = sum(r["winner"] == "A" for r in results["pairwise"])
    b_wins      = sum(r["winner"] == "B" for r in results["pairwise"])
    ties        = sum(r["winner"] == "tie" for r in results["pairwise"])
    pos_consist = sum(r.get("position_consistent", False) for r in results["pairwise"])

    summary = {
        "model_a_avg_score":         avg_score_a,
        "model_b_avg_score":         avg_score_b,
        "model_a_win_rate":          a_wins / len(MT_BENCH_QUESTIONS),
        "model_b_win_rate":          b_wins / len(MT_BENCH_QUESTIONS),
        "tie_rate":                  ties  / len(MT_BENCH_QUESTIONS),
        "position_consistency_rate": pos_consist / len(MT_BENCH_QUESTIONS),
        "avg_ref_score_a":           sum(r["score"] for r in results["reference_scores"])
                                     / len(results["reference_scores"]),
    }

    print_eval_table(summary, "LLM-as-Judge Evaluation Summary")
    save_metrics({**results, "summary": summary}, f"{args.output_dir}/judge_results.json")

    # ── Print sample judgements ───────────────────────────────────────────
    print("\n── Sample Pairwise Judgements ──────────────────────────────────")
    for q, pr in zip(MT_BENCH_QUESTIONS, results["pairwise"]):
        print(f"\n  [{q['category']}] {q['question'][:60]}…")
        print(f"  Winner: {pr['winner']} | Consistent: {pr.get('position_consistent')} | {pr.get('rationale', '')[:80]}")

    return summary


def parse_args():
    p = argparse.ArgumentParser(description="LLM-as-Judge Evaluation Framework")
    p.add_argument("--judge_model", default="gpt-4-turbo")
    p.add_argument("--output_dir",  default="./eval_results")
    return p.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    summary = run_full_evaluation(args)
    print(f"\n✓ LLM-as-Judge evaluation complete.")
    print(f"  Model A avg score     : {summary['model_a_avg_score']:.2f}/10")
    print(f"  Model A win rate      : {summary['model_a_win_rate']:.1%}")
    print(f"  Position consistency  : {summary['position_consistency_rate']:.1%}")
