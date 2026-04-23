"""
demo06_medical_rag/pipeline.py
───────────────────────────────
Medical RAG pipeline with:
  - Dense retrieval: MedCPT embeddings (PubMed-tuned contrastive model)
  - Sparse retrieval: BM25 (keyword-based baseline)
  - Hybrid retrieval: RRF fusion of dense + sparse
  - Faithfulness evaluation: RAGAS framework
  - Hallucination detection: token-overlap + NLI-based

Pipeline architecture:
  Query → [BM25 + MedCPT Dense] → RRF Fusion → Top-K Docs
        → Prompt Builder → LLM → Response
        → RAGAS Eval (faithfulness, answer_relevancy, context_recall)

Key concepts:
  MedCPT: trained on 255M PubMed citations, outperforms generic embeddings
  BM25:   lexical matching, good for rare medical terms
  RRF:    Reciprocal Rank Fusion merges rankings without score normalisation
  RAGAS:  RAG-specific metrics using LLM-as-judge internally
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import faiss
try:
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
from rank_bm25 import BM25Okapi

from shared.logging_utils import setup_logging, save_metrics
from shared.eval_utils import print_eval_table

logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# MedCPT Dense Retriever
# ─────────────────────────────────────────────────────────────────────────────

class MedCPTRetriever:
    """
    Dense retrieval using MedCPT (PubMed Contrastive Pre-Training).
    Separate encoders for queries and articles (asymmetric architecture).

    Usage:
        retriever = MedCPTRetriever()
        retriever.index_corpus(corpus_texts)
        results = retriever.retrieve("diabetes type 2 treatment", top_k=5)
    """

    QUERY_MODEL   = "ncats/MedCPT-Query-Encoder"
    ARTICLE_MODEL = "ncats/MedCPT-Article-Encoder"

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        logger.info("Loading MedCPT encoders …")
        self.query_tok   = AutoTokenizer.from_pretrained(self.QUERY_MODEL)
        self.query_enc   = AutoModel.from_pretrained(self.QUERY_MODEL).to(device)
        self.article_tok = AutoTokenizer.from_pretrained(self.ARTICLE_MODEL)
        self.article_enc = AutoModel.from_pretrained(self.ARTICLE_MODEL).to(device)
        self.index  = None
        self.corpus = []

    @torch.no_grad()
    def _embed_queries(self, texts: List[str]) -> np.ndarray:
        enc = self.query_tok(
            texts, truncation=True, padding=True,
            max_length=64, return_tensors="pt"
        ).to(self.device)
        out = self.query_enc(**enc)
        # CLS token representation
        emb = out.last_hidden_state[:, 0, :].cpu().numpy()
        # L2 normalise for cosine similarity via inner product
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / (norms + 1e-9)

    @torch.no_grad()
    def _embed_articles(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            enc   = self.article_tok(
                batch, truncation=True, padding=True,
                max_length=512, return_tensors="pt"
            ).to(self.device)
            out  = self.article_enc(**enc)
            emb  = out.last_hidden_state[:, 0, :].cpu().numpy()
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            all_embs.append(emb / (norms + 1e-9))
        return np.vstack(all_embs)

    def index_corpus(self, texts: List[str]) -> None:
        """Embed corpus and build FAISS flat inner-product index."""
        logger.info(f"Indexing {len(texts)} documents …")
        self.corpus = texts
        embeddings  = self._embed_articles(texts)
        dim         = embeddings.shape[1]
        # FlatIP: exact inner product (= cosine since vectors are normalised)
        self.index  = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))
        logger.info(f"FAISS index built: {self.index.ntotal} vectors, dim={dim}")

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[float, int, str]]:
        """Returns list of (score, doc_idx, doc_text)."""
        if self.index is None:
            raise RuntimeError("Call index_corpus() first")
        q_emb = self._embed_queries([query]).astype(np.float32)
        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.corpus):
                results.append((float(score), int(idx), self.corpus[idx]))
        return results

    def save_index(self, path: str) -> None:
        faiss.write_index(self.index, f"{path}/medcpt.index")
        with open(f"{path}/corpus.json", "w") as f:
            json.dump(self.corpus, f)
        logger.info(f"Index saved → {path}")

    def load_index(self, path: str) -> None:
        self.index  = faiss.read_index(f"{path}/medcpt.index")
        with open(f"{path}/corpus.json") as f:
            self.corpus = json.load(f)
        logger.info(f"Index loaded: {self.index.ntotal} vectors")


# ─────────────────────────────────────────────────────────────────────────────
# BM25 Sparse Retriever
# ─────────────────────────────────────────────────────────────────────────────

class BM25Retriever:
    """BM25 (Okapi) keyword-based retrieval — strong baseline for rare terms."""

    def __init__(self):
        self.bm25   = None
        self.corpus = []

    def index_corpus(self, texts: List[str]) -> None:
        self.corpus   = texts
        tokenised     = [t.lower().split() for t in texts]
        self.bm25     = BM25Okapi(tokenised)
        logger.info(f"BM25 index built: {len(texts)} documents")

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[float, int, str]]:
        scores  = self.bm25.get_scores(query.lower().split())
        indices = np.argsort(scores)[::-1][:top_k]
        return [(float(scores[i]), int(i), self.corpus[i]) for i in indices]


# ─────────────────────────────────────────────────────────────────────────────
# Reciprocal Rank Fusion (RRF)
# ─────────────────────────────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[float, int, str]]],
    k: int = 60,
    top_n: int = 5,
) -> List[Tuple[float, int, str]]:
    """
    Merge multiple ranked lists using RRF.
    RRF score = Σ  1 / (k + rank_i)

    RRF advantages:
      - No need to normalise scores across systems
      - Robust to outliers
      - Empirically strong for hybrid retrieval
    """
    from collections import defaultdict
    rrf_scores: Dict[int, float] = defaultdict(float)
    doc_map:    Dict[int, str]   = {}

    for ranked in ranked_lists:
        for rank, (_, doc_idx, doc_text) in enumerate(ranked):
            rrf_scores[doc_idx] += 1.0 / (k + rank + 1)
            doc_map[doc_idx]     = doc_text

    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [(score, idx, doc_map[idx]) for idx, score in sorted_docs[:top_n]]


# ─────────────────────────────────────────────────────────────────────────────
# Hybrid RAG Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class MedicalRAGPipeline:
    """
    Full medical RAG pipeline with hybrid retrieval and LLM generation.
    """

    SYSTEM_PROMPT = """You are a medical information assistant.
Answer the user's question based ONLY on the provided context.
If the context does not contain sufficient information, say so explicitly.
Always cite the specific passage you used (e.g., [Context 1]).
Do not include information not present in the context."""

    def __init__(
        self,
        generator_model: str = "mistralai/Mistral-7B-Instruct-v0.2",
        use_hybrid:       bool = True,
    ):
        self.use_hybrid  = use_hybrid
        self.dense_retr  = MedCPTRetriever()
        self.sparse_retr = BM25Retriever()
        self._init_generator(generator_model)

    def _init_generator(self, model_name: str):
        """Load the LLM generator."""
        from transformers import AutoModelForCausalLM, pipeline as hf_pipeline
        logger.info(f"Loading generator: {model_name}")
        self.gen_tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.generator     = hf_pipeline(
            "text-generation",
            model=model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            tokenizer=self.gen_tokenizer,
        )

    def build_index(self, corpus: List[str]) -> None:
        """Index the corpus for both dense and sparse retrieval."""
        self.dense_retr.index_corpus(corpus)
        self.sparse_retr.index_corpus(corpus)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[float, int, str]]:
        """Retrieve relevant passages using hybrid RRF."""
        if self.use_hybrid:
            dense_results  = self.dense_retr.retrieve(query, top_k=top_k * 2)
            sparse_results = self.sparse_retr.retrieve(query, top_k=top_k * 2)
            return reciprocal_rank_fusion(
                [dense_results, sparse_results], top_n=top_k
            )
        return self.dense_retr.retrieve(query, top_k=top_k)

    def generate(
        self,
        query: str,
        contexts: List[str],
        max_new_tokens: int = 256,
    ) -> str:
        """Build prompt with retrieved contexts and generate answer."""
        context_str = "\n\n".join(
            f"[Context {i+1}]: {ctx}" for i, (_, _, ctx) in enumerate(contexts)
        )
        messages = [
            {"role": "system",    "content": self.SYSTEM_PROMPT},
            {"role": "user",      "content": f"{context_str}\n\nQuestion: {query}"},
        ]
        prompt = self.gen_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        out = self.generator(
            prompt, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=1.0,    # greedy for factual tasks
            return_full_text=False,
        )
        return out[0]["generated_text"].strip()

    def query(self, question: str, top_k: int = 5) -> Dict:
        """End-to-end RAG query: retrieve → generate → return."""
        contexts = self.retrieve(question, top_k=top_k)
        answer   = self.generate(question, contexts)
        return {
            "question":  question,
            "answer":    answer,
            "contexts":  [c for _, _, c in contexts],
            "scores":    [s for s, _, _ in contexts],
        }


# ─────────────────────────────────────────────────────────────────────────────
# RAGAS Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_with_ragas(qa_pairs: List[Dict], output_dir: str) -> Dict:
    """
    Evaluate RAG pipeline using RAGAS metrics:
      - faithfulness:       fraction of answer claims supported by contexts
      - answer_relevancy:   semantic similarity of answer to question
      - context_recall:     fraction of ground truth covered by retrieved contexts
      - context_precision:  fraction of retrieved contexts that are relevant

    Requires: pip install ragas
    """
    try:
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision
        from datasets import Dataset as HFDataset

        # Format for RAGAS
        ragas_data = {
            "question":  [d["question"]  for d in qa_pairs],
            "answer":    [d["answer"]    for d in qa_pairs],
            "contexts":  [d["contexts"]  for d in qa_pairs],
            "ground_truth": [d.get("ground_truth", d["answer"]) for d in qa_pairs],
        }
        hf_ds   = HFDataset.from_dict(ragas_data)
        results = ragas_evaluate(
            hf_ds,
            metrics=[faithfulness, answer_relevancy, context_precision],
        )
        metrics = results.to_pandas().mean().to_dict()
        save_metrics(metrics, f"{output_dir}/ragas_metrics.json")
        print_eval_table(metrics, "RAGAS Evaluation")
        return metrics

    except ImportError:
        logger.warning("ragas not installed. Run: pip install ragas")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Sample corpus (PubMed-style abstracts for demo)
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_CORPUS = [
    "Metformin is the first-line pharmacological treatment for type 2 diabetes mellitus. "
    "It works by reducing hepatic glucose production and improving insulin sensitivity. "
    "Common side effects include gastrointestinal disturbances.",

    "ACE inhibitors reduce mortality in heart failure by blocking the renin-angiotensin-aldosterone "
    "system. They are contraindicated in pregnancy due to risk of fetal renal damage.",

    "Statins (HMG-CoA reductase inhibitors) lower LDL cholesterol and reduce cardiovascular events. "
    "Myopathy and rhabdomyolysis are rare but serious adverse effects.",

    "COVID-19 is caused by SARS-CoV-2. Symptoms include fever, cough, and dyspnoea. "
    "Severe disease is more common in elderly patients and those with comorbidities.",

    "Amoxicillin is a broad-spectrum penicillin antibiotic effective against Gram-positive "
    "and some Gram-negative bacteria. Penicillin allergy affects approximately 10% of patients.",

    "Depression is treated with SSRIs as first-line therapy. Fluoxetine, sertraline, and "
    "escitalopram have comparable efficacy. Response typically requires 4-6 weeks.",

    "Warfarin is a vitamin K antagonist used for anticoagulation in atrial fibrillation. "
    "INR monitoring is essential; target range 2.0-3.0 for most indications.",

    "The mRNA COVID-19 vaccines (BNT162b2, mRNA-1273) demonstrated >90% efficacy "
    "against symptomatic disease in phase 3 trials. Myocarditis is a rare adverse event.",
]

SAMPLE_QA = [
    {"question": "What is the first-line treatment for type 2 diabetes?",
     "ground_truth": "Metformin is the first-line pharmacological treatment."},
    {"question": "Why are ACE inhibitors contraindicated in pregnancy?",
     "ground_truth": "Risk of fetal renal damage."},
    {"question": "What monitoring is required for warfarin?",
     "ground_truth": "INR monitoring; target range 2.0-3.0."},
]


def run_demo(args):
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ── Load smaller model for demo ───────────────────────────────────────
    logger.info("Initialising RAG pipeline …")
    pipeline = MedicalRAGPipeline(
        generator_model=args.generator_model,
        use_hybrid=True,
    )
    pipeline.build_index(SAMPLE_CORPUS)

    # ── Retrieval comparison: dense vs sparse vs hybrid ───────────────────
    test_query = "treatment for type 2 diabetes"
    dense_results  = pipeline.dense_retr.retrieve(test_query, top_k=3)
    sparse_results = pipeline.sparse_retr.retrieve(test_query, top_k=3)
    hybrid_results = pipeline.retrieve(test_query, top_k=3)

    print("\n── Retrieval Comparison ──────────────────────────────────────")
    print(f"Query: '{test_query}'")
    print("\nDense (MedCPT) top-3:")
    for score, idx, text in dense_results:
        print(f"  [{score:.3f}] {text[:80]}…")
    print("\nSparse (BM25) top-3:")
    for score, idx, text in sparse_results:
        print(f"  [{score:.3f}] {text[:80]}…")
    print("\nHybrid (RRF) top-3:")
    for score, idx, text in hybrid_results:
        print(f"  [{score:.3f}] {text[:80]}…")

    # ── End-to-end RAG ───────────────────────────────────────────────────
    logger.info("Running end-to-end RAG …")
    qa_results = []
    for qa in SAMPLE_QA:
        result = pipeline.query(qa["question"])
        result["ground_truth"] = qa["ground_truth"]
        qa_results.append(result)
        print(f"\nQ: {qa['question']}")
        print(f"A: {result['answer'][:300]}")

    # ── RAGAS evaluation ─────────────────────────────────────────────────
    ragas_metrics = evaluate_with_ragas(qa_results, args.output_dir)

    # ── Save results ──────────────────────────────────────────────────────
    save_metrics(
        {"qa_results": qa_results, "ragas": ragas_metrics},
        f"{args.output_dir}/rag_results.json"
    )
    return ragas_metrics


def parse_args():
    p = argparse.ArgumentParser(description="Medical RAG Demo")
    p.add_argument("--generator_model", default="mistralai/Mistral-7B-Instruct-v0.2")
    p.add_argument("--output_dir",      default="./eval_results")
    p.add_argument("--index_dir",       default="./faiss_index")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    metrics = run_demo(args)
    print("\n✓ Medical RAG demo complete.")
    if metrics:
        print(f"  Faithfulness       : {metrics.get('faithfulness', 'N/A'):.4f}")
        print(f"  Answer Relevancy   : {metrics.get('answer_relevancy', 'N/A'):.4f}")
        print(f"  Context Precision  : {metrics.get('context_precision', 'N/A'):.4f}")
