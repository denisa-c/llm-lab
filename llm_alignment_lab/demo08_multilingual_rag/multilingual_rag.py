"""
demo08_multilingual_rag/multilingual_rag.py
────────────────────────────────────────────
Multilingual RAG pipeline supporting EN/FR/DE/AR medical queries.

Key challenges vs monolingual RAG:
  1. Embedding space: requires multilingual embeddings that align languages
  2. Cross-lingual retrieval: FR query must match EN documents (and vice versa)
  3. Language detection: route to appropriate retrieval strategy
  4. Evaluation per language: some languages have lower recall due to corpus coverage

Models used:
  - BGE-M3 (BAAI/bge-m3): 100+ language multilingual embeddings
    • ColBERT-style late interaction for better retrieval
    • Dense + sparse + ColBERT hybrid retrieval
  - Multilingual NLLB or mBART for optional translation fallback
  - Mistral-7B or GPT-4 for generation (handles multilingual prompts)

Evaluation metrics per language:
  - Retrieval: NDCG@5, MRR, Recall@5
  - Generation: faithfulness (RAGAS), exact match (if answers known)
  - Cross-lingual: does FR query find EN document correctly?
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.logging_utils import setup_logging, save_metrics
from shared.eval_utils import print_eval_table

logger = setup_logging()

SUPPORTED_LANGS = ["en", "fr", "de", "ar"]


# ─────────────────────────────────────────────────────────────────────────────
# Language detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_language(text: str) -> str:
    """
    Detect language of input text.
    Uses langdetect library or falls back to keyword heuristics.
    """
    try:
        from langdetect import detect
        return detect(text)
    except Exception:
        # Simple keyword heuristics
        text_lower = text.lower()
        fr_markers = ["le ", "la ", "les ", "de ", "du ", "est ", "que ", "quel"]
        de_markers = ["der ", "die ", "das ", "und ", "ist ", "mit ", "bei "]
        ar_markers = ["ال", "في", "من", "إلى", "على", "هو", "هي"]
        if any(m in text_lower for m in ar_markers):
            return "ar"
        if any(m in text_lower for m in de_markers):
            return "de"
        if any(m in text_lower for m in fr_markers):
            return "fr"
        return "en"


# ─────────────────────────────────────────────────────────────────────────────
# BGE-M3 Multilingual Retriever
# ─────────────────────────────────────────────────────────────────────────────

class BGEM3Retriever:
    """
    Multilingual dense retriever using BGE-M3.

    BGE-M3 supports:
      - Dense retrieval (standard sentence embeddings)
      - Sparse retrieval (SPLADE-like lexical weights)
      - ColBERT retrieval (multi-vector late interaction)

    For this demo we use dense embeddings only (simplest + still strong).
    For production: use FlagEmbedding library's BGEM3FlagModel with colbert_scores.
    """

    MODEL_NAME = "BAAI/bge-m3"

    def __init__(self, device: str = "cpu"):
        logger.info(f"Loading BGE-M3 model …")
        try:
            from sentence_transformers import SentenceTransformer
            self.model  = SentenceTransformer(self.MODEL_NAME, device=device)
            self.device = device
        except Exception as e:
            logger.warning(f"BGE-M3 load failed: {e}. Using TF-IDF fallback.")
            self.model  = None

        import faiss
        self.faiss  = faiss
        self.index  = None
        self.corpus = []

    def _embed(self, texts: List[str], batch_size: int = 32) -> "np.ndarray":
        import numpy as np
        if self.model is not None:
            # normalize_embeddings=True → cosine similarity via inner product
            embs = self.model.encode(
                texts, batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > 100,
            )
        else:
            # TF-IDF fallback for offline environments
            from sklearn.feature_extraction.text import TfidfVectorizer
            if not hasattr(self, "_tfidf"):
                self._tfidf = TfidfVectorizer(max_features=512).fit(texts)
            embs = self._tfidf.transform(texts).toarray().astype(np.float32)
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            embs /= norms + 1e-9
        return np.array(embs, dtype=np.float32)

    def build_index(self, documents: List[Dict]) -> None:
        """
        Index a multilingual corpus.
        Each document: {"id": str, "text": str, "lang": str, "title": str}
        """
        import numpy as np
        self.corpus = documents
        texts = [d["text"] for d in documents]
        logger.info(f"Embedding {len(texts)} multilingual documents …")
        embs = self._embed(texts)

        dim         = embs.shape[1]
        self.index  = self.faiss.IndexFlatIP(dim)
        self.index.add(embs)
        logger.info(f"FAISS index built: {self.index.ntotal} vecs, dim={dim}")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        lang_filter: Optional[str] = None,
    ) -> List[Dict]:
        """
        Retrieve top-k documents for a (potentially non-English) query.

        Cross-lingual retrieval works because BGE-M3 embeds all languages
        into a shared semantic space — an FR query maps near EN documents
        about the same concept.
        """
        if self.index is None:
            raise RuntimeError("Call build_index() first")
        import numpy as np
        q_emb = self._embed([query])
        k_search = top_k * 3 if lang_filter else top_k
        scores, indices = self.index.search(q_emb, k_search)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= len(self.corpus):
                continue
            doc = self.corpus[idx]
            if lang_filter and doc.get("lang") != lang_filter:
                continue
            results.append({**doc, "score": float(score)})
            if len(results) >= top_k:
                break
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Multilingual corpus (sample)
# ─────────────────────────────────────────────────────────────────────────────

MULTILINGUAL_CORPUS = [
    # English
    {"id": "en_01", "lang": "en", "title": "Metformin",
     "text": "Metformin is first-line pharmacological treatment for type 2 diabetes. "
             "It reduces hepatic glucose production and improves insulin sensitivity."},
    {"id": "en_02", "lang": "en", "title": "ACE Inhibitors",
     "text": "ACE inhibitors (e.g. lisinopril) reduce mortality in heart failure and "
             "are nephroprotective in diabetic patients. Contraindicated in pregnancy."},
    {"id": "en_03", "lang": "en", "title": "Depression treatment",
     "text": "SSRIs are first-line treatment for major depression. "
             "Response typically requires 4–6 weeks. Monitor for suicidal ideation initially."},
    # French
    {"id": "fr_01", "lang": "fr", "title": "Metformine",
     "text": "La metformine est le traitement pharmacologique de première intention du diabète "
             "de type 2. Elle réduit la production hépatique de glucose."},
    {"id": "fr_02", "lang": "fr", "title": "Inhibiteurs ECA",
     "text": "Les inhibiteurs de l'ECA (ex. lisinopril) réduisent la mortalité dans "
             "l'insuffisance cardiaque et sont néphroprotecteurs chez les diabétiques."},
    # German
    {"id": "de_01", "lang": "de", "title": "Metformin",
     "text": "Metformin ist die Erstlinientherapie bei Typ-2-Diabetes. "
             "Es reduziert die hepatische Glukoseproduktion und verbessert die Insulinsensitivität."},
    {"id": "de_02", "lang": "de", "title": "ACE-Hemmer",
     "text": "ACE-Hemmer (z.B. Lisinopril) reduzieren die Sterblichkeit bei Herzinsuffizienz. "
             "Sie sind in der Schwangerschaft kontraindiziert."},
    # Arabic
    {"id": "ar_01", "lang": "ar", "title": "الميتفورمين",
     "text": "الميتفورمين هو العلاج الدوائي الأول لمرض السكري من النوع الثاني. "
             "يعمل على تقليل إنتاج الجلوكوز في الكبد وتحسين حساسية الأنسولين."},
    {"id": "ar_02", "lang": "ar", "title": "مثبطات الإنزيم المحول",
     "text": "مثبطات الإنزيم المحول للأنجيوتنسين تقلل الوفيات في قصور القلب "
             "وهي محمية للكلى في مرضى السكري."},
]

MULTILINGUAL_QA = [
    {"lang": "en", "query": "What is the first-line treatment for type 2 diabetes?",
     "expected_doc_ids": ["en_01", "fr_01", "de_01", "ar_01"]},
    {"lang": "fr", "query": "Quel est le traitement de première intention du diabète de type 2?",
     "expected_doc_ids": ["fr_01", "en_01", "de_01"]},
    {"lang": "de", "query": "Wie wird Typ-2-Diabetes behandelt?",
     "expected_doc_ids": ["de_01", "en_01", "fr_01"]},
    {"lang": "ar", "query": "ما هو علاج مرض السكري من النوع الثاني؟",
     "expected_doc_ids": ["ar_01", "en_01"]},
    {"lang": "en", "query": "Are ACE inhibitors safe in pregnancy?",
     "expected_doc_ids": ["en_02", "fr_02", "de_02", "ar_02"]},
]


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval evaluation
# ─────────────────────────────────────────────────────────────────────────────

def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
    """Fraction of relevant documents found in top-k results."""
    retrieved_k = retrieved_ids[:k]
    hits = sum(1 for r in retrieved_k if r in relevant_ids)
    return hits / len(relevant_ids) if relevant_ids else 0.0


def ndcg_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
    """Normalised Discounted Cumulative Gain at k."""
    import math
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, doc_id in enumerate(retrieved_ids[:k])
        if doc_id in relevant_ids
    )
    # Ideal DCG: all relevant docs at top
    ideal_k = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_k))
    return dcg / idcg if idcg > 0 else 0.0


def mean_reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """MRR: 1/rank of first relevant document."""
    for rank, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            return 1.0 / (rank + 1)
    return 0.0


def evaluate_retrieval_per_language(
    retriever: BGEM3Retriever,
    qa_pairs:  List[Dict],
    top_k:     int = 5,
) -> Dict:
    """
    Evaluate retrieval performance per language.
    Returns metrics broken down by source language.
    """
    results_by_lang = {lang: {"recall": [], "ndcg": [], "mrr": []}
                       for lang in SUPPORTED_LANGS}
    all_results = []

    for qa in qa_pairs:
        docs = retriever.retrieve(qa["query"], top_k=top_k)
        retrieved_ids = [d["id"] for d in docs]
        relevant_ids  = qa["expected_doc_ids"]
        lang          = qa["lang"]

        recall = recall_at_k(retrieved_ids, relevant_ids, top_k)
        ndcg   = ndcg_at_k(retrieved_ids, relevant_ids, top_k)
        mrr    = mean_reciprocal_rank(retrieved_ids, relevant_ids)

        if lang in results_by_lang:
            results_by_lang[lang]["recall"].append(recall)
            results_by_lang[lang]["ndcg"].append(ndcg)
            results_by_lang[lang]["mrr"].append(mrr)

        all_results.append({
            "lang": lang, "query": qa["query"][:60],
            "retrieved_ids": retrieved_ids[:top_k],
            "relevant_ids": relevant_ids,
            "recall@5": recall, "ndcg@5": ndcg, "mrr": mrr,
        })

    import numpy as np
    summary = {}
    for lang, metrics in results_by_lang.items():
        if metrics["recall"]:
            summary[f"{lang}_recall@{top_k}"] = float(np.mean(metrics["recall"]))
            summary[f"{lang}_ndcg@{top_k}"]   = float(np.mean(metrics["ndcg"]))
            summary[f"{lang}_mrr"]             = float(np.mean(metrics["mrr"]))

    # Overall averages
    for metric in ["recall", "ndcg", "mrr"]:
        all_vals = [v for m in results_by_lang.values() for v in m[metric]]
        if all_vals:
            summary[f"overall_{metric}"] = float(np.mean(all_vals))

    return summary, all_results


# ─────────────────────────────────────────────────────────────────────────────
# Multilingual generation
# ─────────────────────────────────────────────────────────────────────────────

MULTILINGUAL_SYSTEM = {
    "en": "Answer the medical question in English based on the provided context only.",
    "fr": "Répondez à la question médicale en français en vous basant uniquement sur le contexte fourni.",
    "de": "Beantworten Sie die medizinische Frage auf Deutsch basierend auf dem bereitgestellten Kontext.",
    "ar": "أجب على السؤال الطبي باللغة العربية بناءً على السياق المقدم فقط.",
}


def generate_multilingual_answer(
    query:    str,
    contexts: List[Dict],
    lang:     str,
    model:    str = "gpt-4-turbo",
) -> str:
    """Generate answer in the query language using retrieved contexts."""
    try:
        from openai import OpenAI
        client = OpenAI()
        ctx_str = "\n\n".join(
            f"[{d.get('lang','?').upper()} Source]: {d['text']}"
            for d in contexts
        )
        system  = MULTILINGUAL_SYSTEM.get(lang, MULTILINGUAL_SYSTEM["en"])
        user    = f"Context:\n{ctx_str}\n\nQuestion: {query}"
        resp    = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user",   "content": user}],
            temperature=0.0, max_tokens=256,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.warning(f"Generation failed: {e}")
        return f"[Mock answer in {lang} for: {query[:50]}]"


# ─────────────────────────────────────────────────────────────────────────────
# Full pipeline demo
# ─────────────────────────────────────────────────────────────────────────────

def run_demo(args):
    import numpy as np
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ── 1. Build retriever ────────────────────────────────────────────────
    retriever = BGEM3Retriever()
    retriever.build_index(MULTILINGUAL_CORPUS)

    # ── 2. Evaluate retrieval per language ────────────────────────────────
    logger.info("Evaluating multilingual retrieval …")
    retrieval_metrics, retrieval_details = evaluate_retrieval_per_language(
        retriever, MULTILINGUAL_QA
    )
    print_eval_table(retrieval_metrics, "Multilingual Retrieval (BGE-M3)")

    # ── 3. Cross-lingual retrieval test ────────────────────────────────────
    print("\n── Cross-Lingual Retrieval Test ─────────────────────────────────")
    cross_queries = [
        ("fr", "Traitement de première intention du diabète?", ["en_01", "de_01"]),
        ("de", "Herzinsuffizienz Medikament?",                 ["en_02", "fr_02"]),
        ("ar", "علاج مرض السكري؟",                             ["en_01", "fr_01"]),
    ]
    for lang, query, expected_non_lang in cross_queries:
        docs = retriever.retrieve(query, top_k=5)
        ids  = [d["id"] for d in docs]
        cross = [i for i in ids if not i.startswith(lang + "_")]
        print(f"\n  [{lang.upper()}] Query: {query[:50]}")
        print(f"  Retrieved: {ids}")
        print(f"  Cross-lingual hits: {cross}")

    # ── 4. End-to-end multilingual RAG ────────────────────────────────────
    logger.info("Running end-to-end multilingual RAG …")
    rag_results = []
    for qa in MULTILINGUAL_QA[:4]:   # limit for demo
        docs   = retriever.retrieve(qa["query"], top_k=3)
        answer = generate_multilingual_answer(qa["query"], docs, qa["lang"])
        rag_results.append({"lang": qa["lang"], "query": qa["query"],
                             "answer": answer, "n_docs": len(docs)})
        print(f"\n  [{qa['lang'].upper()}] {qa['query'][:60]}")
        print(f"  → {answer[:200]}")

    # ── 5. Save results ───────────────────────────────────────────────────
    save_metrics({
        "retrieval_metrics": retrieval_metrics,
        "retrieval_details": retrieval_details,
        "rag_results":       rag_results,
    }, f"{args.output_dir}/multilingual_results.json")

    return retrieval_metrics


def parse_args():
    p = argparse.ArgumentParser(description="Multilingual RAG Demo")
    p.add_argument("--output_dir",      default="./eval_results")
    p.add_argument("--generator_model", default="gpt-4-turbo")
    return p.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    metrics = run_demo(args)
    print(f"\n✓ Multilingual RAG demo complete.")
    print(f"  Overall Recall@5 : {metrics.get('overall_recall', 0):.3f}")
    print(f"  Overall NDCG@5   : {metrics.get('overall_ndcg', 0):.3f}")
    print(f"  Overall MRR      : {metrics.get('overall_mrr', 0):.3f}")
