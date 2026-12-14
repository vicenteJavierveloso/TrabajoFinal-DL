"""Recuperador documental con dos configuraciones comparables: Densa (FAISS) e Híbrida (FAISS + BM25)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import faiss
import numpy as np

from src.ollama_client import OllamaClient

_STOPWORDS_EN = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was",
    "were", "what", "when", "where", "which", "who", "will", "with",
}


def tokenize(text: str) -> list[str]:
    """Tokenización léxica simple para BM25 eliminando puntuación y stopwords frecuentes."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS_EN and len(t) > 1]


class BM25Scorer:
    """Implementación ligera y determinista de BM25Okapi sobre los fragmentos indexados."""

    def __init__(self, chunks: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs_tokens = [
            tokenize(f"{c.get('article_title', '')} {c.get('text', '')}") for c in chunks
        ]
        self.n_docs = len(self.docs_tokens)
        self.doc_lens = [len(toks) for toks in self.docs_tokens]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.term_freqs = [Counter(toks) for toks in self.docs_tokens]

        df: Counter[str] = Counter()
        for toks in self.docs_tokens:
            for term in set(toks):
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        """Retorna el vector de puntajes BM25 para todos los fragmentos."""
        q_tokens = tokenize(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not q_tokens or self.n_docs == 0:
            return scores

        for idx in range(self.n_docs):
            tf_map = self.term_freqs[idx]
            dl = self.doc_lens[idx]
            total = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                total += idf * (tf * (self.k1 + 1.0)) / denom
            scores[idx] = total
        return scores


class HybridRetriever:
    """Recuperador que soporta modo 'dense' (solo FAISS) y modo 'hybrid' (FAISS + BM25)."""

    def __init__(
        self,
        faiss_index: faiss.Index,
        chunks: list[dict[str, Any]],
        ollama: OllamaClient,
        embed_model: str,
        hybrid_alpha: float = 0.65,
    ) -> None:
        self.faiss_index = faiss_index
        self.chunks = chunks
        self.ollama = ollama
        self.embed_model = embed_model
        self.hybrid_alpha = hybrid_alpha
        self.bm25 = BM25Scorer(chunks)

    def _embed_query(self, query: str) -> np.ndarray:
        vec = np.array(
            self.ollama.embed([f"search_query: {query}"], model=self.embed_model),
            dtype=np.float32,
        )
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        norm = np.where(norm == 0, 1.0, norm)
        return (vec / norm).astype(np.float32)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid",
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Recupera los top_k fragmentos más relevantes junto con sus puntajes desglosados."""
        if mode not in ("dense", "hybrid"):
            raise ValueError(f"Modo de recuperación no soportado: '{mode}'. Usa 'dense' o 'hybrid'.")

        n_total = len(self.chunks)
        if n_total == 0:
            return []

        k = max(1, min(top_k, n_total))
        q_vec = self._embed_query(query)

        # Obtener similitud coseno densa contra todos los fragmentos en FAISS
        dense_scores_raw, dense_indices = self.faiss_index.search(q_vec, n_total)
        dense_scores = np.zeros(n_total, dtype=np.float32)
        for score, idx in zip(dense_scores_raw[0], dense_indices[0]):
            if 0 <= idx < n_total:
                dense_scores[idx] = max(0.0, float(score))

        bm25_raw = self.bm25.score_all(query)
        max_bm25 = float(bm25_raw.max()) if n_total > 0 else 0.0
        bm25_norm = (bm25_raw / max_bm25) if max_bm25 > 0 else np.zeros(n_total, dtype=np.float32)

        if mode == "dense":
            final_scores = dense_scores
        else:
            alpha = self.hybrid_alpha
            final_scores = alpha * dense_scores + (1.0 - alpha) * bm25_norm

        ranked_indices = np.argsort(-final_scores)[:k]

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            score_val = float(final_scores[idx])
            if score_val < min_score:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "score": round(score_val, 4),
                    "dense_score": round(float(dense_scores[idx]), 4),
                    "lexical_score": round(float(bm25_norm[idx]), 4),
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "article_title": chunk["article_title"],
                    "section": chunk.get("section", "paragraph_0"),
                    "source_url": chunk.get("source_url", ""),
                    "dataset_version": chunk.get("dataset_version", ""),
                    "access_date": chunk.get("access_date", ""),
                    "char_start": chunk.get("char_start", 0),
                    "char_end": chunk.get("char_end", 0),
                    "text": chunk["text"],
                }
            )
        return results
