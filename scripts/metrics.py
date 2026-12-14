"""Métricas de recuperación (Recall@k, Precision@k) y generación (EM, F1, abstención, grounding)."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

from src.rag_pipeline import ABSTENTION_TOKEN

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text: str) -> str:
    """Normalización estándar de SQuAD (minúsculas, sin puntuación, artículos ni espacios extra)."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = _ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, references: list[str]) -> float:
    norm_pred = normalize_answer(prediction)
    return 1.0 if any(norm_pred == normalize_answer(ref) for ref in references) else 0.0


def token_f1(prediction: str, references: list[str]) -> float:
    pred_tokens = normalize_answer(prediction).split()
    best = 0.0
    for ref in references:
        ref_tokens = normalize_answer(ref).split()
        if not pred_tokens and not ref_tokens:
            best = max(best, 1.0)
            continue
        if not pred_tokens or not ref_tokens:
            continue
        common = Counter(pred_tokens) & Counter(ref_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(pred_tokens)
        rec = num_same / len(ref_tokens)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def grounding_ratio(prediction: str, context_texts: list[str]) -> float:
    """Proporción de tokens de la respuesta presentes en los fragmentos recuperados."""
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0
    ctx_tokens = set(normalize_answer(" ".join(context_texts)).split())
    if not ctx_tokens:
        return 0.0
    supported = sum(1 for tok in pred_tokens if tok in ctx_tokens)
    return supported / len(pred_tokens)


def is_abstention(prediction: str) -> bool:
    return ABSTENTION_TOKEN in prediction.upper()


def chunk_contains_evidence(chunk: dict[str, Any], question_item: dict[str, Any]) -> bool:
    """Define si un fragmento recuperado es evidencia relevante para una pregunta respondible.

    Criterio explícito:
    - El fragmento pertenece al documento objetivo (`doc_id` coincide), Y
    - Contiene al menos una de las respuestas de referencia normalizadas (o la oración de evidencia).
    """
    if chunk["doc_id"] != question_item["doc_id"]:
        return False
    norm_chunk = normalize_answer(chunk["text"])
    for ref in question_item.get("reference_answers", []):
        norm_ref = normalize_answer(ref)
        if norm_ref and norm_ref in norm_chunk:
            return True
    ev = question_item.get("evidence_fragment") or ""
    if ev and normalize_answer(ev) in norm_chunk:
        return True
    return False


def compute_retrieval_metrics(
    retrieved_chunks: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    question_item: dict[str, Any],
    k: int,
) -> dict[str, float]:
    """Calcula Recall@k y Precision@k a nivel de documento y de fragmento.

    Definiciones explícitas:
    - Nivel documento (doc_id): existe exactamente 1 documento relevante por pregunta respondible.
      * Doc Recall@k = 1 si doc_id relevante está en los top-k recuperados (deduplicados), else 0.
      * Doc Precision@k = (# docs relevantes en top-k) / k.
    - Nivel fragmento (chunk con evidencia):
      * Denominador Recall@k = total de fragmentos en el índice que contienen la respuesta de referencia.
      * Denominador Precision@k = k (cantidad de fragmentos evaluados en top-k).
    """
    top_k_chunks = retrieved_chunks[:k]

    # Nivel documento
    retrieved_doc_ids = list(dict.fromkeys(c["doc_id"] for c in top_k_chunks))
    doc_hit = 1.0 if question_item["doc_id"] in retrieved_doc_ids else 0.0
    doc_precision_at_k = doc_hit / max(1, len(retrieved_doc_ids))

    # Nivel fragmento con evidencia
    total_relevant_chunks = sum(1 for c in all_chunks if chunk_contains_evidence(c, question_item))
    relevant_in_top_k = sum(1 for c in top_k_chunks if chunk_contains_evidence(c, question_item))

    chunk_recall_at_k = (
        relevant_in_top_k / total_relevant_chunks if total_relevant_chunks > 0 else 0.0
    )
    chunk_precision_at_k = relevant_in_top_k / max(1, k)

    return {
        "doc_recall_at_k": round(doc_hit, 4),
        "doc_precision_at_k": round(doc_precision_at_k, 4),
        "chunk_recall_at_k": round(chunk_recall_at_k, 4),
        "chunk_precision_at_k": round(chunk_precision_at_k, 4),
        "relevant_chunks_in_index": float(total_relevant_chunks),
        "relevant_chunks_in_top_k": float(relevant_in_top_k),
    }
