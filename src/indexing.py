"""Indexación vectorial con FAISS, persistencia en disco y control de versiones del corpus."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.chunking import chunk_corpus
from src.ollama_client import OllamaClient


class IndexNotFoundError(FileNotFoundError):
    """Error cuando el índice vectorial aún no ha sido construido."""


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def compute_corpus_hash(corpus: list[dict[str, Any]]) -> str:
    """Hash determinista del corpus procesado para trazabilidad LLMOps."""
    payload = [
        {
            "doc_id": d["doc_id"],
            "sha": d.get("content_sha256")
            or hashlib.sha256(d["text"].encode("utf-8")).hexdigest(),
        }
        for d in sorted(corpus, key=lambda x: x["doc_id"])
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def build_index(
    corpus: list[dict[str, Any]],
    ollama: OllamaClient,
    embed_model: str,
    index_dir: Path,
    chunks_dir: Path,
    chunk_size_words: int = 60,
    chunk_overlap_words: int = 15,
) -> dict[str, Any]:
    """Fragmenta el corpus, genera embeddings y persiste el índice FAISS + metadatos."""
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicación a nivel de documento antes de fragmentar
    unique_docs: list[dict[str, Any]] = []
    seen_doc_hashes: set[str] = set()
    for doc in corpus:
        doc_hash = hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()
        if doc_hash in seen_doc_hashes:
            continue
        seen_doc_hashes.add(doc_hash)
        doc_copy = dict(doc)
        doc_copy["content_sha256"] = doc_hash
        unique_docs.append(doc_copy)

    chunks = chunk_corpus(
        unique_docs,
        chunk_size_words=chunk_size_words,
        chunk_overlap_words=chunk_overlap_words,
    )
    if not chunks:
        raise ValueError("El corpus no generó fragmentos válidos para indexar.")

    # Prefijo recomendado para documentos en nomic-embed-text (inofensivo en otros modelos)
    texts_to_embed = [f"search_document: {c['article_title']}. {c['text']}" for c in chunks]
    raw_vectors = ollama.embed(texts_to_embed, model=embed_model)
    matrix = _normalize_rows(np.array(raw_vectors, dtype=np.float32))

    dim = int(matrix.shape[1])
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(matrix)

    # Persistir fragmentos, vectores, índice FAISS y metadatos por separado
    chunks_path = chunks_dir / "chunks.json"
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    faiss.write_index(faiss_index, str(index_dir / "faiss.index"))
    np.save(index_dir / "vectors.npy", matrix)
    (index_dir / "chunks_metadata.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metadata = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "embed_model": embed_model,
        "embedding_dim": dim,
        "index_type": "FAISS IndexFlatIP (cosine similarity over L2-normalized vectors)",
        "chunk_unit": "words",
        "chunk_size_words": chunk_size_words,
        "chunk_overlap_words": chunk_overlap_words,
        "documents_indexed": len(unique_docs),
        "chunks_indexed": len(chunks),
        "corpus_sha256": compute_corpus_hash(unique_docs),
        "doc_ids": [d["doc_id"] for d in unique_docs],
    }
    (index_dir / "index_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata


def load_index(index_dir: Path) -> tuple[faiss.Index, list[dict[str, Any]], dict[str, Any]]:
    """Carga el índice FAISS, los metadatos de fragmentos y la ficha del índice."""
    faiss_path = index_dir / "faiss.index"
    chunks_path = index_dir / "chunks_metadata.json"
    meta_path = index_dir / "index_metadata.json"

    if not (faiss_path.exists() and chunks_path.exists() and meta_path.exists()):
        raise IndexNotFoundError(
            f"Índice vectorial no encontrado o incompleto en {index_dir}. "
            "Ejecuta la indexación antes de consultar."
        )

    faiss_index = faiss.read_index(str(faiss_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return faiss_index, chunks, metadata
