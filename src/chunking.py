"""Fragmentación documental (chunking) con trazabilidad completa y control de duplicados."""

from __future__ import annotations

import hashlib
import re
from typing import Any


def chunk_document(
    doc: dict[str, Any],
    chunk_size_words: int = 60,
    chunk_overlap_words: int = 15,
) -> list[dict[str, Any]]:
    """Divide un documento en fragmentos con solapamiento y metadatos de ubicación.

    Usa palabras como unidad base (con desplazamientos exactos en caracteres) para
    mantener fragmentos acotados y coherentes respecto al tamaño de los párrafos del corpus.
    """
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words debe ser mayor que 0")
    if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
        raise ValueError("chunk_overlap_words debe cumplir 0 <= overlap < chunk_size_words")

    text = doc["text"]
    word_spans = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", text)]
    if not word_spans:
        return []

    step = chunk_size_words - chunk_overlap_words
    chunks: list[dict[str, Any]] = []
    chunk_idx = 0
    start_w = 0

    while start_w < len(word_spans):
        end_w = min(start_w + chunk_size_words, len(word_spans))
        char_start = word_spans[start_w][0]
        char_end = word_spans[end_w - 1][1]
        chunk_text = text[char_start:char_end].strip()

        chunk_id = f"{doc['doc_id']}__c{chunk_idx:02d}"
        chunk_sha = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()

        chunks.append(
            {
                "chunk_id": chunk_id,
                "doc_id": doc["doc_id"],
                "article_title": doc["article_title"],
                "section": doc.get("section", f"paragraph_{doc.get('paragraph_index', 0)}"),
                "paragraph_index": doc.get("paragraph_index", 0),
                "source_url": doc.get("source_url", ""),
                "dataset_version": doc.get("dataset_version", "SQuAD 2.0"),
                "access_date": doc.get("access_date", ""),
                "license": doc.get("license", ""),
                "chunk_index": chunk_idx,
                "word_start": start_w,
                "word_end": end_w,
                "char_start": char_start,
                "char_end": char_end,
                "word_count": end_w - start_w,
                "chunk_sha256": chunk_sha,
                "text": chunk_text,
            }
        )

        if end_w >= len(word_spans):
            break
        start_w += step
        chunk_idx += 1

    return chunks


def chunk_corpus(
    corpus: list[dict[str, Any]],
    chunk_size_words: int = 60,
    chunk_overlap_words: int = 15,
) -> list[dict[str, Any]]:
    """Fragmenta todo el corpus eliminando fragmentos duplicados exactos."""
    all_chunks: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for doc in corpus:
        for ch in chunk_document(
            doc,
            chunk_size_words=chunk_size_words,
            chunk_overlap_words=chunk_overlap_words,
        ):
            if ch["chunk_sha256"] in seen_hashes:
                continue
            seen_hashes.add(ch["chunk_sha256"])
            all_chunks.append(ch)

    return all_chunks
