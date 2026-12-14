import hashlib
import json
from pathlib import Path

from src.rag.config import settings


def sha256_normalized(text: str) -> str:
    """Hash SHA-256 sobre texto normalizado para detectar fragmentos duplicados."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def chunk_document(
    doc: dict,
    chunk_size_words: int = 60,
    overlap_words: int = 15,
) -> list[dict]:
    """Divide un documento en fragmentos con solapamiento y metadatos de trazabilidad."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words debe ser mayor a 0.")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words debe estar entre 0 y chunk_size_words - 1.")

    words = doc["text"].split()
    step = chunk_size_words - overlap_words
    chunks = []

    if not words:
        return chunks

    chunk_idx = 0
    for start in range(0, len(words), step):
        end = min(start + chunk_size_words, len(words))
        chunk_text = " ".join(words[start:end])

        chunk_entry = {
            "chunk_id": f"{doc['doc_id']}__chunk_{chunk_idx:03d}",
            "chunk_index": chunk_idx,
            "doc_id": doc["doc_id"],
            "article_title": doc["article_title"],
            "source_name": doc.get("source_name", "SQuAD 2.0"),
            "source_url": doc.get("source_url", ""),
            "license": doc.get("license", "CC BY-SA 4.0"),
            "dataset_version": doc.get("dataset_version", "v2.0"),
            "access_date": doc.get("access_date", ""),
            "doc_sha256": doc.get("sha256", ""),
            "chunk_sha256": sha256_normalized(chunk_text),
            "location": f"{doc.get('location', 'paragraph_0')} | words {start}-{end}",
            "word_start": start,
            "word_end": end,
            "word_count": end - start,
            "text": chunk_text,
        }
        chunks.append(chunk_entry)
        chunk_idx += 1

        # si ya llegamos al final del documento, evitamos generar colas redundantes
        if end >= len(words):
            break

    return chunks


def chunk_corpus(
    corpus: list[dict],
    chunk_size_words: int = 60,
    overlap_words: int = 15,
) -> tuple[list[dict], int]:
    """fragmenta todo el corpus eliminando fragmentos duplicados por hash SHA-256."""
    all_chunks = []
    seen_chunk_hashes = set()
    duplicates_removed = 0

    for doc in corpus:
        doc_chunks = chunk_document(
            doc,
            chunk_size_words=chunk_size_words,
            overlap_words=overlap_words,
        )
        for ch in doc_chunks:
            if ch["chunk_sha256"] in seen_chunk_hashes:
                duplicates_removed += 1
                continue
            seen_chunk_hashes.add(ch["chunk_sha256"])
            all_chunks.append(ch)

    return all_chunks, duplicates_removed


def save_chunks(chunks: list[dict], output_path: Path | None = None) -> Path:
    """Guarda los fragmentos generados en data/chunks/chunks.json."""
    target = output_path or (settings.chunks_dir / "chunks.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


if __name__ == "__main__":
    corpus_path = settings.corpus_dir / "corpus.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))

    chunks, dups = chunk_corpus(
        corpus,
        chunk_size_words=settings.chunk_size_words,
        overlap_words=settings.chunk_overlap_words,
    )
    saved_to = save_chunks(chunks)
    print(f"Fragmentos generados: {len(chunks)} (duplicados omitidos: {dups})")
    print(f"Guardado en: {saved_to}")
    print(f"Ejemplo chunk[0]: {chunks[0]['chunk_id']} -> {chunks[0]['location']}")