import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.rag.chunking import chunk_corpus, save_chunks
from src.rag.config import settings
from src.rag.embeddings import OllamaEmbeddingClient
from src.rag.prepare_corpus import clean_text, sha256_text


class VectorIndexNotFoundError(FileNotFoundError):
    """Se lanza cuando el índice vectorial no existe o está incompleto en disco."""


class VectorIndexer:
    """Gestiona la creación, persistencia, carga y actualización del índice vectorial."""

    def __init__(
        self,
        index_dir: Path | None = None,
        embedding_client: OllamaEmbeddingClient | None = None,
    ) -> None:
        self.index_dir = index_dir or settings.index_dir
        self.embedding_client = embedding_client or OllamaEmbeddingClient()

    @property
    def vectors_path(self) -> Path:
        return self.index_dir / "vectors.npy"

    @property
    def metadata_path(self) -> Path:
        return self.index_dir / "metadata.json"

    @property
    def manifest_path(self) -> Path:
        return self.index_dir / "manifest.json"

    def exists(self) -> bool:
        return (
            self.vectors_path.exists()
            and self.metadata_path.exists()
            and self.manifest_path.exists()
        )

    def build_from_corpus(
        self,
        corpus: list[dict],
        chunk_size_words: int | None = None,
        overlap_words: int | None = None,
        save_chunks_file: bool = True,
    ) -> dict:
        """Fragmenta, genera embeddings y persiste el índice completo en disco."""
        c_size = chunk_size_words or settings.chunk_size_words
        c_overlap = overlap_words if overlap_words is not None else settings.chunk_overlap_words

        chunks, duplicates_removed = chunk_corpus(
            corpus,
            chunk_size_words=c_size,
            overlap_words=c_overlap,
        )
        if not chunks:
            raise ValueError("El corpus no produjo fragmentos para indexar.")

        if save_chunks_file:
            save_chunks(chunks)

        texts = [ch["text"] for ch in chunks]
        vectors = self.embedding_client.embed_texts(texts)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.vectors_path, vectors)
        self.metadata_path.write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        manifest = {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "embedding_model": self.embedding_client.model,
            "vector_dim": int(vectors.shape[1]),
            "num_documents": len(corpus),
            "num_chunks": len(chunks),
            "duplicates_removed": duplicates_removed,
            "chunk_size_words": c_size,
            "chunk_overlap_words": c_overlap,
            "document_hashes": {d["doc_id"]: d.get("sha256", "") for d in corpus},
        }
        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest

    def load(self) -> tuple[np.ndarray, list[dict], dict]:
        """Carga vectores, metadatos y manifiesto desde disco."""
        if not self.exists():
            raise VectorIndexNotFoundError(
                f"Índice vectorial no encontrado en {self.index_dir}. "
                "Ejecuta primero: python3 -m scripts.build_index"
            )
        vectors = np.load(self.vectors_path)
        chunks = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if len(chunks) != vectors.shape[0]:
            raise RuntimeError("Inconsistencia entre cantidad de vectores y metadatos.")
        return vectors, chunks, manifest

    def upsert_document(
        self,
        corpus_path: Path,
        doc_id: str,
        article_title: str,
        text: str,
        source_name: str = "Actualización documental local",
        source_url: str = "local://update",
        location: str = "section_0",
    ) -> dict:
        """Agrega o actualiza un documento en el corpus y reconstruye el índice sin duplicados."""
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        cleaned = clean_text(text)
        new_hash = sha256_text(cleaned)

        new_doc = {
            "doc_id": doc_id,
            "article_title": article_title,
            "raw_title": article_title.replace(" ", "_"),
            "source_name": source_name,
            "source_url": source_url,
            "license": "CC BY-SA 4.0",
            "dataset_version": "updated",
            "access_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "language": "en",
            "paragraph_index": 0,
            "location": location,
            "sha256": new_hash,
            "word_count": len(cleaned.split()),
            "char_count": len(cleaned),
            "text": cleaned,
        }

        # Reemplaza si ya existe el mismo doc_id; si no, lo agrega
        updated = False
        for i, existing in enumerate(corpus):
            if existing["doc_id"] == doc_id:
                corpus[i] = new_doc
                updated = True
                break
        if not updated:
            corpus.append(new_doc)

        corpus_path.write_text(
            json.dumps(corpus, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return self.build_from_corpus(corpus)