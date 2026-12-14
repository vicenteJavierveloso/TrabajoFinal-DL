"""CLI para preparar el corpus desde SQuAD 2.0 y construir el índice vectorial FAISS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_settings
from src.data_prep import prepare_corpus_and_eval
from src.indexing import build_index
from src.ollama_client import OllamaClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara corpus SQuAD 2.0 y construye índice FAISS.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Tamaño de chunk en palabras.")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Solapamiento en palabras.")
    parser.add_argument("--skip-index", action="store_true", help="Solo preparar datos sin generar embeddings.")
    args = parser.parse_args()

    settings = get_settings()
    chunk_size = args.chunk_size or settings.chunk_size_words
    chunk_overlap = args.chunk_overlap if args.chunk_overlap is not None else settings.chunk_overlap_words

    print(f"[1/2] Preparando corpus y particiones desde {settings.raw_squad_path} ...")
    manifest = prepare_corpus_and_eval(
        raw_squad_path=settings.raw_squad_path,
        data_dir=settings.data_dir,
        seed=settings.llm_seed,
    )
    print(
        f"      OK -> {manifest['documents_count']} docs ({manifest['total_words']} palabras), "
        f"dev={manifest['dev_questions']}, test={manifest['test_questions']}, "
        f"hash={manifest['corpus_sha256'][:12]}"
    )

    if args.skip_index:
        print("[2/2] Indexación omitida por --skip-index.")
        return

    print(
        f"[2/2] Construyendo índice FAISS con {settings.embed_model} "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap}) ..."
    )
    corpus = json.loads((settings.processed_dir / "corpus.json").read_text(encoding="utf-8"))
    ollama = OllamaClient(base_url=settings.ollama_base_url, timeout_s=settings.ollama_timeout_s)
    meta = build_index(
        corpus=corpus,
        ollama=ollama,
        embed_model=settings.embed_model,
        index_dir=settings.index_dir,
        chunks_dir=settings.chunks_dir,
        chunk_size_words=chunk_size,
        chunk_overlap_words=chunk_overlap,
    )
    print(
        f"      OK -> {meta['chunks_indexed']} chunks indexados (dim={meta['embedding_dim']}) "
        f"en {settings.index_dir}"
    )


if __name__ == "__main__":
    main()
