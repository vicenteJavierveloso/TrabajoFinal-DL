import argparse
import json
from pathlib import Path

from src.rag.config import settings
from src.rag.indexer import VectorIndexer


def main() -> None:
    parser = argparse.ArgumentParser(description="Construye el índice vectorial del corpus RAG.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=settings.corpus_dir / "corpus.json",
        help="Ruta al archivo corpus.json",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=settings.index_dir,
        help="Directorio de salida del índice vectorial",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=settings.chunk_size_words,
        help="Tamaño de fragmento en palabras",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=settings.chunk_overlap_words,
        help="Solapamiento entre fragmentos en palabras",
    )
    args = parser.parse_args()

    if not args.corpus.exists():
        raise FileNotFoundError(
            f"No se encontró {args.corpus}. Ejecuta primero: python3 -m src.rag.prepare_corpus"
        )

    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    indexer = VectorIndexer(index_dir=args.index_dir)
    manifest = indexer.build_from_corpus(
        corpus,
        chunk_size_words=args.chunk_size,
        overlap_words=args.overlap,
    )

    print("Índice vectorial construido correctamente:")
    for k, v in manifest.items():
        if k != "document_hashes":
            print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()