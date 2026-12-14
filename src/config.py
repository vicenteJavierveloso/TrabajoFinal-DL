"""Configuración centralizada del sistema RAG mediante variables de entorno."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Parámetros de configuración de la aplicación, Ollama y recuperación."""

    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    prompt_version: str = os.getenv("PROMPT_VERSION", "v1.0-defensive")

    # Ollama
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    llm_model: str = os.getenv("LLM_MODEL", "gemma2:9b")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    ollama_timeout_s: float = float(os.getenv("OLLAMA_TIMEOUT_S", "180"))

    # Parámetros de generación fijados en Avance 1
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    llm_top_p: float = float(os.getenv("LLM_TOP_P", "1.0"))
    llm_top_k: int = int(os.getenv("LLM_TOP_K", "40"))
    llm_num_ctx: int = int(os.getenv("LLM_NUM_CTX", "2048"))
    llm_num_predict: int = int(os.getenv("LLM_NUM_PREDICT", "256"))
    llm_seed: int = int(os.getenv("LLM_SEED", "42"))

    # Recuperación y fragmentación
    retriever_mode: str = os.getenv("RETRIEVER_MODE", "hybrid")
    chunk_size_words: int = int(os.getenv("CHUNK_SIZE_WORDS", "60"))
    chunk_overlap_words: int = int(os.getenv("CHUNK_OVERLAP_WORDS", "15"))
    top_k: int = int(os.getenv("TOP_K", "3"))
    min_score_threshold: float = float(os.getenv("MIN_SCORE_THRESHOLD", "0.25"))
    hybrid_alpha: float = float(os.getenv("HYBRID_ALPHA", "0.65"))

    # Rutas
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    raw_squad_path: Path = Path(os.getenv("RAW_SQUAD_PATH", "data/raw/dev-v2.0.json"))
    index_dir: Path = Path(os.getenv("INDEX_DIR", "data/index"))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def docs_dir(self) -> Path:
        return self.processed_dir / "docs"

    @property
    def chunks_dir(self) -> Path:
        return self.data_dir / "chunks"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"


def get_settings() -> Settings:
    """Retorna una instancia fresca de Settings leyendo el entorno actual."""
    return Settings()
