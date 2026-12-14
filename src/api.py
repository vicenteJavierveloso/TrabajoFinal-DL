"""API FastAPI del sistema RAG con validación, manejo de errores, re-indexación e interfaz web."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.config import Settings, get_settings
from src.data_prep import clean_text, text_sha256
from src.indexing import IndexNotFoundError, build_index, load_index
from src.ollama_client import OllamaClient, OllamaConnectionError, OllamaModelError
from src.rag_pipeline import RAGPipeline
from src.retriever import HybridRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("rag.api")


class QueryRequest(BaseModel):
    question: str = Field(..., description="Pregunta en lenguaje natural sobre el corpus.")
    top_k: int | None = Field(default=None, ge=1, le=10, description="Número de fragmentos a recuperar.")
    mode: Literal["dense", "hybrid"] | None = Field(
        default=None, description="Modo de recuperación: 'dense' (FAISS) o 'hybrid' (FAISS + BM25)."
    )

    @field_validator("question")
    @classmethod
    def validate_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("La pregunta no puede estar vacía ni contener solo espacios.")
        if len(cleaned) > 1000:
            raise ValueError("La pregunta supera el máximo permitido de 1000 caracteres.")
        return cleaned


class DocumentUpsertRequest(BaseModel):
    doc_id: str = Field(..., min_length=3, max_length=120)
    article_title: str = Field(..., min_length=2, max_length=200)
    text: str = Field(..., min_length=10, max_length=20000)
    source_url: str = Field(default="local://manual-update")
    section: str = Field(default="paragraph_0")


class AppState:
    """Contenedor de estado del servicio (separado del ciclo de vida HTTP)."""

    def __init__(self, settings: Settings | None = None, ollama: OllamaClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.ollama = ollama or OllamaClient(
            base_url=self.settings.ollama_base_url,
            timeout_s=self.settings.ollama_timeout_s,
        )
        self.pipeline: RAGPipeline | None = None
        self.index_metadata: dict[str, Any] | None = None
        self.index_error: str | None = None

    def reload_index(self) -> bool:
        """Intenta cargar el índice FAISS desde disco."""
        try:
            faiss_index, chunks, metadata = load_index(self.settings.index_dir)
            retriever = HybridRetriever(
                faiss_index=faiss_index,
                chunks=chunks,
                ollama=self.ollama,
                embed_model=self.settings.embed_model,
                hybrid_alpha=self.settings.hybrid_alpha,
            )
            self.pipeline = RAGPipeline(
                settings=self.settings,
                ollama=self.ollama,
                retriever=retriever,
                index_metadata=metadata,
            )
            self.index_metadata = metadata
            self.index_error = None
            logger.info(
                "Índice cargado: %s docs, %s chunks, hash=%s",
                metadata.get("documents_indexed"),
                metadata.get("chunks_indexed"),
                str(metadata.get("corpus_sha256", ""))[:12],
            )
            return True
        except IndexNotFoundError as exc:
            self.pipeline = None
            self.index_metadata = None
            self.index_error = str(exc)
            logger.warning("Índice no disponible al cargar: %s", exc)
            return False


def create_app(
    settings: Settings | None = None,
    ollama_client: OllamaClient | None = None,
) -> FastAPI:
    """Fábrica de la aplicación FastAPI (facilita pruebas unitarias e inyección de dependencias)."""
    state = AppState(settings=settings, ollama=ollama_client)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state.reload_index()
        yield

    app = FastAPI(
        title="Sistema RAG — Electivo Deep Learning (ULagos)",
        description="API de recuperación documental (FAISS + BM25) y generación con Ollama (gemma2:9b).",
        version=state.settings.app_version,
        lifespan=lifespan,
    )
    app.state.rag = state

    static_index = Path(__file__).resolve().parent.parent / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        if not static_index.exists():
            raise HTTPException(status_code=404, detail="Interfaz web no encontrada.")
        return FileResponse(static_index)

    @app.get("/health")
    def health() -> dict[str, Any]:
        ollama_status = state.ollama.health_check(
            required_models=[state.settings.llm_model, state.settings.embed_model]
        )
        index_ready = state.pipeline is not None and state.index_metadata is not None
        overall_ok = (
            index_ready
            and ollama_status["reachable"]
            and len(ollama_status["missing_models"]) == 0
        )
        return {
            "status": "ok" if overall_ok else "degraded",
            "app_version": state.settings.app_version,
            "prompt_version": state.settings.prompt_version,
            "models": {
                "llm_model": state.settings.llm_model,
                "embed_model": state.settings.embed_model,
            },
            "retriever": {
                "default_mode": state.settings.retriever_mode,
                "default_top_k": state.settings.top_k,
                "min_score_threshold": state.settings.min_score_threshold,
            },
            "index": {
                "ready": index_ready,
                "error": state.index_error,
                "metadata": state.index_metadata,
            },
            "ollama": ollama_status,
        }

    @app.post("/query")
    def query_rag(req: QueryRequest) -> dict[str, Any]:
        if state.pipeline is None:
            # Reintento perezoso por si el índice se generó después del arranque
            state.reload_index()
        if state.pipeline is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Índice vectorial no disponible. Ejecuta la indexación "
                    "(POST /reindex o scripts/prepare_and_index.py) antes de consultar."
                ),
            )

        try:
            result = state.pipeline.query(
                question=req.question,
                top_k=req.top_k,
                mode=req.mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except OllamaConnectionError as exc:
            logger.error("Falla de conexión con Ollama: %s", exc)
            raise HTTPException(
                status_code=503,
                detail=f"Servicio Ollama no disponible: {exc}",
            ) from exc
        except OllamaModelError as exc:
            logger.error("Error de modelo en Ollama: %s", exc)
            raise HTTPException(
                status_code=502,
                detail=f"Error del modelo en Ollama: {exc}",
            ) from exc

        # Registro LLMOps sin incluir texto sensible de la pregunta o respuesta
        trace = result["trace"]
        logger.info(
            "query_trace request_id=%s status=%s mode=%s docs=%s total_s=%s tokens_in=%s tokens_out=%s",
            result["request_id"],
            trace["status"],
            trace["retriever_mode"],
            trace["retrieved_doc_ids"],
            trace["total_duration_s"],
            trace["prompt_eval_count"],
            trace["eval_count"],
        )
        return result

    @app.post("/reindex")
    def reindex() -> dict[str, Any]:
        corpus_path = state.settings.processed_dir / "corpus.json"
        if not corpus_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No se encontró corpus procesado en {corpus_path}.",
            )
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        try:
            metadata = build_index(
                corpus=corpus,
                ollama=state.ollama,
                embed_model=state.settings.embed_model,
                index_dir=state.settings.index_dir,
                chunks_dir=state.settings.chunks_dir,
                chunk_size_words=state.settings.chunk_size_words,
                chunk_overlap_words=state.settings.chunk_overlap_words,
            )
        except OllamaConnectionError as exc:
            raise HTTPException(status_code=503, detail=f"Servicio Ollama no disponible: {exc}") from exc
        except OllamaModelError as exc:
            raise HTTPException(status_code=502, detail=f"Error de embeddings en Ollama: {exc}") from exc

        state.reload_index()
        return {"status": "reindexed", "metadata": metadata}

    @app.post("/documents")
    def upsert_document(doc_req: DocumentUpsertRequest) -> dict[str, Any]:
        """Agrega o actualiza un documento en el corpus y re-indexa automáticamente."""
        corpus_path = state.settings.processed_dir / "corpus.json"
        state.settings.processed_dir.mkdir(parents=True, exist_ok=True)
        state.settings.docs_dir.mkdir(parents=True, exist_ok=True)

        corpus: list[dict[str, Any]] = []
        if corpus_path.exists():
            corpus = json.loads(corpus_path.read_text(encoding="utf-8"))

        cleaned = clean_text(doc_req.text)
        new_entry = {
            "doc_id": doc_req.doc_id,
            "article_title": doc_req.article_title,
            "section": doc_req.section,
            "paragraph_index": 0,
            "source_url": doc_req.source_url,
            "dataset_version": "SQuAD 2.0 + custom update",
            "access_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "license": "CC BY-SA 4.0",
            "language": "en",
            "word_count": len(cleaned.split()),
            "char_count": len(cleaned),
            "content_sha256": text_sha256(cleaned),
            "text": cleaned,
        }

        updated = False
        for i, existing in enumerate(corpus):
            if existing["doc_id"] == doc_req.doc_id:
                corpus[i] = new_entry
                updated = True
                break
        if not updated:
            corpus.append(new_entry)

        corpus_path.write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")
        (state.settings.docs_dir / f"{doc_req.doc_id}.txt").write_text(cleaned, encoding="utf-8")

        try:
            metadata = build_index(
                corpus=corpus,
                ollama=state.ollama,
                embed_model=state.settings.embed_model,
                index_dir=state.settings.index_dir,
                chunks_dir=state.settings.chunks_dir,
                chunk_size_words=state.settings.chunk_size_words,
                chunk_overlap_words=state.settings.chunk_overlap_words,
            )
        except OllamaConnectionError as exc:
            raise HTTPException(status_code=503, detail=f"Servicio Ollama no disponible: {exc}") from exc

        state.reload_index()
        return {
            "status": "updated" if updated else "created",
            "doc_id": doc_req.doc_id,
            "metadata": metadata,
        }

    return app


app = create_app()
