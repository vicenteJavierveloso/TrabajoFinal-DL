import httpx
import numpy as np

from src.rag.config import settings


class EmbeddingServiceError(RuntimeError):
    """Error al comunicarse con el servicio de embeddings de Ollama."""


class OllamaEmbeddingClient:
    """Cliente para generar embeddings con Ollama (modelo separado del LLM generador)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.embedding_model
        self.timeout_s = timeout_s or settings.ollama_timeout_s

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        """Normaliza cada vector a norma unitaria L2 para similitud coseno."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (vectors / norms).astype(np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Genera embeddings L2-normalizados para una lista de textos."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                # Endpoint moderno de Ollama (/api/embed soporta lotes)
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": texts},
                )
                if resp.status_code == 404:
                    # Fallback para versiones antiguas de Ollama (/api/embeddings)
                    vectors = []
                    for text in texts:
                        r = client.post(
                            f"{self.base_url}/api/embeddings",
                            json={"model": self.model, "prompt": text},
                        )
                        r.raise_for_status()
                        vectors.append(r.json()["embedding"])
                    arr = np.asarray(vectors, dtype=np.float32)
                    return self._l2_normalize(arr)

                resp.raise_for_status()
                data = resp.json()
                embeddings = data.get("embeddings")
                if not embeddings:
                    raise EmbeddingServiceError(
                        f"Ollama no devolvió embeddings para el modelo '{self.model}'."
                    )
                arr = np.asarray(embeddings, dtype=np.float32)
                return self._l2_normalize(arr)

        except httpx.TimeoutException as exc:
            raise EmbeddingServiceError(
                f"Timeout ({self.timeout_s}s) al generar embeddings con '{self.model}'."
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingServiceError(
                f"Error de conexión/HTTP con Ollama ({self.base_url}) para '{self.model}': {exc}"
            ) from exc

    def embed_query(self, query: str) -> np.ndarray:
        """Genera un único embedding L2-normalizado para una consulta."""
        matrix = self.embed_texts([query])
        return matrix[0]