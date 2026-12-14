"""Cliente HTTP robusto para interactuar con el servicio local de Ollama."""

from __future__ import annotations

import time
from typing import Any

import httpx


class OllamaServiceError(RuntimeError):
    """Error base para fallas de comunicación o respuesta de Ollama."""


class OllamaConnectionError(OllamaServiceError):
    """Error cuando el servicio Ollama no responde o es inalcanzable."""


class OllamaModelError(OllamaServiceError):
    """Error cuando el modelo solicitado no existe o falla durante inferencia."""


class OllamaClient:
    """Encapsula llamadas a /api/tags, /api/embed y /api/chat de Ollama."""

    def __init__(self, base_url: str, timeout_s: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def list_models(self) -> list[str]:
        """Retorna la lista de nombres de modelos instalados en Ollama."""
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(f"No se pudo conectar con Ollama en {self.base_url}: {exc}") from exc
        return [m.get("name", "") for m in payload.get("models", [])]

    def health_check(self, required_models: list[str] | None = None) -> dict[str, Any]:
        """Verifica conectividad con Ollama y disponibilidad de los modelos requeridos."""
        try:
            installed = self.list_models()
        except OllamaConnectionError as exc:
            return {
                "reachable": False,
                "error": str(exc),
                "installed_models": [],
                "missing_models": required_models or [],
            }

        missing: list[str] = []
        for req in required_models or []:
            # Acepta coincidencia exacta o con etiqueta :latest implícita
            found = any(m == req or m.split(":")[0] == req or f"{req}:latest" == m for m in installed)
            if not found:
                missing.append(req)

        return {
            "reachable": True,
            "error": None,
            "installed_models": installed,
            "missing_models": missing,
        }

    def embed(self, texts: list[str], model: str) -> list[list[float]]:
        """Genera embeddings para una lista de textos usando un modelo dedicado."""
        if not texts:
            return []

        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": model, "input": texts},
                )
                if resp.status_code == 404:
                    # Fallback para versiones antiguas de Ollama que solo exponen /api/embeddings
                    vectors: list[list[float]] = []
                    for text in texts:
                        r2 = client.post(
                            f"{self.base_url}/api/embeddings",
                            json={"model": model, "prompt": text},
                        )
                        if r2.status_code >= 400:
                            raise OllamaModelError(
                                f"Error al generar embeddings con '{model}': {r2.status_code} {r2.text}"
                            )
                        vectors.append(r2.json()["embedding"])
                    return vectors

                if resp.status_code >= 400:
                    raise OllamaModelError(
                        f"Error al generar embeddings con '{model}': {resp.status_code} {resp.text}"
                    )
                data = resp.json()
                embeddings = data.get("embeddings")
                if not embeddings or len(embeddings) != len(texts):
                    raise OllamaModelError(f"Respuesta inválida de embeddings desde Ollama: {data}")
                return embeddings
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(f"Falla de red al solicitar embeddings a Ollama: {exc}") from exc

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ejecuta una llamada /api/chat y separa métricas de carga e inferencia."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if options:
            payload["options"] = options

        t0 = time.perf_counter()
        data: dict[str, Any] = {}
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                for attempt in range(2):
                    resp = client.post(f"{self.base_url}/api/chat", json=payload)
                    if resp.status_code == 500 and attempt == 0:
                        time.sleep(2.0)
                        continue
                    if resp.status_code >= 400:
                        raise OllamaModelError(
                            f"Error en /api/chat con modelo '{model}': {resp.status_code} {resp.text}"
                        )
                    data = resp.json()
                    break
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(f"Falla de conexión con Ollama en /api/chat: {exc}") from exc
        wall_s = time.perf_counter() - t0

        content = data.get("message", {}).get("content", "")
        load_s = data.get("load_duration", 0) / 1e9
        prompt_eval_s = data.get("prompt_eval_duration", 0) / 1e9
        eval_s = data.get("eval_duration", 0) / 1e9
        total_s = data.get("total_duration", 0) / 1e9 or wall_s

        return {
            "content": content.strip(),
            "done_reason": data.get("done_reason", "unknown"),
            "prompt_eval_count": int(data.get("prompt_eval_count", 0)),
            "eval_count": int(data.get("eval_count", 0)),
            "load_duration_s": round(load_s, 4),
            "prompt_eval_duration_s": round(prompt_eval_s, 4),
            "eval_duration_s": round(eval_s, 4),
            "inference_duration_s": round(prompt_eval_s + eval_s, 4),
            "total_duration_s": round(total_s, 4),
            "wall_duration_s": round(wall_s, 4),
        }
