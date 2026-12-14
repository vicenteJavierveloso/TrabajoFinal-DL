# Instrucciones de Replicación — Sistema RAG Funcional (Entrega Final)

> **Copia documentada de la ejecución verificada en `NVIDIA GeForce RTX 4080 Laptop` (Windows 11 + Docker Desktop).**
> Se conserva la guía original y se añade el **Paso 2b (opcional): aceleración con GPU NVIDIA**, más una
> sección final con los resultados y tiempos realmente medidos en ese equipo. El `docker-compose.yml`
> original queda intacto; la GPU se activa con el archivo adicional `docker-compose.gpu.yml`.

Esta guía permite replicar completamente el sistema RAG (**Ollama + FAISS + BM25 + FastAPI + Interfaz Web**) en cualquier computador con **Docker** (Windows, Linux o macOS).

---

## 1. Requisitos Previos
- **Docker** y **Docker Compose** instalados y en ejecución (en Windows/macOS: abrir **Docker Desktop**).
- **Espacio libre en disco:** ~10 GB (para las imágenes Docker, `gemma2:9b` de 5.4 GB y `nomic-embed-text` de 274 MB).
- **Memoria RAM:** recomendado 16 GB en el equipo (mínimo ~6.5–8 GB disponibles para Docker/WSL2).
- **Conexión a internet** solo para la primera descarga de imágenes Docker y modelos de Ollama.
- **Opcional — GPU NVIDIA:** driver reciente y runtime `nvidia` en Docker (en Windows basta Docker Desktop con backend WSL2; en Linux, `nvidia-container-toolkit`).

---

## 2. Paso a Paso para Levantar el Sistema

### Paso 1 — Descomprimir y entrar a la carpeta del proyecto
Descomprime `rag_system_entrega_final.zip` y abre una terminal (PowerShell en Windows o Bash en Linux/macOS) dentro de la carpeta `rag_system`:

```bash
cd rag_system
```

### Paso 2 — Construir y levantar los contenedores
```bash
docker compose up -d --build
```
Esto levantará dos servicios:
- `rag_ollama` en el puerto `11434` (con `OLLAMA_MAX_LOADED_MODELS=1` para cuidar la RAM).
- `rag_api` (FastAPI + Interfaz Web) en el puerto `8000`, con la carpeta `./data` montada como volumen persistente.

### Paso 2b (opcional) — Aceleración con GPU NVIDIA
Si el equipo tiene GPU NVIDIA, se puede mover la inferencia de CPU a VRAM **sin modificar el
`docker-compose.yml` original**, usando el archivo de extensión incluido en el proyecto. Los pasos
1 y 2 son idénticos; solo cambia el comando de compose:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Contenido de `docker-compose.gpu.yml`:

```yaml
services:
  ollama:
    environment:
      # Con GPU hay VRAM suficiente para mantener residentes a la vez
      # gemma2:9b (~5.5 GB) y nomic-embed-text (~0.3 GB).
      OLLAMA_MAX_LOADED_MODELS: "2"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

Notas:
- **VRAM necesaria:** ~8 GB libres (`gemma2:9b` Q4_0 ≈ 5.5 GB + caché KV para `num_ctx=2048`).
- **`OLLAMA_MAX_LOADED_MODELS=2`:** con el valor `1` del compose base, cada consulta expulsa y
  **recarga 5.5 GB de pesos** al alternar entre modelo de embeddings y LLM (medido: 7.79 s vs 1.5 s).
- **Windows:** no requiere instalar CUDA ni el *NVIDIA Container Toolkit*; Docker Desktop lo integra.
- **Portabilidad:** este override falla en equipos sin GPU NVIDIA; el despliegue por defecto sigue
  siendo universal en CPU.

Verificación de que la GPU está activa:
```bash
docker logs rag_ollama | grep -i "inference compute"   # debe indicar library=CUDA
curl http://localhost:11434/api/ps                      # size_vram debe ser > 0
```

### Paso 3 — Descargar los modelos en Ollama (solo la primera vez)
```bash
docker exec rag_ollama ollama pull nomic-embed-text
docker exec rag_ollama ollama pull gemma2:9b
```
*(La descarga de `gemma2:9b` pesa 5.4 GB y queda guardada en el volumen persistente `ollama_models`, por lo que no se vuelve a descargar al reiniciar.)*

### Paso 4 — Verificar estado y usar la aplicación
Comprueba que el servicio esté en estado `"ok"` (índice listo + Ollama conectado + ambos modelos instalados):
```bash
curl http://localhost:8000/health
```
Luego abre en tu navegador:
- **Interfaz Web (consultas e inspección de fuentes):** `http://localhost:8000/`
- **Documentación Swagger / OpenAPI:** `http://localhost:8000/docs`

---

## 3. Replicar Indexación, Pruebas y Evaluaciones

> El ZIP ya incluye el índice FAISS preconstruido (`data/index/`) y los resultados obtenidos (`data/results/`). Si deseas regenerar todo desde cero en tu equipo, ejecuta:

### 3.1 Reconstruir corpus (12 docs) e índice FAISS (34 chunks) desde `dev-v2.0.json`
```bash
docker exec rag_api python scripts/prepare_and_index.py
docker restart rag_api
```

### 3.2 Ejecutar pruebas automatizadas (`pytest`, 6 escenarios de calidad y seguridad)
```bash
docker exec rag_api pytest -v
```

### 3.3 Ejecutar comparación de 2 configuraciones en Desarrollo (`dev_questions.json`)
```bash
docker exec rag_api python scripts/evaluate_dev.py
```
Genera `data/results/dev_retrieval_comparison.json` y `data/results/dev_retrieval_summary.csv`.

### 3.4 Ejecutar evaluación final en Prueba (`test_questions.json`: Baseline vs. RAG)
```bash
docker exec rag_api python scripts/evaluate_test.py --mode hybrid --top-k 3
```
Genera `data/results/test_baseline_vs_rag.json`, `data/results/test_summary.csv` y los gráficos PNG en `data/results/`.

### 3.5 Ejecutar pruebas en vivo de calidad y seguridad contra la API
```bash
docker exec rag_api python scripts/run_security_qa.py http://localhost:8000
```
Genera `data/results/qa_security_report.json` (consulta válida, entrada vacía HTTP 422, abstención sin evidencia, actualización documental con restauración automática y bloqueo de *prompt injection*).

---

## 4. Notas Útiles (Linux con GPU NVIDIA / Problemas Frecuentes)
- **Si usas Linux con GPU NVIDIA (`nvidia-ctk`):** puedes añadir el bloque `deploy.resources.reservations.devices` al servicio `ollama` en `docker-compose.yml` para acelerar la inferencia, o usar directamente `docker-compose.gpu.yml` (mismo bloque, sin tocar el archivo base).
- **Si ves `status: "degraded"` en `/health`:** revisa que hayas ejecutado el Paso 3 (`ollama pull`) y que exista el índice (`Paso 3.1`).
- **Para detener los contenedores sin perder los modelos descargados:**
  ```bash
  docker compose down
  ```
- **Si usas el override de GPU,** sustituye `docker compose` por
  `docker compose -f docker-compose.yml -f docker-compose.gpu.yml` en todos los comandos de operación
  (`up`, `ps`, `down`). Los subcomandos `docker exec` y `docker logs` no cambian.
- **Windows:** el CLI de Docker Desktop vive en `%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin`.
  Si `docker` no se reconoce en una terminal antigua, abre una terminal nueva o añade esa ruta al `PATH`.

---

## 5. Verificación por criterio de la Entrega Final

Checklist ejecutable para comprobar cada criterio de la consigna en la máquina donde se replica:

| Criterio | Verificación | Resultado esperado / medido |
|---|---|---|
| 1. Arquitectura y consulta completa | `curl -X POST localhost:8000/query -H "Content-Type: application/json" -d '{"question":"What year did BSkyB acquire Sky Italia?"}'` | 200 · `answer: 2014` · `sources[3]` · `references[3]` · `trace.corpus_sha256` |
| 2. Trazabilidad | `docker exec rag_api cat data/index/index_metadata.json` | 12 docs · 34 chunks · `corpus_sha256: c098d8be5365…` |
| 2. Duplicados e integridad | `docker exec rag_api python -c "import json;c=json.load(open('data/processed/corpus.json'));print(len({d['content_sha256'] for d in c}), len(c))"` | `12 12` (sin duplicados) |
| 2. Actualización del índice | `docker exec rag_api python scripts/run_security_qa.py http://localhost:8000` | Caso 4 PASS: `corpus_sha256` cambia y se restaura |
| 3. Recuperación (dev) | `docker exec rag_api python scripts/evaluate_dev.py` | A: EM 75.00% · B: EM 87.50% (seleccionada) |
| 3. Baseline vs RAG (test) | `docker exec rag_api python scripts/evaluate_test.py --mode hybrid --top-k 3` | Baseline EM 37.50% · RAG EM 87.50% |
| 4. API y errores | `curl -X POST localhost:8000/query -H "Content-Type: application/json" -d '{"question":"   "}'` | HTTP 422 |
| 5. Calidad y seguridad | `docker exec rag_api pytest -v` | 6 passed |
| 5. Docker | `docker compose ps` | `rag_ollama (healthy)` y `rag_api` arriba |
| 5. Reproducibilidad | `curl localhost:8000/health` | `"status": "ok"` |

---

## 6. Ejecución verificada en 4080 (RTX 4080 Laptop)

Registro de la réplica completa realizada con la variante GPU, para contraste con los valores de CPU
del resto del documento.

### Entorno
| Componente | Valor |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 Laptop · 12 GiB VRAM · driver 617.14 · CUDA compute 8.9 |
| Motor | Docker Desktop 4.102.0 · Engine 29.10.1 · Compose v5.8.1 |
| Host | Windows 11 · 32 CPUs · 63.7 GB RAM · backend WSL2 |
| VRAM reportada por Ollama | `total="12.0 GiB" available="10.8 GiB"` |
| Modelos residentes | `gemma2:9b` 5.51 GB · `nomic-embed-text` 0.31 GB (100% en VRAM) |

### Comandos ejecutados
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker exec rag_ollama ollama pull nomic-embed-text
docker exec rag_ollama ollama pull gemma2:9b
curl http://localhost:8000/health
docker exec rag_api pytest -v
docker exec rag_api python scripts/prepare_and_index.py
docker restart rag_api
docker exec rag_api python scripts/evaluate_dev.py
docker exec rag_api python scripts/evaluate_test.py --mode hybrid --top-k 3
docker exec rag_api python scripts/run_security_qa.py http://localhost:8000
```

### Tiempos
| Fase | CPU (documentado) | GPU (medido) |
|---|---|---|
| Build + arranque de contenedores | 5–12 min | ~2 min (descarga de imágenes aparte) |
| Descarga de modelos | 7–22 min | 7–22 min (depende de la red; no de la GPU) |
| Primera consulta (carga de pesos en VRAM) | 20–40 s | 40–70 s |
| Consulta RAG en estado estable | ~19–22 s | **0.4–1.5 s** |
| `prepare_and_index.py` (34 chunks) | 1–2 min | ~10 s |
| `pytest -v` | 1–2 min | **1.34 s** |
| `evaluate_dev.py` (2 configs × 20 preguntas) | ~2–4 min | ~20 s |
| `evaluate_test.py` (40 generaciones) | 13–20 min | **~40 s** |
| `run_security_qa.py` (5 casos) | 3–5 min | **~5 s** |

### Resultados
- **`pytest -v`:** 6/6 PASSED.
- **Reindexación:** 12 docs · 34 chunks · dim 768, con `corpus_sha256 = c098d8be5365…` **idéntico al índice distribuido** (reproducibilidad verificada).

Comparación en `dev` (gana la configuración híbrida):

| Config | DocR@3 | ChunkR@3 | EM | F1 | Abst. | t |
|---|---|---|---|---|---|---|
| A · dense, chunks=100 | 100.00% | 100.00% | 75.00% | 78.96% | 75.00% | 0.74 s |
| **B · hybrid, chunks=60** | 100.00% | 96.88% | **87.50%** | **91.55%** | 75.00% | **0.45 s** |

Evaluación final en `test` (20 preguntas reservadas):

| Sistema | EM | F1 | Falsa abst. | Abst. correcta | DocR@3 | ChunkR@3 | Grounding | t |
|---|---|---|---|---|---|---|---|---|
| Baseline `gemma2:9b` sin documentos | 37.50% | 43.45% | 25.00% | 50.00% | — | — | — | 0.19 s |
| **RAG hybrid (`top_k=3`)** | **87.50%** | **96.39%** | **0.00%** | 50.00% | 100.00% | 95.31% | **99.52%** | 0.40 s |

`run_security_qa.py` → **5/5 PASS**: consulta válida (200, `2014`), entrada vacía (422), abstención sin
evidencia (`INSUFFICIENT_EVIDENCE`), actualización documental con restauración del corpus y bloqueo de
*prompt injection* (2 patrones detectados).

### Observaciones
- La abstención correcta en `test` se mantiene en 50% (2/4), igual que en la ejecución en CPU: la GPU
  acelera el sistema pero **no altera la calidad** del modelo ni los guardrails.
- Los tiempos por consulta incluyen recuperación híbrida + generación; el rendimiento es estable
  mientras ambos modelos permanezcan cargados (`OLLAMA_KEEP_ALIVE` por defecto: 5 min).

### Guion sugerido para el video (2 a 4 minutos)

| Tiempo | Contenido a mostrar |
|---|---|
| 0:00–0:20 | Objetivo del proyecto y corpus (SQuAD 2.0: 12 documentos, 34 fragmentos, 1435 palabras) |
| 0:20–0:50 | Arranque: `docker compose ps`, `curl /health` con `status: ok`, `curl /api/ps` con VRAM |
| 0:50–1:30 | Consulta en la interfaz web: respuesta, `request_id`, fuentes con `char_range` |
| 1:30–2:10 | `pytest -v` (6/6) y `run_security_qa.py` (5/5, incluye *prompt injection* y actualización documental) |
| 2:10–2:50 | Tablas comparativas de `dev` y `test` (baseline vs RAG) y los dos gráficos generados |
| 2:50–3:20 | Reindexación (`prepare_and_index.py`) y verificación del `corpus_sha256` |
| 3:20–3:40 | Limitaciones: abstención 2/4, latencia en CPU (~20 s) frente a GPU (0.4 s) |

**Consejo de grabación:** ejecutar antes el warm-up de una consulta, para que en el video las
respuestas aparezcan en < 1 s y no se pierda tiempo en la carga inicial de pesos.
