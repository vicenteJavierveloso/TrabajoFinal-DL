# Sistema RAG Funcional — Electivo Deep Learning (Universidad de Los Lagos)

> **Copia documentada de la ejecución verificada en `NVIDIA GeForce RTX 4080 Laptop` (Windows 11 + Docker Desktop).**
> Este documento conserva el contenido original del `README.md` y añade la ruta acelerada por GPU
> (sección [Ejecución con GPU NVIDIA](#ejecución-con-gpu-nvidia-rtx-4080-laptop)) junto con los
> resultados realmente medidos en ese equipo. El `docker-compose.yml` original no se modifica: la
> aceleración se aplica con el archivo adicional `docker-compose.gpu.yml`, incluido en esta carpeta.

## Cumplimiento de la consigna (Entrega Final)

| Criterio | Puntos | Dónde se evidencia |
|---|---:|---|
| 1. Arquitectura e implementación RAG | 10 | Sección *Arquitectura del Sistema* + [`RESULTADOS.md`](RESULTADOS.md) §1 (consulta completa con referencias) |
| 2. Organización y trazabilidad documental | 10 | *Estructura del Repositorio* + `RESULTADOS.md` §2 (metadatos, chunking, duplicados, reindexación) |
| 3. Recuperación y verificación de fuentes | 30 | *Reproducibilidad de Pruebas* + `RESULTADOS.md` §3 (dev: 2 configuraciones; test: baseline vs RAG) |
| 4. API y acceso al sistema | 10 | *Instalación y uso* + `RESULTADOS.md` §4 (endpoints, validación, errores, contrato) |
| 5. Aseguramiento, Docker y reproducibilidad | 20 | *Despliegue Docker en detalle* + `RESULTADOS.md` §5 (6 pruebas, 5 casos QA, dependencias) |
| 6. Presentación final | 20 | Guion de video de 2–4 min en `RESULTADOS.md` §5.3 |

Resultados medidos en esta ejecución: **EM 87.50% · F1 96.39% · Grounding 99.52%** en la partición de
prueba (20 preguntas), frente a **EM 37.50% · F1 43.45%** del mismo modelo sin documentos.

> **Versión web:** [`RESULTADOS.html`](RESULTADOS.html) contiene el mismo informe en un único archivo
> autocontenido (tablas, diagrama SVG e imágenes incrustadas), listo para abrir sin conexión o imprimir
> a PDF.

---

Sistema de **Generación Aumentada por Recuperación (RAG)** construido sobre el subconjunto trazable de **SQuAD 2.0** definido en el Avance 1, integrando **FAISS + BM25** (recuperación híbrida), **Ollama** (`nomic-embed-text` para embeddings y `gemma2:9b` para generación), **FastAPI**, interfaz web de inspección de fuentes y despliegue reproducible con **Docker Compose**.

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    U[Usuario / Interfaz Web] --> API[FastAPI Backend\nValidación + Guardrails]
    API --> RET[Recuperador Híbrido\nFAISS coseno + BM25]
    RET --> IDX[(Índice FAISS + Metadatos\ndata/index/)]
    RET --> EMB[Ollama /api/embed\nnomic-embed-text]
    API --> GEN[Ollama /api/chat\ngemma2:9b]
    API --> LOG[Traza LLMOps\nID, hash corpus, latencia, tokens]
```

### Separación de modelos
- **Modelo de embeddings:** `nomic-embed-text` (768 dimensiones, ~274 MB).
- **Modelo de generación:** `gemma2:9b` (Q4_0, 5.4 GB), seleccionado en el Avance 1 con parámetros controlados (`temperature=0.0`, `top_p=1.0`, `top_k=40`, `num_ctx=2048`, `num_predict=256`, `seed=42`).

---

## Estructura del Repositorio

```text
rag_system/
├── Dockerfile                 # Imagen Python 3.11-slim + FastAPI + FAISS
├── docker-compose.yml         # Orquestación de Ollama + RAG API con volúmenes persistentes
├── docker-compose.gpu.yml     # Override opcional: reserva de GPU NVIDIA para Ollama
├── .env.example               # Variables de entorno documentadas
├── requirements.txt           # Dependencias Python fijadas
├── INFORME_FINAL_RAG.md       # Informe técnico completo de la Entrega Final
├── src/
│   ├── config.py              # Configuración centralizada por variables de entorno
│   ├── data_prep.py           # Preparación reproducible del corpus SQuAD 2.0 (seed=42)
│   ├── chunking.py            # Fragmentación por palabras con solapamiento y offsets
│   ├── ollama_client.py       # Cliente HTTP para /api/tags, /api/embed y /api/chat
│   ├── indexing.py            # Construcción/persistencia de índice FAISS + hash SHA-256
│   ├── retriever.py           # Recuperación densa (FAISS) e híbrida (FAISS + BM25)
│   ├── rag_pipeline.py        # Pipeline RAG defensivo, citas verificables y traza LLMOps
│   └── api.py                 # Endpoints FastAPI (/health, /query, /reindex, /documents, /)
├── static/
│   └── index.html             # Interfaz web con escape seguro e inspección de fuentes
├── scripts/
│   ├── metrics.py             # Recall@k, Precision@k, EM, F1, grounding y abstención
│   ├── prepare_and_index.py   # CLI de preparación del corpus e indexación FAISS
│   ├── evaluate_dev.py        # Comparación Config A vs Config B en dev_questions.json
│   ├── evaluate_test.py       # Evaluación final Baseline vs RAG en test_questions.json
│   └── run_security_qa.py     # Pruebas end-to-end de calidad y seguridad contra la API
├── tests/
│   └── test_system.py         # Suite pytest (6 escenarios de calidad, fallas y seguridad)
├── ejecutado en 4080/         # Copias documentadas de la ejecución verificada con GPU
└── data/
    ├── raw/                   # Fuente original (dev-v2.0.json) y documentos crudos extraídos
    ├── processed/             # Corpus limpio (corpus.json, docs/*.txt, manifest.json)
    ├── chunks/                # Fragmentos trazables (chunks.json)
    ├── index/                 # Índice FAISS (faiss.index, vectors.npy, index_metadata.json)
    ├── eval/                  # Particiones separadas: dev_questions.json y test_questions.json
    └── results/               # Resultados JSON/CSV, reporte QA y gráficos PNG
```

---

## Requisitos Previos
- **Docker** y **Docker Compose** (probado en Docker `29.10.1`).
- **Espacio en disco:** ~8–10 GB libres (imágenes Docker + `gemma2:9b` 5.4 GB + `nomic-embed-text` 274 MB).
- **Memoria RAM:** mínimo ~6.5–8 GB asignados a Docker/WSL2 (recomendado 16 GB en host).
- Archivo `dev-v2.0.json` de SQuAD 2.0 en `data/raw/dev-v2.0.json` (origen: `https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json`, licencia CC BY-SA 4.0).
- **Opcional (ruta GPU):** GPU NVIDIA con driver reciente y runtime `nvidia` disponible en Docker (en Windows basta Docker Desktop con backend WSL2).

### Dependencias Python (instaladas en la imagen)

| Paquete | Versión verificada |
|---|---|
| Python | 3.11.18 |
| fastapi | 0.168.0 |
| uvicorn | 0.56.0 |
| pydantic | 2.14.4 |
| httpx | 0.29.0 |
| numpy | 2.4.6 |
| faiss-cpu | 1.16.1 |
| matplotlib | 3.11.2 |
| pytest | 9.2.0 |

Están declaradas en `requirements.txt` como rangos mínimos (`>=`), de modo que la instalación es
reproducible sin fijar parches específicos del sistema operativo.

---

## Instalación, Carga de Modelos y Ejecución (Docker)

### 1. Construir y levantar los contenedores
```bash
docker compose up -d --build
```

| Servicio | Contenedor | Puerto | Volumen / Persistencia |
|---|---|---:|---|
| `ollama` | `rag_ollama` | `11434:11434` | Volumen nombrado `ollama_models:/root/.ollama` |
| `rag-api` | `rag_api` | `8000:8000` | Bind mount `./data:/app/data` (corpus, índice y resultados) |

Variables clave de memoria en `ollama`:
- `OLLAMA_MAX_LOADED_MODELS=1` (evita cargar simultáneamente embeddings y LLM en entornos con RAM acotada).
- `OLLAMA_NUM_PARALLEL=1` y `OLLAMA_FLASH_ATTENTION=1`.

### 2. Descargar los modelos en Ollama (solo la primera vez)
```bash
docker exec rag_ollama ollama pull nomic-embed-text
docker exec rag_ollama ollama pull gemma2:9b
```

### 3. Preparar el corpus y construir el índice FAISS
```bash
docker exec rag_api python scripts/prepare_and_index.py
docker restart rag_api
```

### 4. Usar el sistema
- **Interfaz Web (inspección de fuentes):** `http://localhost:8000/`
- **Documentación interactiva (Swagger/OpenAPI):** `http://localhost:8000/docs`
- **Estado del servicio:** `GET http://localhost:8000/health`
- **Consulta vía `curl`:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What year did BSkyB acquire Sky Italia?", "mode": "hybrid", "top_k": 3}'
```

---

## Despliegue Docker en detalle

### Servicios, puertos, volúmenes y persistencia

| Servicio | Contenedor | Imagen | Puerto | Volumen | Persistencia |
|---|---|---|---|---|---|
| `ollama` | `rag_ollama` | `ollama/ollama:latest` (8.56 GB) | `11434:11434` | `ollama_models:/root/.ollama` | Los modelos descargados sobreviven a `docker compose down` |
| `rag-api` | `rag_api` | build local `rag_system-rag-api` (638 MB) | `8000:8000` | `./data:/app/data` | Corpus, índice FAISS, chunks y resultados quedan en el host |

- `restart: unless-stopped` en ambos servicios.
- `rag-api` depende de `ollama` con `condition: service_healthy` (healthcheck con `ollama list`).
- `ollama` usa `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_NUM_PARALLEL=1` y `OLLAMA_FLASH_ATTENTION=1`
  para controlar el uso de memoria.

### Variables de entorno

| Grupo | Variables |
|---|---|
| Aplicación | `APP_VERSION=1.0.0`, `PROMPT_VERSION=v1.0-defensive` |
| Conexión Ollama | `OLLAMA_BASE_URL=http://ollama:11434`, `OLLAMA_TIMEOUT_S=240` |
| Modelos | `LLM_MODEL=gemma2:9b`, `EMBED_MODEL=nomic-embed-text` |
| Generación | `LLM_TEMPERATURE=0.0`, `LLM_TOP_P=1.0`, `LLM_TOP_K=40`, `LLM_NUM_CTX=2048`, `LLM_NUM_PREDICT=256`, `LLM_SEED=42` |
| Recuperación | `RETRIEVER_MODE=hybrid`, `TOP_K=3`, `MIN_SCORE_THRESHOLD=0.25`, `HYBRID_ALPHA=0.65` |
| Fragmentación | `CHUNK_SIZE_WORDS=60`, `CHUNK_OVERLAP_WORDS=15` |
| Rutas | `DATA_DIR=/app/data`, `RAW_SQUAD_PATH=/app/data/raw/dev-v2.0.json`, `INDEX_DIR=/app/data/index` |

Todas están documentadas también en `.env.example`. El compose fija las críticas explícitamente, por
lo que no es necesario crear un `.env` para ejecutar el sistema.

### Carga de modelos y persistencia

```bash
# Solo la primera vez; quedan en el volumen ollama_models
docker exec rag_ollama ollama pull nomic-embed-text   # 274 MB
docker exec rag_ollama ollama pull gemma2:9b          # 5.4 GB

# Verificar modelos instalados
docker exec rag_ollama ollama list
```

### Comandos de operación

```bash
docker compose up -d --build     # construir y levantar
docker compose ps                # estado de servicios
docker compose logs -f rag_api   # logs de la API
docker compose down              # detener (conserva volúmenes y ./data)
docker compose up -d --build --force-recreate   # recrear tras cambiar variables
```

### Verificación mínima

```bash
curl http://localhost:8000/health      # status ok + modelos + metadatos del índice
curl http://localhost:8000/           # interfaz web
curl http://localhost:8000/docs       # Swagger
```

---

## Ejecución con GPU NVIDIA (RTX 4080 Laptop)

El despliegue estándar funciona en CPU, pero `gemma2:9b` es un modelo de 9B parámetros y en CPU
cada consulta RAG cuesta ~19–22 s (ver *Limitaciones Conocidas*). Si el equipo tiene GPU NVIDIA, la
inferencia puede ejecutarse íntegramente en VRAM sin tocar el `docker-compose.yml` original.

### Requisitos
- GPU NVIDIA con al menos ~8 GB de VRAM libre (`gemma2:9b` Q4_0 ≈ 5.5 GB + caché KV para `num_ctx=2048`).
- Windows: **Docker Desktop con backend WSL2** y driver NVIDIA del sistema. No hace falta instalar
  CUDA ni el *NVIDIA Container Toolkit*: Docker Desktop ya integra el runtime `nvidia`.
- Linux: `nvidia-container-toolkit` instalado en el host.

### Cómo habilitarla
El override **no modifica** el archivo del entregable; se aplica junto a él:

```bash
# Construir y levantar con GPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build

# A partir de aquí, todos los comandos de operación usan el mismo par de archivos
docker compose -f docker-compose.yml -f docker-compose.gpu.yml ps
docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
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

**Por qué `OLLAMA_MAX_LOADED_MODELS: "2"`:** con el valor `1` del compose base, el flujo de una
consulta (embeddings → generación) obliga a Ollama a expulsar y **recargar los 5.5 GB de `gemma2`
en cada petición**. Medido en este equipo: 7.79 s por consulta con `1` frente a 1.5 s con `2`.
En CPU ese ajuste no conviene (RAM acotada), por eso se aplica solo en el override de GPU.

### Verificar que realmente usa la GPU
```bash
# 1) Logs de arranque: debe indicar library=CUDA
docker logs rag_ollama | grep -i "inference compute"

# 2) Tras una consulta: size_vram debe ser > 0
curl http://localhost:11434/api/ps
```

Salida esperada (medida en este equipo):

```text
# docker logs rag_ollama
inference compute id=0 library=CUDA compute=8.9 name=CUDA0
description="NVIDIA GeForce RTX 4080 Laptop GPU" driver=13.4
pci_id=0000:01:00.0 type=discrete total="12.0 GiB" available="10.8 GiB"

# curl http://localhost:11434/api/ps
gemma2:9b           size=5.51GB  size_vram=5.51GB
nomic-embed-text    size=0.31GB  size_vram=0.31GB
```

### Rendimiento medido (RTX 4080 Laptop, 12 GiB)

| Escenario | CPU (documentado) | GPU (medido) |
|---|---|---|
| Primera consulta tras arrancar (carga de pesos en VRAM) | 20–40 s | 40–70 s |
| Consulta RAG en estado estable (`top_k=3`) | ~19–22 s | **0.4–1.5 s** |
| Media por consulta en `evaluate_dev.py` (config B) | — | 0.45 s |
| Media por consulta en `evaluate_test.py` (RAG) | — | 0.40 s |
| Cadena completa (index + dev + test + QA) | decenas de minutos | **~1 minuto** |

> La primera consulta es más lenta porque sube los pesos a VRAM; después ambos modelos quedan
> residentes y cada consulta baja a menos de 2 segundos.

### Resultados obtenidos con esta configuración
Ejecución completa sobre la partición reservada (20 preguntas) y la suite de seguridad:

| Sistema | EM | F1 | Falsa abst. | Abst. correcta | DocR@3 | ChunkR@3 | Grounding |
|---|---|---|---|---|---|---|---|
| Baseline `gemma2:9b` sin documentos | 37.50% | 43.45% | 25.00% | 50.00% | — | — | — |
| **RAG hybrid (`top_k=3`)** | **87.50%** | **96.39%** | **0.00%** | 50.00% | 100.00% | 95.31% | **99.52%** |

- `pytest -v`: **6/6 PASSED**.
- `evaluate_dev.py`: gana `config_B_hybrid_c60` (EM 87.50%, F1 91.55%, abstención 75%).
- `run_security_qa.py`: **5/5 PASS** (incluye bloqueo de *prompt injection* y restauración del corpus).
- Reindexación reproducible: el índice regenerado conserva `corpus_sha256 = c098d8be5365…`,
  12 documentos y 34 chunks, idéntico al índice distribuido.

---

## Reproducibilidad de Pruebas y Evaluaciones

```bash
# 1. Suite automatizada pytest (6 escenarios de calidad, errores y seguridad)
docker exec rag_api pytest -v

# 2. Comparación de 2 configuraciones de recuperación en dev (20 preguntas)
docker exec rag_api python scripts/evaluate_dev.py

# 3. Evaluación final en test (20 preguntas reservadas: Baseline vs RAG + gráficos)
docker exec rag_api python scripts/evaluate_test.py --mode hybrid --top-k 3

# 4. Pruebas end-to-end en vivo contra la API FastAPI
docker exec rag_api python scripts/run_security_qa.py http://localhost:8000
```

Con GPU, todas las rutas se ejecutan con el prefijo de compose indicado arriba (`-f docker-compose.yml -f docker-compose.gpu.yml`).

---

## Limitaciones Conocidas
1. **Latencia en CPU:** En equipos sin GPU NVIDIA dedicada (ejecución en CPU sobre WSL2), la inferencia de `gemma2:9b` promedia ~19–22 s por consulta RAG debido a la evaluación del prompt con 3 fragmentos. Con GPU (RTX 4080 Laptop) se midió 0.4–1.5 s por consulta en estado estable.
2. **Memoria en WSL2:** Con 6.6 GiB asignados a Docker, es imprescindible mantener `OLLAMA_MAX_LOADED_MODELS=1` para evitar cierres por memoria al alternar entre `nomic-embed-text` y `gemma2:9b`. En la variante GPU (≥10 GiB de VRAM) se usa `2` para evitar recargas de pesos.
3. **Idioma del corpus:** El corpus SQuAD 2.0 está en inglés sin traducción; consultas en español pueden reducir el puntaje léxico BM25.
4. **Abstención en premisas sutiles:** Aunque el prompt defensivo elevó la abstención en `dev` al 75%, en `test` la abstención correcta fue de 50% (2/4), evidenciando que preguntas adversariales con contradicción fina siguen siendo un desafío para modelos 9B cuantizados.
5. **Portabilidad del override GPU:** `docker-compose.gpu.yml` falla en equipos sin GPU NVIDIA. Por eso se mantiene separado y el despliegue por defecto (`docker compose up -d`) sigue siendo 100% CPU y universal.
