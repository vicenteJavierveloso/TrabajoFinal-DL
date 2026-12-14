# Proyecto RA II: Experimentación con LLMs y Desarrollo de un Sistema RAG

**Institución:** Universidad de Los Lagos  
**Asignatura:** Electivo Profesional — Deep Learning  
**Docente:** Joel Torres Carrasco  
**Integrantes:**
- Antoine Briones
- Ignacio Soto
- Vicente Veloso
- Felipe Vera

---

## 1. Descripción General

Este proyecto aborda el problema de las alucinaciones y la falta de respaldo documental en modelos de lenguaje de gran tamaño (*Large Language Models*, LLMs) mediante el diseño, evaluación y despliegue de un sistema de **Generación Aumentada por Recuperación (RAG)** ejecutado localmente sobre **Ollama**, con recuperación híbrida (**FAISS + BM25**), API REST en **FastAPI**, interfaz web de inspección de fuentes y empaquetado reproducible en **Docker Compose**.

El desarrollo comprende dos etapas:

1. **Avance — Experimentación y Selección de LLMs:** construcción trazable del corpus de evaluación (**SQuAD 2.0**), protocolo controlado y comparación experimental de **4 modelos** de familias y organizaciones distintas (`160` corridas en desarrollo). Documentado en `experimento_avance.ipynb`.
2. **Entrega Final — Sistema RAG Funcional:** integración del modelo ganador (**`gemma2:9b`**) con recuperación híbrida (**FAISS + BM25**) y *embeddings* dedicados (**`nomic-embed-text`**), guardrails defensivos contra *prompt injection*, traza LLMOps, evaluación en desarrollo (`Recall@k`, `Precision@k`), comparación en testeo reservado (sin documentos vs. RAG), suite automatizada `pytest` y despliegue con Docker. Documentado en `INFORME_FINAL_RAG.md` e `INSTRUCCIONES_REPLICACION.md`.

---

## 2. Resumen de Resultados

### 2.1 Avance: Selección del LLM (`dev_questions.json`, 160 corridas)

| Modelo | Organización | Parámetros | EM (%) | F1 (%) | Grounding (%) | Abst. F1 (%) | Falsas Abst. | Latencia prom. (s) | Puntaje Ponderado (/5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemma2:9b`** | Google | 9.2B | **81.2** | **91.8** | **100.0** | **66.7** | **0/32** | 7.90 | **4.14** |
| `llama3.2:3b` | Meta | 3.2B | 62.5 | 77.5 | 92.4 | 33.3 | 2/32 | **2.03** | 4.07 |
| `qwen2.5:7b` | Alibaba Cloud | 7.6B | 31.2 | 61.6 | 92.1 | 57.1 | 2/32 | 5.64 | 3.76 |
| `deepseek-r1:7b` | DeepSeek | 7.6B | 6.2 | 35.3 | 78.6 | 57.1 | 2/32 | 59.44 | 2.91 |

### 2.2 Entrega Final: Configuraciones de Recuperación (`dev_questions.json`)

| Configuración | Modo | Chunks (palabras/overlap) | Doc Recall@3 | Doc Precision@3 | EM (%) | F1 (%) | Grounding (%) | Falsas Abst. (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Config A | Densa (`FAISS`) | 100 / 20 | 100.0% | 46.9% | 75.0 | 79.0 | 100.0 | 12.5 |
| **Config B (Seleccionada)** | **Híbrida (`FAISS + BM25`, α=0.65)** | **60 / 15** | **100.0%** | **65.6%** | **81.3** | **89.5** | **100.0** | **0.0** |

### 2.3 Evaluación Final en Preguntas Reservadas (`test_questions.json`, 20 preguntas)

| Sistema | EM (%) | F1 (%) | Falsas Abst. (%) | Abstención Correcta (%) | Grounding (%) | Doc Recall@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma2:9b` sin documentos (Baseline) | 37.5 | 43.5 | 25.0 | 50.0 | — | — |
| **`gemma2:9b` + RAG Híbrido (Config B)** | **87.5** (+50.0) | **96.4** (+52.9) | **0.0** | **50.0** | **99.5** | **100.0%** |

---

## 3. Arquitectura del Sistema RAG

```mermaid
flowchart LR
    U["Usuario / Interfaz Web (static/index.html)"] --> API["FastAPI Backend (src/api.py)\nValidación + Guardrails"]
    API --> RET["Recuperador Híbrido (src/retriever.py)\nFAISS coseno + BM25"]
    RET --> IDX[("Índice FAISS + Metadatos\ndata/index/")]
    RET --> EMB["Ollama /api/embed\nnomic-embed-text"]
    API --> GEN["Ollama /api/chat\ngemma2:9b"]
    API --> LOG["Traza LLMOps\nUUID, hash corpus, latencia, tokens"]
```

### Diferenciación de modelos
- **Modelo de *embeddings*:** `nomic-embed-text` (768 dimensiones, ~274 MB en Ollama).
- **Modelo de generación:** `gemma2:9b` (9.2B parámetros, cuantización `Q4_0`, 5.4 GB en Ollama), manteniendo los parámetros fijados en el Avance (`temperature=0.0`, `top_p=1.0`, `top_k=40`, `num_ctx=2048`, `num_predict=256`, `seed=42`).

---

## 4. Estructura del Repositorio

```text
TrabajoFinal-DL/
├── Dockerfile                    # Imagen Python 3.11-slim + FastAPI + FAISS
├── docker-compose.yml            # Orquestación de rag_ollama y rag_api
├── .env.example                  # Variables de entorno documentadas
├── requirements.txt              # Dependencias Python
├── experimento_avance.ipynb      # Notebook reproducible del Avance (4 LLMs)
├── INFORME_FINAL_RAG.md          # Informe técnico completo de la Entrega Final
├── INSTRUCCIONES_REPLICACION.md  # Guía paso a paso de replicación
├── src/
│   ├── config.py                 # Configuración centralizada por variables de entorno
│   ├── data_prep.py              # Preparación reproducible del corpus SQuAD 2.0 (seed=42)
│   ├── chunking.py               # Fragmentación por palabras con solapamiento y offsets
│   ├── ollama_client.py          # Cliente HTTP para /api/tags, /api/embed y /api/chat
│   ├── indexing.py               # Construcción/persistencia de índice FAISS + SHA-256
│   ├── retriever.py              # Recuperación densa (FAISS) e híbrida (FAISS + BM25)
│   ├── rag_pipeline.py           # Pipeline RAG defensivo, citas verificables y traza LLMOps
│   └── api.py                    # Endpoints FastAPI (/health, /query, /reindex, /documents, /)
├── static/
│   └── index.html                # Interfaz web de consultas e inspección de fuentes
├── scripts/
│   ├── prepare_and_index.py      # CLI de preparación del corpus e indexación FAISS
│   ├── metrics.py                # Recall@k, Precision@k, EM, F1, grounding y abstención
│   ├── evaluate_dev.py           # Comparación Config A vs Config B en dev_questions.json
│   ├── evaluate_test.py          # Evaluación final Baseline vs RAG en test_questions.json
│   └── run_security_qa.py        # Pruebas end-to-end de calidad y seguridad contra la API
├── tests/
│   └── test_system.py            # Suite pytest (6 escenarios de calidad, fallas y seguridad)
└── data/
    ├── raw/                      # Fuente original (dev-v2.0.json) y documentos crudos extraídos
    ├── processed/                # Corpus limpio (corpus.json, docs/*.txt, manifest.json)
    ├── chunks/                   # Fragmentos trazables (chunks.json)
    ├── index/                    # Índice FAISS (faiss.index, vectors.npy, index_metadata.json)
    ├── eval/                     # Particiones disjuntas: dev_questions.json y test_questions.json
    └── results/                  # Resultados JSON/CSV, reporte QA y gráficos PNG
```

---

## 5. Ejecución con Docker Compose (Recomendado)

### 5.1 Construir y levantar los contenedores
```bash
docker compose up -d --build
```

| Servicio | Contenedor | Puerto | Volumen / Persistencia |
| :--- | :--- | :---: | :--- |
| `ollama` | `rag_ollama` | `11434:11434` | Volumen nombrado `ollama_models:/root/.ollama` |
| `rag-api` | `rag_api` | `8000:8000` | Bind mount `./data:/app/data:z` (compatible con SELinux) |

### 5.2 Descargar los modelos en Ollama (primera vez)
```bash
docker exec rag_ollama ollama pull nomic-embed-text
docker exec rag_ollama ollama pull gemma2:9b
```

### 5.3 Preparar corpus e indexar (si se desea regenerar desde cero)
```bash
docker exec rag_api python scripts/prepare_and_index.py
docker restart rag_api
```

### 5.4 Acceso al sistema
- **Interfaz web de inspección de fuentes:** `http://localhost:8000/`
- **Documentación interactiva (Swagger):** `http://localhost:8000/docs`
- **Estado del sistema:** `GET http://localhost:8000/health`
- **Consulta vía `curl`:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What year did BSkyB acquire Sky Italia?", "mode": "hybrid", "top_k": 3}'
```

---

## 6. Ejecución Local (Entorno Python)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Preparar corpus e índice FAISS (requiere Ollama activo en localhost:11434)
python3 scripts/prepare_and_index.py

# Levantar API FastAPI e interfaz web
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

---

## 7. Pruebas Automatizadas y Evaluaciones Experimentales

```bash
# 1. Suite automatizada pytest (6 escenarios: válidos, vacío, sin evidencia, update, fallas, prompt injection)
python3 -m pytest tests/ -v

# 2. Comparación de 2 configuraciones de recuperación en desarrollo (Recall@k y Precision@k)
python3 scripts/evaluate_dev.py

# 3. Evaluación final en las 20 preguntas reservadas: gemma2:9b sin documentos vs. RAG
python3 scripts/evaluate_test.py

# 4. Pruebas end-to-end de calidad y seguridad contra la API levantada
python3 scripts/run_security_qa.py
```

---

## 8. Video Demostrativo

- **Enlace al video (2 a 4 minutos):** *(agregar enlace aquí antes de la entrega final)*

---

## 9. Limitaciones Conocidas

1. **Posible exposición en preentrenamiento:** al provenir el corpus de SQuAD 2.0 (Wikipedia en inglés, licencia `CC BY-SA 4.0`), `gemma2:9b` puede conocer parte de las entidades previamente; esto se contrasta explícitamente en la evaluación final (`EM` sube de `37.5%` sin documentos a `87.5%` con RAG).
2. **Latencia en hardware local:** en equipos con VRAM limitada o inferencia en CPU, `gemma2:9b` (~5.4 GB) requiere descarga en RAM del sistema, incrementando el tiempo de respuesta frente a modelos más pequeños.
3. **Abstención en trampas adversariales finas:** preguntas con contradicciones sutiles de orden numérico o negación parcial pueden requerir ajuste fino del umbral `MIN_SCORE_THRESHOLD` y del prompt defensivo.
