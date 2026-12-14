# Proyecto RA II: Experimentación con LLMs y Desarrollo de un Sistema RAG

**Institución:** Universidad de Los Lagos  
**Asignatura:** Electivo Profesional — Deep Learning  
**Docente:** Joel Torres Carrasco  
**Integrantes:**
- Integrante 1 *(completar)*
- Integrante 2 *(completar)*
- Integrante 3 *(completar)*
- Integrante 4 *(completar)*

---

## 1. Descripción General

Este proyecto aborda el problema de las alucinaciones y la falta de respaldo documental en modelos de lenguaje de gran tamaño (*Large Language Models*, LLMs) mediante el diseño, evaluación y despliegue de un sistema de **Generación Aumentada por Recuperación (RAG)** ejecutado localmente sobre **Ollama**, expuesto mediante **FastAPI** y empaquetado con **Docker**.

El desarrollo comprende dos etapas:

1. **Avance — Experimentación y Selección de LLMs:** construcción trazable del corpus de evaluación (**SQuAD 2.0**), diseño de un protocolo controlado y comparación experimental de **4 modelos** de familias y organizaciones distintas (`160` corridas en desarrollo). Documentado en `experimento_avance.ipynb`.
2. **Entrega Final — Sistema RAG Funcional:** integración del modelo ganador (**`gemma2:9b`**) con un pipeline completo de lectura, limpieza, fragmentación, generación de *embeddings* (**`nomic-embed-text`**), indexación vectorial persistente, recuperación, verificación de fuentes, API REST, interfaz web, pruebas de seguridad (*prompt injection*) y despliegue en Docker.

---

## 2. Resumen de Resultados del Avance (Selección del LLM)

Se evaluaron 4 modelos en Ollama bajo condiciones controladas (`temperature=0.0`, `top_p=1.0`, `top_k=40`, `num_ctx=2048`, `seed=42`) sobre `20` preguntas de desarrollo (`16` respondibles y `4` sin respuesta) × `2` repeticiones = `160` ejecuciones:

| Modelo | Organización | Parámetros | EM (%) | F1 (%) | Grounding (%) | Abst. F1 (%) | Falsas Abst. | Latencia prom. (s) | Puntaje Ponderado (/5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemma2:9b`** | Google | 9.2B | **81.2** | **91.8** | **100.0** | **66.7** | **0/32** | 7.90 | **4.14** |
| `llama3.2:3b` | Meta | 3.2B | 62.5 | 77.5 | 92.4 | 33.3 | 2/32 | **2.03** | 4.07 |
| `qwen2.5:7b` | Alibaba Cloud | 7.6B | 31.2 | 61.6 | 92.1 | 57.1 | 2/32 | 5.64 | 3.76 |
| `deepseek-r1:7b` | DeepSeek | 7.6B | 6.2 | 35.3 | 78.6 | 57.1 | 2/32 | 59.44 | 2.91 |

**Modelo seleccionado para el sistema RAG:** **`gemma2:9b`**, por liderar en exactitud (`EM` y `F1`), fidelidad léxica al contexto (`100%`), consistencia entre repeticiones (`100%`) y ausencia de falsas abstenciones (`0/32`).

---

## 3. Arquitectura del Sistema RAG

```mermaid
flowchart LR
    RAW["dev-v2.0.json (SQuAD 2.0)"] --> PREP["Limpieza y Trazabilidad (prepare_corpus.py)"]
    PREP --> CHUNK["Fragmentación + SHA-256 (chunking.py)"]
    CHUNK --> EMB["Embeddings: nomic-embed-text (Ollama)"]
    EMB --> IDX["Índice Persistente: vectors.npy + metadata.json"]

    USER["Usuario / Interfaz Web"] --> API["FastAPI (/query, /health, /reindex)"]
    API --> RET["Recuperador Coseno (retriever.py)"]
    IDX --> RET
    RET --> GEN["Generador: gemma2:9b (Ollama)"]
    GEN --> API
    API --> USER
```

### Diferenciación de modelos
- **Modelo de *embeddings*:** `nomic-embed-text` (768 dimensiones, ~274 MB en Ollama). Encargado únicamente de proyectar fragmentos y consultas al espacio vectorial normalizado L2.
- **Modelo de generación:** `gemma2:9b` (9.2B parámetros, cuantización `Q4_0` en Ollama). Encargado únicamente de sintetizar respuestas estrictamente respaldadas por los fragmentos recuperados o abstenerse (`INSUFFICIENT_EVIDENCE`).

---

## 4. Organización y Trazabilidad Documental

```text
TrabajoFinal-DL/
├── data/
│   ├── corpus/               # corpus.json (metadatos + SHA-256) y docs/*.txt (12 documentos limpios)
│   ├── eval/                 # dev_questions.json (20) y test_questions.json (20), disjuntos del corpus
│   ├── chunks/               # chunks.json (fragmentos con chunk_id, ubicación y hash SHA-256)
│   └── index/                # vectors.npy, metadata.json y manifest.json (índice persistente)
├── src/
│   ├── rag/                  # config, prepare_corpus, chunking, embeddings, indexer, retriever, generator, pipeline
│   └── api/                  # schemas.py, main.py y static/index.html
├── scripts/                  # build_index, evaluate_retrieval, evaluate_test, run_qa_security_tests
├── results/rag/              # Evidencias experimentales (JSON, CSV y gráficos)
├── instrucciones/            # Pauta oficial del proyecto
├── dev-v2.0.json             # Dataset fuente SQuAD 2.0 (CC BY-SA 4.0)
├── experimento_avance.ipynb  # Notebook reproducible del Avance
├── informe_rag_final.ipynb   # Notebook/informe reproducible de la Entrega Final
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

### Criterios de corpus, fragmentación y actualización
- **Corpus:** 12 artículos de Wikipedia extraídos de SQuAD 2.0 (`dev-v2.0.json`, accedido el `2026-12-08`, licencia `CC BY-SA 4.0`, idioma inglés sin traducción). Las preguntas y respuestas de referencia se almacenan en `data/eval/` y nunca se indexan.
- **Fragmentación:** ventana deslizante por palabras con solapamiento configurable (por defecto `60` palabras y solapamiento de `15` palabras, ~25%) para preservar continuidad semántica en los bordes sobre documentos de `75` a `164` palabras.
- **Control de duplicados:** verificación por hash `SHA-256` tanto a nivel de documento como de fragmento normalizado.
- **Actualización del índice:** `VectorIndexer.upsert_document()` y el endpoint `POST /reindex` permiten incorporar o modificar documentos actualizando `vectors.npy`, `metadata.json` y `manifest.json` sin duplicar entradas.

---

## 5. Instalación y Ejecución Local

### 5.1 Requisitos previos
- Python 3.11+
- Docker y Docker Compose (para ejecutar Ollama y/o el stack completo)

### 5.2 Entorno Python
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 5.3 Levantar Ollama y descargar los modelos
```bash
docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
docker exec -it ollama ollama pull nomic-embed-text
docker exec -it ollama ollama pull gemma2:9b
```
*(Si dispones de GPU NVIDIA con `nvidia-container-toolkit`, añade `--gpus=all` al comando `docker run`.)*

### 5.4 Preparar corpus e indexar
```bash
python3 -m src.rag.prepare_corpus
python3 -m scripts.build_index
```

### 5.5 Ejecutar una consulta de prueba y levantar la API
```bash
# Consulta end-to-end por consola
python3 -m src.rag.pipeline

# Levantar API FastAPI e interfaz web
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
- **Interfaz web de inspección de fuentes:** `http://localhost:8000/`
- **Documentación interactiva (Swagger):** `http://localhost:8000/docs`
- **Estado del sistema:** `http://localhost:8000/health`

---

## 6. Ejecución con Docker Compose

```bash
docker compose up --build -d
```

Una vez iniciados los contenedores, descarga los modelos en el servicio `ollama` (se persisten en el volumen `ollama_data`):
```bash
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull gemma2:9b
```

| Servicio | Puerto | Volúmenes | Variables principales |
| :--- | :---: | :--- | :--- |
| `ollama` | `11434` | `ollama_data:/root/.ollama` | `OLLAMA_HOST=0.0.0.0` |
| `rag-api` | `8000` | `./data:/app/data`, `./results:/app/results` | `OLLAMA_BASE_URL=http://ollama:11434`, `GENERATION_MODEL=gemma2:9b`, `EMBEDDING_MODEL=nomic-embed-text` |

---

## 7. Evaluación Experimental y Pruebas de Calidad/Seguridad

```bash
# 1. Comparación de 2 configuraciones de recuperación en desarrollo (Recall@k y Precision@k)
python3 -m scripts.evaluate_retrieval

# 2. Evaluación final en las 20 preguntas reservadas: gemma2:9b sin documentos vs. RAG
python3 -m scripts.evaluate_test

# 3. Pruebas de calidad, validación, actualización documental, fallas y prompt injection
python3 -m scripts.run_qa_security_tests
```

---

## 8. Video Demostrativo

- **Enlace al video (2 a 4 minutos):** *(agregar enlace aquí antes de la entrega final)*

---

## 9. Limitaciones Conocidas

1. **Posible exposición en preentrenamiento:** al provenir el corpus de SQuAD 2.0 (Wikipedia en inglés), el LLM puede conocer parte de las entidades previamente; esto se contrasta explícitamente comparando `gemma2:9b` sin documentos frente al sistema RAG sobre las 20 preguntas reservadas.
2. **Latencia en hardware local:** en equipos con VRAM limitada (o ejecución en CPU), `gemma2:9b` (~5.4 GB) requiere descarga parcial o total en RAM del sistema, incrementando el tiempo de respuesta frente a modelos más pequeños.
3. **Abstención en trampas sutiles:** preguntas adversariales basadas en orden numérico o negaciones muy finas siguen siendo desafiantes y dependen de la calidad del prompt y del umbral de similitud configurado.