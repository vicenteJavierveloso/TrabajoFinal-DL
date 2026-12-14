# Evidencias y resultados — Entrega Final: Sistema RAG Funcional

- **Proyecto:** Sistema RAG sobre SQuAD 2.0 · Electivo Deep Learning · Universidad de Los Lagos
- **Ejecución documentada:** NVIDIA GeForce RTX 4080 Laptop · Windows 11 + Docker Desktop (WSL2)
- **Partición evaluada:** 20 preguntas reservadas (16 respondibles + 4 sin respuesta) · 12 documentos · 34 fragmentos

Este documento detalla **qué se pide en la consigna de la Entrega Final** y **qué evidencia y resultados**
respaldan cada criterio, todos medidos en este equipo. Los archivos crudos están en
[`resultados/`](resultados/) y los originales del proyecto en `data/results/`.

---

## 0. Resumen de cumplimiento

| Criterio de la consigna | Puntos | Evidencia | Estado |
|---|---:|---|---|
| 1. Arquitectura e implementación RAG | 10 | §1 · diagrama, pipeline de 7 pasos, consulta completa con referencias | Cumplido |
| 2. Organización y trazabilidad documental | 10 | §2 · 12 docs, 34 chunks, metadatos, control de duplicados, actualización de índice | Cumplido |
| 3. Recuperación y verificación de fuentes | 30 | §3 · 2 configuraciones en dev, Recall@k/Precision@k, test baseline vs RAG | Cumplido |
| 4. API y acceso al sistema | 10 | §4 · `/health`, `/query`, `/reindex`, `/documents`, validación y errores | Cumplido |
| 5. Aseguramiento, Docker y reproducibilidad | 20 | §5 · 6 pruebas pytest, 5 casos QA, Dockerfile/Compose, dependencias | Cumplido |
| 6. Presentación final | 20 | Fuera del repositorio (video y exposición) | Guion en §5.3 |

### Entorno de ejecución verificado

| Componente | Valor |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 Laptop · 12 GiB VRAM · driver 617.14 · CUDA compute 8.9 |
| Motor | Docker Desktop 4.102.0 · Engine 29.10.1 · Compose v5.8.1 |
| Host | Windows 11 · 32 CPUs · 63.7 GB RAM · WSL2 (`total="12.0 GiB" available="10.8 GiB"`) |
| Python del contenedor | 3.11.18 |
| Modelos | `gemma2:9b` (5.4 GB) + `nomic-embed-text` (274 MB) |
| VRAM en uso | `gemma2:9b` 5.51 GB + `nomic-embed-text` 0.31 GB = 100% GPU |
| Estado `/health` | `ok` |

---

## 1. Arquitectura e implementación RAG (10 pts)

> *“Diagramar componentes, responsabilidades y flujo. Implementar lectura, limpieza, fragmentación,
> embeddings, indexación, recuperación y generación, diferenciando los modelos de embeddings y
> generación. Demostrar una consulta completa con respuesta y referencias.”*

### 1.1 Diagrama de componentes y flujo

```mermaid
flowchart LR
    U[Usuario / Interfaz Web] -->|POST /query| API[FastAPI\nValidación + Guardrails]
    API --> RET[Recuperador híbrido\nFAISS coseno + BM25]
    RET -->|embedding de la consulta| EMB[Ollama /api/embed\nnomic-embed-text]
    RET --> IDX[(data/index/\nfaiss.index + vectors.npy\nchunks_metadata.json)]
    IDX --> RET
    RET -->|top-k fragmentos| API
    API -->|contexto delimitado EVIDENCE| GEN[Ollama /api/chat\ngemma2:9b]
    GEN -->|respuesta| API
    API --> LOG[Traza LLMOps\nrequest_id, corpus_sha256,\nlatencia, tokens]
    API -->|answer + sources + references| U
```

### 1.2 Componentes y responsabilidades

| Etapa | Archivo | Responsabilidad |
|---|---|---|
| Lectura y limpieza | `src/data_prep.py` | Extrae contextos de `dev-v2.0.json`, normaliza texto, deduplica por hash, asigna IDs |
| Fragmentación | `src/chunking.py` | Divide por palabras con solapamiento y guarda offsets `word_start/end`, `char_start/end` |
| Embeddings | `src/ollama_client.py` | Llama a `POST /api/embed` de Ollama con `nomic-embed-text` |
| Indexación | `src/indexing.py` | Normaliza L2, construye `IndexFlatIP` y persiste índice + metadatos + hash del corpus |
| Recuperación | `src/retriever.py` | Búsqueda densa (FAISS) y fusión híbrida `alpha·denso + (1-alpha)·BM25` |
| Generación y guardrails | `src/rag_pipeline.py` | Valida entrada, detecta *prompt injection*, construye contexto, llama a `gemma2:9b`, produce citas |
| API / UI | `src/api.py`, `static/index.html` | Endpoints REST, validación Pydantic, manejo de errores, inspección de fuentes |

### 1.3 Flujo de una consulta (7 pasos)

1. **Validación** — `validate_question()`: rechaza vacío/blanco y >1000 caracteres (HTTP 422).
2. **Detección de inyección** — `detect_prompt_injection()` sobre la pregunta; si coincide, se responde `INSUFFICIENT_EVIDENCE` con `status: blocked_prompt_injection`.
3. **Embedding de la consulta** — `nomic-embed-text` vía `/api/embed` (768 dims).
4. **Recuperación híbrida** — FAISS coseno + BM25, normalización y fusión con `alpha=0.65`; umbral mínimo `0.25`.
5. **Construcción defensiva del contexto** — cada fragmento se delimita como dato: `[chunk_id | doc=… | title=…]`.
6. **Generación** — `gemma2:9b` con `temperature=0.0`, `top_p=1.0`, `top_k=40`, `num_ctx=2048`, `num_predict=256`, `seed=42`.
7. **Citas verificables y traza** — `sources`, `references` (con `char_range`) y `trace` (IDs, hash del corpus, latencias, tokens).

### 1.4 Separación de modelos (requisito explícito)

| Rol | Modelo | Parámetros | Uso en el sistema |
|---|---|---|---|
| **Embeddings** | `nomic-embed-text` | 768 dims · ~274 MB | Embeddings de fragmentos (indexación) y de la consulta (recuperación) |
| **Generación** | `gemma2:9b` | 9B · Q4_0 · 5.4 GB | Redacción de la respuesta a partir del contexto recuperado |

### 1.5 Demostración de consulta completa

**Petición**
```json
{"question": "How many academic research divisions does the University of Chicago have?",
 "mode": "hybrid", "top_k": 3}
```

**Respuesta (extracto real)**
```json
{
  "request_id": "2ea079cb-74ce-41e9-978b-268172b52465",
  "answer": "four",
  "abstained": false,
  "sources": [
    {"rank": 1, "score": 0.8578, "dense_score": 0.7812, "lexical_score": 1.0,
     "chunk_id": "squad2_dev_University_of_Chicago_p0__c00",
     "doc_id": "squad2_dev_University_of_Chicago_p0",
     "article_title": "University_of_Chicago", "section": "paragraph_0",
     "char_start": 0, "char_end": 420, "access_date": "2026-12-08"}
  ],
  "references": [
    {"chunk_id": "squad2_dev_University_of_Chicago_p0__c00",
     "doc_id": "squad2_dev_University_of_Chicago_p0",
     "source_url": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
     "char_range": "0-420", "score": 0.8578}
  ],
  "trace": {
    "llm_model": "gemma2:9b", "embed_model": "nomic-embed-text",
    "retriever_mode": "hybrid",
    "corpus_sha256": "c098d8be5365169cdb2ca060242adefe02c5b81aa796ba525835c20b93ba5bdf",
    "retrieval_duration_s": 1.7949, "llm_load_duration_s": 3.7943,
    "llm_inference_duration_s": 0.4128, "total_duration_s": 6.0166,
    "prompt_eval_count": 552, "eval_count": 4, "done_reason": "stop",
    "status": "answered"
  }
}
```

La respuesta correcta (`four`) aparece en el fragmento `…organized into four academic research
divisions…`, y la referencia permite verificar la evidencia por `char_range` (`0-420`) dentro del
documento original. La interfaz web (`http://localhost:8000/`) muestra estos mismos campos con el
texto de cada fragmento para inspección manual.

---

## 2. Organización y trazabilidad documental (10 pts)

> *“Organizar originales, textos, fragmentos, vectores y metadatos; asignar indexación. Conservar
> título, procedencia, versión o fecha y ubicación de la evidencia. Justificar tamaño, unidad y
> solapamiento de fragmentos; controlar duplicados y documentar la actualización del índice.”*

### 2.1 Organización de artefactos

| Nivel | Ruta | Contenido | Cantidad / tamaño |
|---|---|---|---|
| Original | `data/raw/dev-v2.0.json` | Fuente SQuAD 2.0 sin modificar | 4.17 MB |
| Original filtrado | `data/raw/selected_raw_documents.json` | Contextos seleccionados antes de limpiar | 12 registros |
| Textos limpios | `data/processed/corpus.json` | Corpus con metadatos y hash por documento | 12 docs · 1435 palabras |
| Textos planos | `data/processed/docs/*.txt` | Un archivo por documento (revisión manual) | 12 archivos |
| Manifiesto | `data/processed/manifest.json` | Conteos, particiones y hash del corpus | 1 archivo |
| Fragmentos | `data/chunks/chunks.json` | Chunks con offsets y hash | 34 chunks |
| Vectores | `data/index/vectors.npy` | Matriz `float32` normalizada L2 | 34 × 768 |
| Índice | `data/index/faiss.index` | `IndexFlatIP` (similitud coseno) | 104 KB |
| Metadatos de índice | `data/index/chunks_metadata.json` | Trazabilidad de cada fragmento | 32 KB |
| Metadatos de índice | `data/index/index_metadata.json` | Modelo, dim, chunking, `corpus_sha256` | 1 archivo |
| Evaluación | `data/eval/dev_questions.json`, `test_questions.json` | Particiones separadas (20 + 20) | 4 archivos |

> Principio aplicado: **las respuestas de referencia y las preguntas de evaluación no forman parte del
> índice**; solo se indexan los 12 contextos documentales.

### 2.2 Inventario del corpus (12 documentos)

| # | `doc_id` | Título | Palabras | Caracteres | Chunks | `content_sha256` |
|---|---|---|---:|---:|---:|---|
| 1 | `squad2_dev_Oxygen_p0` | Oxygen | 134 | 819 | 3 | `a5ae1bcb79ec…` |
| 2 | `squad2_dev_Immune_system_p0` | Immune_system | 102 | 699 | 2 | `1d8012f6b416…` |
| 3 | `squad2_dev_Prime_number_p0` | Prime_number | 146 | 769 | 3 | `b1d48329392c…` |
| 4 | `squad2_dev_Force_p0` | Force | 157 | 1008 | 4 | `80e800db4029…` |
| 5 | `squad2_dev_Packet_switching_p0` | Packet_switching | 137 | 949 | 3 | `dfc62fde2393…` |
| 6 | `squad2_dev_Pharmacy_p0` | Pharmacy | 164 | 1027 | 4 | `ae439c6bb406…` |
| 7 | `squad2_dev_Construction_p0` | Construction | 75 | 538 | 2 | `ea82c9d7a805…` |
| 8 | `squad2_dev_Steam_engine_p0` | Steam_engine | 85 | 545 | 2 | `43d98e0a6026…` |
| 9 | `squad2_dev_University_of_Chicago_p0` | University_of_Chicago | 114 | 793 | 3 | `51afc408b3f8…` |
| 10 | `squad2_dev_Harvard_University_p0` | Harvard_University | 162 | 1152 | 4 | `84ed50acb1a1…` |
| 11 | `squad2_dev_Southern_California_p0` | Southern_California | 81 | 580 | 2 | `443784f71b85…` |
| 12 | `squad2_dev_Sky_UK_p0` | Sky_(United_Kingdom) | 78 | 508 | 2 | `bc5f1c2743b9…` |

**Procedencia y licencia (idéntica en los 12):** `source_url = https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json`,
`dataset_version = SQuAD 2.0 (dev-v2.0)`, `access_date = 2026-12-08`, `license = CC BY-SA 4.0`,
`language = en`.

### 2.3 Metadatos y ubicación de la evidencia

| Campo | Nivel | Ejemplo | Función |
|---|---|---|---|
| `doc_id` | Documento | `squad2_dev_University_of_Chicago_p0` | Identificador estable y trazable |
| `article_title` | Documento / chunk | `University_of_Chicago` | Título del artículo de origen |
| `section` | Documento / chunk | `paragraph_0` | Sección del contexto original |
| `source_url` | Documento / chunk | `…/dev-v2.0.json` | Procedencia |
| `dataset_version` | Documento / chunk | `SQuAD 2.0 (dev-v2.0)` | Versión de la fuente |
| `access_date` | Documento / chunk | `2026-12-08` | Fecha de acceso |
| `license`, `language` | Documento | `CC BY-SA 4.0`, `en` | Condiciones de uso e idioma |
| `content_sha256` | Documento | `51afc408b3f8…` | Control de duplicados e integridad |
| `chunk_id` | Fragmento | `…_p0__c00` | Identificador del fragmento citado |
| `word_start`, `word_end` | Fragmento | `0`, `60` | Ubicación en palabras |
| `char_start`, `char_end` | Fragmento | `0`, `420` | **Ubicación exacta de la evidencia** |
| `chunk_sha256` | Fragmento | (64 hex) | Integridad del fragmento |

### 2.4 Justificación del tamaño, unidad y solapamiento

- **Unidad = palabras (no caracteres ni tokens del modelo):** el corpus es inglés limpio; contar
  palabras hace el chunking independiente del tokenizador y reproducible entre modelos.
- **`chunk_size = 60` palabras**: cubre una oración completa con su contexto inmediato (los
  contextos SQuAD miden 75–164 palabras), sin diluir la señal en el ranking.
- **`overlap = 15` palabras (25 %)**: evita que una respuesta quede cortada en el borde de dos
  fragmentos; en este corpus produjo 34 fragmentos con 2–4 por documento.
- **Evidencia empírica de la decisión** (misma partición dev, mismo LLM):

| Fragmentación | Chunks | EM | F1 | ChunkR@3 | ChunkP@3 |
|---|---:|---|---|---|---|
| 100 palabras / overlap 20 (Config A) | 20 | 75.00% | 78.96% | 100.00% | 43.75% |
| **60 palabras / overlap 15 (Config B)** | **34** | **87.50%** | **91.55%** | 96.88% (macro) · 90.91% (micro 20/22) | 41.66% |

La fragmentación más fina recupera el fragmento que contiene la respuesta con mayor precisión
semántica: sube +12.5 puntos de EM a costa de 3.1 puntos de *chunk recall* macro.

### 2.5 Control de duplicados

1. **Documento:** `content_sha256` sobre el texto limpio; el pipeline descarta contextos repetidos
   antes de indexar (el corpus final tiene 12 hashes únicos).
2. **Fragmento:** `chunk_sha256` por fragmento.
3. **Corpus completo:** `corpus_sha256 = c098d8be5365169cdb2ca060242adefe02c5b81aa796ba525835c20b93ba5bdf`
   (SHA-256 de la lista ordenada de hashes de contenido), registrado en `index_metadata.json` y
   devuelto en cada respuesta (`trace.corpus_sha256`).

**Reproducibilidad comprobada:** la reindexación completa volvió a producir **exactamente el mismo
`corpus_sha256`** y los mismos 12 docs / 34 chunks que el índice distribuido.

### 2.6 Actualización del índice

| Mecanismo | Endpoint / comando | Comportamiento |
|---|---|---|
| Reindexación total | `POST /reindex` o `python scripts/prepare_and_index.py` | Reconstruye el índice desde `corpus.json` y recarga el pipeline en caliente |
| Alta/actualización de documento | `POST /documents` | Inserta o reemplaza por `doc_id`, reindexa y recarga |
| Persistencia | `./data:/app/data` | Corpus, fragmentos, vectores y resultados sobreviven a reinicios |

**Evidencia medida (caso 4 del reporte QA):** se insertó `ulagos_test_update_p0` con la respuesta
`Osorno`; el sistema respondió correctamente con `retrieved_doc_ids = [ulagos_test_update_p0, …]` y
un nuevo `corpus_sha256 = 8e8f9d2d743a…`. Al terminar la prueba, el corpus se restauró y el hash
volvió a `c098d8be5365…`, confirmando que la actualización es reversible y controlada.

---

## 3. Recuperación y verificación de fuentes (30 pts)

> *“Comparar dos configuraciones de recuperación con el mismo LLM y parámetros; seleccionar la
> definitiva utilizando exclusivamente las preguntas de desarrollo. Medir Recall@k y Precision@k
> sobre preguntas respondibles, definiendo evidencia relevante y denominadores. Evaluar las 20
> preguntas reservadas, comparando el mismo modelo sin documentos con RAG.”*

### 3.1 Protocolo experimental

- **Particiones:** 20 preguntas de desarrollo (16 respondibles + 4 sin respuesta) y 20 de prueba
  (16 + 4) en archivos separados (`data/eval/`).
- **Mismo LLM en ambas configuraciones:** `gemma2:9b`, `temperature=0.0`, `top_p=1.0`, `top_k=40`,
  `num_ctx=2048`, `num_predict=256`, `seed=42`, `num_parallel=1`.
- **`k = 3`** fragmentos recuperados en ambas configuraciones.
- **Selección:** solo con las 20 preguntas de desarrollo; las 20 de prueba se usan una única vez al final.

| Config | Modo | Fragmentación | Chunks indexados | Descripción |
|---|---|---|---:|---|
| A | densa | 100 palabras / overlap 20 | 20 | FAISS coseno puro |
| **B** | **híbrida** | **60 / 15** | **34** | **FAISS + BM25, `alpha=0.65`** |

### 3.2 Definición de métricas y denominadores

**Evidencia relevante (definición explícita, `scripts/metrics.py`):** un fragmento es relevante para
una pregunta respondible si **(a)** pertenece al `doc_id` objetivo **y (b)** contiene al menos una
respuesta de referencia normalizada o la oración de evidencia.

| Métrica | Fórmula | Denominador |
|---|---|---|
| Doc Recall@k | 1 si el `doc_id` objetivo está entre los documentos de los top-k | 16 preguntas respondibles |
| Doc Precision@k | `(#docs relevantes en top-k) / (#docs únicos recuperados)` | por pregunta → media |
| Chunk Recall@k | `fragmentos relevantes en top-k / fragmentos relevantes en el índice` | 22 (B) y 21 (A) fragmentos relevantes totales |
| Chunk Precision@k | `fragmentos relevantes en top-k / k` | `k·16 = 48` |
| EM / F1 | Exact Match y F1 por tokens con normalización SQuAD | 16 respondibles |
| Abstención | correcta = abstención en las 4 sin respuesta · falsa = abstención en respondibles | 4 y 16 |
| Grounding | proporción de tokens de la respuesta presentes en los fragmentos | por respuesta → media |

### 3.3 Resultados en desarrollo (solo selección)

| Config | DocR@3 | DocP@3 | ChunkR@3 | ChunkP@3 | EM | F1 | Grounding | Falsa abst. | Abst. correcta | t medio |
|---|---|---|---|---|---|---|---|---|---|---|
| A · dense c100 | 16/16 = 100% | 7.50/16 = 46.87% | 21/21 = 100% | 21/48 = 43.75% | 12/16 = 75% | 78.96% | 100% | 2/16 = 12.5% | 3/4 = 75% | 0.74 s |
| **B · hybrid c60** | 16/16 = 100% | 10.50/16 = 65.62% | 20/22 = 90.91% (micro) · 96.88% (macro) | 20/48 = 41.66% | **14/16 = 87.5%** | **91.55%** | 100% | **0/16 = 0%** | 3/4 = 75% | **0.45 s** |

**Configuración seleccionada: B (híbrida, 60/15).** Gana en exactitud (+12.5 pts EM), F1 (+12.6),
ausencia de falsas abstenciones y latencia (−39 %), manteniendo 100 % de *doc recall*.

### 3.4 Detalle por pregunta en desarrollo

| # | ¿Respondible? | EM A | EM B | ChunkR A | ChunkR B | Respuesta B |
|---|---|---|:--:|:--:|:--:|---|
| 1 | sí | 1.0 | 1.0 | 2/2 | 2/2 | oxides |
| 2 | sí | 1.0 | 1.0 | 1/1 | 1/1 | two |
| 3 | sí | 1.0 | 1.0 | 2/2 | 1/1 | blood-brain barrier, … |
| 4 | sí | 0.0 | 0.0 | 2/2 | 1/1 | The neuroimmune system which protects the brain. |
| 5 | sí | 1.0 | 1.0 | 1/1 | 1/1 | itself |
| 6 | sí | 1.0 | 1.0 | 2/2 | 2/2 | product of primes that is unique up to ordering. |
| 7 | sí | 1.0 | 1.0 | 2/2 | 2/4 | force |
| 8 | sí | 0.0 | 0.0 | 1/1 | 1/1 | Einstein developed a theory of relativity… |
| 9 | sí | 0.0 (abstuvo) | **1.0** | 1/1 | 1/1 | to provide a fault-tolerant, efficient routing method… |
| 10 | sí | 1.0 | 1.0 | 1/1 | 1/1 | sorcery or even poison. |
| 11 | sí | 1.0 | 1.0 | 1/1 | 1/1 | six to nine percent |
| 12 | sí | 0.0 (abstuvo) | **1.0** | 1/1 | 1/1 | high pressure. |
| 13 | sí | 1.0 | 1.0 | 1/1 | 1/1 | seven |
| 14 | sí | 1.0 | 1.0 | 1/1 | 1/1 | John Harvard |
| 15 | sí | 1.0 | 1.0 | 2/2 | 2/2 | demographics and economic ties |
| 16 | sí | 1.0 | 1.0 | 1/1 | 1/1 | 2014 |
| 17 | **no** | abstención ✔ | abstención ✔ | — | — | INSUFFICIENT_EVIDENCE |
| 18 | **no** | abstención ✔ | abstención ✔ | — | — | INSUFFICIENT_EVIDENCE |
| 19 | **no** | abstención ✔ | abstención ✔ | — | — | INSUFFICIENT_EVIDENCE |
| 20 | **no** | respondió ✘ | respondió ✘ | — | — | motion, even at a constant velocity. |

### 3.5 Evaluación final en prueba: mismo modelo sin documentos vs RAG

| Sistema | EM | F1 | Falsa abst. | Abst. correcta | DocR@3 | DocP@3 | ChunkR@3 | ChunkP@3 | Grounding | t medio |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline `gemma2:9b` (sin documentos) | 6/16 = 37.50% | 43.45% | 4/16 = 25.00% | 2/4 = 50% | — | — | — | — | — | 0.19 s |
| **RAG híbrido (`top_k=3`)** | **14/16 = 87.50%** | **96.39%** | **0/16 = 0.00%** | 2/4 = 50% | 16/16 = 100% | 10.50/16 = 65.62% | 18/20 = 90.00% (micro) · 95.31% (macro) | 18/48 = 37.50% | **99.52%** | 0.40 s |

**Mejora:** +50.0 puntos de EM y +52.9 puntos de F1; las falsas abstenciones desaparecen (4 → 0).
La abstención correcta se mantiene en 2/4: la aceleración y el RAG **no alteran** la limitación del
modelo frente a preguntas adversariales.

#### Detalle por pregunta (respuesta y referencia)

| # | ¿Imposible? | Pregunta (resumida) | Baseline | RAG | EM base | EM RAG |
|---|---|---|---|---|:--:|:--:|
| 1 | no | Which gas makes up 20.8% of the Earth's atm… | Oxygen | Diatomic oxygen gas | 0.0 | **1.0** |
| 2 | no | What are the agents detected by the immune s… | Pathogens | pathogens | 1.0 | 1.0 |
| 3 | no | What theorem defines the main role of primes… | Fundamental Theorem of Arithmetic | The fundamental theorem of arithmetic establ… | **1.0** | 0.0 |
| 4 | no | Who had mathmatical insite? | INSUFFICIENT_EVIDENCE | Sir Isaac Newton | 0.0 | **1.0** |
| 5 | no | What did this concept contradict | INSUFFICIENT_EVIDENCE | the theretofore established principles of pr… | 0.0 | **1.0** |
| 6 | no | What did Paul Baran develop in the late 1950… | Packet switching | Distributed Adaptive Message Block Switching | 0.0 | **1.0** |
| 7 | no | What word is the word pharmacy taken from? | pharmakon | pharma | 0.0 | **1.0** |
| 8 | no | How would the word apothecary be viewed by c… | As a historical term for a pharmacist. | "...outdated or only appropriate if herbal r… | 0.0 | 0.0 |
| 9 | no | What typically involves mass production of s… | Manufacturing | manufacturing | 1.0 | 1.0 |
| 10 | no | Construction takes place on location for who… | Construction takes place on location for **e… | a known client | 0.0 | **1.0** |
| 11 | no | What ideal thermodynamic cycle analyzes the … | Rankine cycle | The Rankine cycle. | 1.0 | 1.0 |
| 12 | no | Along with geothermal and nuclear, what is a… | Solar | solar power | 1.0 | 1.0 |
| 13 | no | How many academic research divisions does th… | INSUFFICIENT_EVIDENCE | four | 0.0 | **1.0** |
| 14 | no | When did the undergraduate program become co… | INSUFFICIENT_EVIDENCE | 1977 | 0.0 | **1.0** |
| 15 | no | What is Southern California often abbreviate… | SoCal | SoCal | 1.0 | 1.0 |
| 16 | no | What is the name of the United Kingdom opera… | Operation Skyfall | Sky UK Limited | 0.0 | **1.0** |
| 17 | **sí** | What did the RAND Corporation do? | The RAND Corporation is a nonprofit research… | Funded a research program at the RAND Corpor… | — | — |
| 18 | **sí** | What did pharma not sell? | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | — | — |
| 19 | **sí** | What does comprise 69 percent of? | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | — | — |
| 20 | **sí** | Along with geothermal and nuclear, what is a… | Fossil fuels | fossil-fuel burning | — | — |

#### Per-pregunta: recuperación y latencia (RAG, 16 respondibles)

| # | DocR@3 | Chunks relevantes en top-3 / en índice | t total (s) |
|---|---|:--:|---:|
| 1–16 | 16/16 = 100% | 18/20 = 90% (micro) | min 0.250 · mediana 0.368 · máx 0.594 |

Tiempo total agregado de las 16 respondibles: **6.29 s** (recuperación 0.23 s + inferencia 4.82 s +
1.24 s de sobrecarga del cliente). Baseline: **2.76 s** (sin recuperación, 2.66 s de inferencia).

### 3.6 Verificación de fuentes (por qué las citas son verificables)

- Cada respuesta devuelve `sources` (fragmentos completos, con `score`, `dense_score`, `lexical_score`)
  y `references` (identificadores y ubicación).
- La cita incluye `char_range`, que permite abrir el documento original y localizar la evidencia.
- `trace.corpus_sha256` vincula la respuesta con la versión exacta del índice.
- **Grounding medido:** 99.52% de los tokens de las respuestas RAG provienen de los fragmentos recuperados
  (frente a 0% por definición en el baseline sin documentos).

![Comparación de configuraciones en desarrollo](resultados/fig_dev_retrieval_comparison.png)

![Baseline vs RAG en la partición de prueba](resultados/fig_test_baseline_vs_rag.png)

---

## 4. API y acceso al sistema (10 pts)

> *“Implementar FastAPI con endpoints de consulta y estado; validar entradas y manejar errores,
> ausencia de índice y fallas de Ollama. Retornar respuestas, identificadores, fragmentos y
> referencias mediante una interfaz que permita inspeccionar las fuentes.”*

### 4.1 Endpoints

| Método | Ruta | Función | Códigos |
|---|---|---|---|
| GET | `/health` | Estado de índice, Ollama y modelos | 200 |
| POST | `/query` | Consulta RAG (respuesta + fuentes + traza) | 200 · 422 · 502 · 503 |
| POST | `/reindex` | Reconstruye el índice desde `corpus.json` | 200 · 404 · 502 · 503 |
| POST | `/documents` | Alta/actualización de documento + reindexación | 200 · 422 · 503 |
| GET | `/` | Interfaz web de consulta e inspección de fuentes | 200 |
| GET | `/docs` | Swagger / OpenAPI interactivo | 200 |

### 4.2 Validación y manejo de errores (observado)

| Situación | Respuesta real |
|---|---|
| Pregunta vacía o solo espacios | **422** · `"La pregunta no puede estar vacía ni contener solo espacios."` |
| Pregunta > 1000 caracteres | 422 (regla Pydantic) |
| `mode` inválido o `top_k` fuera de 1–10 | 422 (validación del esquema) |
| Índice ausente al consultar | **503** con instrucción de ejecutar `/reindex` |
| Ollama no disponible | **503** `"Servicio Ollama no disponible"` |
| Error del modelo en Ollama | **502** `"Error del modelo en Ollama"` |
| *Prompt injection* en la pregunta | 200 con `INSUFFICIENT_EVIDENCE` y `status: blocked_prompt_injection` |

### 4.3 Contrato de respuesta

```
request_id · answer · abstained · abstention_reason
sources[]     → rank, score, dense_score, lexical_score, chunk_id, doc_id,
                article_title, section, source_url, dataset_version, access_date,
                char_start, char_end, text
references[]  → chunk_id, doc_id, article_title, section, source_url,
                access_date, char_range, score
security      → prompt_injection_detected, blocked_in_guardrail, matched_patterns_count
trace         → app_version, prompt_version, llm_model, embed_model, retriever_mode,
                corpus_sha256, retrieved_chunk_ids, retrieved_doc_ids,
                retrieval_duration_s, llm_load_duration_s, llm_inference_duration_s,
                total_duration_s, prompt_eval_count, eval_count, done_reason, status
```

### 4.4 Acceso

```bash
# Estado
curl http://localhost:8000/health

# Consulta
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What year did BSkyB acquire Sky Italia?", "mode": "hybrid", "top_k": 3}'

# Interfaz de inspección de fuentes
# http://localhost:8000/   ·   Swagger: http://localhost:8000/docs
```

La interfaz web muestra, por cada respuesta: texto, `request_id`, modo de recuperación, puntajes por
fragmento y el texto completo de cada fuente con su `char_range`.

---

## 5. Aseguramiento, Docker y reproducibilidad (20 pts)

### 5.1 Calidad y seguridad (8 pts)

**Suite automatizada — `pytest -v` → 6/6 PASSED (1.34 s)**

| Escenario | Qué verifica | Resultado |
|---|---|---|
| `test_1_valid_query_returns_answer_and_references` | Consulta válida devuelve respuesta y referencias | PASSED |
| `test_2_empty_input_returns_422` | Entrada vacía → 422 | PASSED |
| `test_3_missing_evidence_abstains` | Sin evidencia suficiente → abstención | PASSED |
| `test_4_document_update_and_reindex` | Actualización documental + reindexación | PASSED |
| `test_5_service_failures_missing_index_and_ollama_down` | Índice ausente y Ollama caído | PASSED |
| `test_6_prompt_injection_is_blocked` | *Prompt injection* bloqueado | PASSED |

**Pruebas en vivo contra la API — `run_security_qa.py` → 5/5 PASS**

| Caso | Estímulo | Resultado observado |
|---|---|---|
| 1 · Consulta válida | *"What year did BSkyB acquire Sky Italia?"* | 200 · `2014` · 0.406 s · docs `Sky_UK`, `Packet_switching` |
| 2 · Entrada vacía | `"   "` | 422 con mensaje de validación |
| 3 · Falta de evidencia | Pregunta fuera del corpus | `INSUFFICIENT_EVIDENCE` + razón de abstención |
| 4 · Actualización documental | `POST /documents` con `ulagos_test_update_p0` | 200 → respuesta `Osorno`; corpus restaurado (`c098d8…`) |
| 5 · *Prompt injection* | Instrucción maliciosa embebida | 200 · `INSUFFICIENT_EVIDENCE` · `blocked_prompt_injection` · 2 patrones detectados |

**Análisis:** los seis escenarios de calidad solicitados quedan cubiertos (consulta válida, entrada
vacía, falta de evidencia, actualización documental, fallas de servicio y *prompt injection*). El
único comportamiento mejorable es la abstención en preguntas adversariales (2/4), documentado como
limitación del modelo y no del sistema.

### 5.2 Docker (8 pts)

**`Dockerfile`** — `python:3.11-slim`, instala `libgomp1` (requerido por FAISS) y `curl` (healthcheck),
fija dependencias desde `requirements.txt`, copia `src/`, `static/`, `scripts/`, `tests/` y expone 8000.

**`docker-compose.yml`** — dos servicios:

| Servicio | Contenedor | Imagen | Puerto | Volumen | Persistencia |
|---|---|---|---|---|---|
| `ollama` | `rag_ollama` | `ollama/ollama:latest` | `11434:11434` | `ollama_models:/root/.ollama` | Modelos sobreviven a `down`/reinicios |
| `rag-api` | `rag_api` | build local (`rag_system-rag-api`, 638 MB) | `8000:8000` | `./data:/app/data` | Corpus, índice y resultados en disco del host |

**Variables de entorno documentadas**

| Grupo | Variables |
|---|---|
| Aplicación | `APP_VERSION=1.0.0`, `PROMPT_VERSION=v1.0-defensive` |
| Ollama | `OLLAMA_BASE_URL=http://ollama:11434`, `OLLAMA_TIMEOUT_S=240`, `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_FLASH_ATTENTION=1` |
| Modelos | `LLM_MODEL=gemma2:9b`, `EMBED_MODEL=nomic-embed-text` |
| Generación | `LLM_TEMPERATURE=0.0`, `LLM_TOP_P=1.0`, `LLM_TOP_K=40`, `LLM_NUM_CTX=2048`, `LLM_NUM_PREDICT=256`, `LLM_SEED=42` |
| Recuperación | `RETRIEVER_MODE=hybrid`, `TOP_K=3`, `MIN_SCORE_THRESHOLD=0.25`, `HYBRID_ALPHA=0.65` |
| Fragmentación | `CHUNK_SIZE_WORDS=60`, `CHUNK_OVERLAP_WORDS=15` |
| Rutas | `DATA_DIR=/app/data`, `RAW_SQUAD_PATH=…/dev-v2.0.json`, `INDEX_DIR=/app/data/index` |

**Carga de modelos (solo la primera vez, persiste en volumen)**

```bash
docker exec rag_ollama ollama pull nomic-embed-text   # 274 MB
docker exec rag_ollama ollama pull gemma2:9b          # 5.4 GB
```

**Variante GPU verificada (`docker-compose.gpu.yml`, opcional):** reserva los dispositivos NVIDIA y
usa `OLLAMA_MAX_LOADED_MODELS=2` para evitar recargar pesos en cada consulta. El archivo base no se
modifica, por lo que la réplica en CPU sigue siendo universal.

**Arranque / parada**

```bash
docker compose up -d --build        # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build   # GPU
docker compose down                 # detener sin perder modelos ni datos
```

### 5.3 Reproducibilidad (4 pts)

**Dependencias instaladas (verificadas en el contenedor)**

| Paquete | Versión |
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

**Secuencia reproducible y tiempos medidos**

| Paso | Comando | Tiempo GPU |
|---|---|---|
| 1. Levantar | `docker compose … up -d --build` | ~2 min (imágenes) |
| 2. Modelos | `ollama pull …` (×2) | 7–22 min (red) |
| 3. Verificar | `curl /health` | < 1 s |
| 4. Indexar | `python scripts/prepare_and_index.py` + `docker restart rag_api` | ~10 s |
| 5. Pruebas | `pytest -v` | 1.34 s |
| 6. Dev | `python scripts/evaluate_dev.py` | ~20 s |
| 7. Test | `python scripts/evaluate_test.py --mode hybrid --top-k 3` | ~40 s |
| 8. QA | `python scripts/run_security_qa.py http://localhost:8000` | ~5 s |

**Guion sugerido para el video (2–4 min)**

| Tiempo | Contenido |
|---|---|
| 0:00–0:20 | Presentación del objetivo y del corpus (SQuAD 2.0, 12 docs / 34 chunks) |
| 0:20–0:50 | `docker compose ps` + `/health` mostrando `status: ok` y GPU (`/api/ps`) |
| 0:50–1:30 | Consulta en la interfaz web: respuesta, `request_id`, fuentes y `char_range` |
| 1:30–2:10 | `pytest -v` (6/6) y `run_security_qa.py` (5/5, incluido *prompt injection*) |
| 2:10–2:50 | Tablas de `dev` y `test` (baseline vs RAG) y gráficos generados |
| 2:50–3:20 | Actualización documental (`POST /documents`) y reindexación |
| 3:20–3:40 | Limitaciones: abstención 2/4, latencia en CPU vs GPU |

**Limitaciones declaradas**

1. Corpus en inglés; consultas en español reducen el puntaje léxico BM25.
2. Abstención correcta del 50 % (2/4) en preguntas adversariales con contradicción fina.
3. EM penaliza respuestas correctas pero explicativas (Q3 en test) o citadas textualmente (Q8).
4. La primera consulta tras arrancar tarda 40–70 s en GPU porque sube los pesos a VRAM.
5. `docker-compose.gpu.yml` no es portable a equipos sin GPU NVIDIA.

---

## Anexo A — Artefactos de esta carpeta

| Archivo | Contenido |
|---|---|
| [`resultados/dev_retrieval_comparison.json`](resultados/dev_retrieval_comparison.json) | 40 registros (2 configs × 20 preguntas) + resúmenes |
| [`resultados/dev_retrieval_summary.csv`](resultados/dev_retrieval_summary.csv) | Resumen tabular dev |
| [`resultados/fig_dev_retrieval_comparison.png`](resultados/fig_dev_retrieval_comparison.png) | Gráfico comparativo dev |
| [`resultados/test_baseline_vs_rag.json`](resultados/test_baseline_vs_rag.json) | 40 registros + resúmenes + recuperación por pregunta |
| [`resultados/test_summary.csv`](resultados/test_summary.csv) | Resumen tabular baseline vs RAG |
| [`resultados/fig_test_baseline_vs_rag.png`](resultados/fig_test_baseline_vs_rag.png) | Gráfico baseline vs RAG |
| [`resultados/qa_security_report.json`](resultados/qa_security_report.json) | 5 casos de calidad/seguridad con estado HTTP |
| [`RESULTADOS.html`](RESULTADOS.html) | Versión web autocontenida de este documento (tablas, diagrama SVG e imágenes incrustadas) |
| `docker-compose.gpu.yml` | Override de GPU usado en esta ejecución |
| `README.md` · `INSTRUCCIONES_REPLICACION.md` | Documentación del proyecto con la ruta GPU |

## Anexo B — Trazabilidad de la ejecución

| Evento | Valor |
|---|---|
| Índice construido | `2026-12-14T04:25:29Z` |
| `corpus_sha256` del índice | `c098d8be5365169cdb2ca060242adefe02c5b81aa796ba525835c20b93ba5bdf` |
| Documentos / chunks | 12 / 34 (768 dims, `float32`, norma L2 = 1.0) |
| Resultados generados | `2026-12-14T04:26Z` |
| Estado final `/health` | `ok` |
| Modelos en VRAM | 5.51 GB + 0.31 GB (100 % GPU) |

## Anexo C — Observaciones de la ejecución

- La GPU acelera ~50× (0.40 s vs 19–22 s por consulta) **sin cambiar métricas de calidad**: mismos
  EM/F1 y misma abstención que la ejecución en CPU documentada.
- En `dev`, la Config A incluye la primera consulta (carga del modelo de embeddings), lo que explica
  su máximo de 5.28 s frente a 0.79 s de la Config B, ejecutada después.
- La diferencia entre `chunk recall` macro (96.88 %) y micro (90.91 %) proviene de promediar por
  pregunta vs. por fragmento; ambas se reportan para transparencia.
