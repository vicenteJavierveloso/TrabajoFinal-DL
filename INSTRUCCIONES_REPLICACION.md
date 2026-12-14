# Instrucciones de Replicación — Sistema RAG Funcional (Entrega Final)

Esta guía permite replicar completamente el sistema RAG (**Ollama + FAISS + BM25 + FastAPI + Interfaz Web**) en cualquier computador con **Docker** (Windows, Linux o macOS).

---

## 1. Requisitos Previos
- **Docker** y **Docker Compose** instalados y en ejecución (en Windows/macOS: abrir **Docker Desktop**).
- **Espacio libre en disco:** ~10 GB (para las imágenes Docker, `gemma2:9b` de 5.4 GB y `nomic-embed-text` de 274 MB).
- **Memoria RAM:** recomendado 16 GB en el equipo (mínimo ~6.5–8 GB disponibles para Docker/WSL2).
- **Conexión a internet** solo para la primera descarga de imágenes Docker y modelos de Ollama.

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
- **Si usas Linux con GPU NVIDIA (`nvidia-ctk`):** puedes añadir el bloque `deploy.resources.reservations.devices` al servicio `ollama` en `docker-compose.yml` para acelerar la inferencia.
- **Si ves `status: "degraded"` en `/health`:** revisa que hayas ejecutado el Paso 3 (`ollama pull`) y que exista el índice (`Paso 3.1`).
- **Para detener los contenedores sin perder los modelos descargados:**
  ```bash
  docker compose down
  ```
