# MVtec Quality Inspector

Sistema de inspeccion visual para `bottle`, `cable` y `metal_nut`, basado en ResNet18 preentrenada y una memoria de parches.

## Requisitos

```powershell
python -m pip install -r requirements.txt
```

Antes de iniciar el servicio debe existir al menos un artefacto `artifacts/{categoria}_features.joblib`. Para generar los tres:

```powershell
python -m src.train_features --categories bottle cable metal_nut --spatial-weight 0.5 --percentile 95
```

Validar backends ONNX:

```powershell
python -m src.evaluate --model-type features --backend onnx_fp32 --categories bottle cable metal_nut
python -m src.evaluate --model-type features --backend onnx_int8 --categories bottle cable metal_nut
```

Para la configuracion optimizada de CPU:

```powershell
python -m src.optimize_cpu
python -m src.train_features --categories bottle cable metal_nut --spatial-weight 0.5 --percentile 95
```

## API FastAPI

Iniciar:

```powershell
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Documentacion interactiva: `http://127.0.0.1:8000/docs`

Endpoints principales:

- `GET /health`
- `GET /metrics`
- `POST /inspect`

Ejemplo de inspeccion:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/inspect" -F "category=bottle" -F "review_band_pct=0.05" -F "file=@data/raw/bottle/test/good/001.png"
```

Los eventos se registran en `logs/predictions.jsonl`.

## Monitoreo y drift

Consultar el estado de drift:

```powershell
curl.exe "http://127.0.0.1:8000/monitoring/drift?category=bottle&window_size=30"
```

El reporte compara los ultimos puntajes de produccion contra `val_scores`, que se guarda como distribucion base dentro de cada artefacto `artifacts/{categoria}_features.joblib`. Se requieren al menos 10 muestras recientes para ejecutar el test KS.

## Copiloto técnico RAG

El manual industrial esta en `docs/quality_manual.md`. Las inspecciones pueden solicitar una recomendacion tecnica y las secciones recuperadas mediante el parametro `include_report=true`.

Ejemplo:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/inspect" -F "category=bottle" -F "review_band_pct=0.05" -F "include_report=true" -F "file=@data/raw/bottle/test/good/001.png"
```

Si `OPENAI_API_KEY` esta configurada, el copiloto usa el modelo indicado por `OPENAI_MODEL` con temperatura baja. Sin la clave, genera automaticamente un reporte determinista basado en el manual local.

Ejecutar el spot-checking asíncrono del juez factual:

```powershell
python -m src.judge_eval --sample-rate 0.25
```

## Visor Streamlit

En otra terminal:

```powershell
streamlit run app_demo.py --server.address 0.0.0.0 --server.port 8501
```

Abrir `http://127.0.0.1:8501`. Para una API en otra direccion:

```powershell
$env:INSPECTOR_API_URL="http://127.0.0.1:8000"
streamlit run app_demo.py
```

## Docker

Construir:

```powershell
docker build -t mvtec-quality-inspector .
```

Ejecutar la API:

```powershell
docker run --rm -p 8000:8000 -v "${PWD}/logs:/app/logs" mvtec-quality-inspector
```

Para ejecutar el visor junto al contenedor debe indicarse la URL accesible desde el host:

```powershell
$env:INSPECTOR_API_URL="http://host.docker.internal:8000"
streamlit run app_demo.py
```

## Pruebas automatizadas

Ejecutar las pruebas E2E con FastAPI TestClient:

```powershell
python -m pytest tests/test_e2e.py -v
```

Ejecutar el benchmark estructurado de 100 casos:

```powershell
python -m src.eval_suite
```

El informe de evaluación se guarda en `reports/eval_suite_100.json`.

## Docker Compose

Levantar API y frontend Next.js juntos:

```powershell
docker compose up --build
```

- API y documentación: `http://127.0.0.1:8000/docs`
- Frontend: `http://127.0.0.1:3000`

## Ingesta opcional de Defect Spectrum

El ingestor local es independiente de la API:

```powershell
python scripts/fetch_defect_spectrum.py
```

Requiere únicamente el paquete opcional `datasets` y acceso a Hugging Face. Si no está disponible, el benchmark continúa sin el chequeo externo y el archivo `data/external/` queda excluido del repositorio.

## Resultados validados

### Rendimiento

- Benchmarks por solicitud: PyTorch FP32 p50 `22.82 ms`, p95 `51.49 ms`, p99 `59.99 ms`.
- ONNX FP32 p50 `13.78 ms`, p95 `26.03 ms`, p99 `28.72 ms`.
- ONNX INT8 p50 `203.62 ms`, p95 `212.72 ms`, p99 `226.51 ms`.

El backend ONNX FP32 reduce la latencia p50 frente a PyTorch FP32 en este equipo.

### Calidad y auditoría

- `pytest`: 4 pruebas E2E aprobadas.
- Benchmark: 100 casos, con 75 válidos de producción, 15 válidos de límite y 10 fuera de alcance.
- RAG: precisión de contexto `1.0` en los casos válidos.
- Monitoreo: test KS disponible mediante `/monitoring/drift`, con rechazo limpio para datos insuficientes.
- API y frontend orquestables mediante `docker compose up --build`.
