# customer-churn-ml

Proyecto integrador de Laboratorio de Minería de Datos (ISTEA).

Predicción de churn de clientes de telecomunicaciones. Parte de un flujo reproducible de entrenamiento (DVC + MLflow + scikit-learn Pipeline) y lo expone como servicio REST con FastAPI y Pydantic, testeado con pytest, empaquetado con Docker / Docker Compose y monitoreado con logging estructurado, Prometheus, Grafana y Evidently.

## Estructura

```
customer-churn-ml/
├── .github/workflows/
│   └── ci-cd.yml            # CI/CD: pytest gate, docker build y push a GHCR
├── app/
│   ├── main.py              # FastAPI, endpoints /health y /predict, middleware de logs
│   ├── schemas.py           # contratos de entrada y salida con Pydantic
│   ├── model_loader.py      # carga del artefacto y metadata del modelo
│   ├── inference.py         # armado de DataFrame y ejecución del pipeline
│   ├── logging_config.py    # formato JSON para logs operativos y de inferencia
│   ├── monitoring.py        # métricas en memoria (/metrics) y log JSONL de predicciones
│   └── prometheus.py        # métricas en formato Prometheus (/metrics/prometheus)
├── data/                    # raw, processed y production (no se suben CSV a git)
├── examples/                # payloads de prueba válido e inválido para /predict
├── models/
│   ├── churn_pipeline.joblib
│   └── model_metadata.json
├── monitoring/
│   ├── drift_report.py      # Data Drift + Prediction Drift con Evidently
│   ├── log_analyzer.py      # resumen de logs y alertas (errores, latencia, reinicios)
│   ├── simulate_traffic.py  # envía el lote de producción a /predict
│   ├── prometheus/          # scrape, reglas de alerta y sus tests
│   ├── grafana/             # fuente de datos y dashboard provisionados
│   ├── DRIFT_ANALYSIS.md    # análisis de variables con drift e impacto en el modelo
│   ├── prediction_logs/     # JSONL de predicciones servidas (no se versiona)
│   └── reports/
├── notebooks/               # EDA exploratorio
├── scripts/run_experiments.sh
├── src/
│   ├── config.py
│   ├── data/make_dataset.py
│   ├── features/preprocessing.py
│   ├── training/train.py
│   ├── evaluation/metrics.py
│   └── inference/predict.py
├── tests/                   # suite pytest (datos, preprocesamiento, modelo, API y drift)
├── Dockerfile
├── compose.yaml
├── pytest.ini
└── requirements.txt
```

## Setup local

```bash
git clone https://github.com/cflg/customer-churn-ml.git
cd customer-churn-ml
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Datos (DVC + DagsHub)

Los CSV no se suben a git. Se versionan con DVC contra un remote en DagsHub ([dagshub.com/cflg/customer-churn-ml](https://dagshub.com/cflg/customer-churn-ml)):

```bash
dvc pull
```

Para regenerar el split 80/20 estratificado por `Churn` (`random_state=42`):

```bash
python -m src.data.make_dataset
```

## Experimentos y modelo seleccionado (MLflow)

```bash
bash scripts/run_experiments.sh
```

Métricas sobre el test set (20%, aislado del entrenamiento):

| run                       | modelo    | accuracy | precision | recall | f1    | ROC-AUC |
|---------------------------|-----------|----------|-----------|--------|-------|---------|
| baseline_most_frequent    | Dummy     | 0.736    | 0.000     | 0.000  | 0.000 | 0.500   |
| logreg_C0.1               | LogReg    | 0.791    | 0.656     | 0.441  | 0.527 | 0.812   |
| logreg_C1                 | LogReg    | 0.794    | 0.663     | 0.449  | 0.535 | 0.812   |
| **logreg_C1_balanced**    | **LogReg**| 0.720    | 0.480     | **0.720** | 0.576 | **0.812** |
| rf_200_depth6             | RF        | 0.783    | 0.690     | 0.323  | 0.440 | 0.800   |
| rf_400_depth12_balanced   | RF        | 0.785    | 0.601     | 0.551  | 0.575 | 0.802   |

### Por qué se eligió `logreg_C1_balanced`

El dataset tiene ~26% de churn, por lo que accuracy por sí sola resulta engañosa. En este problema el error más costoso es el **falso negativo**: clasificar como estable a un cliente que estaba por darse de baja impide accionar una campaña de retención a tiempo. Por eso priorizamos **recall** sobre la clase `Yes` manteniendo buen **ROC-AUC**.

`logreg_C1_balanced` logra el mejor recall (0.720) y el mayor ROC-AUC (0.812) con el modelo más simple. Quedó registrado en MLflow Model Registry como `customer-churn-classifier` (versión 1, `run_id=d8ce42b0f1dc4891bfa8e4267b840f0b`) y exportado en `models/churn_pipeline.joblib` junto con `models/model_metadata.json`.

## Testing (pytest)

```bash
pytest -v
```

La suite en `tests/` cubre:
- Esquema de datos y presencia de columnas requeridas (`test_data_schema.py`).
- Pipeline de preprocesamiento, imputación de faltantes en `TotalCharges` y categorías no vistas (`test_preprocessing.py`).
- Carga del artefacto del modelo y su metadata (`test_model_loader.py`).
- Inferencia, rangos de probabilidad y umbrales de `risk_level` (`test_predictor.py`).
- Endpoints `GET /health`, `POST /predict`, documentación OpenAPI `/docs` y rechazo `422` ante payloads inválidos (`test_api.py`).
- Preparación de datos, lectura del log JSONL y Prediction Drift (`test_monitoring.py`).
- Endpoint `/metrics`, contadores de errores/latencia y log de predicciones (`test_service_metrics.py`).
- Parseo de logs y reglas de alerta (`test_log_analyzer.py`).
- Métricas Prometheus y coherencia con las alertas y el dashboard (`test_prometheus.py`).

## Servicio REST (FastAPI + Pydantic)

Para levantar el servicio localmente sin Docker:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Documentación interactiva Swagger UI: `http://localhost:8000/docs`

### `GET /health`

Verifica disponibilidad del servicio y versión del modelo cargado en memoria:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "customer-churn-classifier",
  "model_version": "1",
  "run_id": "d8ce42b0f1dc4891bfa8e4267b840f0b"
}
```

### `POST /predict`

Recibe las 19 variables del cliente, valida tipos, rangos y categorías permitidas con Pydantic y devuelve predicción, probabilidad, nivel de riesgo (`LOW` < 0.30, `MEDIUM` entre 0.30 y 0.60, `HIGH` >= 0.60), versión del modelo y `request_id`:

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: req-demo-01" \
  -d @examples/predict_request_valid.json
```

Respuesta:

```json
{
  "prediction": "Yes",
  "probability": 0.9154,
  "risk_level": "HIGH",
  "model_version": "1",
  "request_id": "req-demo-01"
}
```

Si la entrada es inválida (por ejemplo `examples/predict_request_invalid.json`), responde `422 Unprocessable Entity` con el detalle de los campos rechazados y el `request_id`.

## Docker y Docker Compose (Runbook)

Variables de entorno configurables (con valores por defecto en `compose.yaml`):
- `IMAGE_TAG` (default `v1.0.0`, tag explícito de la imagen en GHCR)
- `PORT` (default `8000`)
- `MODEL_PATH` (default `models/churn_pipeline.joblib`)
- `MODEL_METADATA_PATH` (default `models/model_metadata.json`)
- `LOG_LEVEL` (default `INFO`)
- `PREDICTION_LOG_PATH` (default `/app/monitoring/prediction_logs/predictions.jsonl`, montado en `./monitoring/prediction_logs`; vacío para desactivarlo)
- `PROMETHEUS_PORT` (default `9090`), `GRAFANA_PORT` (default `3000`) y `GRAFANA_ADMIN_PASSWORD` (default `admin`), solo con el perfil `observability`

Comandos operativos:

```bash
# Construir imagen localmente
docker build -t ghcr.io/cflg/customer-churn-ml:v1.0.0 .

# Levantar el servicio en segundo plano
docker compose up -d

# Verificar estado y health check
docker compose ps

# Ver logs estructurados
docker compose logs -f churn-api

# Detener el servicio
docker compose down

# Actualizar imagen desde GHCR y reiniciar
docker compose pull && docker compose up -d
```

## CI/CD y publicación en GHCR

El workflow [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml) se dispara en cada `push` o `pull_request` sobre `master` y al publicar tags semánticos (`v*.*.*`):

1. **Job `test` (gate de calidad)**: hace `checkout`, instala Python 3.12 y `requirements.txt`, y ejecuta `pytest -v`. Si falla algún test, el pipeline se detiene y no construye ni publica la imagen.
2. **Job `build-and-push`** (`needs: test`): construye la imagen con `Dockerfile` y, salvo en pull requests, se autentica en `ghcr.io` usando `GITHUB_TOKEN` y publica la imagen en `ghcr.io/cflg/customer-churn-ml`.
3. **Versionado explícito**: cada build genera el tag inmutable `sha-<commit>` y, al crear un release/tag Git (por ejemplo `v1.0.0`), publica el tag explícito `ghcr.io/cflg/customer-churn-ml:v1.0.0`. No se depende de `latest`.

## Deployment en host Linux

El despliegue en un servidor Linux con Docker Engine y Docker Compose no requiere compilar código ni clonar el dataset en el host: alcanza con `compose.yaml` y acceso a GHCR.

```bash
# 1. Autenticación en GitHub Container Registry (si el paquete es privado)
echo "$GHCR_TOKEN" | docker login ghcr.io -u <usuario_github> --password-stdin

# 2. Definir la versión explícita a desplegar y descargar la imagen
export IMAGE_TAG=v1.0.0
docker compose pull

# 3. Levantar el servicio en segundo plano
docker compose up -d

# 4. Verificar estado, health check y logs
docker compose ps
curl -s http://localhost:8000/health
docker compose logs --tail=50 churn-api
```

Para actualizar a una nueva versión (por ejemplo `v1.0.1`):

```bash
export IMAGE_TAG=v1.0.1
docker compose pull && docker compose up -d
```

## Monitoreo

El monitoreo tiene dos capas que responden preguntas distintas. Prometheus y Grafana dan el historial y las alertas de ambas:

| Capa | Pregunta | Herramientas |
|---|---|---|
| Software | ¿El servicio funciona? | logs JSON, `/health`, healthcheck de Docker, `/metrics`, Prometheus y Grafana, `monitoring/log_analyzer.py` |
| Modelo | ¿El mundo sobre el que predice se parece al de entrenamiento? | tasa de churn predicha en Grafana; Evidently (Data Drift y Prediction Drift), `monitoring/drift_report.py` |

### Logging estructurado

La API emite un JSON por línea en stdout (`docker compose logs churn-api`). Cada registro tiene `timestamp`, `level`, `event` y campos según el evento:

| `event` | Cuándo | Campos relevantes |
|---|---|---|
| `service_startup` | inicio del proceso | `model_name`, `model_version`, `run_id`, `source`, `prediction_log` |
| `startup_error` | no se pudo cargar el modelo | `error` |
| `http_request` | toda request | `request_id`, `method`, `path`, `status_code`, `latency_ms` |
| `inference_prediction` | predicción exitosa | `request_id`, `prediction`, `probability`, `risk_level`, `model_version`, `inference_ms` |
| `validation_error` | payload rechazado (422) | `request_id`, `error_count` |
| `inference_error` / `unhandled_exception` | fallo interno (500) | `request_id`, `error` |
| `model_unavailable` | request con modelo no cargado (503) | `request_id` |
| `service_shutdown` | detención | — |

El `request_id` se toma del header `X-Request-ID` o se genera, y se devuelve en la respuesta. Así se puede seguir una request de punta a punta y, más adelante, cruzar predicciones con la etiqueta real.

### Health check

`GET /health` devuelve `200` con la versión del modelo si el servicio puede predecir, y `503` si el modelo no está en memoria. Docker lo consulta cada 30 s: tras 3 fallos el contenedor pasa a `unhealthy` (visible en `docker compose ps`).

### Métricas operativas: `GET /metrics`

Contadores en memoria desde el arranque del proceso (se reinician con el contenedor):

```bash
curl -s http://localhost:8000/metrics
```

```json
{
  "model_loaded": true,
  "model_version": "1",
  "uptime_seconds": 3.8,
  "requests": {"total": 501, "by_status_code": {"200": 490, "422": 11},
               "client_errors_4xx": 11, "server_errors_5xx": 0, "error_rate_5xx": 0.0},
  "predict_latency_ms": {"window_size": 500, "p50": 4.36, "p95": 6.33, "p99": 8.34, "max": 52.03},
  "predictions": {"total": 489, "by_class": {"No": 153, "Yes": 336},
                  "by_risk_level": {"LOW": 68, "MEDIUM": 129, "HIGH": 292},
                  "churn_rate": 0.6871, "mean_probability": 0.6355}
}
```

La latencia se calcula sobre las últimas 1000 requests a `/predict`. Los health checks se excluyen para no diluir los percentiles.

### Observabilidad: Prometheus y Grafana

Prometheus consulta `GET /metrics/prometheus` cada 15 s y guarda 15 días de historial. Grafana levanta con la fuente de datos y el dashboard ya cargados desde el repo.

```bash
IMAGE_TAG=dev docker compose --profile observability up -d --build
python -m monitoring.simulate_traffic --input data/raw/customer_churn_historical.csv --n 750 --rate 5
python -m monitoring.simulate_traffic --n 2500 --rate 10
docker compose --profile observability down   # agregar -v para borrar el historial
```

- Dashboard: `http://localhost:3000` (se ve sin login; para editarlo, usuario `admin`)
- Alertas: `http://localhost:9090/alerts`

Los dos puertos escuchan solo en `localhost`. Sin el perfil, `docker compose up -d` levanta únicamente la API. `--build` hace falta porque la imagen publicada `v1.0.0` es anterior a este endpoint.

![Dashboard de Grafana durante la demo](docs/img/grafana-dashboard.png)

La captura es de la demo de arriba: primero clientes históricos, después el lote de producción. La franja roja marca desde cuándo está activa la alerta.

| Métrica | Tipo | Para qué |
|---|---|---|
| `http_requests_total{method, path, status}` | contador | tráfico y errores |
| `http_request_duration_seconds{path}` | histograma | latencia p95 y p99 |
| `churn_predictions_total{prediction, risk_level}` | contador | tasa de churn predicha y niveles de riesgo |
| `churn_predicted_probability` | histograma | distribución de la probabilidad predicha |
| `churn_reference_rate` | gauge | referencia de la alerta de drift, leída de `model_metadata.json` |
| `churn_model_loaded`, `churn_model_info{name, version}` | gauge | modelo activo |

`/health`, `/metrics` y el propio scrape no se cuentan: diluirían el tráfico y la tasa de error. Las URLs inexistentes comparten la etiqueta `unmatched`, para no crear una serie por cada dirección inventada.

| Alerta | Condición, sostenida 2 minutos |
|---|---|
| `LatenciaPredictAlta` | p95 de `/predict` > 200 ms |
| `PredictionDriftChurn` | tasa de churn predicha en 5 minutos más de 20 puntos sobre la referencia (39.5%), con al menos 100 predicciones |

La referencia se recalcula en `train.py --register`, así que acompaña a cada modelo. La ventana de 5 minutos está pensada para la demo: con menos tráfico hay que alargarla o no se llega a las 100 predicciones.

**Cómo se usa junto con Evidently:** la alerta avisa que cambiaron las predicciones; `monitoring.drift_report` sobre el log de predicciones muestra qué variables lo explican.

Las reglas tienen tests propios:

```bash
docker run --rm --entrypoint promtool -v "$PWD/monitoring/prometheus:/p:ro,z" -w /p \
  prom/prometheus:v3.17.0 test rules alerts_test.yml
```

### Cómo se detecta cada problema

| Problema | Señal | Dónde mirar |
|---|---|---|
| Servicio caído | `/health` no responde o da `503`; contenedor `unhealthy`; eventos `startup_error` | `docker compose ps`, `curl /health`, logs |
| Reinicios | más de un `service_startup` en el período; `uptime_seconds` bajo | `log_analyzer`, `/metrics` |
| Errores HTTP | aumento de `5xx` (`inference_error`, `unhandled_exception`) o de `422` (cliente que envía datos con otro formato) | `/metrics`, `log_analyzer` |
| Aumento de latencia | `p95` de `/predict` por encima del umbral; header `X-Process-Time-Ms` | Grafana, alerta `LatenciaPredictAlta`, `log_analyzer` |
| Cambio en las salidas del modelo | `churn_rate` y `mean_probability` lejos de la referencia (39.5% y 0.42) | Grafana, alerta `PredictionDriftChurn`, `drift_report` |

### Análisis de logs y alertas

`monitoring/log_analyzer.py` resume los logs del servicio y evalúa reglas de alerta. Si alguna se dispara, termina con código `1`, así que se puede programar con cron:

```bash
docker compose logs --no-log-prefix churn-api | python -m monitoring.log_analyzer
python -m monitoring.log_analyzer --input service.log --max-p95-ms 100 --output monitoring/reports/service_health.json
```

| Regla | Umbral por defecto | Nivel |
|---|---|---|
| Eventos `startup_error`, `model_unavailable`, `unhandled_exception` | cualquiera | CRITICAL |
| Tasa de respuestas `5xx` | > 1% | CRITICAL |
| Latencia p95 de `/predict` | > 200 ms | WARNING |
| Requests rechazadas por contrato (`422`) | > 20% | WARNING |
| Más de un `service_startup` | > 1 | WARNING |
| Más de una versión de modelo en el período | > 1 | INFO |

### Monitoreo del modelo: Data Drift y Prediction Drift con Evidently

```bash
# Referencia histórica vs. lote de producción entregado por la cátedra
python -m monitoring.drift_report

# Referencia histórica vs. predicciones realmente servidas por la API
python -m monitoring.drift_report --current monitoring/prediction_logs/predictions.jsonl
```

Genera en `monitoring/reports/`:
- `data_drift_report.html`: `DataDriftPreset` sobre las 19 features de entrada.
- `prediction_drift_report.html`: `ColumnDriftMetric` sobre `predicted_probability` y `predicted_churn`.
- `data_drift_summary.json`: resumen con variables con drift, scores, distribuciones y salidas del modelo.

El lote de producción no tiene `Churn`, así que no se puede medir la degradación de performance (recall, ROC-AUC). El Prediction Drift funciona como señal adelantada mientras no llegan las etiquetas. El análisis completo (variables con drift, magnitud, impacto y acción propuesta) está en [`monitoring/DRIFT_ANALYSIS.md`](monitoring/DRIFT_ANALYSIS.md).

### Demo de punta a punta

```bash
docker compose up -d --build
python -m monitoring.simulate_traffic --url http://localhost:8000 --n 500 --invalid-share 0.03
curl -s http://localhost:8000/metrics
docker compose logs --no-log-prefix churn-api | python -m monitoring.log_analyzer
python -m monitoring.drift_report --current monitoring/prediction_logs/predictions.jsonl
```

### Limitaciones conocidas

- El JSON de `/metrics` vive en memoria y se pierde al reiniciar; el historial está en Prometheus. Si la API corriera con varios workers de uvicorn, `prometheus-client` necesitaría su modo multiproceso.
- Las alertas se ven en Prometheus y Grafana, pero no hay notificaciones push: faltaría Alertmanager.
- La alerta de churn mide solo la salida del modelo y solo hacia arriba. No reemplaza a Evidently ni indica si el modelo acierta.
- Sin etiquetas reales del período de producción no se puede medir la performance. El cruce de predicciones con bajas reales usando `request_id` queda como paso operativo.
- Los umbrales de drift son los por defecto de Evidently (Wasserstein normalizado y Jensen-Shannon ≥ 0.10; dataset drift si ≥ 50% de las columnas). Con lotes chicos el resultado es más ruidoso.
