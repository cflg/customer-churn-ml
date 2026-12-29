"""Métricas en formato Prometheus (`GET /metrics/prometheus`).

Complementan a `GET /metrics` (JSON, en memoria): Prometheus las consulta cada
15 s y guarda el historial, así que sobreviven a los reinicios de la API.
"""
from prometheus_client import Counter, Gauge, Histogram

PROMETHEUS_PATH = "/metrics/prometheus"

# Consultas automáticas o de operación: contarlas diluiría tráfico y errores.
OPERATIONAL_PATHS = frozenset({"/health", "/metrics", PROMETHEUS_PATH})

# Valor único para rutas que no existen: usar la URL recibida crearía una serie
# nueva por cada dirección inventada.
UNKNOWN_PATH = "unmatched"

# /predict responde en ~5 ms, por eso hay más cortes abajo. El de 0.2 s coincide
# con el umbral de la alerta de latencia.
LATENCY_BUCKETS = (
    0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.025, 0.05,
    0.1, 0.15, 0.2, 0.25, 0.5, 1.0, 2.5,
)
PROBABILITY_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Requests HTTP por método, ruta y código (sin endpoints operativos)",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Latencia de las requests HTTP en segundos",
    ["path"],
    buckets=LATENCY_BUCKETS,
)
PREDICTIONS = Counter(
    "churn_predictions_total",
    "Predicciones servidas por clase y nivel de riesgo",
    ["prediction", "risk_level"],
)
PROBABILITY = Histogram(
    "churn_predicted_probability",
    "Distribución de la probabilidad de churn predicha",
    buckets=PROBABILITY_BUCKETS,
)
MODEL_LOADED = Gauge("churn_model_loaded", "1 si el modelo está en memoria, 0 si no")
MODEL_INFO = Gauge(
    "churn_model_info", "Modelo que está sirviendo la API", ["name", "version"]
)
REFERENCE_RATE = Gauge(
    "churn_reference_rate",
    "Tasa de churn que predice el modelo sobre los datos de referencia",
)

# Prometheus no ve el primer incremento de una serie que aparece ya en 1: se
# crean en 0 las que usan el dashboard y las alertas.
for _status in ("200", "422", "500", "503"):
    HTTP_REQUESTS.labels("POST", "/predict", _status)
for _prediction in ("Yes", "No"):
    for _risk in ("LOW", "MEDIUM", "HIGH"):
        PREDICTIONS.labels(_prediction, _risk)


def set_model(
    name: str | None, version: str | None, reference_rate: float | None
) -> None:
    """Publica el modelo activo; `name=None` indica que no hay modelo cargado."""
    MODEL_INFO.clear()
    MODEL_LOADED.set(1 if name else 0)
    if name:
        MODEL_INFO.labels(name, version).set(1)
    # NaN: sin referencia la alerta de churn no puede compararse ni dispararse.
    REFERENCE_RATE.set(float("nan") if reference_rate is None else reference_rate)


def observe_request(
    method: str, path: str, route_path: str | None, status_code: int, latency_ms: float
) -> None:
    """Registra una request usando la ruta declarada, no la URL recibida."""
    if path in OPERATIONAL_PATHS:
        return
    label = route_path or UNKNOWN_PATH
    HTTP_REQUESTS.labels(method, label, str(status_code)).inc()
    HTTP_LATENCY.labels(label).observe(latency_ms / 1000)


def observe_prediction(prediction: str, probability: float, risk_level: str) -> None:
    PREDICTIONS.labels(prediction, risk_level).inc()
    PROBABILITY.observe(probability)
