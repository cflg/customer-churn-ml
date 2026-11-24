"""Tests de monitoreo de software: /metrics, contadores y log de predicciones."""
import json

from fastapi.testclient import TestClient

from app.main import app
from app.monitoring import PredictionLogger, ServiceMetrics


def test_service_metrics_counts_and_percentiles():
    """Los contadores separan 4xx/5xx y la latencia solo considera /predict."""
    m = ServiceMetrics()
    for latency in [10.0, 20.0, 30.0, 40.0, 100.0]:
        m.record_request("/predict", 200, latency)
    m.record_request("/predict", 422, 5.0)
    m.record_request("/predict", 500, 7.0)
    m.record_request("/health", 200, 999.0)
    m.record_prediction("Yes", 0.8, "HIGH")
    m.record_prediction("No", 0.2, "LOW")

    snap = m.snapshot()
    assert snap["requests"]["total"] == 8
    assert snap["requests"]["client_errors_4xx"] == 1
    assert snap["requests"]["server_errors_5xx"] == 1
    assert snap["requests"]["error_rate_5xx"] == 0.125
    assert snap["predict_latency_ms"]["window_size"] == 7
    assert snap["predict_latency_ms"]["max"] == 100.0
    assert snap["predictions"]["churn_rate"] == 0.5
    assert snap["predictions"]["mean_probability"] == 0.5


def test_metrics_endpoint_reflects_traffic(client, valid_customer_payload):
    """/metrics debe reflejar requests exitosas, rechazos y predicciones."""
    client.post("/predict", json=valid_customer_payload)
    client.post("/predict", json=dict(valid_customer_payload, tenure=-1))

    data = client.get("/metrics").json()
    assert data["model_loaded"] is True
    assert data["model_version"] == "1"
    assert data["uptime_seconds"] >= 0
    assert data["requests"]["by_status_code"]["200"] >= 1
    assert data["requests"]["by_status_code"]["422"] == 1
    assert data["predictions"]["total"] == 1
    assert data["predict_latency_ms"]["window_size"] == 2


def test_prediction_logger_disabled_by_default(tmp_path):
    logger = PredictionLogger(None)
    assert not logger.enabled
    logger.log("r1", "1", {"tenure": 1}, {"prediction": "No", "probability": 0.1, "risk_level": "LOW"})


def test_predict_writes_prediction_log(tmp_path, monkeypatch, valid_customer_payload):
    """Con PREDICTION_LOG_PATH, cada predicción queda en JSONL con sus features."""
    log_path = tmp_path / "logs" / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log_path))

    with TestClient(app) as test_client:
        res = test_client.post(
            "/predict", json=valid_customer_payload, headers={"X-Request-ID": "req-log-1"}
        )
        assert res.status_code == 200
        test_client.post("/predict", json=dict(valid_customer_payload, tenure=-1))

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1  # los requests inválidos no se registran
    record = json.loads(lines[0])
    assert record["request_id"] == "req-log-1"
    assert record["tenure"] == valid_customer_payload["tenure"]
    assert record["prediction"] == res.json()["prediction"]
    assert record["model_version"] == "1"
