"""Tests de las métricas Prometheus y de su coherencia con alertas y dashboard."""
import json
import re

from prometheus_client import REGISTRY
import pytest

from app.prometheus import LATENCY_BUCKETS, PROMETHEUS_PATH
from monitoring.log_analyzer import DEFAULT_MAX_P95_MS
from src.config import ROOT_DIR

ALERTS = (ROOT_DIR / "monitoring" / "prometheus" / "alerts.yml").read_text(encoding="utf-8")
DASHBOARD = ROOT_DIR / "monitoring" / "grafana" / "dashboards" / "churn.json"


def _value(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def _requests(path: str, status: str, method: str = "POST") -> float:
    return _value("http_requests_total", method=method, path=path, status=status)


def test_predict_updates_counters_and_histograms(client, valid_customer_payload):
    ok, rejected = _requests("/predict", "200"), _requests("/predict", "422")
    probabilities = _value("churn_predicted_probability_count")
    latencies = _value("http_request_duration_seconds_count", path="/predict")

    body = client.post("/predict", json=valid_customer_payload).json()
    labels = {"prediction": body["prediction"], "risk_level": body["risk_level"]}
    served = _value("churn_predictions_total", **labels)
    client.post("/predict", json=valid_customer_payload)
    client.post("/predict", json=dict(valid_customer_payload, tenure=-1))

    assert _requests("/predict", "200") == ok + 2
    assert _requests("/predict", "422") == rejected + 1
    assert _value("churn_predictions_total", **labels) == served + 1
    assert _value("churn_predicted_probability_count") == probabilities + 2
    assert _value("http_request_duration_seconds_count", path="/predict") == latencies + 3


def test_endpoint_exposes_model_and_reference(client):
    res = client.get(PROMETHEUS_PATH)
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/plain")
    assert "churn_model_loaded 1.0" in res.text
    assert "churn_reference_rate 0.3954" in res.text
    assert 'version="1"' in res.text


def test_operational_paths_do_not_count_as_traffic(client):
    client.get("/health")
    client.get("/metrics")
    client.get(PROMETHEUS_PATH)
    text = client.get(PROMETHEUS_PATH).text
    assert 'path="/health"' not in text
    assert 'path="/metrics' not in text
    # El scrape tampoco debe alterar el JSON de /metrics.
    assert PROMETHEUS_PATH not in client.get("/metrics").json()["requests"]["by_path"]


def test_unknown_urls_share_one_label(client):
    before = _requests("unmatched", "404", method="GET")
    client.get("/no-existe-1")
    client.get("/no-existe-2")
    assert _requests("unmatched", "404", method="GET") == before + 2
    assert "no-existe" not in client.get(PROMETHEUS_PATH).text


def test_model_not_loaded_is_visible(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as test_client:
        text = test_client.get(PROMETHEUS_PATH).text
    assert "churn_model_loaded 0.0" in text
    assert "churn_reference_rate NaN" in text


def test_latency_threshold_is_the_same_everywhere():
    """alerts.yml, log_analyzer y un corte del histograma deben coincidir."""
    threshold = float(re.search(r"\)\s*>\s*([\d.]+)\n\s+for:", ALERTS).group(1))
    assert threshold == pytest.approx(DEFAULT_MAX_P95_MS / 1000)
    assert threshold in LATENCY_BUCKETS


def test_alerts_and_dashboard_use_existing_metrics(client):
    """Renombrar una métrica no debe dejar paneles o alertas vacíos en silencio."""
    exposed = client.get(PROMETHEUS_PATH).text
    panels = json.loads(DASHBOARD.read_text(encoding="utf-8"))["panels"]
    exprs = "\n".join(t["expr"] for p in panels for t in p["targets"])
    used = set(re.findall(r"\b(?:http|churn)_[a-z_]+", exprs + ALERTS))
    assert len(panels) == 4
    assert used
    for name in used:
        assert f"\n{name}" in exposed, name
    for record in set(re.findall(r"churn:[\w:]+", exprs)):
        assert f"record: {record}" in ALERTS
