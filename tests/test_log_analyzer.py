"""Tests del análisis de logs y reglas de alerta del servicio."""
import json

from monitoring.log_analyzer import (
    AlertThresholds,
    evaluate_alerts,
    parse_log_lines,
    summarize,
)


def _line(event: str, **fields) -> str:
    return json.dumps({"timestamp": "2026-11-24T22:00:00+00:00", "event": event, **fields})


def _healthy_logs(n: int = 20) -> list[str]:
    lines = [_line("service_startup", model_version="1")]
    for i in range(n):
        lines.append(
            _line(
                "inference_prediction",
                request_id=f"r{i}",
                prediction="Yes" if i % 2 else "No",
                probability=0.7 if i % 2 else 0.2,
                risk_level="HIGH" if i % 2 else "LOW",
                model_version="1",
                inference_ms=3.0,
            )
        )
        lines.append(
            _line("http_request", path="/predict", status_code=200, latency_ms=10.0 + i)
        )
    return lines


def test_parse_ignores_non_json_and_compose_prefix():
    lines = [
        "INFO:     Uvicorn running on http://0.0.0.0:8000",
        "customer-churn-api  | " + _line("http_request", path="/health", status_code=200, latency_ms=1),
        "{not json",
    ]
    records = parse_log_lines(lines)
    assert len(records) == 1
    assert records[0]["path"] == "/health"


def test_summary_of_healthy_service_has_no_alerts():
    summary = summarize(parse_log_lines(_healthy_logs()))
    assert summary["requests"]["total"] == 20
    assert summary["requests"]["error_rate_5xx"] == 0.0
    assert summary["predictions"]["churn_rate"] == 0.5
    assert summary["predict_latency_ms"]["p50"] == 19.0
    assert summary["model_versions"] == ["1"]
    assert evaluate_alerts(summary) == []


def test_alerts_on_errors_latency_and_restarts():
    lines = _healthy_logs()
    lines.append(_line("service_startup", model_version="1"))
    lines.append(_line("http_request", path="/predict", status_code=500, latency_ms=900.0))
    lines.append(_line("inference_error", request_id="rx", error="boom"))
    lines.append(_line("unhandled_exception", request_id="ry", error="boom"))

    summary = summarize(parse_log_lines(lines))
    alerts = evaluate_alerts(summary, AlertThresholds(max_p95_ms=25.0))
    joined = "\n".join(alerts)
    assert "unhandled_exception" in joined
    assert "5xx" in joined
    assert "latencia p95" in joined
    assert "se inició 2 veces" in joined


def test_alert_on_high_validation_rate():
    lines = []
    for i in range(10):
        lines.append(_line("validation_error", request_id=f"v{i}", path="/predict"))
        lines.append(_line("http_request", path="/predict", status_code=422, latency_ms=2.0))
    summary = summarize(parse_log_lines(lines))
    alerts = evaluate_alerts(summary)
    assert any("rechazadas por contrato" in a for a in alerts)


def test_health_checks_do_not_dilute_error_rate():
    lines = [_line("http_request", path="/health", status_code=200, latency_ms=1.0)] * 990
    lines += [_line("http_request", path="/predict", status_code=200, latency_ms=5.0)] * 5
    lines += [_line("http_request", path="/predict", status_code=500, latency_ms=5.0)] * 5
    summary = summarize(parse_log_lines(lines))
    assert summary["requests"]["total"] == 10
    assert summary["requests"]["error_rate_5xx"] == 0.5
