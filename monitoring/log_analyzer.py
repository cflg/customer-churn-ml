"""
Análisis de los logs JSON del servicio para monitoreo de software.

Responde "¿el servicio funciona?" a partir de los eventos que emite la API
(`service_startup`, `http_request`, `inference_prediction`, `validation_error`,
`inference_error`, `model_unavailable`, `unhandled_exception`) y evalúa reglas
de alerta simples sobre errores y latencia.

Uso (con el servicio corriendo en Docker Compose):
    docker compose logs --no-log-prefix churn-api | python -m monitoring.log_analyzer
    python -m monitoring.log_analyzer --input service.log --max-p95-ms 200

Código de salida: 0 si no hay alertas, 1 si alguna regla se dispara. Así puede
usarse desde cron o desde un paso de CI.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable

DEFAULT_MAX_ERROR_RATE_5XX = 0.01  # 1% de respuestas 5xx
DEFAULT_MAX_P95_MS = 200.0  # p95 de /predict en ms; mismo umbral que alerts.yml
DEFAULT_MAX_VALIDATION_RATE = 0.20  # 20% de requests rechazadas por contrato

# Consultas automáticas (healthcheck de Docker): contarlas diluye la tasa de error.
# Un /health con 503 igual se detecta por el evento `model_unavailable`.
OPERATIONAL_PATHS = frozenset({"/health", "/metrics"})

CRITICAL_EVENTS = ("startup_error", "model_unavailable", "unhandled_exception")


@dataclass(frozen=True)
class AlertThresholds:
    max_error_rate_5xx: float = DEFAULT_MAX_ERROR_RATE_5XX
    max_p95_ms: float = DEFAULT_MAX_P95_MS
    max_validation_rate: float = DEFAULT_MAX_VALIDATION_RATE


def parse_log_lines(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Extrae los registros JSON; ignora líneas de uvicorn u otro texto plano."""
    records = []
    for line in lines:
        line = line.strip()
        start = line.find("{")
        if start == -1:
            continue
        try:
            record = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and "event" in record:
            records.append(record)
    return records


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[rank - 1]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Resume disponibilidad, errores, latencia y salidas del modelo."""
    events = Counter(r["event"] for r in records)
    http = [
        r
        for r in records
        if r["event"] == "http_request" and r.get("path") not in OPERATIONAL_PATHS
    ]
    status = Counter(str(r.get("status_code")) for r in http)
    predict_latencies = [
        float(r["latency_ms"])
        for r in http
        if r.get("path") == "/predict" and "latency_ms" in r
    ]
    inference_ms = [
        float(r["inference_ms"])
        for r in records
        if r["event"] == "inference_prediction" and "inference_ms" in r
    ]
    predictions = [r for r in records if r["event"] == "inference_prediction"]
    model_versions = sorted(
        {str(r["model_version"]) for r in records if r.get("model_version")}
    )

    total = len(http)
    errors_5xx = sum(n for code, n in status.items() if code.startswith("5"))
    errors_4xx = sum(n for code, n in status.items() if code.startswith("4"))
    validation = events.get("validation_error", 0)
    n_pred = len(predictions)

    timestamps = sorted(r["timestamp"] for r in records if r.get("timestamp"))

    return {
        "period": {
            "first": timestamps[0] if timestamps else None,
            "last": timestamps[-1] if timestamps else None,
        },
        "events": dict(events),
        "service_starts": events.get("service_startup", 0),
        "model_versions": model_versions,
        "requests": {
            "total": total,
            "by_status_code": dict(status),
            "errors_4xx": errors_4xx,
            "errors_5xx": errors_5xx,
            "error_rate_5xx": round(errors_5xx / total, 4) if total else 0.0,
            "validation_errors": validation,
            "validation_rate": round(validation / total, 4) if total else 0.0,
        },
        "predict_latency_ms": {
            "count": len(predict_latencies),
            "p50": _percentile(predict_latencies, 50),
            "p95": _percentile(predict_latencies, 95),
            "p99": _percentile(predict_latencies, 99),
            "max": max(predict_latencies) if predict_latencies else 0.0,
        },
        "inference_ms_p95": _percentile(inference_ms, 95),
        "predictions": {
            "total": n_pred,
            "churn_rate": (
                round(sum(r.get("prediction") == "Yes" for r in predictions) / n_pred, 4)
                if n_pred
                else 0.0
            ),
            "by_risk_level": dict(Counter(r.get("risk_level") for r in predictions)),
            "mean_probability": (
                round(sum(float(r.get("probability", 0)) for r in predictions) / n_pred, 4)
                if n_pred
                else 0.0
            ),
        },
    }


def evaluate_alerts(
    summary: dict[str, Any], thresholds: AlertThresholds = AlertThresholds()
) -> list[str]:
    """Aplica reglas simples y devuelve la lista de alertas disparadas."""
    alerts = []
    events = summary["events"]
    req = summary["requests"]

    for event in CRITICAL_EVENTS:
        if events.get(event):
            alerts.append(f"CRITICAL: {events[event]} evento(s) '{event}'")

    if summary["service_starts"] > 1:
        alerts.append(
            f"WARNING: el servicio se inició {summary['service_starts']} veces "
            "(posibles reinicios del contenedor)"
        )

    if req["error_rate_5xx"] > thresholds.max_error_rate_5xx:
        alerts.append(
            f"CRITICAL: tasa de errores 5xx {req['error_rate_5xx']:.2%} "
            f"> umbral {thresholds.max_error_rate_5xx:.2%}"
        )

    if req["validation_rate"] > thresholds.max_validation_rate:
        alerts.append(
            f"WARNING: {req['validation_rate']:.2%} de requests rechazadas por "
            f"contrato (> {thresholds.max_validation_rate:.2%}); revisar el cliente "
            "que consume la API o cambios en el formato de los datos"
        )

    p95 = summary["predict_latency_ms"]["p95"]
    if p95 > thresholds.max_p95_ms:
        alerts.append(
            f"WARNING: latencia p95 de /predict {p95:.1f} ms "
            f"> umbral {thresholds.max_p95_ms:.0f} ms"
        )

    if len(summary["model_versions"]) > 1:
        alerts.append(
            "INFO: se observaron varias versiones de modelo en el período: "
            + ", ".join(summary["model_versions"])
        )
    return alerts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--input",
        type=Path,
        help="Archivo de logs (por defecto lee de stdin)",
    )
    parser.add_argument("--max-error-rate", type=float, default=DEFAULT_MAX_ERROR_RATE_5XX)
    parser.add_argument("--max-p95-ms", type=float, default=DEFAULT_MAX_P95_MS)
    parser.add_argument(
        "--max-validation-rate", type=float, default=DEFAULT_MAX_VALIDATION_RATE
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Ruta opcional para guardar el resumen y las alertas en JSON",
    )
    args = parser.parse_args()

    if args.input:
        with open(args.input, encoding="utf-8") as f:
            records = parse_log_lines(f)
    else:
        records = parse_log_lines(sys.stdin)

    summary = summarize(records)
    alerts = evaluate_alerts(
        summary,
        AlertThresholds(
            max_error_rate_5xx=args.max_error_rate,
            max_p95_ms=args.max_p95_ms,
            max_validation_rate=args.max_validation_rate,
        ),
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print()
    if alerts:
        print("ALERTAS:")
        for alert in alerts:
            print(f"  - {alert}")
    else:
        print("Sin alertas: servicio operando dentro de los umbrales.")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "alerts": alerts}, f, indent=2, ensure_ascii=False)

    return 1 if alerts else 0


if __name__ == "__main__":
    sys.exit(main())
