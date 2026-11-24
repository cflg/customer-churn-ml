"""Métricas operativas en memoria y registro de predicciones para monitoreo.

- `ServiceMetrics` acumula contadores de requests, errores, latencias y
  distribución de predicciones desde que arrancó el proceso. Se exponen en
  `GET /metrics` para responder "¿el servicio funciona?" sin depender de una
  plataforma externa de observabilidad.
- `PredictionLogger` (opcional, activado con `PREDICTION_LOG_PATH`) guarda en
  JSONL las features recibidas y la salida del modelo de cada inferencia, de
  modo que el lote realmente servido pueda compararse contra la referencia con
  Evidently (`python -m monitoring.drift_report --current <archivo>.jsonl`).
"""
from collections import Counter, deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

LATENCY_WINDOW = 1000  # cantidad de requests recientes usadas para percentiles
# Solo se mide latencia de inferencia: los health checks periódicos de Docker
# son triviales y diluirían los percentiles.
LATENCY_TRACKED_PATHS = frozenset({"/predict"})


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Percentil por método nearest-rank sobre una lista ya ordenada."""
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(pct / 100.0 * len(sorted_values)))
    return sorted_values[rank - 1]


class ServiceMetrics:
    """Contadores thread-safe de operación del servicio y salidas del modelo."""

    def __init__(self, latency_window: int = LATENCY_WINDOW) -> None:
        self._lock = threading.Lock()
        self._latency_window = latency_window
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.started_at = time.time()
            self.requests_total = 0
            self.status_codes: Counter[str] = Counter()
            self.paths: Counter[str] = Counter()
            self.latencies_ms: deque[float] = deque(maxlen=self._latency_window)
            self.predictions: Counter[str] = Counter()
            self.risk_levels: Counter[str] = Counter()
            self.probability_sum = 0.0

    def record_request(self, path: str, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self.requests_total += 1
            self.status_codes[str(status_code)] += 1
            self.paths[path] += 1
            if path in LATENCY_TRACKED_PATHS:
                self.latencies_ms.append(latency_ms)

    def record_prediction(
        self, prediction: str, probability: float, risk_level: str
    ) -> None:
        with self._lock:
            self.predictions[prediction] += 1
            self.risk_levels[risk_level] += 1
            self.probability_sum += probability

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total = self.requests_total
            client_errors = sum(
                n for code, n in self.status_codes.items() if code.startswith("4")
            )
            server_errors = sum(
                n for code, n in self.status_codes.items() if code.startswith("5")
            )
            latencies = sorted(self.latencies_ms)
            n_pred = sum(self.predictions.values())
            return {
                "uptime_seconds": round(time.time() - self.started_at, 1),
                "requests": {
                    "total": total,
                    "by_status_code": dict(self.status_codes),
                    "by_path": dict(self.paths),
                    "client_errors_4xx": client_errors,
                    "server_errors_5xx": server_errors,
                    "error_rate_5xx": round(server_errors / total, 4) if total else 0.0,
                },
                "predict_latency_ms": {
                    "window_size": len(latencies),
                    "p50": _percentile(latencies, 50),
                    "p95": _percentile(latencies, 95),
                    "p99": _percentile(latencies, 99),
                    "max": latencies[-1] if latencies else 0.0,
                },
                "predictions": {
                    "total": n_pred,
                    "by_class": dict(self.predictions),
                    "by_risk_level": dict(self.risk_levels),
                    "churn_rate": (
                        round(self.predictions.get("Yes", 0) / n_pred, 4)
                        if n_pred
                        else 0.0
                    ),
                    "mean_probability": (
                        round(self.probability_sum / n_pred, 4) if n_pred else 0.0
                    ),
                },
            }


class PredictionLogger:
    """Agrega una línea JSON por inferencia a un archivo (JSONL)."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "PredictionLogger":
        return cls(os.getenv("PREDICTION_LOG_PATH") or None)

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def log(
        self,
        request_id: str,
        model_version: str,
        features: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        if not self.path:
            return
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "model_version": model_version,
            **features,
            "prediction": result["prediction"],
            "probability": result["probability"],
            "risk_level": result["risk_level"],
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
