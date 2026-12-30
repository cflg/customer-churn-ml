"""
Simula tráfico de producción contra la API enviando filas del lote actual.

Sirve para alimentar los logs, `GET /metrics` y el log de predicciones
(`PREDICTION_LOG_PATH`) con datos que la API realmente procesó, y después
analizarlos con `monitoring.log_analyzer` y `monitoring.drift_report`.

Uso:
    python -m monitoring.simulate_traffic --url http://localhost:8000 --n 500
    python -m monitoring.simulate_traffic --invalid-share 0.05
    python -m monitoring.simulate_traffic --n 2000 --rate 5   # tráfico sostenido

Solo usa la biblioteca estándar para poder correrse desde cualquier host.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

from src.config import FEATURE_COLUMNS, ROOT_DIR

DEFAULT_CURRENT_PATH = ROOT_DIR / "data" / "production" / "customer_churn_current.csv"


def row_to_payload(row: pd.Series) -> dict:
    """Convierte una fila del CSV al contrato de /predict (NaN -> None)."""
    payload = {}
    for col in FEATURE_COLUMNS:
        value = row[col]
        if col == "TotalCharges":
            value = pd.to_numeric(value, errors="coerce")
        if isinstance(value, float) and math.isnan(value):
            value = None
        elif hasattr(value, "item"):
            value = value.item()
        payload[col] = value
    return payload


def corrupt(payload: dict, rng: random.Random) -> dict:
    """Genera un payload inválido para ejercitar el camino de error 422."""
    bad = dict(payload)
    field, value = rng.choice(
        [("tenure", -5), ("Contract", "Weekly"), ("MonthlyCharges", "n/a")]
    )
    bad[field] = value
    return bad


def post_json(url: str, payload: dict, request_id: str, timeout: float) -> tuple[int, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "X-Request-ID": request_id},
        method="POST",
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
    except urllib.error.HTTPError as exc:
        status = exc.code
    return status, (time.perf_counter() - start) * 1000


def main() -> int:
    parser = argparse.ArgumentParser(description="Simula tráfico contra /predict.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--input", type=Path, default=DEFAULT_CURRENT_PATH)
    parser.add_argument("--n", type=int, default=500, help="Cantidad de requests")
    parser.add_argument(
        "--invalid-share",
        type=float,
        default=0.02,
        help="Proporción de payloads inválidos a enviar",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=0.0,
        help="Requests por segundo (0 = lo más rápido posible)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    df = pd.read_csv(args.input)
    sample = df.sample(n=min(args.n, len(df)), random_state=args.seed)
    predict_url = args.url.rstrip("/") + "/predict"

    statuses: dict[int, int] = {}
    latencies = []
    start = time.monotonic()
    for i, (_, row) in enumerate(sample.iterrows()):
        if args.rate > 0:
            time.sleep(max(0.0, start + i / args.rate - time.monotonic()))
        payload = row_to_payload(row)
        if rng.random() < args.invalid_share:
            payload = corrupt(payload, rng)
        request_id = f"sim-{row.get('customerID', i)}"
        try:
            status, latency = post_json(predict_url, payload, request_id, args.timeout)
        except urllib.error.URLError as exc:
            print(f"No se pudo conectar con {predict_url}: {exc.reason}", file=sys.stderr)
            return 2
        statuses[status] = statuses.get(status, 0) + 1
        latencies.append(latency)

    latencies.sort()
    p95 = latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)] if latencies else 0.0
    print(f"Requests enviadas: {len(latencies)}")
    print(f"Respuestas por status: {dict(sorted(statuses.items()))}")
    print(f"Latencia cliente p95: {p95:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
