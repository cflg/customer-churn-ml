"""Tests unitarios sobre las funciones de preparación y análisis de monitoreo/drift."""
import json

import pandas as pd

from monitoring.drift_report import (
    append_model_predictions,
    compute_feature_shift_summary,
    prepare_features,
)
from src.config import FEATURE_COLUMNS


def test_prepare_features_cleans_total_charges(valid_customer_payload):
    """prepare_features debe seleccionar FEATURE_COLUMNS y convertir espacios vacíos a NaN."""
    row_empty = dict(valid_customer_payload, customerID="CUST-1", TotalCharges=" ")
    df = pd.DataFrame([row_empty])
    cleaned = prepare_features(df)
    assert list(cleaned.columns) == FEATURE_COLUMNS
    assert pd.isna(cleaned.loc[0, "TotalCharges"])


def test_compute_feature_shift_summary(loaded_artifact, valid_customer_payload):
    """El resumen estadístico debe calcular diferencias numéricas y categóricas."""
    ref_row = dict(valid_customer_payload, tenure=36, MonthlyCharges=65.0)
    cur_row = dict(valid_customer_payload, tenure=12, MonthlyCharges=95.0)

    ref_df = append_model_predictions(
        prepare_features(pd.DataFrame([ref_row])), loaded_artifact.pipeline
    )
    cur_df = append_model_predictions(
        prepare_features(pd.DataFrame([cur_row])), loaded_artifact.pipeline
    )

    summary = compute_feature_shift_summary(ref_df, cur_df)
    assert summary["reference_rows"] == 1
    assert summary["current_rows"] == 1
    assert summary["numeric_shifts"]["tenure"]["abs_diff"] == -24.0
    assert summary["numeric_shifts"]["MonthlyCharges"]["abs_diff"] == 30.0


def test_load_batch_reads_prediction_log_jsonl(tmp_path, valid_customer_payload):
    """El lote actual puede venir del log JSONL que escribe la API."""
    from monitoring.drift_report import load_batch

    path = tmp_path / "predictions.jsonl"
    rows = [
        dict(valid_customer_payload, request_id=f"r{i}", prediction="No", probability=0.1)
        for i in range(3)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    df = load_batch(path)
    assert len(df) == 3
    assert list(prepare_features(df).columns) == FEATURE_COLUMNS


def test_prediction_drift_report_detects_shift(tmp_path):
    """Un cambio fuerte en las salidas del modelo debe marcarse como prediction drift."""
    from monitoring.drift_report import generate_prediction_drift_report

    ref = pd.DataFrame(
        {
            "predicted_probability": [0.1, 0.2, 0.15, 0.3, 0.25] * 40,
            "predicted_churn": ["No", "No", "No", "No", "Yes"] * 40,
        }
    )
    cur = pd.DataFrame(
        {
            "predicted_probability": [0.7, 0.8, 0.75, 0.9, 0.85] * 40,
            "predicted_churn": ["Yes", "Yes", "Yes", "Yes", "No"] * 40,
        }
    )
    summary = generate_prediction_drift_report(ref, cur, tmp_path)
    assert summary["prediction_drift"] is True
    assert summary["columns"]["predicted_probability"]["drift_detected"] is True
    assert (tmp_path / "prediction_drift_report.html").exists()
