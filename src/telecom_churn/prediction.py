"""Single-customer inference with configurable demonstration risk bands."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


def predict_customer(
    input_path: Path, model_path: Path, medium: float = 0.35, high: float = 0.65
) -> dict:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    required = {"customerID", "tenure", "MonthlyCharges", "TotalCharges"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"Eksik alanlar: {sorted(missing)}")
    pipeline = joblib.load(model_path)
    probability = float(pipeline.predict_proba(pd.DataFrame([payload]))[0, 1])
    risk = "High" if probability >= high else "Medium" if probability >= medium else "Low"
    return {
        "Customer ID": payload["customerID"],
        "Churn Probability": probability,
        "Retention Probability": 1 - probability,
        "Predicted Class": int(probability >= 0.5),
        "Risk Level": risk,
        "Model Version": "0.6.0",
    }
