import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import ROOT
from .data_validation import EXPECTED_COLUMNS

FIELDS = EXPECTED_COLUMNS[:-1]
OPTIONS = {
    k: ["Yes", "No"]
    for k in FIELDS
    if k not in ["customerID", "tenure", "MonthlyCharges", "TotalCharges"]
}
OPTIONS.update(
    gender=["Female", "Male"],
    SeniorCitizen=["No", "Yes"],
    MultipleLines=["Yes", "No", "No phone service"],
    InternetService=["DSL", "Fiber optic", "No"],
    Contract=["Month-to-month", "One year", "Two year"],
    PaymentMethod=[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)
for k in FIELDS[9:15]:
    OPTIONS[k] = ["Yes", "No", "No internet service"]


def validate(frame):
    if set(frame) != set(FIELDS) or frame.empty or len(frame.columns) != len(FIELDS):
        raise ValueError(f"Eksik veya fazla sütun ya da boş tablo: {set(FIELDS) ^ set(frame)}")
    x = frame[FIELDS].copy().reset_index(drop=True)
    x["SeniorCitizen"] = x.SeniorCitizen.replace({0: "No", 1: "Yes", "0": "No", "1": "Yes"})
    bad = x.isna().any(axis=1) | x.customerID.astype(str).str.match(r"^[=+@-]|^\s*$")
    for k in ["tenure", "MonthlyCharges", "TotalCharges"]:
        x[k] = pd.to_numeric(x[k], errors="coerce")
        bad |= ~np.isfinite(x[k]) | (x[k] < 0)
    bad |= x.tenure % 1 != 0
    for k, values in OPTIONS.items():
        bad |= ~x[k].isin(values)
    for k in FIELDS[9:15]:
        bad |= (x.InternetService == "No") != (x[k] == "No internet service")
    bad |= (x.PhoneService == "No") != (x.MultipleLines == "No phone service")
    if bad.any():
        raise ValueError(f"Geçersiz CSV satırları: {(x.index[bad] + 2).tolist()[:30]}")
    return x


def load_model():
    folder = ROOT / "models"
    path = folder / "final_pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError("Model yok. python main.py --stage evaluate çalıştırın.")
    return joblib.load(path), json.loads((folder / "final_model_metadata.json").read_text())


def batch(frame, resource=None):
    x = validate(frame)
    model, meta = resource or load_model()
    p = model.predict_proba(x)[:, 1]
    return pd.DataFrame(
        {
            "customerID": x.customerID,
            "Kayıp": p,
            "Devam": 1 - p,
            "Sınıf": (p >= meta["threshold"]).astype(int),
            "Risk": np.select([p >= 0.65, p >= 0.35], ["Yüksek", "Orta"], "Düşük"),
            "Eşik": meta["threshold"],
            "Sürüm": meta["version"],
        }
    ).sort_values("Kayıp", ascending=False)


def predict_customer(input_path: Path, model_path=None):
    x = validate(pd.DataFrame([json.loads(input_path.read_text(encoding="utf-8"))]))
    if (
        model_path
        and Path(model_path).resolve() != (ROOT / "models/final_pipeline.joblib").resolve()
    ):
        raise ValueError("Yalnızca proje modeli kullanılabilir.")
    return batch(x).iloc[0].to_dict()
