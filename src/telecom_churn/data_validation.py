"""Dataset schema validation."""

from __future__ import annotations

import pandas as pd

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def validate_schema(frame: pd.DataFrame, strict_rows: bool = True) -> list[str]:
    errors: list[str] = []
    if list(frame.columns) != EXPECTED_COLUMNS:
        errors.append("Sütun şeması beklenen IBM Telco şemasıyla eşleşmiyor.")
    if strict_rows and len(frame) != 7043:
        errors.append(f"Beklenen 7043 satır yerine {len(frame)} satır bulundu.")
    if "customerID" in frame and frame["customerID"].duplicated().any():
        errors.append("customerID benzersiz değil.")
    if "Churn" in frame and not set(frame["Churn"].dropna().unique()) <= {"Yes", "No"}:
        errors.append("Churn yalnızca Yes/No içermeli.")
    return errors


def assert_valid(frame: pd.DataFrame, strict_rows: bool = True) -> None:
    errors = validate_schema(frame, strict_rows)
    if errors:
        raise ValueError(" ".join(errors))
