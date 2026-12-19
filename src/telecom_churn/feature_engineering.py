"""Domain features implemented as an sklearn-compatible transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


class TelecomFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add ten deterministic customer-behaviour features without using the target."""

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> TelecomFeatureEngineer:
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        frame = x.copy()
        tenure = pd.to_numeric(frame["tenure"], errors="coerce")
        total = pd.to_numeric(frame["TotalCharges"], errors="coerce")
        monthly = pd.to_numeric(frame["MonthlyCharges"], errors="coerce")
        frame["TenureGroup"] = pd.cut(
            tenure,
            [-1, 12, 24, 36, 48, 60, np.inf],
            labels=["0-12", "13-24", "25-36", "37-48", "49-60", "61+"],
        ).astype("object")
        present = [column for column in SERVICE_COLUMNS if column in frame]
        frame["TotalServices"] = (frame[present] == "Yes").sum(axis=1)
        frame["AverageMonthlySpend"] = total.div(tenure.replace(0, np.nan)).fillna(monthly)
        frame["HasSecurityService"] = (frame["OnlineSecurity"] == "Yes").astype(int)
        frame["HasStreamingService"] = (
            (frame["StreamingTV"] == "Yes") | (frame["StreamingMovies"] == "Yes")
        ).astype(int)
        frame["HasSupportService"] = (frame["TechSupport"] == "Yes").astype(int)
        frame["IsMonthToMonth"] = (frame["Contract"] == "Month-to-month").astype(int)
        frame["IsAutomaticPayment"] = (
            frame["PaymentMethod"].astype(str).str.contains("automatic", case=False).astype(int)
        )
        frame["ChargesPerService"] = monthly.div(frame["TotalServices"].replace(0, 1))
        frame["BillingDifference"] = total - monthly * tenure
        numeric = frame.select_dtypes(include=np.number)
        if not np.isfinite(numeric.fillna(0).to_numpy()).all():
            raise ValueError("Feature engineering sonsuz değer üretti.")
        return frame
