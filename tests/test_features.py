import numpy as np
import pandas as pd

from telecom_churn.feature_engineering import TelecomFeatureEngineer


def row(tenure=10, total="500"):
    return pd.DataFrame(
        [
            {
                "tenure": tenure,
                "TotalCharges": total,
                "MonthlyCharges": 50,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaymentMethod": "Bank transfer (automatic)",
            }
        ]
    )


def test_transformer_adds_ten_features():
    source = row()
    transformed = TelecomFeatureEngineer().fit_transform(source)
    assert len(set(transformed.columns) - set(source.columns)) == 10


def test_zero_tenure_is_safe():
    transformed = TelecomFeatureEngineer().transform(row(0, " "))
    assert np.isfinite(transformed.select_dtypes("number").fillna(0).to_numpy()).all()


def test_total_services_counts_yes_only():
    assert TelecomFeatureEngineer().transform(row()).loc[0, "TotalServices"] == 4


def test_average_spend_formula():
    assert TelecomFeatureEngineer().transform(row()).loc[0, "AverageMonthlySpend"] == 50


def test_boolean_business_features():
    result = TelecomFeatureEngineer().transform(row()).iloc[0]
    assert (
        result["HasSecurityService"] == result["HasSupportService"] == result["IsMonthToMonth"] == 1
    )


def test_target_is_never_required_or_created():
    assert "Churn" not in TelecomFeatureEngineer().transform(row()).columns
