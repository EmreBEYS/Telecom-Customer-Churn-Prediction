import numpy as np
import pandas as pd

from telecom_churn.preprocessing import build_preprocessor, clean_data, feature_columns, split_data


def frame(n=100):
    return pd.DataFrame(
        {
            "customerID": [f"C{i}" for i in range(n)],
            "tenure": np.arange(n),
            "MonthlyCharges": np.linspace(20, 100, n),
            "TotalCharges": [" " if i == 0 else str(i * 20) for i in range(n)],
            "Contract": ["Month-to-month", "One year"] * (n // 2),
            "Churn": ["No", "Yes"] * (n // 2),
            "SeniorCitizen": [0, 1] * (n // 2),
        }
    )


def test_total_charges_coerced_to_numeric():
    cleaned = clean_data(frame())
    assert cleaned["TotalCharges"].dtype.kind in "fc" and cleaned["TotalCharges"].isna().sum() == 1


def test_target_encoded_zero_one():
    assert set(clean_data(frame())["Churn"]) == {0, 1}


def test_senior_citizen_treated_as_category():
    assert set(clean_data(frame())["SeniorCitizen"]) == {"No", "Yes"}


def test_split_sizes_are_70_15_15():
    parts = split_data(frame())
    assert (len(parts.x_train), len(parts.x_validation), len(parts.x_test)) == (70, 15, 15)


def test_split_is_reproducible():
    a, b = split_data(frame()), split_data(frame())
    assert a.x_train.index.tolist() == b.x_train.index.tolist()


def test_customer_id_is_not_model_feature():
    numeric, categorical = feature_columns(clean_data(frame()).drop(columns=["Churn"]))
    assert "customerID" not in numeric + categorical


def test_unknown_category_is_accepted():
    cleaned = clean_data(frame())
    x = cleaned.drop(columns=["Churn"])
    processor = build_preprocessor(x)
    processor.fit(x.iloc[:80])
    altered = x.iloc[[80]].copy()
    altered["Contract"] = "Unknown contract"
    assert processor.transform(altered).shape[0] == 1
