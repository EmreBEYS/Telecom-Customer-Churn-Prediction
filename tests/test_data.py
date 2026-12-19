import pandas as pd
import pytest

from telecom_churn.data_loader import profile_data
from telecom_churn.data_validation import EXPECTED_COLUMNS, assert_valid, validate_schema


def sample_frame() -> pd.DataFrame:
    row = {column: "No" for column in EXPECTED_COLUMNS}
    row.update(
        customerID="0001-AA",
        SeniorCitizen=0,
        tenure=1,
        MonthlyCharges=20.0,
        TotalCharges="20",
        Churn="No",
    )
    return pd.DataFrame([row])


def test_expected_schema_has_21_columns():
    assert len(EXPECTED_COLUMNS) == 21


def test_valid_sample_schema_without_row_constraint():
    assert validate_schema(sample_frame(), strict_rows=False) == []


def test_invalid_target_is_reported():
    frame = sample_frame()
    frame.loc[0, "Churn"] = "Maybe"
    assert any("Yes/No" in item for item in validate_schema(frame, strict_rows=False))


def test_duplicate_customer_id_is_reported():
    frame = pd.concat([sample_frame(), sample_frame()], ignore_index=True)
    assert any("benzersiz" in item for item in validate_schema(frame, strict_rows=False))


def test_assert_valid_raises():
    with pytest.raises(ValueError):
        assert_valid(sample_frame(), strict_rows=True)


def test_profile_reports_shape_and_target():
    profile = profile_data(sample_frame())
    assert profile["rows"] == 1 and profile["columns"] == 21
    assert profile["churn_counts"] == {"No": 1}
