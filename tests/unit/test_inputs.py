import pandas as pd
import pytest

from telecom_churn.config import ROOT
from telecom_churn.prediction import FIELDS, OPTIONS, validate


@pytest.fixture
def data():
    return pd.read_csv(ROOT / "examples/sample_customers.csv")


@pytest.mark.parametrize("field", FIELDS)
def test_missing(data, field):
    with pytest.raises(ValueError):
        validate(data.drop(columns=field))


@pytest.mark.parametrize("field", OPTIONS)
def test_category(data, field):
    data[field] = "?"
    with pytest.raises(ValueError):
        validate(data)


@pytest.mark.parametrize("field", ["MonthlyCharges", "TotalCharges", "tenure"])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_amounts(data, field, value):
    data[field] = value
    with pytest.raises(ValueError):
        validate(data)


def test_order(data):
    pd.testing.assert_frame_equal(validate(data), validate(data[data.columns[::-1]]))


def test_zero(data):
    data.tenure = 0
    assert validate(data).tenure.eq(0).all()


def test_empty(data):
    with pytest.raises(ValueError):
        validate(data.head(0))


def test_extra(data):
    with pytest.raises(ValueError):
        validate(data.assign(Churn=1))


def test_dependency(data):
    with pytest.raises(ValueError):
        validate(data.assign(InternetService="No"))
