import pandas as pd

from telecom_churn.eda import categorical_tests, cramers_v, numeric_summary


def test_cramers_v_detects_perfect_association():
    a = pd.Series(["a", "a", "b", "b"] * 20)
    b = pd.Series(["x", "x", "y", "y"] * 20)
    assert cramers_v(a, b) > 0.95


def test_cramers_v_constant_is_zero():
    assert cramers_v(pd.Series(["a"] * 10), pd.Series([0, 1] * 5)) == 0


def test_numeric_summary_contains_shape_statistics():
    result = numeric_summary(pd.DataFrame({"x": [1, 2, 3, 4]}))
    assert {"mean", "50%", "skewness", "kurtosis"} <= set(result.columns)


def test_categorical_tests_omit_identifier():
    frame = pd.DataFrame(
        {"customerID": ["a", "b", "c", "d"], "Plan": ["A", "A", "B", "B"], "Churn": [0, 0, 1, 1]}
    )
    result = categorical_tests(frame)
    assert result["feature"].tolist() == ["Plan"]
