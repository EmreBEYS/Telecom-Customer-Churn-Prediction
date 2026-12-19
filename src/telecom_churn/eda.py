"""Statistical exploration restricted to the training partition."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def numeric_summary(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.select_dtypes(include=np.number)
    summary = numeric.describe(percentiles=[0.25, 0.5, 0.75]).T
    summary["skewness"] = numeric.skew()
    summary["kurtosis"] = numeric.kurtosis()
    return summary


def cramers_v(left: pd.Series, right: pd.Series) -> float:
    table = pd.crosstab(left, right)
    if table.empty or min(table.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    phi2 = chi2 / n
    rows, cols = table.shape
    corrected = max(0.0, phi2 - ((cols - 1) * (rows - 1)) / max(n - 1, 1))
    rows_c = rows - ((rows - 1) ** 2) / max(n - 1, 1)
    cols_c = cols - ((cols - 1) ** 2) / max(n - 1, 1)
    denominator = min(cols_c - 1, rows_c - 1)
    return float(np.sqrt(corrected / denominator)) if denominator > 0 else 0.0


def categorical_tests(frame: pd.DataFrame, target: str = "Churn") -> pd.DataFrame:
    rows = []
    for column in frame.select_dtypes(exclude=np.number).columns:
        if column in {target, "customerID"}:
            continue
        table = pd.crosstab(frame[column], frame[target])
        chi2, p_value, _, expected = chi2_contingency(table)
        rows.append(
            {
                "feature": column,
                "chi2": chi2,
                "p_value": p_value,
                "cramers_v": cramers_v(frame[column], frame[target]),
                "min_expected_frequency": float(expected.min()),
            }
        )
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False)
