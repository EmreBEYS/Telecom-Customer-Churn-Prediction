import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


def reliability(y, p):
    observed, expected = calibration_curve(y, p, n_bins=10)
    return pd.DataFrame(
        {"observed": observed, "expected": expected, "brier": brier_score_loss(y, p)}
    )
