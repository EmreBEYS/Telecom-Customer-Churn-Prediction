from telecom_churn.calibration import reliability
from telecom_churn.threshold_analysis import sweep


def test_threshold_grid():
    out = sweep([0, 1], [0.2, 0.4])
    assert len(out) == 17 and out.f2.max() == 1 and out.iloc[-1].fnr == 1


def test_perfect_calibration():
    assert reliability([0, 1], [0, 1]).brier.max() == 0
