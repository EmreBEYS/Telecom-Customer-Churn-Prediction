import numpy as np

from telecom_churn.baseline_models import estimators
from telecom_churn.evaluation import classification_metrics


def test_seven_baselines_are_defined():
    assert len(estimators()) == 7


def test_metric_probability_bounds():
    metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "specificity",
    ]:
        assert 0 <= metrics[key] <= 1


def test_perfect_predictions_have_perfect_metrics():
    metrics = classification_metrics([0, 1], [0.01, 0.99])
    assert metrics["accuracy"] == metrics["f1"] == metrics["roc_auc"] == 1


def test_confusion_counts_are_correct():
    metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8])
    assert [metrics[k] for k in ["tn", "fp", "fn", "tp"]] == [1, 1, 1, 1]


def test_threshold_changes_recall():
    low = classification_metrics([0, 1, 1], [0.1, 0.4, 0.6], 0.3)
    high = classification_metrics([0, 1, 1], [0.1, 0.4, 0.6], 0.7)
    assert low["recall"] > high["recall"]


def test_log_loss_is_finite():
    assert np.isfinite(classification_metrics([0, 1], [0.25, 0.75])["log_loss"])
