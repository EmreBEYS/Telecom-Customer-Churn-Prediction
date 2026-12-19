import json

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from telecom_churn.prediction import predict_customer
from telecom_churn.xgboost_model import manual_boosting_example, model_parameters


def test_configured_xgboost_parameters():
    params = model_parameters()
    assert params["objective"] == "binary:logistic" and params["random_state"] == 42


def test_manual_example_has_eight_gradients():
    assert len(manual_boosting_example()["gradient"]) == 8


def test_manual_gradient_and_hessian():
    result = manual_boosting_example()
    assert np.allclose(result["gradient"][:4], 0.5)
    assert np.allclose(result["hessian"], 0.25)


def test_manual_leaf_weights_are_symmetric():
    left, right = manual_boosting_example()["weights"]
    assert left == -right and left < 0


def test_manual_split_gain_is_positive():
    assert manual_boosting_example()["gain"] > 0


def test_prediction_rejects_missing_fields(tmp_path):
    source = tmp_path / "customer.json"
    source.write_text(json.dumps({"customerID": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Eksik"):
        predict_customer(source, tmp_path / "absent.joblib")


def test_serialized_model_predictions_are_identical(tmp_path):
    model = DummyClassifier(strategy="prior").fit([[0], [1], [2]], [0, 1, 1])
    before = model.predict_proba([[3]])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    after = joblib.load(path).predict_proba([[3]])
    assert np.array_equal(before, after)

