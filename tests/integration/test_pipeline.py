import json

import pandas as pd
import pytest

from telecom_churn import final_evaluation as ev
from telecom_churn import optimization as opt
from telecom_churn import prediction as pr
from telecom_churn.config import ROOT
from telecom_churn.preprocessing import split_data


@pytest.fixture
def sample():
    data = pd.read_csv(ROOT / "examples/sample_customers.csv")
    x = pd.concat([data] * 60, ignore_index=True)
    x["customerID"] = [f"T{i}" for i in range(len(x))]
    x["Churn"] = ["Yes", "No", "Yes", "No", "No", "Yes"] * 30
    x["MonthlyCharges"] += x.index % 13
    return x


def test_fixture_training(sample, tmp_path, monkeypatch):
    s = split_data(sample)
    for module in [opt, ev]:
        monkeypatch.setattr(module, "M", tmp_path / "metrics")
        monkeypatch.setattr(module, "D", tmp_path / "models")
    monkeypatch.setattr(opt, "CFG", {"trials": 3, "n_iter": 1})
    monkeypatch.setattr(opt, "BOUNDS", {"n_estimators": [2, 6], "max_depth": [2, 3]})
    opt.optimize(s)
    opt.optimize(s)
    assert len(pd.read_csv(opt.M / "optuna_trials.csv")) == 3
    ev.evaluate(s)
    before = (opt.M / "final_metrics.json").read_bytes()
    ev.evaluate(s)
    assert before == (opt.M / "final_metrics.json").read_bytes()
    assert len(json.loads(before)["results"]) >= 11
    monkeypatch.setattr(pr, "ROOT", tmp_path)
    example = sample.drop(columns="Churn").iloc[:3]
    output = pr.batch(example)
    assert output.Kayıp.between(0, 1).all()
    path = tmp_path / "müşteri.json"
    path.write_text(example.iloc[0].to_json(), encoding="utf8")
    assert pr.predict_customer(path)["Kayıp"] == pytest.approx(output.loc[0, "Kayıp"])


def test_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        pr.load_model()


def test_disjoint(sample):
    s = split_data(sample)
    assert not set(s.x_train.index) & set(s.x_validation.index)
    assert not set(s.x_test.index) & (set(s.x_train.index) | set(s.x_validation.index))
