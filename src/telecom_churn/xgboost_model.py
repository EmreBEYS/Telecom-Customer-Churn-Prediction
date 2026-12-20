"""Four controlled XGBoost experiments and model persistence."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import ROOT
from .evaluation import classification_metrics
from .feature_engineering import TelecomFeatureEngineer
from .preprocessing import build_preprocessor


class FoldWeightedXGB(XGBClassifier):
    def fit(self, X, y, **kwargs):
        counts = np.bincount(y)
        self.set_params(scale_pos_weight=float(counts[0] / counts[1]))
        return super().fit(X, y, **kwargs)


def model_parameters() -> dict:
    with (ROOT / "configs" / "models.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)["xgboost"]


def make_pipeline(
    x_train: pd.DataFrame, *, extended: bool, weighted: bool, y_train=None, default: bool = False
) -> Pipeline:
    prepared = TelecomFeatureEngineer().fit_transform(x_train) if extended else x_train
    steps = []
    if extended:
        steps.append(("features", TelecomFeatureEngineer()))
    steps.append(("preprocessor", build_preprocessor(prepared, scale_numeric=False)))
    parameters = (
        {"random_state": 42, "tree_method": "hist", "n_jobs": 4, "eval_metric": "logloss"}
        if default
        else model_parameters()
    )
    classifier = FoldWeightedXGB if weighted else XGBClassifier
    steps.append(("model", classifier(**parameters)))
    return Pipeline(steps)


def run_experiments(x_train, y_train, x_validation, y_validation, output: Path) -> pd.DataFrame:
    definitions = [
        ("default_original", False, False, True),
        ("configured_original", False, False, False),
        ("configured_extended", True, False, False),
        ("weighted_extended", True, True, False),
    ]
    rows, fitted = [], {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, extended, weighted, default in definitions:
        pipeline = make_pipeline(
            x_train, extended=extended, weighted=weighted, y_train=y_train, default=default
        )
        started = perf_counter()
        cv_result = cross_validate(
            pipeline, x_train, y_train, cv=cv, scoring="average_precision", n_jobs=1
        )
        pipeline.fit(x_train, y_train)
        training_seconds = perf_counter() - started
        predict_started = perf_counter()
        probability = pipeline.predict_proba(x_validation)[:, 1]
        metrics = classification_metrics(y_validation, probability)
        metrics.update(
            {
                "experiment": name,
                "training_seconds": training_seconds,
                "prediction_seconds": perf_counter() - predict_started,
                "cv_average_precision_mean": float(cv_result["test_score"].mean()),
                "cv_average_precision_std": float(cv_result["test_score"].std()),
            }
        )
        rows.append(metrics)
        fitted[name] = pipeline
    result = pd.DataFrame(rows).sort_values("average_precision", ascending=False)
    best_name = result.iloc[0]["experiment"]
    best = fitted[best_name]
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, output / "xgboost_pipeline.joblib")
    joblib.dump(best[:-1], output / "preprocessor.joblib")
    best.named_steps["model"].save_model(output / "xgboost_model.json")
    preprocessor = best.named_steps["preprocessor"]
    features = preprocessor.get_feature_names_out().tolist()
    (output / "feature_names.json").write_text(
        json.dumps(features, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metadata = {
        "model_version": "0.6.0",
        "selected_experiment": best_name,
        "threshold": 0.5,
        "test_set_used": False,
    }
    (output / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics_dir = output.parent / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(metrics_dir / "xgboost_metrics.csv", index=False)
    (metrics_dir / "xgboost_metrics.json").write_text(
        json.dumps(result.to_dict("records"), indent=2), encoding="utf-8"
    )
    return result


def manual_boosting_example(labels=(0, 0, 0, 0, 1, 1, 1, 1), reg_lambda: float = 1.0) -> dict:
    """Verify the first logistic boosting step from an initial probability of 0.5."""
    y = np.asarray(labels, dtype=float)
    probability = np.full_like(y, 0.5)
    gradient = probability - y
    hessian = probability * (1 - probability)
    left, right = np.arange(len(y)) < len(y) // 2, np.arange(len(y)) >= len(y) // 2
    weight_left = -gradient[left].sum() / (hessian[left].sum() + reg_lambda)
    weight_right = -gradient[right].sum() / (hessian[right].sum() + reg_lambda)
    gain = 0.5 * (
        gradient[left].sum() ** 2 / (hessian[left].sum() + reg_lambda)
        + gradient[right].sum() ** 2 / (hessian[right].sum() + reg_lambda)
        - gradient.sum() ** 2 / (hessian.sum() + reg_lambda)
    )
    return {
        "gradient": gradient,
        "hessian": hessian,
        "weights": (weight_left, weight_right),
        "gain": float(gain),
    }
