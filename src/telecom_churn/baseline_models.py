"""Train and compare seven reference classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .evaluation import classification_metrics
from .preprocessing import build_preprocessor


def estimators(random_state: int = 42) -> dict[str, object]:
    return {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=random_state),
        "decision_tree": DecisionTreeClassifier(max_depth=6, random_state=random_state),
        "random_forest": RandomForestClassifier(
            n_estimators=250, n_jobs=4, random_state=random_state
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_state),
        "knn": KNeighborsClassifier(n_neighbors=15),
        "gaussian_nb": GaussianNB(),
    }


def train_baselines(x_train, y_train, x_validation, y_validation, output: Path) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }
    for name, model in estimators().items():
        scale = name in {"logistic_regression", "knn", "gaussian_nb"}
        pipeline = Pipeline(
            [("preprocessor", build_preprocessor(x_train, scale)), ("model", clone(model))]
        )
        started = perf_counter()
        cv_result = cross_validate(pipeline, x_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        pipeline.fit(x_train, y_train)
        training_seconds = perf_counter() - started
        predict_started = perf_counter()
        probability = pipeline.predict_proba(x_validation)[:, 1]
        metrics = classification_metrics(y_validation, probability)
        metrics.update(
            {
                "model": name,
                "training_seconds": training_seconds,
                "prediction_seconds": perf_counter() - predict_started,
            }
        )
        for metric in scoring:
            metrics[f"cv_{metric}_mean"] = float(cv_result[f"test_{metric}"].mean())
            metrics[f"cv_{metric}_std"] = float(cv_result[f"test_{metric}"].std())
        rows.append(metrics)
        joblib.dump(pipeline, output / f"{name}.joblib")
    result = pd.DataFrame(rows).sort_values("average_precision", ascending=False)
    metrics_dir = output.parent / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(metrics_dir / "baseline_metrics.csv", index=False)
    (metrics_dir / "baseline_metrics.json").write_text(
        json.dumps(result.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    return result
