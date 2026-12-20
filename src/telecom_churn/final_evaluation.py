import json
import pickle
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as sm
from sklearn.pipeline import make_pipeline

from .baseline_models import estimators
from .calibration import reliability
from .evaluation import classification_metrics
from .optimization import D, M, candidate
from .preprocessing import build_preprocessor
from .threshold_analysis import sweep


def evaluate(s):
    params = json.loads((M / "best_params.json").read_text())
    x, y, v, z = s.x_train, s.y_train, s.x_validation, s.y_validation
    if (M / "final_metrics.json").exists():
        if not (D / "final_pipeline.joblib").exists():
            joblib.dump(candidate(x, params).fit(x, y), D / "final_pipeline.joblib")
        return
    ab = []
    for remove in [[], ["Contract"], ["MonthlyCharges", "TotalCharges"]]:
        a = x.drop(columns=remove)
        model = candidate(a, params, extended=False).fit(a, y)
        ab.append(
            {
                "removed": ",".join(remove) or "original",
                "ap": sm.average_precision_score(
                    z, model.predict_proba(v.drop(columns=remove))[:, 1]
                ),
            }
        )
    models = {
        k: make_pipeline(
            build_preprocessor(x, k in ["knn", "logistic_regression", "gaussian_nb"]), m
        )
        for k, m in estimators().items()
    }
    models.update(
        default=candidate(x, {}, extended=False),
        engineered=candidate(x, {}),
        weighted=candidate(x, {}, True),
        optimized=candidate(x, params),
    )
    info = {}
    for k, m in models.items():
        start = perf_counter()
        m.fit(x, y)
        elapsed = perf_counter() - start
        p = m.predict_proba(v)[:, 1]
        info[k] = {
            "train_seconds": elapsed,
            "bytes": len(pickle.dumps(m)),
            "train_ap": sm.average_precision_score(y, m.predict_proba(x)[:, 1]),
            "validation_ap": sm.average_precision_score(z, p),
        }
    ab.append({"removed": "extended", "ap": info["optimized"]["validation_ap"]})
    pd.DataFrame(ab).to_csv(M / "ablation.csv", index=False)
    reliability(z, p).to_csv(M / "calibration.csv", index=False)
    table = sweep(z, p)
    table.to_csv(M / "threshold_results.csv", index=False)
    threshold = float(table.loc[table.f2.idxmax(), "threshold"])
    metadata = {
        "version": "0.8.0",
        "model": "optimized",
        "threshold": threshold,
        "params": params,
        "calibration": "none",
        "seed": 42,
    }
    (D / "final_model_metadata.json").write_text(json.dumps(metadata, indent=2))
    joblib.dump(models["optimized"], D / "final_pipeline.joblib")
    rows = []
    probs = {}
    for k, m in models.items():
        start = perf_counter()
        p = m.predict_proba(s.x_test)[:, 1]
        duration = perf_counter() - start
        probs[k] = p
        for t in [0.5, threshold] if k == "optimized" and threshold != 0.5 else [0.5]:
            truth = s.y_test
            pred = p >= t
            rows.append(
                dict(
                    model=k,
                    threshold=t,
                    **info[k],
                    **classification_metrics(truth, p, t),
                    f2=sm.fbeta_score(truth, pred, beta=2),
                    brier=sm.brier_score_loss(truth, p),
                    mcc=sm.matthews_corrcoef(truth, pred),
                    kappa=sm.cohen_kappa_score(truth, pred),
                    inference_seconds=duration,
                )
            )
    pd.DataFrame(probs).assign(truth=truth.to_numpy()).to_csv(D / "scores.csv", index=False)
    result = pd.DataFrame(rows)
    for name in ["final_metrics", "model_comparison"]:
        result.to_csv(M / (name + ".csv"), index=False)
    (M / "final_metrics.json").write_text(
        json.dumps({"metadata": metadata, "results": rows}, indent=2)
    )
    diagnostics(s)


def diagnostics(s):
    scores = pd.read_csv(D / "scores.csv")
    p = scores.optimized.to_numpy()
    y = scores.truth.to_numpy()
    t = json.loads((D / "final_model_metadata.json").read_text())["threshold"]
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(1000):
        i = rng.integers(len(y), size=len(y))
        samples.append(
            {
                "ap": sm.average_precision_score(y[i], p[i]),
                "auc": sm.roc_auc_score(y[i], p[i]),
                "recall": sm.recall_score(y[i], p[i] >= t),
            }
        )
    pd.DataFrame(samples).quantile([0.025, 0.975]).to_csv(M / "confidence_intervals.csv")
    frame = s.x_test.assign(
        tenure=pd.cut(s.x_test.tenure, [-1, 12, 36, 72]),
        MonthlyCharges=pd.cut(s.x_test.MonthlyCharges, [0, 40, 80, 150]),
        truth=y,
        pred=p >= t,
    )
    segments = []
    for col in [
        "Contract",
        "tenure",
        "InternetService",
        "MonthlyCharges",
        "SeniorCitizen",
        "TechSupport",
    ]:
        for group, g in frame.groupby(col, observed=True):
            tn, fp, fn, tp = sm.confusion_matrix(g.truth, g.pred, labels=[0, 1]).ravel()
            segments.append(
                {
                    "field": col,
                    "group": str(group),
                    "n": len(g),
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "recall": tp / max(1, tp + fn),
                }
            )
    pd.DataFrame(segments).to_csv(M / "segments.csv", index=False)
