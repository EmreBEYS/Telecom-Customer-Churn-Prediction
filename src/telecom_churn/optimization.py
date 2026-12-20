import json
from time import perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
import yaml
from scipy.stats import randint, uniform
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score

from .config import ROOT
from .evaluation import classification_metrics
from .xgboost_model import make_pipeline

M = ROOT / "reports/metrics"
D = ROOT / "models"
CV = StratifiedKFold(5, shuffle=True, random_state=42)
CFG = yaml.safe_load((ROOT / "configs/optimization.yaml").read_text())
BOUNDS = CFG["bounds"]
INT = {"n_estimators", "max_depth", "min_child_weight"}


def candidate(x, params, weighted=False, extended=True):
    return make_pipeline(x, extended=extended, weighted=weighted, default=True).set_params(
        **{"model__" + k: v for k, v in params.items()}
    )


def optimize(s):
    x, y = s.x_train, s.y_train
    D.mkdir(exist_ok=True)
    M.mkdir(parents=True, exist_ok=True)
    if (D / "optimized_pipeline.joblib").exists() and (M / "optimization_results.csv").exists():
        return
    cache = D / "random.json"
    if not cache.exists():
        space = {
            "model__" + k: randint(a, b + 1) if k in INT else uniform(a, b - a)
            for k, (a, b) in BOUNDS.items()
        }
        search = RandomizedSearchCV(
            candidate(x, {}),
            space,
            n_iter=CFG["n_iter"],
            cv=CV,
            random_state=42,
            n_jobs=1,
            scoring="average_precision",
            refit=False,
            error_score="raise",
            verbose=1,
        ).fit(x, y)
        pd.DataFrame(search.cv_results_).to_csv(M / "random_search.csv", index=False)
        cache.write_text(
            json.dumps({k[7:]: v for k, v in search.best_params_.items()}, default=int)
        )

    def objective(t):
        params = {
            k: (t.suggest_int if k in INT else t.suggest_float)(k, a, b)
            for k, (a, b) in BOUNDS.items()
        }
        scores = []
        for i, (a, b) in enumerate(CV.split(x, y)):
            model = candidate(x, params).fit(x.iloc[a], y.iloc[a])
            scores.append(average_precision_score(y.iloc[b], model.predict_proba(x.iloc[b])[:, 1]))
            t.report(np.mean(scores), i)
            if i < 4 and t.should_prune():
                raise optuna.TrialPruned()
        return np.mean(scores)

    study = optuna.create_study(
        direction="maximize",
        study_name="extended42",
        storage="sqlite:///" + (D / "study.db").as_posix().replace("{", "{{").replace("}", "}}"),
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )
    study.optimize(
        objective,
        n_trials=max(
            0, CFG["trials"] - sum(t.state.name in ("COMPLETE", "PRUNED") for t in study.trials)
        ),
    )
    study.trials_dataframe().to_csv(M / "optuna_trials.csv", index=False)
    pd.Series(optuna.importance.get_param_importances(study)).to_csv(M / "importance.csv")
    rows = []

    def measure(name, params, weighted=False, extended=True):
        model = candidate(x, params, weighted, extended)
        scores = cross_val_score(model, x, y, cv=CV, scoring="average_precision", n_jobs=1)
        start = perf_counter()
        model.fit(x, y)
        elapsed = perf_counter() - start
        rows.append(
            dict(
                model=name,
                cv=scores.mean(),
                std=scores.std(),
                seconds=elapsed,
                **{f"fold{i}": v for i, v in enumerate(scores)},
                **classification_metrics(s.y_validation, model.predict_proba(s.x_validation)[:, 1]),
            )
        )
        return model

    measure("default", {}, False, False)
    measure("standard", {})
    measure("weighted", {}, True)
    options = {"random": json.loads(cache.read_text()), "optuna": study.best_params}
    models = {k: measure(k, v) for k, v in options.items()}
    best = max(rows[-2:], key=lambda r: r["cv"])["model"]
    measure("optimized_weighted", options[best], True)
    (M / "best_params.json").write_text(json.dumps(options[best], indent=2))
    models[best][-1].save_model(D / "xgboost_optimized.json")
    joblib.dump(models[best], D / "optimized_pipeline.joblib")
    pd.DataFrame(rows).to_csv(M / "optimization_results.csv", index=False)
