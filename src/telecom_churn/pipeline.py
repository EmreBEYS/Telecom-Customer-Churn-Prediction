"""Command-stage orchestration."""

from .config import ROOT
from .data_loader import load_data
from .data_validation import assert_valid
from .feature_engineering import TelecomFeatureEngineer
from .preprocessing import split_data


def run_stage(stage: str) -> None:
    frame = load_data()
    assert_valid(frame)
    if stage == "validate":
        return
    splits = split_data(frame)
    if stage == "preprocess":
        return
    if stage == "features":
        TelecomFeatureEngineer().fit_transform(splits.x_train)
        return
    if stage == "eda":
        from .visualization import generate_eda_figures

        train = splits.x_train.assign(Churn=splits.y_train.map({0: "No", 1: "Yes"}))
        generate_eda_figures(train, ROOT / "reports" / "figures" / "eda")
        return
    if stage == "baseline":
        from .baseline_models import train_baselines

        train_baselines(
            splits.x_train,
            splits.y_train,
            splits.x_validation,
            splits.y_validation,
            ROOT / "models",
        )
        return
    if stage == "xgboost":
        from .xgboost_model import run_experiments

        run_experiments(
            splits.x_train,
            splits.y_train,
            splits.x_validation,
            splits.y_validation,
            ROOT / "models",
        )
        return
    if stage == "optimize":
        from .optimization import optimize

        return optimize(splits)
    if stage == "evaluate":
        from .final_evaluation import evaluate

        return evaluate(splits)
    if stage == "explain":
        from .explainability import explain

        return explain(splits)
    if stage == "all":
        for item in ["eda", "features", "baseline", "xgboost", "optimize", "evaluate", "explain"]:
            run_stage(item)
        return
    raise ValueError(f"Bilinmeyen stage: {stage}")
