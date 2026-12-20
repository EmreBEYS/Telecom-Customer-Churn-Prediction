import argparse

from telecom_churn.config import configure_logging
from telecom_churn.pipeline import run_stage

parser = argparse.ArgumentParser()
parser.add_argument(
    "--stage",
    choices=[
        "validate",
        "preprocess",
        "eda",
        "features",
        "baseline",
        "xgboost",
        "optimize",
        "evaluate",
        "explain",
        "all",
    ],
    required=True,
)
args = parser.parse_args()
configure_logging()
run_stage(args.stage)
