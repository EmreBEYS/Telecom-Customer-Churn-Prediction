import argparse
import json
from pathlib import Path

from telecom_churn.prediction import predict_customer

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--model", type=Path, default=Path("models/xgboost_pipeline.joblib"))
args = parser.parse_args()
print(json.dumps(predict_customer(args.input, args.model), ensure_ascii=False, indent=2))

