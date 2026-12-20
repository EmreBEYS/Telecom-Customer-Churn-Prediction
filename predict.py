import argparse
import json
from pathlib import Path

import pandas as pd

from telecom_churn.prediction import batch, predict_customer

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--batch", action="store_true")
parser.add_argument("--model", type=Path)
args = parser.parse_args()
if args.batch:
    print(batch(pd.read_csv(args.input)).to_csv(index=False))
else:
    print(json.dumps(predict_customer(args.input, args.model), ensure_ascii=False, indent=2))
