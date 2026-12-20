import json
import tracemalloc
from time import perf_counter

from telecom_churn.data_loader import load_data
from telecom_churn.explainability import contributions
from telecom_churn.prediction import ROOT, batch, load_model
from telecom_churn.preprocessing import split_data

x = split_data(load_data()).x_train.dropna()
tracemalloc.start()
start = perf_counter()
r = load_model()
times = {"load": perf_counter() - start}
for n in [1, 100, 1000, 10000]:
    sample = x.sample(n, replace=True, random_state=42)
    start = perf_counter()
    batch(sample, r)
    times[str(n)] = perf_counter() - start
start = perf_counter()
contributions(r[0], x.iloc[:1])
times["shap"] = perf_counter() - start
times["peak_python_bytes"] = tracemalloc.get_traced_memory()[1]
times["model_bytes"] = (ROOT / "models/final_pipeline.joblib").stat().st_size
out = ROOT / "reports/benchmarks"
out.mkdir(exist_ok=True)
(out / "windows.json").write_text(json.dumps(times, indent=2))
