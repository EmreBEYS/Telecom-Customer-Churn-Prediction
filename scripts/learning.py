"""Training-only learning curve and frozen test confusion matrices."""

import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import learning_curve

from telecom_churn.data_loader import load_data
from telecom_churn.optimization import CV, ROOT, M, candidate
from telecom_churn.preprocessing import split_data

s = split_data(load_data())
model = candidate(s.x_train, json.loads((M / "best_params.json").read_text()))
sizes, train, valid = learning_curve(
    model,
    s.x_train,
    s.y_train,
    cv=CV,
    scoring="average_precision",
    shuffle=True,
    random_state=42,
    n_jobs=1,
)
pd.DataFrame({"n": sizes, "Eğitim": train.mean(1), "Doğrulama": valid.mean(1)}).to_csv(
    M / "learning.csv", index=False
)
fig, axes = plt.subplots(3, 4, figsize=(15, 10), layout="constrained")
for ax, (_, row) in zip(axes.ravel(), pd.read_csv(M / "final_metrics.csv").iterrows()):
    ConfusionMatrixDisplay(row[["tn", "fp", "fn", "tp"]].to_numpy(dtype=int).reshape(2, 2)).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(f"{row.model} ({row.threshold:.2f})")
fig.savefig(ROOT / "reports/figures/evaluation/matrices.png", dpi=80)
