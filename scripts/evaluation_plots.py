import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from telecom_churn.optimization import ROOT, D, M

r = pd.read_csv(M / "final_metrics.csv").set_index("model")
s = pd.read_csv(D / "scores.csv")
fig, ax = plt.subplots(4, 3, figsize=(18, 21), layout="constrained")
a = ax.ravel()
sns.heatmap(r[["accuracy", "recall", "f1", "roc_auc", "average_precision"]], ax=a[0], annot=True)
for k in s.columns[:-1]:
    x, y, _ = roc_curve(s.truth, s[k])
    a[1].plot(x, y, label=k)
    y, x, _ = precision_recall_curve(s.truth, s[k])
    a[2].plot(x, y)
a[1].legend(fontsize=7)
pd.read_csv(M / "threshold_results.csv").plot(
    x="threshold", y=["precision", "recall", "f1", "f2"], ax=a[3]
)
pd.read_csv(M / "calibration.csv").plot(x="expected", y="observed", ax=a[4])
a[4].plot([0, 1], [0, 1], "--")
for i, cols in enumerate(
    [
        ["train_ap", "validation_ap"],
        ["train_seconds"],
        ["inference_seconds"],
        ["tn", "fp", "fn", "tp"],
    ],
    5,
):
    r[cols].plot.barh(ax=a[i])
pd.read_csv(M / "ablation.csv").plot.barh(x="removed", y="ap", ax=a[9])
pd.read_csv(M / "segments.csv").plot.barh(x="group", y="recall", ax=a[10])
m = r.iloc[-1][["tn", "fp", "fn", "tp"]].values.reshape(2, 2)
sns.heatmap(m / m.sum(axis=1, keepdims=True), annot=True, ax=a[11])
for axis, title in zip(
    a,
    [
        "Test",
        "ROC",
        "PR",
        "Doğrulama",
        "Kalibrasyon",
        "AP farkı",
        "Eğitim (sn)",
        "Tahmin (sn)",
        "Hata sayıları",
        "Öznitelik deneyi",
        "Duyarlılık",
        "Normalize matris",
    ],
):
    axis.set_title(title)
out = ROOT / "reports/figures/evaluation"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "comparison.png", dpi=85)
