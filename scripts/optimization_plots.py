import matplotlib.pyplot as plt
import pandas as pd

from telecom_churn.optimization import ROOT, M

t = pd.read_csv(M / "optuna_trials.csv")
r = pd.read_csv(M / "optimization_results.csv").set_index("model")
c = t[t.state == "COMPLETE"]
f, a = plt.subplots(3, 3, figsize=(18, 15), layout="constrained")
axes = a.ravel()
axes[0].plot(c.number, c.value.cummax())
pd.read_csv(M / "importance.csv", index_col=0).plot.barh(ax=axes[1], legend=False)
p = c.filter(regex="^params_")
axes[2].plot(((p - p.min()) / (p.max() - p.min())).values.T, alpha=0.4)
axes[2].set_xticks(range(len(p.columns)), p.columns.str[7:], rotation=90)
axes[3].tricontourf(c.params_learning_rate, c.params_subsample, c.value)
axes[3].set(xlabel="learning_rate", ylabel="subsample")
axes[4].bar(t.number, pd.to_timedelta(t.duration).dt.total_seconds())
((p - p.min()) / (p.max() - p.min())).plot.box(ax=axes[5], rot=90)
r.average_precision.plot.bar(ax=axes[6])
r.filter(regex="fold").T.plot.box(ax=axes[7], rot=90)
r.seconds.plot.bar(ax=axes[8])
for ax, title in zip(
    axes,
    [
        "En iyi CV AP",
        "Parametre önemi",
        "Paralel koordinatlar",
        "AP (ara değerler tahmini)",
        "Deneme süresi (sn)",
        "Ölçekli dağılımlar",
        "Doğrulama AP",
        "Katlama AP",
        "Eğitim süresi (sn)",
    ],
):
    ax.set_title(title)
out = ROOT / "reports/figures/optimization"
out.mkdir(exist_ok=True, parents=True)
f.savefig(out / "search.png")
