import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from .optimization import ROOT, D, M


def contributions(model, x):
    values = model[:-1].transform(x)
    names = model[-2].get_feature_names_out().tolist()
    return shap.TreeExplainer(model[-1])(pd.DataFrame(values, columns=names))


def explain(s):
    out = ROOT / "reports/figures/shap"
    out.mkdir(parents=True, exist_ok=True)
    model = joblib.load(D / "final_pipeline.joblib")
    x = s.x_validation
    e = contributions(model, x)
    imp = pd.DataFrame({"feature": e.feature_names, "shap": abs(e.values).mean(0)})
    booster = model[-1].get_booster()
    for k in ["gain", "weight", "cover"]:
        scores = booster.get_score(importance_type=k)
        imp[k] = [scores.get("f" + str(i), 0) for i in imp.index]
    imp["permutation"] = permutation_importance(
        model[-1], e.data, s.y_validation, scoring="average_precision", random_state=42, n_repeats=3
    ).importances_mean
    imp = imp.sort_values("shap", ascending=False)
    imp.to_csv(M / "shap_importance.csv", index=False)
    interaction = shap.TreeExplainer(model[-1]).shap_interaction_values(e.data[:100])
    pd.DataFrame(abs(interaction).mean(0), columns=e.feature_names, index=e.feature_names).to_csv(
        M / "interactions.csv"
    )

    def save(name):
        plt.savefig(out / (name + ".png"), bbox_inches="tight", dpi=85)
        plt.close()

    shap.plots.beeswarm(e, max_display=20, show=False)
    save("summary")
    shap.plots.bar(e, max_display=10, show=False)
    save("bar")
    shap.plots.scatter(e[:, int(imp.index[0])], show=False)
    save("dependence")
    shap.plots.heatmap(e[:100], show=False)
    save("heatmap")
    t = json.loads((D / "final_model_metadata.json").read_text())["threshold"]
    p = model.predict_proba(s.x_test)[:, 1]
    y = s.y_test.to_numpy()
    used = []
    rows = []
    for name, order in [
        ("high", -p),
        ("low", p),
        ("boundary", abs(p - t)),
        ("fp", np.where((y == 0) & (p >= t), -p, 2)),
        ("fn", np.where((y == 1) & (p < t), p, 2)),
    ]:
        i = next(i for i in np.argsort(order) if i not in used and order[i] < 2)
        used.append(i)
        local = contributions(model, s.x_test.iloc[[i]])[0]
        shap.plots.waterfall(local, show=False)
        save(name)
        v = pd.Series(local.values, index=local.feature_names)
        rows.append(
            {
                "case": name,
                "truth": y[i],
                "pred": int(p[i] >= t),
                "probability": p[i],
                "increase": v.idxmax(),
                "decrease": v.idxmin(),
            }
        )
    pd.DataFrame(rows).to_csv(M / "local.csv", index=False)
