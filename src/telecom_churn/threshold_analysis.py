import pandas as pd

from .evaluation import classification_metrics


def sweep(y, p):
    rows = []
    for i in range(10, 91, 5):
        r = classification_metrics(y, p, i / 100)
        rows.append(
            dict(
                **r,
                threshold=i / 100,
                f2=5 * r["tp"] / max(1, 5 * r["tp"] + 4 * r["fn"] + r["fp"]),
                fpr=1 - r["specificity"],
                fnr=1 - r["recall"],
            )
        )
    return pd.DataFrame(rows)
