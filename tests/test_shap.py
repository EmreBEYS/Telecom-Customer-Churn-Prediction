import numpy as np
import pandas as pd

from telecom_churn.explainability import contributions
from telecom_churn.optimization import candidate


def test_additivity():
    x = pd.DataFrame({"a": range(30)})
    model = candidate(x, {"n_estimators": 3}, extended=False).fit(x, [0] * 15 + [1] * 15)
    e = contributions(model, x)
    np.testing.assert_allclose(
        e.base_values + e.values.sum(1),
        model[-1].predict(model[:-1].transform(x), output_margin=True),
        atol=1e-5,
    )
