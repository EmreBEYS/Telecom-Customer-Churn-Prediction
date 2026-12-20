import numpy as np

from telecom_churn.optimization import CFG, CV
from telecom_churn.xgboost_model import FoldWeightedXGB


def test_fold_weights():
    m = FoldWeightedXGB(n_estimators=1, n_jobs=1)
    for n in [2, 5]:
        m.fit(np.arange(n + 1).reshape(-1, 1), [0] * n + [1])
        assert m.scale_pos_weight == n


def test_search_protocol():
    assert CV.n_splits == 5 and CV.shuffle and CV.random_state == 42
    assert CFG["trials"] >= 50 and CFG["n_iter"] == 40
