import json

import pytest

from telecom_churn import config
from telecom_churn.data_loader import default_data_path


@pytest.mark.skipif(
    not default_data_path().exists(), reason="Local IBM data required for notebook runs"
)
def test_notebook_cells(tmp_path, monkeypatch):
    from IPython.display import display

    notebooks = sorted((config.ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 9
    import shutil

    from telecom_churn import optimization

    assert optimization.M.exists()
    shutil.copytree(config.ROOT / "configs", tmp_path / "configs")
    (tmp_path / "data/raw").mkdir(parents=True)
    shutil.copy(default_data_path(), tmp_path / "data/raw")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    for path in notebooks:
        namespace = {"display": display}
        for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), str(path), "exec"), namespace)  # noqa: S102 - repository notebook execution
    assert (tmp_path / "models/xgboost_pipeline.joblib").exists()
