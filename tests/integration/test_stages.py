import pytest

from telecom_churn import pipeline
from telecom_churn.data_loader import default_data_path


@pytest.mark.skipif(not default_data_path().exists(), reason="IBM dataset required")
@pytest.mark.parametrize("stage", ["validate", "preprocess", "features", "optimize", "evaluate"])
def test_local_stage(stage):
    if (
        stage in ["optimize", "evaluate"]
        and not (pipeline.ROOT / "models/optimized_pipeline.joblib").exists()
    ):
        pytest.skip("Requires local trained model")
    pipeline.run_stage(stage)
