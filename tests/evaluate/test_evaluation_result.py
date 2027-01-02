import json
from pathlib import Path

import pandas as pd
import pytest

import mlflow
from mlflow.metrics import MetricValue, make_metric
from mlflow.models import EvaluationResult


@pytest.mark.parametrize("preload_content", [False, True])
def test_save_evaluation_result_with_lazy_table(tmp_path, preload_content):
    def absolute_distance(predictions, targets):
        return MetricValue(scores=abs(predictions - targets).tolist())

    result = mlflow.models.evaluate(
        data=pd.DataFrame({"observed": [2.0, 4.0, 8.0, 16.0], "estimated": [1.0, 4.0, 9.0, 15.0]}),
        targets="observed",
        predictions="estimated",
        model_type="regressor",
        evaluators="default",
        extra_metrics=[make_metric(eval_fn=absolute_distance, greater_is_better=False)],
        evaluator_config={"log_model_explainability": False},
    )
    artifact = result.artifacts["eval_results_table"]
    assert artifact._content is None
    expected_table = {
        "columns": ["observed", "estimated", "absolute_distance/score"],
        "data": [[2.0, 1.0, 1.0], [4.0, 4.0, 0.0], [8.0, 9.0, 1.0], [16.0, 15.0, 1.0]],
    }
    if preload_content:
        assert artifact.content == expected_table

    output_path = tmp_path / "evaluation"
    result.save(output_path)
    with (output_path / "artifacts" / "eval_results_table.json").open() as f:
        assert json.load(f) == expected_table

    source_path = Path(mlflow.artifacts.download_artifacts(artifact_uri=artifact.uri))
    source_path.unlink()
    loaded_result = EvaluationResult.load(output_path)
    assert loaded_result.metrics == result.metrics
    assert loaded_result.artifacts["eval_results_table"].content == expected_table
