import pytest

from mlflow import MlflowClient
from mlflow.mcp.tools.scorers import list_scorers, register_llm_judge_scorer


@pytest.fixture
def experiment_id():
    return MlflowClient().create_experiment("exp")


def test_register_and_list_llm_judge(ctx, experiment_id):
    assert list_scorers(ctx, experiment_id=experiment_id).scorers == []

    registered = register_llm_judge_scorer(
        ctx,
        name="quality",
        instructions="Is {{ outputs }} a good answer to {{ inputs }}?",
        experiment_id=experiment_id,
        description="Checks quality",
        extra_headers={"X-Team": "a"},
    )
    assert registered.name == "quality"
    assert registered.experiment_id == experiment_id
    assert registered.version == 1

    (scorer,) = list_scorers(ctx, experiment_id=experiment_id).scorers
    assert scorer.name == "quality"
    assert scorer.description == "Checks quality"
    assert scorer.required_args is None

    # Registering an existing name adds a version.
    again = register_llm_judge_scorer(
        ctx, name="quality", instructions="Is {{ outputs }} right?", experiment_id=experiment_id
    )
    assert again.version == 2
