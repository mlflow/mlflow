import pytest

from mlflow.exceptions import MlflowException
from mlflow.genai.judges import ModelAPI, make_judge
from mlflow.genai.scorers import Guidelines


@pytest.mark.parametrize("model_api", ["responses", ModelAPI.RESPONSES])
def test_responses_model_api_accepted_for_openai(model_api):
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model="openai:/gpt-5",
        model_api=model_api,
        feedback_value_type=bool,
    )
    assert judge.model_api is ModelAPI.RESPONSES


@pytest.mark.parametrize(
    "model", ["anthropic:/claude-sonnet", "gateway:/endpoint", "databricks", "gemini:/gemini-2"]
)
def test_responses_model_api_rejects_unsupported_provider(model):
    with pytest.raises(MlflowException, match="model_api='responses' is not supported"):
        make_judge(
            name="quality",
            instructions="Judge {{ outputs }}.",
            model=model,
            model_api=ModelAPI.RESPONSES,
            feedback_value_type=bool,
        )


def test_responses_model_api_rejected_for_builtin_judges():
    scorer = Guidelines(guidelines="Be polite.", model="openai:/gpt-5", model_api="responses")
    with pytest.raises(MlflowException, match="Built-in judges do not support"):
        scorer(inputs="hi", outputs="hello")
