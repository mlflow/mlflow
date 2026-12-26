from unittest import mock

import pandas as pd
import pytest

import mlflow.pyfunc
from mlflow.deployments import set_deployments_target
from mlflow.entities.param import Param
from mlflow.exceptions import MlflowException
from mlflow.prompt.promptlab_model import _PromptlabModel, save_model

set_deployments_target("http://localhost:5000")


def construct_model(route):
    return _PromptlabModel(
        "Write me a story about {{ thing }}.",
        [Param(key="thing", value="books")],
        [Param(key="temperature", value=0.5), Param(key="max_tokens", value=10)],
        route,
    )


def test_promptlab_prompt_replacement():
    data = pd.DataFrame(
        data=[
            {"thing": "books"},
            {"thing": "coffee"},
            {"thing": "nothing"},
        ]
    )

    model = construct_model("completions")
    get_route_patch = mock.patch(
        "mlflow.deployments.MlflowDeploymentClient.get_endpoint",
        return_value=mock.Mock(endpoint_type="llm/v1/completions"),
    )

    with (
        get_route_patch,
        mock.patch("mlflow.deployments.MlflowDeploymentClient.predict") as mock_query,
    ):
        model.predict(data)

        calls = [
            mock.call(
                endpoint="completions",
                inputs={
                    "prompt": f"Write me a story about {thing}.",
                    "temperature": 0.5,
                    "max_tokens": 10,
                },
            )
            for thing in data["thing"]
        ]

        mock_query.assert_has_calls(calls, any_order=True)


def test_promptlab_works_with_chat_route():
    mock_response = {
        "choices": [
            {"message": {"role": "user", "content": "test"}, "metadata": {"finish_reason": "stop"}}
        ]
    }
    model = construct_model("chat")
    get_route_patch = mock.patch(
        "mlflow.deployments.MlflowDeploymentClient.get_endpoint",
        return_value=mock.Mock(endpoint_type="llm/v1/chat"),
    )

    with (
        get_route_patch,
        mock.patch("mlflow.deployments.MlflowDeploymentClient.predict", return_value=mock_response),
    ):
        response = model.predict(pd.DataFrame(data=[{"thing": "books"}]))

        assert response == ["test"]


def test_promptlab_works_with_completions_route():
    mock_response = {
        "choices": [
            {
                "text": "test",
                "metadata": {"finish_reason": "stop"},
            }
        ]
    }
    model = construct_model("completions")
    get_route_patch = mock.patch(
        "mlflow.deployments.MlflowDeploymentClient.get_endpoint",
        return_value=mock.Mock(endpoint_type="llm/v1/completions"),
    )

    with (
        get_route_patch,
        mock.patch("mlflow.deployments.MlflowDeploymentClient.predict", return_value=mock_response),
    ):
        response = model.predict(pd.DataFrame(data=[{"thing": "books"}]))

        assert response == ["test"]


@pytest.mark.parametrize("route", ["chat", "completions"])
@pytest.mark.parametrize("save_and_load", [False, True])
def test_promptlab_uses_configured_deployment_client(route, save_and_load, tmp_path, monkeypatch):
    target_uri = "http://127.0.0.1:20081"
    monkeypatch.setattr("mlflow.deployments.utils._deployments_target", target_uri)
    model = construct_model(route)
    if save_and_load:
        model_path = tmp_path / "model"
        save_model(
            model_path,
            prompt_template=model.prompt_template,
            prompt_parameters=model.prompt_parameters,
            model_parameters=model.model_parameters,
            model_route=model.model_route,
            pip_requirements=[],
        )
        model = mlflow.pyfunc.load_model(model_path)

    endpoint_response = {
        "name": route,
        "endpoint_type": f"llm/v1/{route}",
        "model": {"name": "synthetic-model", "provider": "openai"},
        "endpoint_url": f"/endpoints/{route}/invocations",
        "limit": None,
    }
    if route == "chat":
        query_data = {"messages": [{"role": "user", "content": "Write me a story about books."}]}
        choice = {"message": {"role": "assistant", "content": "synthetic-ok"}}
    else:
        query_data = {"prompt": "Write me a story about books."}
        choice = {"text": "synthetic-ok"}

    mock_response = mock.Mock(status_code=200)
    mock_response.json.side_effect = [endpoint_response, {"choices": [choice]}, endpoint_response]
    with mock.patch("requests.Session.request", return_value=mock_response) as mock_request:
        assert model.predict(pd.DataFrame(columns=["thing"])) == []
        mock_request.assert_not_called()

        assert model.predict(pd.DataFrame([{"thing": "books"}])) == ["synthetic-ok"]

        assert [call.args for call in mock_request.call_args_list] == [
            ("GET", f"{target_uri}/api/2.0/endpoints/{route}"),
            ("POST", f"{target_uri}/endpoints/{route}/invocations"),
            ("GET", f"{target_uri}/api/2.0/endpoints/{route}"),
        ]
        assert mock_request.call_args_list[1].kwargs["json"] == query_data | {
            "temperature": 0.5,
            "max_tokens": 10,
        }


def test_promptlab_requires_configured_deployment_target(monkeypatch):
    monkeypatch.setattr("mlflow.deployments.utils._deployments_target", None)
    monkeypatch.delenv("MLFLOW_DEPLOYMENTS_TARGET", raising=False)
    model = construct_model("chat")

    assert model.predict(pd.DataFrame(columns=["thing"])) == []
    with pytest.raises(MlflowException, match="No deployments target has been set"):
        model.predict(pd.DataFrame([{"thing": "books"}]))
