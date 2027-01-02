from copy import deepcopy
from unittest import mock

import pytest
from openai.types.chat import ChatCompletion

from mlflow.deployments import get_deploy_client
from mlflow.exceptions import MlflowException


@pytest.fixture
def mock_openai_creds(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "my-secret-key")


@pytest.fixture
def mock_azure_openai_creds(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "my-secret-key")
    monkeypatch.setenv("OPENAI_API_TYPE", "azure")
    monkeypatch.setenv("OPENAI_API_BASE", "my-base")
    monkeypatch.setenv("OPENAI_DEPLOYMENT_NAME", "my-deployment")
    monkeypatch.setenv("OPENAI_API_VERSION", "2023-05-15")


@pytest.fixture
def mock_bad_azure_openai_creds(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_TYPE", "azure")
    monkeypatch.setenv("OPENAI_API_VERSION", "2023-05-15")
    monkeypatch.setenv("OPENAI_API_BASE", "https://openai-for.openai.azure.com/")


def test_get_deploy_client(mock_openai_creds):
    get_deploy_client("openai")


@pytest.mark.parametrize("api_type", [None, "azure", "azure_ad", "azuread"])
def test_predict_forwards_generation_options(monkeypatch, api_type):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    if api_type is None:
        monkeypatch.delenv("OPENAI_API_TYPE", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_TYPE", api_type)
    inputs = {
        "messages": [{"role": "user", "content": "Hello!"}],
        "temperature": 0,
        "max_tokens": 17,
        "stop": ["END"],
        "response_format": {"type": "json_object"},
        "stream": False,
        "model": "ignored-model",
    }
    original_inputs = deepcopy(inputs)
    client_class = "openai.AzureOpenAI" if api_type else "openai.OpenAI"
    with mock.patch(client_class) as mock_client:
        completion = mock_client.return_value.chat.completions.create
        completion.return_value.model_dump.return_value = {"choices": []}
        response = get_deploy_client("openai").predict(endpoint="test", inputs=inputs)

    completion.assert_called_once_with(**{**original_inputs, "model": "test"})
    assert response == {"choices": []}
    assert inputs == original_inputs


@pytest.mark.parametrize("api_type", [None, "azure"])
@pytest.mark.parametrize("with_request_options", [False, True])
def test_predict_sdk_request_body(monkeypatch, api_type, with_request_options):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:1")
    if api_type is None:
        monkeypatch.delenv("OPENAI_API_TYPE", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_TYPE", api_type)
        monkeypatch.setenv("OPENAI_API_VERSION", "2023-05-15")
    inputs = {
        "messages": [{"role": "user", "content": "Hello!"}],
        "temperature": 0,
        "max_tokens": 17,
        "stop": ["END"],
        "response_format": {"type": "json_object"},
        "model": "ignored-model",
    }
    completion = ChatCompletion(
        id="test", choices=[], created=0, model="test", object="chat.completion"
    )
    request_options = (
        {
            "extra_body": {"provider_option": 1},
            "extra_headers": {"x-test": "test"},
            "extra_query": {"custom": "test"},
            "timeout": 3,
        }
        if with_request_options
        else {}
    )
    request_inputs = inputs | request_options
    original_inputs = deepcopy(request_inputs)
    client_class = "openai.AzureOpenAI" if api_type else "openai.OpenAI"
    with mock.patch(f"{client_class}.post", return_value=completion) as mock_post:
        response = get_deploy_client("openai").predict(endpoint="test", inputs=request_inputs)

    mock_post.assert_called_once()
    assert mock_post.call_args.args == ("/chat/completions",)
    assert mock_post.call_args.kwargs["body"] == {**inputs, "model": "test"}
    expected_options = (
        {
            "extra_json": {"provider_option": 1},
            "headers": {"x-test": "test"},
            "params": {"custom": "test"},
            "timeout": 3,
        }
        if with_request_options
        else {}
    )
    assert {
        key: value
        for key, value in mock_post.call_args.kwargs["options"].items()
        if key in ("extra_json", "headers", "params", "timeout")
    } == expected_options
    assert response == completion.model_dump()
    assert request_inputs == original_inputs


@pytest.mark.parametrize("api_type", [None, "azure"])
def test_predict_invalid_option(monkeypatch, api_type):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:1")
    if api_type is None:
        monkeypatch.delenv("OPENAI_API_TYPE", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_TYPE", api_type)
        monkeypatch.setenv("OPENAI_API_VERSION", "2023-05-15")

    client_class = "openai.AzureOpenAI" if api_type else "openai.OpenAI"
    with mock.patch(f"{client_class}.request", side_effect=AssertionError("Unexpected request")):
        with pytest.raises(TypeError, match="unexpected keyword argument 'invalid_option'"):
            get_deploy_client("openai").predict(
                endpoint="test",
                inputs={"messages": [], "invalid_option": True},
            )


@pytest.mark.parametrize("api_type", [None, "azure"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "other-model"),
        ("model", None),
        ("stream", True),
        ("stream", False),
    ],
)
def test_predict_rejects_extra_body_overrides(monkeypatch, api_type, field, value):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    if api_type is None:
        monkeypatch.delenv("OPENAI_API_TYPE", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_TYPE", api_type)
    client_class = "openai.AzureOpenAI" if api_type else "openai.OpenAI"
    with mock.patch(client_class) as mock_client:
        with pytest.raises(MlflowException, match="must not be set through 'extra_body'"):
            get_deploy_client("openai").predict(
                endpoint="test", inputs={"messages": [], "extra_body": {field: value}}
            )
        mock_client.assert_not_called()


def test_predict_rejects_streaming(mock_openai_creds):
    with pytest.raises(MlflowException, match="Streaming is not supported"):
        get_deploy_client("openai").predict(
            endpoint="test", inputs={"messages": [], "stream": True}
        )


def test_predict_openai(mock_openai_creds):
    client = get_deploy_client("openai")
    mock_resp = {
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "created": 1677858242,
        "model": "gpt-4o-mini",
        "usage": {
            "prompt_tokens": 13,
            "completion_tokens": 7,
            "total_tokens": 20,
        },
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "\n\nThis is a test!",
                },
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "headers": {"Content-Type": "application/json"},
    }
    with mock.patch(
        "openai.OpenAI",
    ) as mock_client:
        mock_client().chat.completions.create().model_dump.return_value = mock_resp
        resp = client.predict(
            endpoint="test",
            inputs={
                "messages": [
                    {"role": "user", "content": "Hello!"},
                ],
            },
        )
        mock_client().chat.completions.create.assert_called_with(
            messages=[{"role": "user", "content": "Hello!"}], model="test"
        )
        assert resp == mock_resp


def test_list_endpoints_openai(mock_openai_creds):
    client = get_deploy_client("openai")

    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "object": "list",
        "data": [
            {
                "id": "model-id-0",
                "object": "model",
                "created": 1686935002,
                "owned_by": "organization-owner",
            },
            {
                "id": "model-id-1",
                "object": "model",
                "created": 1686935002,
                "owned_by": "organization-owner",
            },
            {"id": "model-id-2", "object": "model", "created": 1686935002, "owned_by": "openai"},
        ],
    }

    with mock.patch(
        "requests.get",
        return_value=mock_response,
    ) as mock_request:
        resp = client.list_endpoints()
        mock_request.assert_called_once()
        assert resp == mock_response.json.return_value


def test_list_endpoints_azure_openai(mock_azure_openai_creds):
    client = get_deploy_client("openai")

    with pytest.raises(
        NotImplementedError, match="List endpoints is not implemented for Azure OpenAI API"
    ):
        client.list_endpoints()


def test_get_endpoint_openai(mock_openai_creds):
    client = get_deploy_client("openai")

    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "gpt-4o-mini",
        "object": "model",
        "created": 1686935002,
        "owned_by": "openai",
    }

    with mock.patch(
        "requests.get",
        return_value=mock_response,
    ) as mock_request:
        resp = client.get_endpoint("gpt-4o-mini")
        mock_request.assert_called_once()
        assert resp == mock_response.json.return_value


def test_get_endpoint_azure_openai(mock_azure_openai_creds):
    client = get_deploy_client("openai")

    with pytest.raises(
        NotImplementedError, match="Get endpoint is not implemented for Azure OpenAI API"
    ):
        client.get_endpoint("gpt-4o-mini")


def test_predict_azure_openai(mock_azure_openai_creds):
    client = get_deploy_client("openai")
    mock_resp = {
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "created": 1677858242,
        "model": "gpt-4o-mini",
        "usage": {
            "prompt_tokens": 13,
            "completion_tokens": 7,
            "total_tokens": 20,
        },
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "\n\nThis is a test!",
                },
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "headers": {"Content-Type": "application/json"},
    }
    with mock.patch("openai.AzureOpenAI") as mock_client:
        mock_client().chat.completions.create().model_dump.return_value = mock_resp
        resp = client.predict(
            endpoint="test",
            inputs={
                "messages": [
                    {"role": "user", "content": "Hello!"},
                ],
            },
        )
        mock_client().chat.completions.create.assert_called_with(
            messages=[{"role": "user", "content": "Hello!"}],
            model="test",
        )
        assert resp == mock_resp


def test_no_openai_api_key():
    client = get_deploy_client("openai")
    with pytest.raises(MlflowException, match="OPENAI_API_KEY environment variable not set"):
        client.predict(
            endpoint="test",
            inputs={
                "messages": [
                    {"role": "user", "content": "Hello!"},
                ],
            },
        )


def test_openai_exception(mock_openai_creds):
    client = get_deploy_client("openai")
    with mock.patch("openai.OpenAI") as mock_client:
        mock_client().chat.completions.create.side_effect = (Exception("foo"),)
        with pytest.raises(Exception, match="foo"):
            client.predict(
                endpoint="test",
                inputs={
                    "messages": [
                        {"role": "user", "content": "Hello!"},
                    ],
                },
            )
        mock_client().chat.completions.create.assert_called_once()
