from contextlib import nullcontext
from unittest import mock

import pytest
import requests

from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation.rate_limiter import eval_retry_context
from mlflow.genai.judges.adapters.databricks_managed_judge_adapter import (
    DatabricksManagedJudgeAdapter,
)
from mlflow.genai.judges.adapters.gateway_adapter import GatewayAdapter
from mlflow.genai.judges.adapters.litellm_adapter import LiteLLMAdapter
from mlflow.genai.judges.adapters.utils import (
    ChatCompletionError,
    _should_propagate_gateway_rate_limit_error,
    disable_gateway_rate_limit_retries,
    get_adapter,
    is_gateway_rate_limit_retries_disabled,
    send_chat_request,
)
from mlflow.genai.judges.constants import _DATABRICKS_DEFAULT_JUDGE_MODEL
from mlflow.types.llm import ChatMessage


@pytest.fixture
def string_prompt():
    return "This is a test prompt"


@pytest.fixture
def list_prompt():
    return [
        ChatMessage(role="system", content="You are a helpful assistant"),
        ChatMessage(role="user", content="Please evaluate this"),
    ]


@pytest.mark.parametrize(
    ("model_uri", "prompt_type", "expected_adapter"),
    [
        # Databricks adapters
        (_DATABRICKS_DEFAULT_JUDGE_MODEL, "string", DatabricksManagedJudgeAdapter),
        (_DATABRICKS_DEFAULT_JUDGE_MODEL, "list", DatabricksManagedJudgeAdapter),
        # Gateway adapter (used when litellm is unavailable)
        ("openai:/gpt-4", "string", GatewayAdapter),
        ("anthropic:/claude-3-5-sonnet-20241022", "string", GatewayAdapter),
        ("gemini:/gemini-2.5-flash", "string", GatewayAdapter),
        ("mistral:/mistral-large", "string", GatewayAdapter),
        # endpoints with string prompt
        ("endpoints:/my-endpoint", "string", GatewayAdapter),
    ],
)
def test_get_adapter_without_litellm(
    model_uri, prompt_type, expected_adapter, string_prompt, list_prompt
):
    prompt = string_prompt if prompt_type == "string" else list_prompt
    with mock.patch(
        "mlflow.genai.judges.adapters.litellm_adapter._is_litellm_available",
        return_value=False,
    ):
        adapter = get_adapter(model_uri, prompt)
        assert isinstance(adapter, expected_adapter)


@pytest.mark.parametrize(
    ("model_uri", "prompt_type", "expected_adapter"),
    [
        # Databricks managed judge (takes top priority)
        (_DATABRICKS_DEFAULT_JUDGE_MODEL, "string", DatabricksManagedJudgeAdapter),
        (_DATABRICKS_DEFAULT_JUDGE_MODEL, "list", DatabricksManagedJudgeAdapter),
        # Gateway adapter (takes priority over LiteLLM for supported providers)
        ("databricks:/my-endpoint", "string", GatewayAdapter),
        ("databricks:/my-endpoint", "list", GatewayAdapter),
        ("endpoints:/my-endpoint", "string", GatewayAdapter),
        # endpoints + list: Gateway rejects, falls through to LiteLLM
        ("endpoints:/my-endpoint", "list", LiteLLMAdapter),
        ("openai:/gpt-4", "string", GatewayAdapter),
        ("openai:/gpt-4", "list", GatewayAdapter),
        ("anthropic:/claude-3-5-sonnet-20241022", "string", GatewayAdapter),
        ("anthropic:/claude-3-5-sonnet-20241022", "list", GatewayAdapter),
    ],
)
def test_get_adapter_with_litellm(
    model_uri, prompt_type, expected_adapter, string_prompt, list_prompt
):
    prompt = string_prompt if prompt_type == "string" else list_prompt
    with mock.patch(
        "mlflow.genai.judges.adapters.litellm_adapter._is_litellm_available",
        return_value=True,
    ):
        adapter = get_adapter(model_uri, prompt)
        assert isinstance(adapter, expected_adapter)


@pytest.mark.parametrize(
    ("model_uri", "prompt_type"),
    [
        # Completely unknown providers
        ("unknown_provider:/some-model", "string"),
        ("unknown_provider:/some-model", "list"),
        # endpoints with list prompt — Gateway rejects, LiteLLM not available
        ("endpoints:/my-endpoint", "list"),
    ],
)
def test_get_adapter_unsupported_without_litellm(
    model_uri, prompt_type, string_prompt, list_prompt
):
    prompt = string_prompt if prompt_type == "string" else list_prompt
    with mock.patch(
        "mlflow.genai.judges.adapters.litellm_adapter._is_litellm_available",
        return_value=False,
    ):
        with pytest.raises(
            MlflowException, match=f"No suitable adapter found for model_uri='{model_uri}'"
        ):
            get_adapter(model_uri, prompt)


def test_send_chat_request_uses_timeout_from_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS", "2")

    mock_response = mock.Mock(status_code=200)
    mock_response.json.return_value = {}

    with mock.patch(
        "mlflow.genai.judges.adapters.utils.requests.post", return_value=mock_response
    ) as mock_post:
        result = send_chat_request(
            endpoint="https://example.com/chat",
            headers={"Authorization": "Bearer token"},
            payload={"messages": []},
            num_retries=0,
        )

    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["timeout"] == 2
    assert result == {}


def test_send_chat_request_timeout_error_uses_timeout_from_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS", "2")

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post",
            side_effect=requests.exceptions.Timeout,
        ) as mock_post,
        pytest.raises(MlflowException, match=r"timed out after 2s"),
    ):
        send_chat_request(
            endpoint="https://example.com/chat",
            headers={},
            payload={"messages": []},
            num_retries=0,
        )

    mock_post.assert_called_once()


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("evaluation", [False, True])
def test_send_chat_request_retry_ownership(status, evaluation):
    failure = mock.Mock(status_code=status)
    failure.json.return_value = {"error": {"message": "Temporarily unavailable"}}
    success = mock.Mock(status_code=200)
    success.json.return_value = {"answer": "yes"}
    with (
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post", side_effect=[failure, success]
        ) as post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as sleep,
        eval_retry_context() if evaluation else nullcontext(),
    ):
        if evaluation and status == 429:
            with pytest.raises(ChatCompletionError, match="Temporarily unavailable") as exc:
                send_chat_request("http://localhost/chat", {}, {}, num_retries=10)
            assert exc.value.status_code == 429
            assert post.call_count == 1
            sleep.assert_not_called()
        else:
            assert send_chat_request("http://localhost/chat", {}, {}, num_retries=10) == {
                "answer": "yes"
            }
            assert post.call_count == 2
            sleep.assert_called_once_with(0)


def test_gateway_retry_suppression_nests_and_resets_after_error():
    assert not is_gateway_rate_limit_retries_disabled()

    def fail_in_nested_context():
        with eval_retry_context():
            assert is_gateway_rate_limit_retries_disabled()
            with eval_retry_context():
                assert is_gateway_rate_limit_retries_disabled()
            assert is_gateway_rate_limit_retries_disabled()
            raise ValueError("failed")

    with pytest.raises(ValueError, match="failed"):
        fail_in_nested_context()
    assert not is_gateway_rate_limit_retries_disabled()


@pytest.mark.parametrize("depth", [0, 2])
def test_gateway_rate_limit_propagation_requires_suppressed_transport(depth):
    error = ChatCompletionError(429, "Temporarily unavailable")
    for _ in range(depth):
        wrapper = MlflowException("Invocation failed")
        wrapper.__cause__ = error
        error = wrapper
    assert not _should_propagate_gateway_rate_limit_error(error)
    with disable_gateway_rate_limit_retries():
        assert _should_propagate_gateway_rate_limit_error(error)


def test_gateway_rate_limit_propagation_terminates_cyclic_causes():
    error = MlflowException("Invocation failed")
    error.__cause__ = error
    with disable_gateway_rate_limit_retries():
        assert not _should_propagate_gateway_rate_limit_error(error)
