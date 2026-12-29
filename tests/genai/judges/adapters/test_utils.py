import json
from contextlib import nullcontext
from typing import Any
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
    redact_url,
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


# --- send_chat_request fallback_endpoint tests ---

BASE_URL = "http://host/v1"
FALLBACK_URL = "http://host/v1/chat/completions"
CHAT_RESPONSE = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}


@pytest.fixture
def confirmed_endpoints(monkeypatch):
    confirmed = {}
    monkeypatch.setattr("mlflow.genai.judges.adapters.utils._CONFIRMED_ENDPOINTS", confirmed)
    return confirmed


def _response(status_code: int, body: dict[str, Any] | str) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = (json.dumps(body) if isinstance(body, dict) else body).encode()
    return resp


def _mock_post(outcomes: dict[str, list[requests.Response | Exception]]):
    """Mock requests.post: each URL returns or raises its outcomes in order, repeating the last."""

    def post(url, **kwargs):
        remaining = outcomes[url]
        outcome = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return mock.patch("mlflow.genai.judges.adapters.utils.requests.post", side_effect=post)


def _has_choices(response_data: dict[str, Any]) -> bool:
    return "choices" in response_data


def _send(num_retries: int = 0, fallback_endpoint: str = FALLBACK_URL):
    return send_chat_request(
        endpoint=BASE_URL,
        headers={},
        payload={"messages": []},
        num_retries=num_retries,
        fallback_endpoint=fallback_endpoint,
        is_chat_response=_has_choices,
    )


def _called_urls(mock_post) -> list[str]:
    return [call.kwargs["url"] for call in mock_post.call_args_list]


def test_send_chat_request_does_not_try_fallback_when_endpoint_answers(confirmed_endpoints):
    with _mock_post({BASE_URL: [_response(200, CHAT_RESPONSE)]}) as mock_post:
        assert _send() == CHAT_RESPONSE

    assert _called_urls(mock_post) == [BASE_URL]
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): BASE_URL}


@pytest.mark.parametrize("status_code", [400, 403, 404, 405, 503])
def test_send_chat_request_falls_back_and_remembers_the_endpoint(
    confirmed_endpoints, status_code: int
):
    outcomes = {
        BASE_URL: [_response(status_code, "<html>not here</html>")],
        FALLBACK_URL: [_response(200, CHAT_RESPONSE)],
    }
    # num_retries is nonzero to check that a retryable status falls back before it is retried.
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
    ):
        assert _send(num_retries=3) == CHAT_RESPONSE
        assert _send(num_retries=3) == CHAT_RESPONSE

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, FALLBACK_URL]
    mock_sleep.assert_not_called()
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): FALLBACK_URL}


@pytest.mark.parametrize(
    ("fallback_outcome", "expected_failure"),
    [
        # The endpoint's error comes from an API and the fallback's does not.
        (_response(404, "not found"), f"{FALLBACK_URL} returned HTTP 404"),
        (_response(401, "unauthorized"), f"{FALLBACK_URL} returned HTTP 401"),
        # A page that answers 200 to anything is not a chat API.
        (_response(200, "<html>welcome</html>"), f"{FALLBACK_URL} returned HTTP 200"),
        (_response(200, {"status": "ok"}), f"{FALLBACK_URL} returned HTTP 200"),
        # Not a timeout or a connection error, so not something a retry could fix.
        (
            requests.exceptions.TooManyRedirects("boom"),
            f"{FALLBACK_URL} failed with TooManyRedirects",
        ),
    ],
)
def test_send_chat_request_raises_the_original_error_when_fallback_does_not_answer(
    confirmed_endpoints, fallback_outcome, expected_failure: str
):
    outcomes = {
        BASE_URL: [_response(404, {"error": {"message": "no such route"}})],
        FALLBACK_URL: [fallback_outcome],
    }
    with (
        _mock_post(outcomes) as mock_post,
        pytest.raises(ChatCompletionError, match="no such route") as exc_info,
    ):
        _send()

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL]
    assert exc_info.value.status_code == 404
    assert exc_info.value.message == "no such route"
    assert exc_info.value.endpoint == BASE_URL
    assert exc_info.value.other_url_failure == expected_failure
    assert confirmed_endpoints == {}


@pytest.mark.parametrize(
    ("endpoint_body", "fallback_status", "fallback_body", "expected_message"),
    [
        # Ollama: the API base is a plain 404 and the chat endpoint reports an unknown model.
        (
            "404 page not found",
            404,
            {"error": {"message": "model 'm' not found"}},
            "model 'm' not found",
        ),
        (
            "404 page not found",
            401,
            {"error": {"message": "Incorrect API key"}},
            "Incorrect API key",
        ),
        (
            "404 page not found",
            400,
            {"error": {"message": "Unsupported parameter"}},
            "Unsupported parameter",
        ),
        # Neither error comes from an API.
        ("404 page not found", 401, "unauthorized", "unauthorized"),
        # Both errors come from an API (e.g. api.openai.com/v1 answers 404 with a JSON error).
        (
            {"error": {"message": "Invalid URL (POST /v1)"}},
            401,
            {"error": {"message": "Incorrect API key"}},
            "Incorrect API key",
        ),
    ],
)
@pytest.mark.parametrize("endpoint_status", [404, 405])
def test_send_chat_request_raises_fallback_error_when_base_url_is_not_an_endpoint(
    confirmed_endpoints,
    endpoint_status: int,
    endpoint_body: dict[str, Any] | str,
    fallback_status: int,
    fallback_body: dict[str, Any] | str,
    expected_message: str,
):
    outcomes = {
        BASE_URL: [_response(endpoint_status, endpoint_body)],
        FALLBACK_URL: [_response(fallback_status, fallback_body)],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
        pytest.raises(ChatCompletionError, match=expected_message) as exc_info,
    ):
        _send(num_retries=3)

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL]
    mock_sleep.assert_not_called()
    assert exc_info.value.status_code == fallback_status
    assert exc_info.value.message == expected_message
    assert exc_info.value.endpoint == FALLBACK_URL
    assert exc_info.value.other_url_failure == f"{BASE_URL} returned HTTP {endpoint_status}"
    # An error does not show which URL is the endpoint, so the next call tries both again.
    assert confirmed_endpoints == {}


@pytest.mark.parametrize("endpoint_status", [401, 403, 500])
def test_send_chat_request_raises_endpoint_error_when_it_is_not_a_missing_route(
    confirmed_endpoints, endpoint_status: int
):
    outcomes = {
        BASE_URL: [_response(endpoint_status, "denied")],
        FALLBACK_URL: [_response(401, {"error": {"message": "Incorrect API key"}})],
    }
    with (
        _mock_post(outcomes) as mock_post,
        pytest.raises(ChatCompletionError, match="denied") as exc_info,
    ):
        _send()

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL]
    assert exc_info.value.status_code == endpoint_status
    assert exc_info.value.endpoint == BASE_URL
    assert exc_info.value.other_url_failure == f"{FALLBACK_URL} returned HTTP 401"


@pytest.mark.parametrize(
    "endpoint_body",
    ["<html>welcome</html>", {"status": "ok"}, {"choices_": []}],
)
def test_send_chat_request_falls_back_when_endpoint_answers_without_a_chat_response(
    confirmed_endpoints, endpoint_body: dict[str, Any] | str
):
    outcomes = {
        BASE_URL: [_response(200, endpoint_body)],
        FALLBACK_URL: [_response(200, CHAT_RESPONSE)],
    }
    with _mock_post(outcomes) as mock_post:
        assert _send() == CHAT_RESPONSE
        assert _send() == CHAT_RESPONSE

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, FALLBACK_URL]
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): FALLBACK_URL}


def test_send_chat_request_does_not_remember_endpoint_that_answers_without_a_chat_response(
    confirmed_endpoints,
):
    outcomes = {
        BASE_URL: [_response(200, {"status": "ok"})],
        FALLBACK_URL: [_response(200, {"status": "ok"}), _response(200, CHAT_RESPONSE)],
    }
    with _mock_post(outcomes) as mock_post:
        # Neither URL returns a chat response: the caller gets what it got before.
        assert _send() == {"status": "ok"}
        assert confirmed_endpoints == {}
        # Nothing was remembered, so the fallback is tried again and now answers.
        assert _send() == CHAT_RESPONSE

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, BASE_URL, FALLBACK_URL]
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): FALLBACK_URL}


def test_send_chat_request_raises_decode_error_when_neither_url_returns_json(confirmed_endpoints):
    outcomes = {
        BASE_URL: [_response(200, "<html>welcome</html>")],
        FALLBACK_URL: [_response(200, "<html>welcome</html>")],
    }
    with (
        _mock_post(outcomes) as mock_post,
        pytest.raises(requests.exceptions.JSONDecodeError, match="Expecting value"),
    ):
        _send()

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL]
    assert confirmed_endpoints == {}


def test_send_chat_request_raises_fallback_error_when_endpoint_answers_without_a_chat_response(
    confirmed_endpoints,
):
    outcomes = {
        BASE_URL: [_response(200, "<html>welcome</html>")],
        FALLBACK_URL: [_response(401, {"error": {"message": "Incorrect API key"}})],
    }
    with (
        _mock_post(outcomes) as mock_post,
        pytest.raises(ChatCompletionError, match="Incorrect API key") as exc_info,
    ):
        _send()

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL]
    assert exc_info.value.status_code == 401
    assert exc_info.value.endpoint == FALLBACK_URL
    assert exc_info.value.other_url_failure == f"{BASE_URL} returned HTTP 200"
    assert confirmed_endpoints == {}


def test_send_chat_request_accepts_any_json_object_without_a_chat_response_check(
    confirmed_endpoints,
):
    with _mock_post({BASE_URL: [_response(200, {"status": "ok"})]}) as mock_post:
        response = send_chat_request(
            endpoint=BASE_URL,
            headers={},
            payload={"messages": []},
            num_retries=0,
            fallback_endpoint=FALLBACK_URL,
        )

    assert response == {"status": "ok"}
    assert _called_urls(mock_post) == [BASE_URL]
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): BASE_URL}


@pytest.mark.parametrize(
    "transport_error",
    [requests.exceptions.Timeout("slow"), requests.exceptions.ConnectionError("reset")],
)
@pytest.mark.parametrize(
    "endpoint_outcome",
    [
        _response(404, "404 page not found"),
        _response(404, {"error": {"message": "Invalid URL"}}),
        _response(405, "method not allowed"),
        _response(200, "<html>welcome</html>"),
    ],
)
def test_send_chat_request_retries_transport_error_on_fallback_when_base_url_is_not_an_endpoint(
    confirmed_endpoints, endpoint_outcome: requests.Response, transport_error: Exception
):
    outcomes = {
        BASE_URL: [endpoint_outcome],
        FALLBACK_URL: [transport_error, _response(200, CHAT_RESPONSE)],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
    ):
        assert _send(num_retries=2) == CHAT_RESPONSE
        assert _send(num_retries=2) == CHAT_RESPONSE

    # The retry goes to the fallback, as it would if the fallback had been the endpoint.
    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, FALLBACK_URL, FALLBACK_URL]
    mock_sleep.assert_called_once_with(0)
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): FALLBACK_URL}


@pytest.mark.parametrize(
    ("transport_error", "expected_message"),
    [
        (
            requests.exceptions.Timeout("slow"),
            f"Request to {FALLBACK_URL} timed out after 300s ({BASE_URL} returned HTTP 404)",
        ),
        (
            requests.exceptions.ConnectionError("reset"),
            f"Failed to connect to {FALLBACK_URL}: reset ({BASE_URL} returned HTTP 404)",
        ),
    ],
)
def test_send_chat_request_raises_fallback_transport_error_when_its_retries_run_out(
    monkeypatch, confirmed_endpoints, transport_error: Exception, expected_message: str
):
    monkeypatch.delenv("MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS", raising=False)
    outcomes = {
        BASE_URL: [_response(404, "404 page not found")],
        FALLBACK_URL: [transport_error],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
        pytest.raises(MlflowException, match="returned HTTP 404") as exc_info,
    ):
        _send(num_retries=2)

    assert exc_info.value.message == expected_message
    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, FALLBACK_URL, FALLBACK_URL]
    assert mock_sleep.call_count == 2
    assert confirmed_endpoints == {}


@pytest.mark.parametrize("endpoint_status", [401, 403, 500, 503])
@pytest.mark.parametrize(
    "transport_error",
    [requests.exceptions.Timeout("slow"), requests.exceptions.ConnectionError("reset")],
)
def test_send_chat_request_does_not_retry_fallback_transport_error_when_endpoint_is_not_missing(
    confirmed_endpoints, endpoint_status: int, transport_error: Exception
):
    outcomes = {
        BASE_URL: [_response(endpoint_status, "denied")],
        FALLBACK_URL: [transport_error],
    }
    with (
        _mock_post(outcomes) as mock_post,
        pytest.raises(ChatCompletionError, match="denied") as exc_info,
    ):
        _send()

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL]
    assert exc_info.value.endpoint == BASE_URL
    assert exc_info.value.other_url_failure == (
        f"{FALLBACK_URL} failed with {type(transport_error).__name__}"
    )


@pytest.mark.parametrize("endpoint_status", [429, 500, 502, 503])
@pytest.mark.parametrize(
    "transport_error",
    [requests.exceptions.Timeout("slow"), requests.exceptions.ConnectionError("reset")],
)
def test_send_chat_request_keeps_trying_fallback_after_transport_error_while_endpoint_is_retried(
    confirmed_endpoints, endpoint_status: int, transport_error: Exception
):
    outcomes = {
        BASE_URL: [_response(endpoint_status, "<html>unavailable</html>")],
        FALLBACK_URL: [transport_error, _response(200, CHAT_RESPONSE)],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
    ):
        assert _send(num_retries=2) == CHAT_RESPONSE
        assert _send(num_retries=2) == CHAT_RESPONSE

    assert _called_urls(mock_post) == [
        BASE_URL,
        FALLBACK_URL,
        BASE_URL,
        FALLBACK_URL,
        FALLBACK_URL,
    ]
    mock_sleep.assert_called_once_with(0)
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): FALLBACK_URL}


@pytest.mark.parametrize(
    "transport_error",
    [requests.exceptions.Timeout("slow"), requests.exceptions.ConnectionError("reset")],
)
def test_send_chat_request_raises_endpoint_error_when_fallback_transport_errors_never_stop(
    confirmed_endpoints, transport_error: Exception
):
    outcomes = {
        BASE_URL: [_response(503, "<html>unavailable</html>")],
        FALLBACK_URL: [transport_error],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
        pytest.raises(ChatCompletionError, match="unavailable") as exc_info,
    ):
        _send(num_retries=2)

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL] * 3
    assert mock_sleep.call_count == 2
    assert exc_info.value.status_code == 503
    assert exc_info.value.endpoint == BASE_URL
    assert exc_info.value.other_url_failure == (
        f"{FALLBACK_URL} failed with {type(transport_error).__name__}"
    )
    assert confirmed_endpoints == {}


def test_send_chat_request_rules_fallback_out_after_a_non_transport_error(confirmed_endpoints):
    outcomes = {
        BASE_URL: [_response(503, "<html>unavailable</html>")],
        FALLBACK_URL: [requests.exceptions.TooManyRedirects("loop")],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
        pytest.raises(ChatCompletionError, match="unavailable") as exc_info,
    ):
        _send(num_retries=2)

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, BASE_URL, BASE_URL]
    assert mock_sleep.call_count == 2
    assert exc_info.value.other_url_failure == f"{FALLBACK_URL} failed with TooManyRedirects"


def test_send_chat_request_tries_fallback_once_per_call_and_keeps_retrying_endpoint(
    confirmed_endpoints,
):
    outcomes = {
        BASE_URL: [_response(503, "busy"), _response(503, "busy"), _response(200, CHAT_RESPONSE)],
        FALLBACK_URL: [_response(404, "not found")],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
    ):
        assert _send(num_retries=3) == CHAT_RESPONSE

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, BASE_URL, BASE_URL]
    assert mock_sleep.call_count == 2
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): BASE_URL}


def test_send_chat_request_retries_fallback_when_base_url_is_not_an_endpoint(
    confirmed_endpoints,
):
    outcomes = {
        BASE_URL: [_response(404, "not found")],
        FALLBACK_URL: [
            _response(503, "busy"),
            _response(429, "slow"),
            _response(200, CHAT_RESPONSE),
        ],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
    ):
        assert _send(num_retries=3) == CHAT_RESPONSE

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, FALLBACK_URL, FALLBACK_URL]
    assert mock_sleep.call_count == 2
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): FALLBACK_URL}


def test_send_chat_request_raises_fallback_error_when_its_retries_run_out(confirmed_endpoints):
    outcomes = {
        BASE_URL: [_response(405, "method not allowed")],
        FALLBACK_URL: [_response(503, "busy")],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
        pytest.raises(ChatCompletionError, match="busy") as exc_info,
    ):
        _send(num_retries=2)

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, FALLBACK_URL, FALLBACK_URL]
    assert mock_sleep.call_count == 2
    assert exc_info.value.status_code == 503
    assert exc_info.value.endpoint == FALLBACK_URL
    assert exc_info.value.other_url_failure == f"{BASE_URL} returned HTTP 405"
    assert confirmed_endpoints == {}


def test_send_chat_request_keeps_trying_fallback_while_both_urls_fail_transiently(
    confirmed_endpoints,
):
    outcomes = {
        BASE_URL: [_response(503, "busy")],
        FALLBACK_URL: [_response(503, "busy"), _response(200, CHAT_RESPONSE)],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
    ):
        assert _send(num_retries=3) == CHAT_RESPONSE

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, BASE_URL, FALLBACK_URL]
    mock_sleep.assert_called_once()
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): FALLBACK_URL}


def test_send_chat_request_does_not_retry_fallback_when_endpoint_rejects_the_request(
    confirmed_endpoints,
):
    outcomes = {
        BASE_URL: [_response(401, {"error": {"message": "bad key"}})],
        FALLBACK_URL: [_response(503, "busy")],
    }
    with (
        _mock_post(outcomes) as mock_post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
        pytest.raises(ChatCompletionError, match="bad key") as exc_info,
    ):
        _send(num_retries=3)

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL]
    mock_sleep.assert_not_called()
    assert exc_info.value.status_code == 401
    assert exc_info.value.other_url_failure == f"{FALLBACK_URL} returned HTTP 503"


def test_send_chat_request_does_not_try_fallback_after_endpoint_has_answered(
    confirmed_endpoints,
):
    outcomes = {BASE_URL: [_response(200, CHAT_RESPONSE), _response(500, "oops")]}
    with _mock_post(outcomes) as mock_post:
        assert _send() == CHAT_RESPONSE
        with pytest.raises(ChatCompletionError, match="oops") as exc_info:
            _send()

    assert _called_urls(mock_post) == [BASE_URL, BASE_URL]
    assert exc_info.value.other_url_failure is None


def test_send_chat_request_adopts_fallback_that_rejects_the_payload(confirmed_endpoints):
    context_error = {"error": {"message": "This model's maximum context length is 8192 tokens"}}
    outcomes = {
        BASE_URL: [_response(404, "not found")],
        FALLBACK_URL: [_response(400, context_error)],
    }
    with (
        _mock_post(outcomes) as mock_post,
        pytest.raises(ChatCompletionError, match="maximum context length") as exc_info,
    ):
        _send()

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL]
    assert exc_info.value.is_context_window_error
    assert exc_info.value.endpoint == FALLBACK_URL
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): FALLBACK_URL}


def test_send_chat_request_remembers_the_endpoint_per_fallback(confirmed_endpoints):
    messages_url = "http://host/v1/messages"
    outcomes = {
        BASE_URL: [_response(404, "not found")],
        FALLBACK_URL: [_response(200, CHAT_RESPONSE)],
        messages_url: [_response(200, CHAT_RESPONSE)],
    }
    with _mock_post(outcomes) as mock_post:
        _send()
        _send(fallback_endpoint=messages_url)

    assert _called_urls(mock_post) == [BASE_URL, FALLBACK_URL, BASE_URL, messages_url]


@pytest.mark.parametrize(
    "message",
    [
        "This model's maximum context length is 8192 tokens",
        "response_format is not supported by this model",
    ],
)
def test_send_chat_request_does_not_try_fallback_when_endpoint_rejects_the_payload(
    confirmed_endpoints, message: str
):
    outcomes = {
        BASE_URL: [_response(400, {"error": {"message": message}}), _response(500, "oops")],
    }
    with _mock_post(outcomes) as mock_post:
        with pytest.raises(ChatCompletionError, match=message) as exc_info:
            _send()
        # The 400 showed that the URL is a chat API, so later errors do not try the fallback.
        with pytest.raises(ChatCompletionError, match="oops"):
            _send()

    assert _called_urls(mock_post) == [BASE_URL, BASE_URL]
    assert exc_info.value.endpoint == BASE_URL
    assert exc_info.value.other_url_failure is None
    assert confirmed_endpoints == {(BASE_URL, FALLBACK_URL): BASE_URL}


def test_send_chat_request_does_not_try_fallback_on_connection_error(confirmed_endpoints):
    outcomes = {BASE_URL: [requests.exceptions.ConnectionError("refused")]}
    with (
        _mock_post(outcomes) as mock_post,
        pytest.raises(MlflowException, match="Failed to connect to http://host/v1"),
    ):
        _send()

    assert _called_urls(mock_post) == [BASE_URL]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://host/v1", "http://host/v1"),
        ("https://user:pass@host:8080/v1?token=secret#frag", "https://host:8080/v1"),
    ],
)
def test_redact_url(url: str, expected: str):
    assert redact_url(url) == expected
