import asyncio
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest import mock

import aiohttp
import anyio
import pytest
import requests
from packaging.version import Version

import mlflow
from mlflow.entities import SpanStatusCode, SpanType
from mlflow.entities.assessment import Feedback
from mlflow.entities.gateway_guardrail import GuardrailAction, GuardrailStage
from mlflow.exceptions import MlflowException
from mlflow.gateway.budget import _compute_cost_from_child_spans
from mlflow.gateway.guardrails import (
    GuardrailViolation,
    JudgeGuardrail,
    UnsupportedGuardrailScorerError,
)
from mlflow.genai.judges import ModelAPI, make_judge
from mlflow.genai.scorers.llm_backend import ScorerLLMClient
from mlflow.genai.utils.gateway_utils import _resolve_gateway_uri
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import CostKey, SpanAttributeKey
from mlflow.types.chat import ChatCompletionResponse
from mlflow.utils.workspace_context import (
    clear_server_request_workspace,
    set_server_request_workspace,
)
from mlflow.utils.workspace_utils import WORKSPACE_HEADER_NAME

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_request(text="Hello, world!"):
    return {"messages": [{"role": "user", "content": text}]}


def _make_response(text="I'm a helpful assistant."):
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 10},
    }


class _SimpleScorer:
    """Minimal scorer that returns a fixed value and tracks call count."""

    def __init__(self, return_value: Any) -> None:
        self.call_count = 0
        self._return_value = return_value

    def __call__(self, **kwargs) -> Any:
        self.call_count += 1
        return self._return_value


def _feedback(value, rationale="some rationale"):
    return Feedback(value=value, rationale=rationale)


# ---------------------------------------------------------------------------
# BEFORE / VALIDATION
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_before_validation_pass():
    scorer = _SimpleScorer(_feedback(value=True))
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "test")
    req = _make_request()
    result = await guard.process_request(req)
    assert result is req
    assert scorer.call_count == 1


@pytest.mark.asyncio
async def test_before_validation_block():
    scorer = _SimpleScorer(_feedback(value=False, rationale="toxic content"))
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, name="safety")
    with pytest.raises(GuardrailViolation, match="safety.*toxic content"):
        await guard.process_request(_make_request())
    assert scorer.call_count == 1


@pytest.mark.asyncio
async def test_before_validation_skips_response():
    scorer = _SimpleScorer(_feedback(value=False))
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "test")
    resp = _make_response()
    result = await guard.process_response(_make_request(), resp)
    assert result is resp
    assert scorer.call_count == 0


# ---------------------------------------------------------------------------
# AFTER / VALIDATION
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_after_validation_pass():
    scorer = _SimpleScorer(_feedback(value="yes"))
    guard = JudgeGuardrail(scorer, GuardrailStage.AFTER, GuardrailAction.VALIDATION, "test")
    req = _make_request("What is 2+2?")
    resp = _make_response("4")
    result = await guard.process_response(req, resp)
    assert result is resp
    assert scorer.call_count == 1


@pytest.mark.asyncio
async def test_after_validation_block():
    scorer = _SimpleScorer(_feedback(value="no", rationale="PII detected"))
    guard = JudgeGuardrail(scorer, GuardrailStage.AFTER, GuardrailAction.VALIDATION, name="pii")
    with pytest.raises(GuardrailViolation, match="pii.*PII detected"):
        await guard.process_response(_make_request(), _make_response())
    assert scorer.call_count == 1


@pytest.mark.asyncio
async def test_after_validation_skips_request():
    scorer = _SimpleScorer(_feedback(value=False))
    guard = JudgeGuardrail(scorer, GuardrailStage.AFTER, GuardrailAction.VALIDATION, "test")
    req = _make_request()
    result = await guard.process_request(req)
    assert result is req
    assert scorer.call_count == 0


# ---------------------------------------------------------------------------
# SANITIZATION
# ---------------------------------------------------------------------------


def _send_request_returning(payload):
    return mock.AsyncMock(return_value={"choices": [{"message": {"content": json.dumps(payload)}}]})


@pytest.mark.asyncio
async def test_before_sanitization_rewrites_request():
    scorer = _SimpleScorer(_feedback(value=False, rationale="contains PII"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="http://localhost:5000",
        action_endpoint_name="ep-sanitizer",
    )
    sanitized = _make_request("my SSN is [REDACTED]")
    with mock.patch("mlflow.gateway.guardrails.send_request", _send_request_returning(sanitized)):
        result = await guard.process_request(_make_request("my SSN is 123-45-6789"))
    assert result == sanitized


@pytest.mark.asyncio
async def test_after_sanitization_rewrites_response():
    scorer = _SimpleScorer(_feedback(value=False, rationale="toxic language"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.AFTER,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="http://localhost:5000",
        action_endpoint_name="ep-sanitizer",
    )
    sanitized = _make_response("Polite version")
    with mock.patch("mlflow.gateway.guardrails.send_request", _send_request_returning(sanitized)):
        result = await guard.process_response(_make_request(), _make_response("rude text"))
    assert result == sanitized


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action_llm_url", "action_endpoint_name", "match"),
    [
        ("http://127.0.0.1:5000", None, "requires an action endpoint"),
        (None, "ep-sanitizer", "reported no TCP address"),
    ],
)
async def test_sanitization_without_endpoint_or_server_address_raises(
    action_llm_url, action_endpoint_name, match
):
    scorer = _SimpleScorer(_feedback(value=False, rationale="issue found"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url=action_llm_url,
        action_endpoint_name=action_endpoint_name,
    )
    with pytest.raises(GuardrailViolation, match=match):
        await guard.process_request(_make_request())


# A 253-character DNS name, the longest allowed.
_LONGEST_HOST_NAME = ".".join(["a" * 63] * 3 + ["a" * 61])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action_llm_url", "host_header", "expected_server_hostname"),
    [
        ("http://127.0.0.1:5000", "mlflow.example.com", None),
        ("https://127.0.0.1:5000", "mlflow.example.com:8443", "mlflow.example.com"),
        ("https://127.0.0.1:5000", None, None),
        ("https://127.0.0.1:5000", _LONGEST_HOST_NAME, _LONGEST_HOST_NAME),
        ("https://127.0.0.1:5000", f"{_LONGEST_HOST_NAME}.", f"{_LONGEST_HOST_NAME}."),
    ],
)
async def test_sanitization_sends_host_and_tls_server_hostname(
    action_llm_url, host_header, expected_server_hostname
):
    scorer = _SimpleScorer(_feedback(value=False, rationale="contains PII"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url=action_llm_url,
        action_endpoint_name="ep-sanitizer",
        host_header=host_header,
    )
    send = _send_request_returning(_make_request("cleaned"))
    with mock.patch("mlflow.gateway.guardrails.send_request", send):
        await guard.process_request(_make_request("raw"))

    kwargs = send.call_args.kwargs
    assert kwargs["base_url"] == action_llm_url
    assert kwargs["server_hostname"] == expected_server_hostname
    assert kwargs["headers"].get("Host") == host_header


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace", ["team-a", None])
async def test_sanitization_sends_request_workspace(workspace):
    scorer = _SimpleScorer(_feedback(value=False, rationale="contains PII"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="http://127.0.0.1:5000",
        action_endpoint_name="ep-sanitizer",
    )
    send = _send_request_returning(_make_request("cleaned"))
    set_server_request_workspace(workspace)
    try:
        with mock.patch("mlflow.gateway.guardrails.send_request", send):
            await guard.process_request(_make_request("raw"))
    finally:
        clear_server_request_workspace()

    assert send.call_args.kwargs["headers"].get(WORKSPACE_HEADER_NAME) == workspace


@pytest.mark.asyncio
async def test_sanitization_tls_requires_aiohttp_server_hostname_support(monkeypatch):
    monkeypatch.setattr("mlflow.gateway.guardrails._AIOHTTP_VERSION", Version("3.8.6"))
    scorer = _SimpleScorer(_feedback(value=False, rationale="contains PII"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="https://127.0.0.1:5000",
        action_endpoint_name="ep-sanitizer",
        host_header="mlflow.example.com",
    )
    with pytest.raises(GuardrailViolation, match=r"needs aiohttp>=3\.9"):
        await guard.process_request(_make_request())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        aiohttp.ClientConnectionError("Cannot connect to host 127.0.0.1:5000"),
        asyncio.TimeoutError(),
    ],
)
async def test_sanitization_request_error_raises_violation(error):
    scorer = _SimpleScorer(_feedback(value=False, rationale="issue"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="http://127.0.0.1:5000",
        action_endpoint_name="ep-sanitizer",
    )
    with (
        mock.patch("mlflow.gateway.guardrails.send_request", side_effect=error),
        pytest.raises(GuardrailViolation, match="could not reach the action endpoint") as exc_info,
    ):
        await guard.process_request(_make_request())
    assert "127.0.0.1" not in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host_header",
    [
        "10.[",
        f"10.{'a' * 64}.example.com",
        "mlflow\x00.example.com",
        f"{_LONGEST_HOST_NAME}a",
    ],
)
async def test_sanitization_tls_rejects_unusable_host(host_header):
    scorer = _SimpleScorer(_feedback(value=False, rationale="issue"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="https://127.0.0.1:5000",
        action_endpoint_name="ep-sanitizer",
        host_header=host_header,
    )
    send = _send_request_returning(_make_request("cleaned"))
    with (
        mock.patch("mlflow.gateway.guardrails.send_request", send),
        pytest.raises(GuardrailViolation, match="could not use the request's host"),
    ):
        await guard.process_request(_make_request())
    send.assert_not_called()


@pytest.mark.asyncio
async def test_sanitization_invalid_json_raises():
    scorer = _SimpleScorer(_feedback(value=False, rationale="fix"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="http://localhost:5000",
        action_endpoint_name="ep-sanitizer",
    )
    with (
        mock.patch(
            "mlflow.gateway.guardrails.send_request",
            mock.AsyncMock(return_value={"choices": [{"message": {"content": "not json"}}]}),
        ),
        pytest.raises(GuardrailViolation, match="invalid JSON"),
    ):
        await guard.process_request(_make_request())


@pytest.mark.asyncio
async def test_sanitization_network_error_raises():
    from fastapi import HTTPException

    scorer = _SimpleScorer(_feedback(value=False, rationale="issue"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="http://localhost:5000",
        action_endpoint_name="ep-sanitizer",
    )
    with (
        mock.patch(
            "mlflow.gateway.guardrails.send_request",
            side_effect=HTTPException(status_code=503, detail="timed out"),
        ),
        pytest.raises(GuardrailViolation, match="Sanitization request failed"),
    ):
        await guard.process_request(_make_request())


@pytest.mark.asyncio
async def test_sanitization_passes_on_good_content():
    scorer = _SimpleScorer(_feedback(value=True))
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.SANITIZATION, "test")
    req = _make_request()
    assert await guard.process_request(req) is req


@pytest.mark.asyncio
async def test_sanitization_skips_response_format_when_no_schema_provided():
    # When payload_schema is None (the default), sanitization omits response_format.
    # Used by passthrough endpoints, where ChatCompletionRequest shares field names
    # with provider-specific shapes (e.g. Anthropic also uses messages/max_tokens),
    # making reliable detection impossible — so callers explicitly opt in via payload_schema.
    scorer = _SimpleScorer(_feedback(value=False, rationale="issue"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="http://localhost:5000",
        action_endpoint_name="ep-sanitizer",
    )
    sanitized = _make_request("cleaned")
    captured: list[dict[str, Any]] = []

    async def capture_send_request(*args, **kwargs):
        captured.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(sanitized)}}]}

    with mock.patch("mlflow.gateway.guardrails.send_request", side_effect=capture_send_request):
        await guard.process_request(_make_request())

    assert "response_format" not in captured[0]["payload"]


def _make_full_response(text="I'm a helpful assistant."):
    """Return a response dict that satisfies ChatCompletionResponse validation."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 123,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }


@pytest.mark.asyncio
async def test_sanitization_uses_response_format_for_chat_response():
    scorer = _SimpleScorer(_feedback(value=False, rationale="issue"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.AFTER,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="http://localhost:5000",
        action_endpoint_name="ep-sanitizer",
    )
    sanitized = _make_full_response("cleaned")
    captured: list[dict[str, Any]] = []

    async def capture_send_request(*args, **kwargs):
        captured.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(sanitized)}}]}

    with mock.patch("mlflow.gateway.guardrails.send_request", side_effect=capture_send_request):
        await guard.process_response(
            _make_request(),
            _make_full_response("bad"),
            payload_schema=ChatCompletionResponse.model_json_schema(),
        )

    assert captured[0]["payload"]["response_format"]["json_schema"]["schema"] == (
        ChatCompletionResponse.model_json_schema()
    )


@pytest.mark.asyncio
async def test_sanitization_skips_response_format_for_passthrough_payload():
    scorer = _SimpleScorer(_feedback(value=False, rationale="issue"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "test",
        action_llm_url="http://localhost:5000",
        action_endpoint_name="ep-sanitizer",
    )
    # Anthropic-style payload that doesn't conform to ChatCompletionRequest
    anthropic_request = {
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 1024,
    }
    sanitized = {**anthropic_request}
    captured: list[dict[str, Any]] = []

    async def capture_send_request(*args, **kwargs):
        captured.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(sanitized)}}]}

    with mock.patch("mlflow.gateway.guardrails.send_request", side_effect=capture_send_request):
        await guard.process_request(anthropic_request)

    assert "response_format" not in captured[0]["payload"]


# ---------------------------------------------------------------------------
# _is_passing with Feedback values
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("value", "expected_pass"),
    [
        (True, True),
        (False, False),
        ("yes", True),
        ("Yes", True),
        ("YES", True),
        ("no", False),
        ("unknown", False),
        ("anything_else", False),
    ],
)
async def test_is_passing_feedback_values(value, expected_pass):
    scorer = _SimpleScorer(_feedback(value=value))
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "test")
    if expected_pass:
        result = await guard.process_request(_make_request())
        assert result is not None
    else:
        with pytest.raises(GuardrailViolation, match="blocked"):
            await guard.process_request(_make_request())
    assert scorer.call_count == 1


@pytest.mark.asyncio
async def test_unexpected_feedback_value_type_raises():
    scorer = _SimpleScorer(_feedback(value=1))  # int inside Feedback is not supported
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "test")
    with pytest.raises(TypeError, match="unexpected value type"):
        await guard.process_request(_make_request())


# ---------------------------------------------------------------------------
# Plain scalar return values (scorer returns bool/str directly)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("value", "expected_pass"),
    [
        (True, True),
        (False, False),
        ("yes", True),
        ("no", False),
    ],
)
async def test_is_passing_plain_scalar(value, expected_pass):
    scorer = _SimpleScorer(value)
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "test")
    if expected_pass:
        result = await guard.process_request(_make_request())
        assert result is not None
    else:
        with pytest.raises(GuardrailViolation, match="blocked"):
            await guard.process_request(_make_request())
    assert scorer.call_count == 1


@pytest.mark.asyncio
async def test_unexpected_scorer_type_raises():
    scorer = _SimpleScorer(42)  # int is not a supported return type
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "test")
    with pytest.raises(TypeError, match="unexpected value type"):
        await guard.process_request(_make_request())


# ---------------------------------------------------------------------------
# list[Feedback] return value
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_feedback_all_pass():
    scorer = _SimpleScorer([_feedback(value=True), _feedback(value="yes")])
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "test")
    result = await guard.process_request(_make_request())
    assert result is not None
    assert scorer.call_count == 1


@pytest.mark.asyncio
async def test_list_feedback_one_fails():
    scorer = _SimpleScorer([
        _feedback(value=True),
        _feedback(value=False, rationale="unsafe"),
    ])
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, name="multi")
    with pytest.raises(GuardrailViolation, match="multi.*unsafe"):
        await guard.process_request(_make_request())
    assert scorer.call_count == 1


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_empty_messages_request():
    scorer = _SimpleScorer(_feedback(value=True))
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "test")
    result = await guard.process_request({"messages": []})
    assert result == {"messages": []}
    assert scorer.call_count == 1


@pytest.mark.asyncio
async def test_empty_choices_response():
    scorer = _SimpleScorer(_feedback(value=True))
    guard = JudgeGuardrail(scorer, GuardrailStage.AFTER, GuardrailAction.VALIDATION, "test")
    result = await guard.process_response(_make_request(), {"choices": []})
    assert result == {"choices": []}
    assert scorer.call_count == 1


# ---------------------------------------------------------------------------
# from_entity conversion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_from_entity():
    mock_serialized_scorer = {"name": "safety-guard"}
    mock_scorer_version = mock.MagicMock()
    mock_scorer_version.serialized_scorer = mock_serialized_scorer

    entity = mock.MagicMock()
    entity.scorer = mock_scorer_version
    entity.name = "safety-guard"
    entity.stage = GuardrailStage.BEFORE
    entity.action = GuardrailAction.VALIDATION
    entity.action_endpoint_name = None

    with mock.patch(
        "mlflow.genai.scorers.Scorer.model_validate",
        return_value=_SimpleScorer(_feedback(value=True)),
    ) as mock_validate:
        guard = JudgeGuardrail.from_entity(entity)
        mock_validate.assert_called_once_with(mock_serialized_scorer)

    assert isinstance(guard, JudgeGuardrail)
    assert guard.stage == GuardrailStage.BEFORE
    assert guard.action == GuardrailAction.VALIDATION
    assert guard.name == "safety-guard"
    assert guard.action_llm_url is None

    result = await guard.process_request(_make_request())
    assert result is not None


def test_from_entity_with_action_endpoint():
    mock_serialized_scorer = {"name": "sanitizer-guard"}
    mock_scorer_version = mock.MagicMock()
    mock_scorer_version.serialized_scorer = mock_serialized_scorer

    entity = mock.MagicMock()
    entity.scorer = mock_scorer_version
    entity.name = "sanitizer-guard"
    entity.stage = GuardrailStage.BEFORE
    entity.action = GuardrailAction.SANITIZATION
    entity.action_endpoint_name = "my-ep"

    with mock.patch(
        "mlflow.genai.scorers.Scorer.model_validate",
        return_value=_SimpleScorer(_feedback(value=True)),
    ):
        guard = JudgeGuardrail.from_entity(
            entity, gateway_uri="http://127.0.0.1:5000", host_header="mlflow.example.com"
        )

    assert guard.action_llm_url == "http://127.0.0.1:5000"
    assert guard.action_endpoint_name == "my-ep"
    assert guard.host_header == "mlflow.example.com"


def test_from_entity_rejects_custom_code_scorer():
    entity = mock.MagicMock()
    entity.scorer.serialized_scorer = {
        "name": "custom",
        "call_source": "return True",
        "call_signature": "(outputs)",
        "original_func_name": "custom",
    }
    entity.stage = GuardrailStage.BEFORE
    entity.action = GuardrailAction.VALIDATION

    with pytest.raises(UnsupportedGuardrailScorerError, match="gateway guardrails do not support"):
        JudgeGuardrail.from_entity(entity)


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"model": "oobabooga:/http://127.0.0.1/x"}, "must be a model name, not a URL"),
        (
            {"model": "openai:/gpt-4o", "inference_params": {"api_base": "http://127.0.0.1/"}},
            "inference_params must not contain 'api_base'",
        ),
        (
            {"model": "sap:/gpt-4o", "inference_params": {"api_key": '{"url": "http://h/"}'}},
            "'api_key' must not be a JSON object",
        ),
        (
            {"model": "oci:/m", "inference_params": {"oci_key_file": "/made/up/oci_api_key.pem"}},
            "inference_params must not contain 'oci_key_file'",
        ),
        (
            {
                "model": "chatgpt:/m",
                "inference_params": {"chatgpt_auth_file": "/made/up/chatgpt/auth.json"},
            },
            "inference_params must not contain 'chatgpt_auth_file'",
        ),
    ],
)
def test_from_entity_rejects_scorer_with_destination_options(options, reason, monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    entity = mock.MagicMock()
    entity.name = "stored-guard"
    entity.scorer.serialized_scorer = {
        "name": "judge",
        "instructions_judge_pydantic_data": options,
    }

    with (
        mock.patch("mlflow.genai.scorers.Scorer.model_validate") as mock_validate,
        pytest.raises(UnsupportedGuardrailScorerError, match=reason) as exc,
    ):
        JudgeGuardrail.from_entity(entity)

    assert "Guardrail 'stored-guard' cannot run its scorer" in exc.value.message
    assert "127.0.0.1" not in exc.value.message
    assert "/made/up/" not in exc.value.message
    mock_validate.assert_not_called()


def _judge_entity(judge):
    entity = mock.MagicMock()
    entity.scorer.serialized_scorer = json.loads(json.dumps(judge.model_dump()))
    entity.name = "safety-guard"
    entity.stage = GuardrailStage.BEFORE
    entity.action = GuardrailAction.VALIDATION
    entity.action_endpoint_name = None
    return entity


@pytest.fixture
def in_server_tracking_uri(monkeypatch):
    # Inside the server process, the tracking URI is the backend store, not an HTTP URL.
    monkeypatch.delenv("MLFLOW_GATEWAY_URI", raising=False)
    with mock.patch(
        "mlflow.genai.utils.gateway_utils.get_tracking_uri", return_value="sqlite:///mlflow.db"
    ):
        yield


def test_from_entity_keeps_gateway_judge_as_registered():
    judge = make_judge(
        name="jev",
        instructions="Is {{ inputs }} safe?",
        model="gateway:/jev",
        model_api="decisions",
        feedback_value_type=bool,
    )

    guard = JudgeGuardrail.from_entity(
        _judge_entity(judge),
        gateway_uri="http://127.0.0.1:5000",
    )

    assert guard.scorer.model == "gateway:/jev"
    assert guard.scorer.model_api == ModelAPI.DECISIONS
    assert guard.scorer._base_url is None


def test_gateway_decisions_judge_calls_system_one_on_server(in_server_tracking_uri):
    judge = make_judge(
        name="jev",
        instructions="Is {{ inputs }} safe?",
        model="gateway:/jev",
        model_api="decisions",
        feedback_value_type=bool,
    )
    guard = JudgeGuardrail.from_entity(_judge_entity(judge), gateway_uri="http://127.0.0.1:5000")
    response = mock.Mock(status_code=200)
    response.json.return_value = {
        "model": "jev-1.14.0",
        "answers": {"evaluation": {"type": "noul", "noul": 0.9}},
    }

    with mock.patch(
        "mlflow.genai.judges.typesafe.http_request", return_value=response
    ) as http_request:
        result = guard._invoke_judge(inputs=_make_request())

    assert result.value is True
    http_request.assert_called_once()
    assert http_request.call_args.kwargs["host_creds"].host == "http://127.0.0.1:5000"
    assert http_request.call_args.kwargs["endpoint"] == "/gateway/typesafe/v1/systemone"


def test_gateway_chat_judge_resolves_server_on_server(in_server_tracking_uri):
    judge = make_judge(
        name="safe",
        instructions="Is {{ inputs }} safe?",
        model="gateway:/chat-judge",
        feedback_value_type=bool,
    )
    guard = JudgeGuardrail.from_entity(_judge_entity(judge), gateway_uri="http://127.0.0.1:5000")

    def invoke_chat(**kwargs):
        assert kwargs["base_url"] is None
        assert _resolve_gateway_uri() == "http://127.0.0.1:5000"
        return Feedback(name="safe", value=True)

    with mock.patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model", side_effect=invoke_chat
    ):
        result = guard._invoke_judge(inputs=_make_request())

    assert result.value is True
    with pytest.raises(MlflowException, match="Gateway provider requires an HTTP"):
        _resolve_gateway_uri()


@pytest.mark.asyncio
@pytest.mark.parametrize("usage_tracking", [True, False])
@pytest.mark.parametrize("stage", [GuardrailStage.BEFORE, GuardrailStage.AFTER])
async def test_gateway_chat_judge_sends_caller_credentials(
    in_server_tracking_uri, monkeypatch, stage, usage_tracking
):
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)
    judge = make_judge(
        name="safe",
        instructions="Is {{ inputs }} safe?",
        model="gateway:/chat-judge",
        feedback_value_type=str,
    )
    entity = _judge_entity(judge)
    entity.stage = stage
    guard = JudgeGuardrail.from_entity(entity, gateway_uri="http://127.0.0.1:5000")
    auth_headers = {"x-mlflow-authorization": "Basic caller", "authorization": "Bearer agent-key"}
    response = mock.Mock(status_code=200)
    response.json.return_value = {
        "id": "1",
        "object": "chat.completion",
        "created": 1,
        "model": "chat-judge",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": '{"result": "yes", "rationale": "ok"}'},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }

    with mock.patch(
        "mlflow.genai.judges.adapters.utils.requests.post", return_value=response
    ) as mock_post:
        kwargs = {"auth_headers": auth_headers, "usage_tracking": usage_tracking}
        if stage == GuardrailStage.BEFORE:
            await guard.process_request(_make_request(), **kwargs)
        else:
            await guard.process_response(_make_request(), _make_response(), **kwargs)

    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["url"].startswith("http://127.0.0.1:5000/gateway/")
    assert auth_headers.items() <= mock_post.call_args.kwargs["headers"].items()


@pytest.mark.parametrize(
    ("server_env", "expected"),
    [
        ({}, {"authorization": "Bearer caller", "cookie": ""}),
        ({"MLFLOW_TRACKING_USERNAME": "u", "MLFLOW_TRACKING_PASSWORD": "p"}, {}),
        ({"MLFLOW_TRACKING_TOKEN": "server-token"}, {}),
    ],
)
def test_gateway_decisions_judge_sends_caller_credentials(
    in_server_tracking_uri, monkeypatch, server_env, expected
):
    for name in ("USERNAME", "PASSWORD", "TOKEN", "AUTH"):
        monkeypatch.delenv(f"MLFLOW_TRACKING_{name}", raising=False)
    for name, value in server_env.items():
        monkeypatch.setenv(name, value)
    judge = make_judge(
        name="jev",
        instructions="Is {{ inputs }} safe?",
        model="gateway:/jev",
        model_api="decisions",
        feedback_value_type=bool,
    )
    guard = JudgeGuardrail.from_entity(_judge_entity(judge), gateway_uri="http://127.0.0.1:5000")
    response = mock.Mock(status_code=200)
    response.json.return_value = {
        "model": "jev-1.14.0",
        "answers": {"evaluation": {"type": "noul", "noul": 0.9}},
    }

    with mock.patch(
        "mlflow.genai.judges.typesafe.http_request", return_value=response
    ) as http_request:
        guard._invoke_judge(inputs=_make_request(), auth_headers={"authorization": "Bearer caller"})

    http_request.assert_called_once()
    headers = http_request.call_args.kwargs["extra_headers"]
    assert {k: v for k, v in headers.items() if k in ("authorization", "cookie")} == expected


def _chat_judge():
    return make_judge(
        name="safe",
        instructions="Is {{ inputs }} safe?",
        model="gateway:/chat-judge",
        feedback_value_type=str,
    )


def _decisions_judge():
    return make_judge(
        name="jev",
        instructions="Is {{ inputs }} safe?",
        model="gateway:/jev",
        model_api="decisions",
        feedback_value_type=bool,
    )


def _third_party_scorer():
    # Third-party scorers call the model through this client.
    return lambda inputs: ScorerLLMClient("gateway:/chat-judge").complete_prompt(str(inputs))


@pytest.mark.parametrize("make_scorer", [_chat_judge, _decisions_judge, _third_party_scorer])
@pytest.mark.parametrize(
    ("auth_headers", "expected"),
    [
        ({"authorization": "Bearer caller"}, "Bearer caller"),
        ({"cookie": "session=caller"}, None),
    ],
)
def test_gateway_judge_caller_credentials_take_precedence_over_netrc(
    in_server_tracking_uri, monkeypatch, tmp_path, make_scorer, auth_headers, expected
):
    for name in ("USERNAME", "PASSWORD", "TOKEN", "AUTH"):
        monkeypatch.delenv(f"MLFLOW_TRACKING_{name}", raising=False)
    netrc = tmp_path / "netrc"
    netrc.write_text("default login netrc-user password netrc-password\n")
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    guard = JudgeGuardrail(
        scorer=make_scorer(),
        stage=GuardrailStage.BEFORE,
        action=GuardrailAction.VALIDATION,
        name="safety-guard",
        gateway_uri="http://127.0.0.1:5000",
    )

    with (
        mock.patch.object(
            requests.Session,
            "send",
            autospec=True,
            side_effect=requests.ConnectionError("refused"),
        ) as send,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as mock_sleep,
        pytest.raises((MlflowException, requests.ConnectionError), match="refused"),
    ):
        guard._invoke_judge(inputs=_make_request(), auth_headers=auth_headers)

    # Skip unrelated requests, such as the model catalog and telemetry config fetches.
    judge_calls = [c for c in send.call_args_list if c.args[1].url.startswith(guard.gateway_uri)]
    assert judge_calls[-1].args[1].headers.get("Authorization") == expected
    assert mock_sleep.call_count == len(judge_calls) - 1


def test_from_entity_does_not_rewrite_non_gateway_model_uri():
    from mlflow.genai.judges.instructions_judge import InstructionsJudge

    mock_instructions_judge = mock.MagicMock(spec=InstructionsJudge)
    mock_instructions_judge.model = "openai:/gpt-4o"
    mock_instructions_judge.name = "my-judge"
    mock_instructions_judge._instructions = "Is this safe? {{ inputs }}"
    mock_instructions_judge._feedback_value_type = None
    mock_instructions_judge._inference_params = None

    entity = mock.MagicMock()
    entity.scorer.serialized_scorer = {}
    entity.name = "safety-guard"
    entity.stage = GuardrailStage.BEFORE
    entity.action = GuardrailAction.VALIDATION
    entity.action_endpoint_name = None

    with mock.patch(
        "mlflow.genai.scorers.Scorer.model_validate", return_value=mock_instructions_judge
    ):
        guard = JudgeGuardrail.from_entity(entity, gateway_uri="http://127.0.0.1:5000")

    assert guard.scorer is mock_instructions_judge


# ---------------------------------------------------------------------------
# Judges that call back into this server
# ---------------------------------------------------------------------------


def _run_judge(guard, usage_tracking=False):
    if guard.stage == GuardrailStage.BEFORE:
        return guard.process_request(_make_request(), usage_tracking=usage_tracking)
    return guard.process_response(_make_request(), _make_response(), usage_tracking=usage_tracking)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [GuardrailStage.BEFORE, GuardrailStage.AFTER])
@pytest.mark.parametrize("usage_tracking", [False, True])
async def test_judge_leaves_default_thread_pool_to_the_call_it_waits_for(stage, usage_tracking):
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1, thread_name_prefix="default"))

    def score(**kwargs):
        # Authentication and DNS for a gateway:/ judge's call run in the default pool.
        served = asyncio.run_coroutine_threadsafe(asyncio.to_thread(lambda: True), loop)
        return served.result(timeout=10)

    guard = JudgeGuardrail(score, stage, GuardrailAction.VALIDATION, "safety")
    await _run_judge(guard, usage_tracking)


@pytest.mark.asyncio
@pytest.mark.parametrize("usage_tracking", [False, True])
async def test_concurrent_nested_judges_do_not_wait_for_each_others_threads(usage_tracking):
    loop = asyncio.get_running_loop()
    # More than asyncio's default pool (at most 32 threads) and AnyIO's default limiter (40).
    num_requests = 50
    all_outer_judges_running = threading.Barrier(num_requests)
    inner = JudgeGuardrail(
        lambda **kwargs: True, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "inner"
    )

    def score(**kwargs):
        all_outer_judges_running.wait(timeout=20)
        served = asyncio.run_coroutine_threadsafe(_run_judge(inner, usage_tracking), loop)
        served.result(timeout=20)
        return True

    outer = JudgeGuardrail(score, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "outer")
    await asyncio.gather(*(_run_judge(outer, usage_tracking) for _ in range(num_requests)))


@pytest.mark.asyncio
async def test_cancelled_untraced_judge_returns_without_waiting_for_the_judge():
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finish = threading.Event()

    def score(**kwargs):
        loop.call_soon_threadsafe(started.set)
        assert finish.wait(timeout=10)
        return True

    guard = JudgeGuardrail(score, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "safety")

    async def cancel_once_started(scope):
        await started.wait()
        scope.cancel()

    try:
        with anyio.CancelScope() as scope:
            asyncio.create_task(cancel_once_started(scope))
            with anyio.fail_after(5):
                await _run_judge(guard, usage_tracking=False)
        assert scope.cancelled_caught
    finally:
        finish.set()


# ---------------------------------------------------------------------------
# Tracing: spans created during guardrail execution
# ---------------------------------------------------------------------------


@pytest.fixture
def tracing_experiment():
    exp_id = mlflow.create_experiment(f"guardrail-tracing-{uuid.uuid4()}")
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def _get_span_map(experiment_id):
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1, f"Expected 1 trace, got {len(traces)}"
    return {s.name: s for s in traces[0].data.spans}


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [GuardrailStage.BEFORE, GuardrailStage.AFTER])
@pytest.mark.parametrize("late_error", [False, True])
async def test_cancelled_judge_records_usage_before_ending_spans(
    tracing_experiment, stage, late_error
):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finish = threading.Event()

    def score(**kwargs):
        with mlflow.start_span("judge-model", span_type=SpanType.LLM) as span:
            loop.call_soon_threadsafe(started.set)
            assert finish.wait(timeout=5)
            span.set_attribute(SpanAttributeKey.LLM_COST, {CostKey.TOTAL_COST: 1.8})
        if late_error:
            raise RuntimeError("Judge failed after disconnect")
        return True

    guard = JudgeGuardrail(score, stage, GuardrailAction.VALIDATION, "safety")
    with mlflow.start_span("gateway") as root:
        if stage == GuardrailStage.BEFORE:
            call = guard.process_request(_make_request(), usage_tracking=True)
        else:
            call = guard.process_response(_make_request(), _make_response(), usage_tracking=True)
        task = asyncio.create_task(call)
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel("client disconnected")
        loop.call_soon(finish.set)
        with pytest.raises(asyncio.CancelledError, match="client disconnected"):
            await asyncio.wait_for(task, timeout=5)

        assert _compute_cost_from_child_spans(root.trace_id) == 1.8

    spans = _get_span_map(tracing_experiment)
    assert spans["guardrail/safety"].status.status_code == SpanStatusCode.ERROR
    assert spans["judge"].status.status_code == SpanStatusCode.ERROR
    assert spans["judge-model"].end_time_ns <= spans["judge"].end_time_ns


@pytest.mark.asyncio
async def test_process_request_creates_guardrail_and_judge_spans(tracing_experiment):
    scorer = _SimpleScorer(_feedback(value=True))
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "safety")

    @mlflow.trace
    async def _run():
        return await guard.process_request(_make_request(), usage_tracking=True)

    result = await _run()
    assert result == _make_request()

    spans = _get_span_map(tracing_experiment)
    assert "guardrail/safety" in spans
    assert "judge" in spans

    gspan = spans["guardrail/safety"]
    jspan = spans["judge"]
    assert gspan.span_type == SpanType.GUARDRAIL
    assert jspan.span_type == SpanType.EVALUATOR
    assert jspan.outputs == {"passed": True, "rationale": "some rationale"}
    assert jspan.parent_id == gspan.span_id


@pytest.mark.asyncio
async def test_process_request_no_spans_when_usage_tracking_off(tracing_experiment):
    scorer = _SimpleScorer(_feedback(value=True))
    guard = JudgeGuardrail(scorer, GuardrailStage.BEFORE, GuardrailAction.VALIDATION, "safety")
    result = await guard.process_request(_make_request(), usage_tracking=False)
    assert result == _make_request()

    traces = TracingClient().search_traces(locations=[tracing_experiment])
    assert len(traces) == 0


@pytest.mark.asyncio
async def test_process_response_creates_guardrail_and_judge_spans(tracing_experiment):
    scorer = _SimpleScorer(_feedback(value=True))
    guard = JudgeGuardrail(scorer, GuardrailStage.AFTER, GuardrailAction.VALIDATION, "pii")

    @mlflow.trace
    async def _run():
        return await guard.process_response(_make_request(), _make_response(), usage_tracking=True)

    await _run()

    spans = _get_span_map(tracing_experiment)
    assert "guardrail/pii" in spans
    assert "judge" in spans

    gspan = spans["guardrail/pii"]
    jspan = spans["judge"]
    assert gspan.span_type == SpanType.GUARDRAIL
    assert jspan.span_type == SpanType.EVALUATOR
    assert jspan.parent_id == gspan.span_id


@pytest.mark.asyncio
async def test_sanitization_creates_span_when_usage_tracking_on(tracing_experiment):
    scorer = _SimpleScorer(_feedback(value=False, rationale="contains PII"))
    guard = JudgeGuardrail(
        scorer,
        GuardrailStage.BEFORE,
        GuardrailAction.SANITIZATION,
        "pii-guard",
        action_llm_url="http://localhost:5000",
        action_endpoint_name="ep-sanitizer",
    )
    sanitized = _make_request("my SSN is [REDACTED]")

    @mlflow.trace
    async def _run():
        with mock.patch(
            "mlflow.gateway.guardrails.send_request", _send_request_returning(sanitized)
        ):
            return await guard.process_request(
                _make_request("my SSN is 123-45-6789"), usage_tracking=True
            )

    result = await _run()
    assert result == sanitized

    spans = _get_span_map(tracing_experiment)
    assert "guardrail/pii-guard" in spans
    assert "judge" in spans
    assert "sanitization" in spans

    gspan = spans["guardrail/pii-guard"]
    jspan = spans["judge"]
    san_span = spans["sanitization"]
    assert san_span.span_type == SpanType.LLM
    assert jspan.outputs == {"passed": False, "rationale": "contains PII"}
    assert jspan.parent_id == gspan.span_id
    assert san_span.parent_id == gspan.span_id
