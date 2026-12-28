import json
from collections import Counter
from functools import partial
from typing import Any
from unittest import mock

import pydantic
import pytest
import requests

from mlflow.entities import Feedback, TraceData
from mlflow.entities.trace import Trace
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_state import TraceState
from mlflow.exceptions import MlflowException
from mlflow.gateway.config import EndpointConfig
from mlflow.gateway.constants import MLFLOW_GATEWAY_CALLER_HEADER, GatewayCaller
from mlflow.gateway.providers.openai import OpenAIConfig
from mlflow.gateway.providers.openai_compatible import OpenAICompatibleAdapter
from mlflow.genai.evaluation.rate_limiter import (
    NoOpRateLimiter,
    call_with_retry,
    eval_retry_context,
)
from mlflow.genai.judges import make_judge
from mlflow.genai.judges.adapters.base_adapter import AdapterInvocationInput
from mlflow.genai.judges.adapters.gateway_adapter import (
    GatewayAdapter,
    InvokeOutput,
    _build_request,
    _get_base_url_fallback_endpoint,
    _get_max_context_tokens,
    _invoke_via_gateway,
    _parse_response_message,
    _should_proactively_prune,
)
from mlflow.genai.judges.adapters.utils import ChatCompletionError, is_context_window_error
from mlflow.genai.judges.utils.tool_calling_utils import _remove_oldest_tool_call_pair
from mlflow.genai.scorers import ConversationCompleteness, scorer
from mlflow.genai.scorers.base import Scorer, make_scorer_ensemble
from mlflow.genai.scorers.job import _score_session_traces
from mlflow.genai.scorers.online.entities import CompletedSession
from mlflow.genai.scorers.online.sampler import OnlineScorerSampler
from mlflow.genai.scorers.online.session_processor import (
    OnlineSessionScoringProcessor,
    SessionScoringTask,
)
from mlflow.genai.utils.gateway_utils import GatewayConfig, gateway_caller
from mlflow.metrics.genai.model_utils import _get_provider_instance, _MlflowGatewayProvider
from mlflow.tracing.constant import TraceMetadataKey
from mlflow.types.llm import ChatMessage


@pytest.fixture
def mock_trace():
    trace_info = TraceInfo(
        trace_id="test-trace",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=1234567890,
        state=TraceState.OK,
    )
    return Trace(info=trace_info, data=None)


def _chat_response(content, tool_calls=None, usage=None):
    """Build a mock OpenAI-format chat completions response dict."""
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _mock_provider(endpoint_url="https://api.openai.com/v1/chat/completions", headers=None):
    provider = mock.MagicMock()
    provider.get_endpoint_url.return_value = endpoint_url
    provider.headers = headers or {}
    provider.adapter_class = OpenAICompatibleAdapter
    # config.model.name is used by chat_to_model to add "model" to the payload
    provider.config.model.name = "gpt-4"
    return provider


# --- is_applicable tests ---


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "mistral", "gateway"])
def test_native_providers_applicable(provider):
    assert GatewayAdapter.is_applicable(model_uri=f"{provider}:/test-model", prompt="test")


def test_unsupported_provider_not_applicable():
    assert not GatewayAdapter.is_applicable(model_uri="unknown_provider:/test-model", prompt="test")


def test_endpoints_with_string_prompt_applicable():
    assert GatewayAdapter.is_applicable(model_uri="endpoints:/my-endpoint", prompt="test prompt")


def test_endpoints_with_list_prompt_not_applicable():
    assert not GatewayAdapter.is_applicable(
        model_uri="endpoints:/my-endpoint",
        prompt=[ChatMessage(role="user", content="test")],
    )


# --- invoke with trace tests ---


def test_invoke_with_trace_calls_tool_loop(mock_trace):
    mock_output = InvokeOutput(
        response=json.dumps({"result": "yes", "rationale": "Looks good"}),
        request_id="req-123",
        num_prompt_tokens=10,
        num_completion_tokens=5,
    )

    adapter = GatewayAdapter()
    input_params = AdapterInvocationInput(
        model_uri="openai:/gpt-4",
        prompt=[ChatMessage(role="user", content="evaluate this")],
        assessment_name="test_metric",
        trace=mock_trace,
    )

    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ) as mock_invoke:
        result = adapter.invoke(input_params)

    mock_invoke.assert_called_once()
    call_kwargs = mock_invoke.call_args[1]
    assert call_kwargs["provider"] == "openai"
    assert call_kwargs["model_name"] == "gpt-4"
    assert call_kwargs["trace"] is mock_trace

    assert result.feedback.name == "test_metric"
    assert result.feedback.value == "yes"
    assert result.feedback.rationale == "Looks good"
    assert result.feedback.trace_id == "test-trace"


def test_invoke_with_trace_string_prompt(mock_trace):
    mock_output = InvokeOutput(
        response=json.dumps({"result": "no", "rationale": "Bad"}),
        request_id=None,
        num_prompt_tokens=None,
        num_completion_tokens=None,
    )

    adapter = GatewayAdapter()
    input_params = AdapterInvocationInput(
        model_uri="openai:/gpt-4",
        prompt="evaluate this string",
        assessment_name="test_metric",
        trace=mock_trace,
    )

    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ) as mock_invoke:
        result = adapter.invoke(input_params)

    mock_invoke.assert_called_once()
    assert result.feedback.value == "no"


# --- invoke without trace tests ---


def test_invoke_without_trace_uses_tool_calling_loop():
    # Non-endpoints providers always go through _invoke_with_tools (even without a trace)
    # so that token usage is captured for JUDGE_COST tracking.
    adapter = GatewayAdapter()
    mock_output = InvokeOutput(
        response=json.dumps({"result": "yes", "rationale": "ok"}),
        request_id=None,
        num_prompt_tokens=None,
        num_completion_tokens=None,
    )
    input_params = AdapterInvocationInput(
        model_uri="openai:/gpt-4",
        prompt=[ChatMessage(role="user", content="test")],
        assessment_name="test_metric",
    )

    with mock.patch.object(
        adapter, "_invoke_and_handle_tools", return_value=mock_output
    ) as mock_invoke:
        result = adapter.invoke(input_params)

    mock_invoke.assert_called_once()
    assert result.feedback.value == "yes"


@pytest.mark.parametrize(
    "model_uri", ["bedrock:/anthropic.claude-v2", "amazon-bedrock:/anthropic.claude-v2"]
)
@pytest.mark.parametrize(
    "prompt", ["test", [ChatMessage(role="user", content="test")]], ids=["str", "messages"]
)
def test_invoke_bedrock_without_trace_skips_tool_calling_loop(model_uri, prompt):
    adapter = GatewayAdapter()
    input_params = AdapterInvocationInput(
        model_uri=model_uri,
        prompt=prompt,
        assessment_name="test_metric",
    )

    with (
        mock.patch.object(adapter, "_invoke_and_handle_tools") as mock_tools,
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._invoke_via_gateway",
            return_value=json.dumps({"result": "yes", "rationale": "ok"}),
        ) as mock_gateway,
    ):
        result = adapter.invoke(input_params)

    mock_tools.assert_not_called()
    mock_gateway.assert_called_once()
    assert result.feedback.value == "yes"


def test_invoke_parses_response_with_newlines_in_json_strings():
    adapter = GatewayAdapter()
    # Simulate LLM response with literal newlines inside JSON string values
    response_with_newlines = (
        '{\n  "rationale": "Let\'s think step by step.\n'
        'The response is clear.",\n  "result": "yes"\n}'
    )

    # Verify this response is indeed invalid under strict JSON parsing
    with pytest.raises(json.JSONDecodeError, match="Invalid control character"):
        json.loads(response_with_newlines)

    mock_output = InvokeOutput(
        response=response_with_newlines,
        request_id=None,
        num_prompt_tokens=None,
        num_completion_tokens=None,
    )
    input_params = AdapterInvocationInput(
        model_uri="ollama:/llama3.2:3b",
        prompt=[ChatMessage(role="user", content="test")],
        assessment_name="test_metric",
    )

    with mock.patch.object(
        adapter, "_invoke_and_handle_tools", return_value=mock_output
    ) as mock_invoke:
        result = adapter.invoke(input_params)

    mock_invoke.assert_called_once()
    assert result.feedback.value == "yes"
    assert "\nThe response is clear." in result.feedback.rationale


# --- invoke_with_structured_output tests ---


def test_invoke_with_structured_output_success():
    class TestSchema(pydantic.BaseModel):
        result: str
        confidence: float

    adapter = GatewayAdapter()
    mock_output = InvokeOutput(
        response=json.dumps({"result": "yes", "confidence": 0.95}),
        request_id="req-1",
        num_prompt_tokens=10,
        num_completion_tokens=5,
    )

    with mock.patch.object(adapter, "_invoke_and_handle_tools", return_value=mock_output):
        result = adapter.invoke_with_structured_output(
            model_uri="openai:/gpt-4",
            messages=[ChatMessage(role="user", content="test")],
            output_schema=TestSchema,
        )

    assert isinstance(result, TestSchema)
    assert result.result == "yes"
    assert result.confidence == 0.95


def test_invoke_with_structured_output_invalid_json():
    class TestSchema(pydantic.BaseModel):
        result: str

    adapter = GatewayAdapter()
    mock_output = InvokeOutput(
        response="not valid json",
        request_id=None,
        num_prompt_tokens=None,
        num_completion_tokens=None,
    )

    with mock.patch.object(adapter, "_invoke_and_handle_tools", return_value=mock_output):
        with pytest.raises(MlflowException, match="Failed to parse response"):
            adapter.invoke_with_structured_output(
                model_uri="openai:/gpt-4",
                messages=[ChatMessage(role="user", content="test")],
                output_schema=TestSchema,
            )


# --- endpoint restriction tests ---


def test_endpoints_rejects_base_url():
    adapter = GatewayAdapter()
    input_params = AdapterInvocationInput(
        model_uri="endpoints:/my-ep",
        prompt="test",
        assessment_name="test_metric",
        base_url="http://proxy:8080",
    )

    with pytest.raises(MlflowException, match="base_url and extra_headers are not supported"):
        adapter.invoke(input_params)


def test_endpoints_rejects_trace(mock_trace):
    adapter = GatewayAdapter()
    input_params = AdapterInvocationInput(
        model_uri="endpoints:/my-ep",
        prompt="test",
        assessment_name="test_metric",
        trace=mock_trace,
    )

    with pytest.raises(MlflowException, match="Trace-based tool calling is not supported"):
        adapter.invoke(input_params)


# --- _invoke_via_gateway with gateway:/ URI tests ---


def _gateway_chat_response(content):
    return {
        "id": "chatcmpl-gw",
        "object": "chat.completion",
        "created": 0,
        "model": "my-endpoint",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def test_invoke_via_gateway_string_prompt():
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.score_model_on_payload",
        return_value='{"result": "yes", "rationale": "ok"}',
    ) as mock_score:
        result = _invoke_via_gateway(
            model_uri="gateway:/my-endpoint",
            provider="gateway",
            prompt="Is this helpful?",
        )

    assert '{"result": "yes"' in result
    mock_score.assert_called_once()
    assert mock_score.call_args[1]["payload"] == "Is this helpful?"


def test_invoke_via_gateway_list_prompt():
    messages = [
        {"role": "system", "content": "You are a judge"},
        {"role": "user", "content": "test"},
    ]

    with (
        mock.patch(
            "mlflow.metrics.genai.model_utils._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.metrics.genai.model_utils._send_request",
            return_value=_gateway_chat_response('{"result": "no", "rationale": "bad"}'),
        ) as mock_send,
    ):
        _invoke_via_gateway(
            model_uri="gateway:/my-endpoint",
            provider="gateway",
            prompt=messages,
        )

    call_kwargs = mock_send.call_args[1]
    assert call_kwargs["payload"]["model"] == "gpt-4"
    assert any(m["content"] == "test" for m in call_kwargs["payload"]["messages"])


def test_invoke_via_gateway_with_inference_params():
    with (
        mock.patch(
            "mlflow.metrics.genai.model_utils._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.metrics.genai.model_utils._send_request",
            return_value=_gateway_chat_response("ok"),
        ) as mock_send,
    ):
        _invoke_via_gateway(
            model_uri="gateway:/my-endpoint",
            provider="gateway",
            prompt=[{"role": "user", "content": "test"}],
            inference_params={"temperature": 0.5},
        )

    call_kwargs = mock_send.call_args[1]
    assert call_kwargs["payload"]["temperature"] == 0.5


def test_invoke_via_gateway_endpoint_url():
    gw_config = GatewayConfig(
        api_base="http://myserver:8080/gateway/v1/",
        endpoint_name="my-endpoint",
        extra_headers=None,
    )
    openai_config = OpenAIConfig(
        openai_api_key="mlflow-gateway-auth",
        openai_api_base=gw_config.api_base.rstrip("/"),
    )
    route_config = EndpointConfig(
        name="gateway",
        endpoint_type="llm/v1/chat",
        model={"provider": "openai", "name": "my-endpoint", "config": openai_config.model_dump()},
    )
    provider = _MlflowGatewayProvider(route_config)
    assert provider.get_endpoint_url("llm/v1/chat") == (
        "http://myserver:8080/gateway/v1/chat/completions"
    )


# --- _build_request tests ---


def test_build_request_basic():
    messages = [ChatMessage(role="user", content="hello")]
    payload = _build_request(
        messages=messages,
        tools=None,
        response_format=None,
        include_response_format=False,
        inference_params=None,
    )
    assert payload["messages"] == [{"role": "user", "content": "hello"}]
    assert "tools" not in payload
    assert "response_format" not in payload


def test_build_request_with_tools():
    messages = [ChatMessage(role="user", content="test")]
    tools = [{"type": "function", "function": {"name": "get_info", "parameters": {}}}]
    payload = _build_request(
        messages=messages,
        tools=tools,
        response_format=None,
        include_response_format=False,
        inference_params=None,
    )
    assert payload["tools"] == tools
    assert payload["tool_choice"] == "auto"


def test_build_request_with_inference_params():
    messages = [ChatMessage(role="user", content="test")]
    payload = _build_request(
        messages=messages,
        tools=None,
        response_format=None,
        include_response_format=False,
        inference_params={"temperature": 0.5, "max_tokens": 100},
    )
    assert payload["temperature"] == 0.5
    assert payload["max_tokens"] == 100


def test_build_request_response_format_is_strict():
    # Regression test for https://github.com/mlflow/mlflow/issues/23981: the AI
    # Gateway (and openai/azure providers) reject a json_schema response format
    # unless it is strict and every object - including nested $defs - declares
    # additionalProperties=False.
    class Address(pydantic.BaseModel):
        city: str

    class CustomSchema(pydantic.BaseModel):
        result: int
        rationale: str
        address: Address

    payload = _build_request(
        messages=[ChatMessage(role="user", content="test")],
        tools=None,
        response_format=CustomSchema,
        include_response_format=True,
        inference_params=None,
    )

    response_format = payload["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["Address"]["additionalProperties"] is False


# --- _parse_response_message tests ---


def test_parse_response_basic():
    resp = _chat_response("Hello!")
    msg, usage = _parse_response_message(resp, provider=_mock_provider())
    assert isinstance(msg, ChatMessage)
    assert msg.role == "assistant"
    assert msg.content == "Hello!"
    assert msg.tool_calls is None


def test_parse_response_with_tool_calls():
    tool_calls = [
        {"id": "call_1", "type": "function", "function": {"name": "test", "arguments": "{}"}}
    ]
    resp = _chat_response(None, tool_calls=tool_calls)
    msg, usage = _parse_response_message(resp, provider=_mock_provider())
    assert msg.content is None
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "call_1"


def test_parse_response_empty_choices_raises():
    resp = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
        "choices": [],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    with pytest.raises(MlflowException, match="Empty choices"):
        _parse_response_message(resp, provider=_mock_provider())


def test_parse_anthropic_response_with_tool_calls(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    provider = _get_provider_instance("anthropic", "claude-3-5-sonnet")

    anthropic_response = {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet",
        "content": [
            {"type": "text", "text": "Let me check that."},
            {
                "type": "tool_use",
                "id": "toolu_abc",
                "name": "get_root_span",
                "input": {"trace_id": "tr-123"},
            },
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 50, "output_tokens": 30},
    }

    msg, usage = _parse_response_message(anthropic_response, provider)
    assert msg.role == "assistant"
    assert msg.content == "Let me check that."
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "toolu_abc"
    assert msg.tool_calls[0].function.name == "get_root_span"


def test_parse_anthropic_response_text_only(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    provider = _get_provider_instance("anthropic", "claude-3-5-sonnet")

    anthropic_response = {
        "id": "msg_456",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet",
        "content": [{"type": "text", "text": '{"result": "yes", "rationale": "Looks good"}'}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }

    msg, usage = _parse_response_message(anthropic_response, provider)
    assert msg.role == "assistant"
    assert msg.tool_calls is None
    parsed = json.loads(msg.content)
    assert parsed["result"] == "yes"


# --- _remove_oldest_tool_call_pair tests ---


def test_remove_tool_call_pair():
    messages = [
        ChatMessage(role="user", content="test"),
        ChatMessage(
            role="assistant",
            tool_calls=[{"id": "call_1", "function": {"name": "f", "arguments": "{}"}}],
        ),
        ChatMessage(role="tool", content="result", tool_call_id="call_1", name="f"),
        ChatMessage(role="assistant", content="final answer"),
    ]
    result = _remove_oldest_tool_call_pair(messages)
    assert len(result) == 2
    assert result[0].role == "user"
    assert result[1].role == "assistant"
    assert result[1].content == "final answer"


def test_remove_no_tool_calls_returns_none():
    messages = [
        ChatMessage(role="user", content="test"),
        ChatMessage(role="assistant", content="answer"),
    ]
    assert _remove_oldest_tool_call_pair(messages) is None


def test_remove_oldest_tool_call_pair_with_dict_tool_calls():
    msg_user = mock.MagicMock(role="user", tool_calls=None, tool_call_id=None)
    msg_assistant = mock.MagicMock(
        role="assistant",
        tool_calls=[{"id": "call_1", "function": {"name": "f"}}],
        tool_call_id=None,
    )
    msg_tool = mock.MagicMock(role="tool", tool_calls=None, tool_call_id="call_1")
    msg_final = mock.MagicMock(role="assistant", tool_calls=None, tool_call_id=None, content="done")

    result = _remove_oldest_tool_call_pair([msg_user, msg_assistant, msg_tool, msg_final])
    assert len(result) == 2
    assert result[0].role == "user"
    assert result[1].role == "assistant"


# --- is_context_window_error tests ---


@pytest.mark.parametrize(
    "message",
    [
        "maximum context length exceeded",
        "This model's maximum context length is 8192 tokens",
        "Request too large: too many tokens",
    ],
)
def test_context_window_errors(message):
    assert is_context_window_error(message)


def test_non_context_error():
    assert not is_context_window_error("invalid api key")


# --- _get_provider tests ---


def test_get_provider_delegates_to_get_provider_instance(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    provider = _get_provider_instance("openai", "gpt-4")
    assert provider.adapter_class is not None
    assert provider.config is not None
    assert provider.config.model.name == "gpt-4"
    assert "openai.com" in provider.get_endpoint_url("llm/v1/chat")
    header_keys_lower = {k.lower() for k in provider.headers}
    assert "authorization" in header_keys_lower or "api-key" in header_keys_lower


def test_get_provider_openai_honors_custom_api_base(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:9876/v1")
    provider = _get_provider_instance("openai", "gpt-4")
    assert provider.get_endpoint_url("llm/v1/chat").startswith("http://127.0.0.1:9876/v1")


def test_get_provider_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    provider = _get_provider_instance("anthropic", "claude-3-5-sonnet")
    assert provider.config.model.name == "claude-3-5-sonnet"
    assert "anthropic.com" in provider.get_endpoint_url("llm/v1/chat")


def test_get_provider_instance_gateway():
    mock_config = mock.MagicMock()
    mock_config.api_base = "http://localhost:5000/gateway/mlflow/v1/"
    mock_config.extra_headers = {"X-Auth": "token"}

    with mock.patch(
        "mlflow.metrics.genai.model_utils.get_gateway_config",
        return_value=mock_config,
    ):
        provider = _get_provider_instance("gateway", "my-endpoint")

    assert "chat/completions" in provider.get_endpoint_url("llm/v1/chat")
    assert provider.config is not None
    assert provider.config.model.name == "my-endpoint"
    assert provider.headers == {"X-Auth": "token"}
    payload = provider.adapter_class.chat_to_model(
        {"messages": [{"role": "user", "content": "hi"}]}, provider.config
    )
    assert payload["model"] == "my-endpoint"


def test_get_provider_instance_gateway_with_base_url():
    with mock.patch("mlflow.metrics.genai.model_utils.get_gateway_config") as mock_get_config:
        provider = _get_provider_instance(
            "gateway",
            "my-endpoint",
            base_url="http://localhost:5000/gateway/mlflow/v1/chat/completions",
        )
        mock_get_config.assert_not_called()

    assert isinstance(provider, _MlflowGatewayProvider)
    assert provider.config.model.name == "my-endpoint"
    assert provider.headers == {}


def test_get_provider_unsupported_raises():
    with pytest.raises(MlflowException, match="not supported"):
        _get_provider_instance("nonexistent-provider", "some-model")


# --- _invoke_and_handle_tools tests ---


def test_single_shot_no_tools():
    response_json = _chat_response(json.dumps({"result": "yes", "rationale": "Looks good"}))

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            return_value=response_json,
        ) as mock_send,
    ):
        output = GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="test")],
            trace=None,
            num_retries=3,
        )

    assert isinstance(output, InvokeOutput)
    assert json.loads(output.response) == {"result": "yes", "rationale": "Looks good"}
    assert output.num_prompt_tokens == 10
    assert output.num_completion_tokens == 5
    mock_send.assert_called_once()


def test_tool_calling_loop(mock_trace):
    tool_call_response = _chat_response(
        None,
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_trace_info", "arguments": "{}"},
            }
        ],
    )
    final_response = _chat_response(json.dumps({"result": "yes", "rationale": "Trace looks good"}))

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=[tool_call_response, final_response],
        ) as mock_send,
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._process_tool_calls",
        ) as mock_process,
    ):
        mock_process.return_value = [
            ChatMessage(
                role="tool",
                content='{"trace_id": "test-trace"}',
                tool_call_id="call_1",
                name="get_trace_info",
            )
        ]

        output = GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="evaluate this")],
            trace=mock_trace,
            num_retries=3,
        )

    assert mock_send.call_count == 2
    mock_process.assert_called_once()
    assert json.loads(output.response) == {"result": "yes", "rationale": "Trace looks good"}


@pytest.mark.parametrize(
    ("call_ids", "signatures", "prune", "parallel"),
    [
        (["call_1"], ["sig_1"], False, False),
        ([None, None], ["sig_1", "sig_2"], False, False),
        ([None, None], ["sig_1", None], False, False),
        (["call_1", "call_2"], ["sig_1", "sig_2"], True, False),
        (["call_1", "call_2"], ["sig_1", None], False, True),
        (["call_1", "call_2"], [None, "sig_2"], False, True),
    ],
)
def test_tool_calling_loop_preserves_gemini_thought_signatures(
    mock_trace, monkeypatch, call_ids, signatures, prune, parallel
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def response(parts):
        return {
            "candidates": [
                {
                    "content": {"role": "model", "parts": parts},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        }

    parts = []
    for call_id, sig in zip(call_ids, signatures, strict=True):
        function_call = {"name": "get_trace_info", "args": {}}
        if call_id is not None:
            function_call["id"] = call_id
        part = {"functionCall": function_call}
        if sig is not None:
            part["thoughtSignature"] = sig
        parts.append(part)
    responses = [response(parts)] if parallel else [response([part]) for part in parts]
    if prune:
        responses.append(
            ChatCompletionError(
                400, "maximum context length exceeded", is_context_window_error=True
            )
        )
    responses.append(response([{"text": json.dumps({"result": "yes", "rationale": "ok"})}]))

    def process_tool_calls(tool_calls, trace):
        return [
            ChatMessage(
                role="tool",
                content='{"trace_id": "test-trace"}',
                tool_call_id=tc.id,
                name=tc.function.name,
            )
            for tc in tool_calls
        ]

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=responses,
        ) as mock_send,
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._process_tool_calls",
            side_effect=process_tool_calls,
        ) as mock_process,
    ):
        output = GatewayAdapter()._invoke_and_handle_tools(
            provider="gemini",
            model_name="gemini-3-flash",
            messages=[ChatMessage(role="user", content="evaluate this")],
            trace=mock_trace,
            num_retries=0,
        )

    tool_rounds = 1 if parallel else len(signatures)
    assert mock_send.call_count == tool_rounds + 1 + int(prune)
    assert mock_process.call_args_list == [
        mock.call(tool_calls=mock.ANY, trace=mock_trace) for _ in range(tool_rounds)
    ]
    assert json.loads(output.response) == {"result": "yes", "rationale": "ok"}
    final_payload = mock_send.call_args_list[-1].kwargs["payload"]
    model_turns = [c for c in final_payload["contents"] if c["role"] == "model"]
    expected_signatures = signatures[1:] if prune else signatures
    assert len(model_turns) == (1 if parallel else len(expected_signatures))
    assert [
        part.get("thoughtSignature") for turn in model_turns for part in turn["parts"]
    ] == expected_signatures
    if parallel:
        assert sum("thoughtSignature" in part for part in model_turns[0]["parts"]) == 1
    if prune or parallel:
        assert [
            part["functionResponse"]["id"]
            for turn in final_payload["contents"]
            for part in turn["parts"]
            if "functionResponse" in part
        ] == (["call_2"] if prune else call_ids)
    if len(call_ids) == 1:
        assert model_turns[0]["parts"] == [
            {
                "functionCall": {"id": "call_1", "name": "get_trace_info", "args": {}},
                "thoughtSignature": "sig_1",
            }
        ]


def test_token_counts_accumulated_across_iterations(mock_trace):
    # Tokens from all iterations (including tool-call rounds) should be summed,
    # matching LiteLLM adapter behavior which accumulates cost across iterations.
    tool_call_response = _chat_response(
        None,
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_trace_info", "arguments": "{}"},
            }
        ],
        usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    )
    final_response = _chat_response(
        json.dumps({"result": "yes", "rationale": "ok"}),
        usage={"prompt_tokens": 150, "completion_tokens": 30, "total_tokens": 180},
    )

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=[tool_call_response, final_response],
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._process_tool_calls",
            return_value=[
                ChatMessage(role="tool", content="{}", tool_call_id="c1", name="get_trace_info")
            ],
        ),
    ):
        output = GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="evaluate this")],
            trace=mock_trace,
            num_retries=3,
        )

    assert output.num_prompt_tokens == 250  # 100 + 150
    assert output.num_completion_tokens == 50  # 20 + 30


def test_context_window_error_triggers_pruning(mock_trace):
    final_response = _chat_response(json.dumps({"result": "yes", "rationale": "ok"}))

    tool_call_response = _chat_response(
        None,
        tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        ],
    )

    call_count = 0

    def mock_send_side_effect(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return tool_call_response
        elif call_count == 2:
            raise ChatCompletionError(
                status_code=400,
                message="maximum context length exceeded",
                is_context_window_error=True,
            )
        else:
            return final_response

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=mock_send_side_effect,
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._process_tool_calls",
            return_value=[ChatMessage(role="tool", content="{}", tool_call_id="c1", name="f")],
        ),
    ):
        output = GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="test")],
            trace=mock_trace,
            num_retries=3,
        )

    assert call_count == 3
    assert json.loads(output.response) == {"result": "yes", "rationale": "ok"}


def test_max_iterations_exceeded(mock_trace, monkeypatch):
    tool_call_response = _chat_response(
        None,
        tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        ],
    )

    monkeypatch.setenv("MLFLOW_JUDGE_MAX_ITERATIONS", "1")

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            return_value=tool_call_response,
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._process_tool_calls",
            return_value=[ChatMessage(role="tool", content="{}", tool_call_id="c1", name="f")],
        ),
    ):
        with pytest.raises(MlflowException, match="iteration limit of 1 exceeded"):
            GatewayAdapter()._invoke_and_handle_tools(
                provider="openai",
                model_name="gpt-4",
                messages=[ChatMessage(role="user", content="test")],
                trace=mock_trace,
                num_retries=3,
            )


def test_response_format_fallback():
    class TestSchema(pydantic.BaseModel):
        result: str = pydantic.Field(description="test")

    final_response = _chat_response(json.dumps({"result": "yes"}))

    call_count = 0

    def mock_send_side_effect(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ChatCompletionError(
                status_code=400,
                message="response_format is not supported",
            )
        return final_response

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=mock_send_side_effect,
        ),
    ):
        output = GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="test")],
            trace=None,
            num_retries=3,
            response_format=TestSchema,
        )

    assert call_count == 2
    assert json.loads(output.response) == {"result": "yes"}


def test_response_format_capability_cached_globally():
    from mlflow.genai.judges.adapters.gateway_adapter import _MODEL_RESPONSE_FORMAT_CAPABILITIES

    class TestSchema(pydantic.BaseModel):
        result: str = pydantic.Field(description="test")

    cache_key = "openai/gpt-4-test-cache"
    _MODEL_RESPONSE_FORMAT_CAPABILITIES.pop(cache_key, None)

    final_response = _chat_response(json.dumps({"result": "yes"}))

    call_count = 0

    def mock_send_side_effect(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ChatCompletionError(
                status_code=400,
                message="response_format is not supported",
            )
        return final_response

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=mock_send_side_effect,
        ),
    ):
        # First call: fails with response_format, retries without, caches
        GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4-test-cache",
            messages=[ChatMessage(role="user", content="test")],
            trace=None,
            num_retries=3,
            response_format=TestSchema,
        )

    assert cache_key in _MODEL_RESPONSE_FORMAT_CAPABILITIES
    assert _MODEL_RESPONSE_FORMAT_CAPABILITIES[cache_key] is False

    # Second call: should skip response_format without hitting an error
    call_count = 0

    def mock_send_no_error(**kwargs):
        nonlocal call_count
        call_count += 1
        return final_response

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=mock_send_no_error,
        ) as mock_send,
    ):
        GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4-test-cache",
            messages=[ChatMessage(role="user", content="test")],
            trace=None,
            num_retries=3,
            response_format=TestSchema,
        )

    # Should succeed on first try (no error), meaning response_format was skipped
    assert call_count == 1
    payload = mock_send.call_args.kwargs["payload"]
    assert "response_format" not in payload

    # Cleanup
    _MODEL_RESPONSE_FORMAT_CAPABILITIES.pop(cache_key, None)


def test_custom_base_url_overrides_provider():
    response_json = _chat_response(json.dumps({"result": "yes"}))

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            return_value=response_json,
        ) as mock_send,
    ):
        GatewayAdapter()._invoke_and_handle_tools(
            provider="anthropic",
            model_name="claude-3",
            messages=[ChatMessage(role="user", content="test")],
            trace=None,
            num_retries=3,
            base_url="https://custom.proxy.com/v1",
        )

    call_kwargs = mock_send.call_args[1]
    assert "custom.proxy.com" in call_kwargs["endpoint"]


@pytest.mark.parametrize(
    ("provider", "base_url", "expected"),
    [
        ("openai", "http://host/v1", "http://host/v1/chat/completions"),
        ("openai", "http://host/v1/", "http://host/v1/chat/completions"),
        ("openai", "http://host", "http://host/chat/completions"),
        ("openai", "http://host/judge?key=1", "http://host/judge/chat/completions?key=1"),
        # The query string is the caller's (a signed URL, say) and is kept as it is.
        ("openai", "http://host/judge?sig=a..b", "http://host/judge/chat/completions?sig=a..b"),
        (
            "openai",
            "http://host/judge?sig=a%2Fb&x=%2e%2e",
            "http://host/judge/chat/completions?sig=a%2Fb&x=%2e%2e",
        ),
        # A URL that cannot be parsed gets no fallback and is left for the request to reject.
        ("openai", "http://[host/v1", None),
        ("openai", "http://host/v1/chat/completions", None),
        ("openai", "http://host/v1/chat/completions/", None),
        ("anthropic", "http://host/v1", "http://host/v1/messages"),
        ("anthropic", "http://host/v1/messages", None),
        ("mistral", "http://host/v1", "http://host/v1/chat/completions"),
        ("togetherai", "http://host/v1", "http://host/v1/chat/completions"),
        # Providers built on OpenAICompatibleProvider
        ("ollama", "http://host:11434/v1", "http://host:11434/v1/chat/completions"),
        ("ollama", "http://host:11434/v1/chat/completions", None),
        ("groq", "http://host/v1", "http://host/v1/chat/completions"),
        ("deepseek", "http://host/v1", "http://host/v1/chat/completions"),
        ("xai", "http://host/v1", "http://host/v1/chat/completions"),
        ("openrouter", "http://host/v1", "http://host/v1/chat/completions"),
        # Gemini's chat path includes the model name
        (
            "gemini",
            "http://host/v1beta/models",
            "http://host/v1beta/models/test-model:generateContent",
        ),
    ],
)
def test_get_base_url_fallback_endpoint(
    monkeypatch, provider: str, base_url: str, expected: str | None
):
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    provider_instance = _get_provider_instance(provider, "test-model")

    assert _get_base_url_fallback_endpoint(provider, provider_instance, base_url) == expected


def test_get_base_url_fallback_endpoint_ignores_openai_api_base_env_var(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_BASE", "http://env-host/custom/v2")
    provider_instance = _get_provider_instance("openai", "test-model")

    assert (
        _get_base_url_fallback_endpoint("openai", provider_instance, "http://host/v1")
        == "http://host/v1/chat/completions"
    )


def test_get_base_url_fallback_endpoint_is_none_for_gateway_provider():
    provider_instance = _get_provider_instance(
        "gateway", "my-endpoint", base_url="http://localhost:5000/gateway/mlflow/v1"
    )

    assert (
        _get_base_url_fallback_endpoint(
            "gateway", provider_instance, "http://localhost:5000/gateway/mlflow/v1"
        )
        is None
    )


@pytest.mark.parametrize("judge_base_url_env", [None, "http://sap-host/v2/completion"])
def test_get_base_url_fallback_endpoint_is_none_for_sap_ai_core(
    monkeypatch, judge_base_url_env: str | None
):
    # sap-ai-core has no API base: its endpoint is a full URL taken from an env var.
    if judge_base_url_env is None:
        monkeypatch.delenv("MLFLOW_GENAI_JUDGE_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_GENAI_JUDGE_BASE_URL", judge_base_url_env)
    provider_instance = _get_provider_instance("sap-ai-core", "test-model")

    assert (
        _get_base_url_fallback_endpoint("sap-ai-core", provider_instance, "http://host/v1") is None
    )


def test_get_base_url_fallback_endpoint_is_none_for_bedrock(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    provider_instance = _get_provider_instance("bedrock", "anthropic.claude-3")

    assert _get_base_url_fallback_endpoint("bedrock", provider_instance, "http://host/v1") is None


def test_get_base_url_fallback_endpoint_is_none_when_provider_cannot_report_its_urls():
    provider_instance = mock.MagicMock()
    provider_instance.get_endpoint_url.side_effect = NotImplementedError

    assert _get_base_url_fallback_endpoint("openai", provider_instance, "http://host/v1") is None
    provider_instance.get_endpoint_url.assert_called_once_with("llm/v1/chat")


def _http_response(status_code: int, body: dict[str, Any] | str) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = (json.dumps(body) if isinstance(body, dict) else body).encode()
    return resp


@pytest.fixture
def confirmed_endpoints(monkeypatch):
    confirmed = {}
    monkeypatch.setattr("mlflow.genai.judges.adapters.utils._CONFIRMED_ENDPOINTS", confirmed)
    return confirmed


def _invoke_openai_judge(base_url: str) -> InvokeOutput:
    return GatewayAdapter()._invoke_and_handle_tools(
        provider="openai",
        model_name="gpt-4",
        messages=[ChatMessage(role="user", content="test")],
        trace=None,
        num_retries=0,
        base_url=base_url,
    )


@pytest.mark.parametrize(
    ("base_url", "expected_urls"),
    [
        # A full endpoint URL, standard or not, is called exactly as before.
        ("http://host/v1/chat/completions", ["http://host/v1/chat/completions"]),
        ("http://host/judge", ["http://host/judge"]),
        # An API base falls back to the provider's chat path.
        ("http://host/v1", ["http://host/v1", "http://host/v1/chat/completions"]),
    ],
)
def test_base_url_accepts_full_endpoint_url_or_api_base(
    monkeypatch, confirmed_endpoints, base_url: str, expected_urls: list[str]
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    working_urls = {"http://host/v1/chat/completions", "http://host/judge"}

    def post(url, **kwargs):
        if url in working_urls:
            return _http_response(200, _chat_response(json.dumps({"result": "yes"})))
        return _http_response(404, "404 page not found")

    with mock.patch(
        "mlflow.genai.judges.adapters.utils.requests.post", side_effect=post
    ) as mock_post:
        output = _invoke_openai_judge(base_url)

    assert json.loads(output.response) == {"result": "yes"}
    assert [call.kwargs["url"] for call in mock_post.call_args_list] == expected_urls
    for call in mock_post.call_args_list:
        assert call.kwargs["headers"]["authorization"] == "Bearer test-key"


def test_base_url_api_base_falls_back_for_openai_compatible_provider(
    monkeypatch, confirmed_endpoints
):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    def post(url, **kwargs):
        if url == "http://localhost:11434/v1/chat/completions":
            return _http_response(200, _chat_response(json.dumps({"result": "yes"})))
        return _http_response(404, "404 page not found")

    with mock.patch(
        "mlflow.genai.judges.adapters.utils.requests.post", side_effect=post
    ) as mock_post:
        output = GatewayAdapter()._invoke_and_handle_tools(
            provider="ollama",
            model_name="qwen2.5:0.5b",
            messages=[ChatMessage(role="user", content="test")],
            trace=None,
            num_retries=0,
            base_url="http://localhost:11434/v1",
        )

    assert json.loads(output.response) == {"result": "yes"}
    assert [call.kwargs["url"] for call in mock_post.call_args_list] == [
        "http://localhost:11434/v1",
        "http://localhost:11434/v1/chat/completions",
    ]


@pytest.mark.parametrize(
    "api_base_body",
    ["<html>welcome</html>", {"status": "ok"}, {"id": "x", "choices": []}],
)
def test_base_url_api_base_that_answers_without_a_chat_response_falls_back(
    monkeypatch, confirmed_endpoints, api_base_body: dict[str, Any] | str
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def post(url, **kwargs):
        if url == "http://host/v1/chat/completions":
            return _http_response(200, _chat_response(json.dumps({"result": "yes"})))
        return _http_response(200, api_base_body)

    with mock.patch(
        "mlflow.genai.judges.adapters.utils.requests.post", side_effect=post
    ) as mock_post:
        first = _invoke_openai_judge("http://host/v1")
        second = _invoke_openai_judge("http://host/v1")

    assert json.loads(first.response) == {"result": "yes"}
    assert json.loads(second.response) == {"result": "yes"}
    assert [call.kwargs["url"] for call in mock_post.call_args_list] == [
        "http://host/v1",
        "http://host/v1/chat/completions",
        "http://host/v1/chat/completions",
    ]
    assert confirmed_endpoints == {
        ("http://host/v1", "http://host/v1/chat/completions"): "http://host/v1/chat/completions"
    }


def test_base_url_with_dots_in_query_string_is_called_as_given(monkeypatch, confirmed_endpoints):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    with mock.patch(
        "mlflow.genai.judges.adapters.utils.requests.post",
        return_value=_http_response(200, _chat_response(json.dumps({"result": "yes"}))),
    ) as mock_post:
        output = _invoke_openai_judge("http://host/judge?sig=a..b")

    assert json.loads(output.response) == {"result": "yes"}
    assert [call.kwargs["url"] for call in mock_post.call_args_list] == [
        "http://host/judge?sig=a..b"
    ]


def test_base_url_error_names_the_urls_that_were_called(monkeypatch, confirmed_endpoints):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post",
            return_value=_http_response(404, "404 page not found"),
        ) as mock_post,
        pytest.raises(MlflowException, match="Failed to invoke judge model") as exc_info,
    ):
        _invoke_openai_judge("http://user:secret@host/v1?token=secret")

    assert mock_post.call_count == 2
    assert exc_info.value.message == (
        "Failed to invoke judge model: 404 page not found "
        "(request to http://host/v1/chat/completions returned HTTP 404; "
        "http://host/v1 returned HTTP 404)"
    )


@pytest.mark.parametrize(
    ("status_code", "expected_error_code"),
    [(401, "INVALID_PARAMETER_VALUE"), (400, "BAD_REQUEST")],
)
def test_base_url_api_base_reports_the_chat_endpoint_error(
    monkeypatch, confirmed_endpoints, status_code: int, expected_error_code: str
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def post(url, **kwargs):
        if url == "http://host/v1/chat/completions":
            return _http_response(status_code, {"error": {"message": "rejected by the API"}})
        return _http_response(404, "404 page not found")

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post", side_effect=post
        ) as mock_post,
        pytest.raises(MlflowException, match="rejected by the API") as exc_info,
    ):
        _invoke_openai_judge("http://host/v1")

    assert mock_post.call_count == 2
    assert exc_info.value.error_code == expected_error_code
    assert exc_info.value.message == (
        "Failed to invoke judge model: rejected by the API "
        f"(request to http://host/v1/chat/completions returned HTTP {status_code}; "
        "http://host/v1 returned HTTP 404)"
    )


@pytest.mark.parametrize(
    ("body", "expected_message"),
    [
        (
            "",
            "Failed to invoke judge model:  (request to "
            "http://host/gateway/mlflow/v1/chat/completions returned HTTP 404)",
        ),
        (
            {"error": {"message": None}},
            "Failed to invoke judge model: None (request to "
            "http://host/gateway/mlflow/v1/chat/completions returned HTTP 404)",
        ),
        ("404 page not found", "Failed to invoke judge model: 404 page not found"),
    ],
)
def test_error_without_base_url_names_the_url_only_when_the_body_is_empty(
    monkeypatch, body, expected_message
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    endpoint = "http://user:secret@host/gateway/mlflow/v1/chat/completions?token=secret"

    with (
        mock.patch(
            "mlflow.gateway.providers.openai.OpenAIProvider.get_endpoint_url",
            return_value=endpoint,
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post",
            return_value=_http_response(404, body),
        ),
        pytest.raises(MlflowException, match="Failed to invoke judge model") as exc_info,
    ):
        _invoke_openai_judge(None)

    assert exc_info.value.message == expected_message
    assert "secret" not in exc_info.value.message


# --- _get_max_context_tokens tests ---


def test_lookup_with_provider():
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter._lookup_model_info",
        return_value={"max_input_tokens": 128000},
    ) as mock_lookup:
        assert _get_max_context_tokens("openai", "gpt-4") == 128000
        mock_lookup.assert_called_once_with("gpt-4", custom_llm_provider="openai")


def test_lookup_missing_model():
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter._lookup_model_info",
        return_value=None,
    ) as mock_lookup:
        assert _get_max_context_tokens("openai", "unknown-model") is None
        mock_lookup.assert_called_once_with("unknown-model", custom_llm_provider="openai")


# --- _should_proactively_prune tests ---


def test_prune_above_threshold():
    assert _should_proactively_prune(
        usage={"prompt_tokens": 9000}, max_context_tokens=10000, threshold=0.85
    )


def test_prune_below_threshold():
    assert not _should_proactively_prune(
        usage={"prompt_tokens": 5000}, max_context_tokens=10000, threshold=0.85
    )


def test_prune_no_max_context():
    assert not _should_proactively_prune(usage={"prompt_tokens": 9000}, max_context_tokens=None)


def test_prune_no_prompt_tokens_in_usage():
    assert not _should_proactively_prune(usage={}, max_context_tokens=10000)


def test_prune_exact_threshold():
    assert _should_proactively_prune(
        usage={"prompt_tokens": 8501}, max_context_tokens=10000, threshold=0.85
    )
    assert not _should_proactively_prune(
        usage={"prompt_tokens": 8500}, max_context_tokens=10000, threshold=0.85
    )


# --- Proactive pruning integration test ---


def test_proactive_pruning_triggers_during_tool_loop(mock_trace):
    tool_call_response = _chat_response(
        None,
        tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        ],
        usage={"prompt_tokens": 9000, "completion_tokens": 100, "total_tokens": 9100},
    )
    final_response = _chat_response(json.dumps({"result": "yes"}))

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=[tool_call_response, final_response],
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._process_tool_calls",
            return_value=[ChatMessage(role="tool", content="{}", tool_call_id="c1", name="f")],
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_max_context_tokens",
            return_value=10000,
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._remove_oldest_tool_call_pair",
            wraps=_remove_oldest_tool_call_pair,
        ) as mock_prune,
    ):
        output = GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="test")],
            trace=mock_trace,
            num_retries=3,
        )

    mock_prune.assert_called_once()
    assert json.loads(output.response) == {"result": "yes"}


# --- Output field population tests ---


def test_invoke_with_tools_populates_output_fields(mock_trace):
    adapter = GatewayAdapter()
    mock_output = InvokeOutput(
        response=json.dumps({"result": "yes", "rationale": "Looks good"}),
        request_id="req-123",
        num_prompt_tokens=10,
        num_completion_tokens=5,
    )

    input_params = AdapterInvocationInput(
        model_uri="openai:/gpt-4",
        prompt=[ChatMessage(role="user", content="evaluate this")],
        assessment_name="test_metric",
        trace=mock_trace,
    )

    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ):
        result = adapter.invoke(input_params)

    assert result.request_id == "req-123"
    assert result.num_prompt_tokens == 10


def test_invoke_with_tools_sets_judge_cost_in_metadata(mock_trace):
    from mlflow.tracing.constant import AssessmentMetadataKey

    adapter = GatewayAdapter()
    mock_output = InvokeOutput(
        response=json.dumps({"result": "yes", "rationale": "Looks good"}),
        request_id="req-123",
        num_prompt_tokens=100,
        num_completion_tokens=50,
    )

    input_params = AdapterInvocationInput(
        model_uri="openai:/gpt-4",
        prompt=[ChatMessage(role="user", content="evaluate this")],
        assessment_name="test_metric",
        trace=mock_trace,
    )

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
            return_value=mock_output,
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._lookup_model_cost",
            return_value=0.003,
        ) as mock_cost,
    ):
        result = adapter.invoke(input_params)

    mock_cost.assert_called_once_with("openai:/gpt-4", 100, 50)
    assert result.cost == 0.003
    assert result.feedback.metadata[AssessmentMetadataKey.JUDGE_COST] == 0.003
    assert result.feedback.metadata[AssessmentMetadataKey.JUDGE_INPUT_TOKENS] == 100
    assert result.feedback.metadata[AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS] == 50


def test_invoke_with_tools_no_judge_cost_when_tokens_unavailable(mock_trace):
    adapter = GatewayAdapter()
    mock_output = InvokeOutput(
        response=json.dumps({"result": "yes", "rationale": "Looks good"}),
        request_id="req-123",
        num_prompt_tokens=None,
        num_completion_tokens=None,
    )

    input_params = AdapterInvocationInput(
        model_uri="openai:/gpt-4",
        prompt=[ChatMessage(role="user", content="evaluate this")],
        assessment_name="test_metric",
        trace=mock_trace,
    )

    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ):
        result = adapter.invoke(input_params)

    assert result.cost is None
    assert result.feedback.metadata is None


def test_invoke_with_tools_no_judge_cost_when_model_pricing_unavailable(mock_trace):
    from mlflow.tracing.constant import AssessmentMetadataKey

    adapter = GatewayAdapter()
    mock_output = InvokeOutput(
        response=json.dumps({"result": "yes", "rationale": "Looks good"}),
        request_id="req-123",
        num_prompt_tokens=100,
        num_completion_tokens=50,
    )

    input_params = AdapterInvocationInput(
        model_uri="openai:/gpt-4",
        prompt=[ChatMessage(role="user", content="evaluate this")],
        assessment_name="test_metric",
        trace=mock_trace,
    )

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
            return_value=mock_output,
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._lookup_model_cost",
            return_value=None,
        ),
    ):
        result = adapter.invoke(input_params)

    assert result.cost is None
    assert AssessmentMetadataKey.JUDGE_COST not in (result.feedback.metadata or {})
    assert result.feedback.metadata[AssessmentMetadataKey.JUDGE_INPUT_TOKENS] == 100
    assert result.feedback.metadata[AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS] == 50


# --- Workspace header forwarding tests ---


def test_invoke_via_gateway_forwards_workspace_header():
    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.get_request_workspace",
            return_value="my-workspace",
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.score_model_on_payload",
            return_value='{"result": "yes", "rationale": "ok"}',
        ) as mock_score,
    ):
        _invoke_via_gateway(
            model_uri="gateway:/my-endpoint",
            provider="gateway",
            prompt="Is this helpful?",
        )

    mock_score.assert_called_once()
    assert mock_score.call_args[1]["extra_headers"]["X-MLFLOW-WORKSPACE"] == "my-workspace"


def test_invoke_via_gateway_no_workspace_header_when_unset():
    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.get_request_workspace",
            return_value=None,
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.score_model_on_payload",
            return_value='{"result": "yes", "rationale": "ok"}',
        ) as mock_score,
    ):
        _invoke_via_gateway(
            model_uri="gateway:/my-endpoint",
            provider="gateway",
            prompt="Is this helpful?",
        )

    mock_score.assert_called_once()
    extra_headers = mock_score.call_args[1].get("extra_headers") or {}
    assert "X-MLFLOW-WORKSPACE" not in extra_headers


def test_invoke_and_handle_tools_forwards_workspace_header():
    adapter = GatewayAdapter()
    captured_headers = {}

    def capture_and_raise(**kwargs):
        captured_headers.update(kwargs.get("headers", {}))
        raise MlflowException("stop")

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.get_request_workspace",
            return_value="my-workspace",
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=capture_and_raise,
        ),
        pytest.raises(MlflowException, match="stop"),
    ):
        adapter._invoke_and_handle_tools(
            provider="gateway",
            model_name="my-endpoint",
            messages=[ChatMessage(role="user", content="evaluate this")],
            trace=None,
            num_retries=0,
        )

    assert captured_headers["X-MLFLOW-WORKSPACE"] == "my-workspace"


@pytest.mark.parametrize(
    ("caller", "expected"),
    [(None, "judge"), (GatewayCaller.ISSUE_DETECTION, "issue_detection")],
)
def test_invoke_via_gateway_attributes_calls_to_the_owning_feature(caller, expected):
    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.score_model_on_payload",
            return_value='{"result": "yes", "rationale": "ok"}',
        ) as mock_score,
        gateway_caller(caller),
    ):
        _invoke_via_gateway(
            model_uri="gateway:/my-endpoint",
            provider="gateway",
            prompt="Is this helpful?",
        )

    assert mock_score.call_args.kwargs["extra_headers"][MLFLOW_GATEWAY_CALLER_HEADER] == expected


@pytest.mark.parametrize(
    ("caller", "expected"),
    [(None, "judge"), (GatewayCaller.ISSUE_DETECTION, "issue_detection")],
)
def test_invoke_and_handle_tools_attributes_calls_to_the_owning_feature(caller, expected):
    captured_headers = {}

    def capture_and_raise(**kwargs):
        captured_headers.update(kwargs.get("headers", {}))
        raise MlflowException("stop")

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
            side_effect=capture_and_raise,
        ),
        gateway_caller(caller),
        pytest.raises(MlflowException, match="stop"),
    ):
        GatewayAdapter()._invoke_and_handle_tools(
            provider="gateway",
            model_name="my-endpoint",
            messages=[ChatMessage(role="user", content="evaluate this")],
            trace=None,
            num_retries=0,
        )

    assert captured_headers[MLFLOW_GATEWAY_CALLER_HEADER] == expected


@pytest.mark.parametrize("status", [400, 401, 403, 429, 500, 503])
def test_gateway_judge_retries_only_throttling(status):
    failure = mock.Mock(status_code=status)
    failure.json.return_value = {"error": {"message": "Temporarily unavailable"}}
    success = mock.Mock(status_code=200)
    success.json.return_value = _chat_response("yes")
    sleeps = []
    limiter = mock.Mock(wraps=NoOpRateLimiter())

    def invoke():
        return GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="evaluate this")],
            trace=None,
            num_retries=10 if status == 429 else 0,
        )

    with (
        eval_retry_context(),
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as inner_sleep,
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post",
            side_effect=[failure, success],
        ) as post,
    ):
        if status == 429:
            output = call_with_retry(invoke, limiter, max_retries=2, sleep=sleeps.append)
            assert output.response == "yes"
            assert post.call_count == 2
            assert sleeps == [1]
            inner_sleep.assert_not_called()
            limiter.report_throttle.assert_called_once()
            limiter.report_success.assert_called_once()
        else:
            with pytest.raises(
                MlflowException, match="Failed to invoke judge model: Temporarily unavailable"
            ) as exc:
                call_with_retry(invoke, limiter, max_retries=2, sleep=sleeps.append)
            assert exc.value.__cause__.status_code == status
            assert post.call_count == 1
            assert sleeps == []
            limiter.report_throttle.assert_not_called()
            limiter.report_success.assert_not_called()


def test_gateway_judge_throttling_exhausts_retry_budget():
    failure = mock.Mock(status_code=429)
    failure.json.return_value = {"error": {"message": "Temporarily unavailable"}}
    sleeps = []
    with (
        eval_retry_context(),
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as inner_sleep,
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post", return_value=failure
        ) as post,
    ):

        def invoke():
            return GatewayAdapter()._invoke_and_handle_tools(
                provider="openai",
                model_name="gpt-4",
                messages=[ChatMessage(role="user", content="evaluate this")],
                trace=None,
                num_retries=10,
            )

        with pytest.raises(
            MlflowException, match="Failed to invoke judge model: Temporarily unavailable"
        ) as exc:
            call_with_retry(invoke, NoOpRateLimiter(), max_retries=2, sleep=sleeps.append)
    assert exc.value.__cause__.status_code == 429
    assert post.call_count == 3
    inner_sleep.assert_not_called()
    assert sleeps == [1, 2]


@pytest.mark.parametrize("decorated", [False, True])
@pytest.mark.parametrize("recovers", [False, True])
def test_custom_scorer_catching_gateway_errors_keeps_native_retries(decorated, recovers):
    failure = mock.Mock(status_code=429)
    failure.json.return_value = {"error": {"message": "Temporarily unavailable"}}
    success = mock.Mock(status_code=200)
    success.json.return_value = _chat_response("yes")

    def judge(outputs):
        try:
            result = GatewayAdapter()._invoke_and_handle_tools(
                provider="openai",
                model_name="gpt-4",
                messages=[ChatMessage(role="user", content=outputs)],
                trace=None,
                num_retries=2,
            )
            return result.response == "yes"
        except Exception as e:
            return Feedback(name="custom", error=e)

    class CustomScorer(Scorer):
        name: str = "custom"

        def __call__(self, outputs):
            return judge(outputs)

    custom = scorer(judge) if decorated else CustomScorer()
    with (
        eval_retry_context(),
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as inner_sleep,
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post",
            side_effect=[failure, success] if recovers else [failure] * 3,
        ) as post,
    ):
        result = call_with_retry(
            lambda: custom.run(outputs="evaluate this"), NoOpRateLimiter(), max_retries=2
        )
        if recovers:
            assert result is True
        else:
            assert isinstance(result, Feedback)
            assert "Temporarily unavailable" in result.error.error_message
        assert post.call_count == (2 if recovers else 3)
        assert inner_sleep.call_count == (1 if recovers else 2)


@pytest.mark.parametrize("decorated", [False, True])
@pytest.mark.parametrize("ensemble", [False, True])
@pytest.mark.parametrize("recovers", [False, True])
def test_custom_scorer_uncaught_gateway_error_uses_single_retry_budget(
    decorated, ensemble, recovers
):
    failure = mock.Mock(status_code=429)
    failure.json.return_value = {"error": {"message": "Temporarily unavailable"}}
    success = mock.Mock(status_code=200)
    success.json.return_value = _chat_response("yes")

    def judge(outputs):
        result = GatewayAdapter()._invoke_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content=outputs)],
            trace=None,
            num_retries=2,
        )
        return result.response == "yes"

    class CustomScorer(Scorer):
        name: str = "custom"

        def __call__(self, outputs):
            return judge(outputs)

    reduced_feedbacks = []

    def tolerant(feedbacks):
        reduced_feedbacks.extend(feedbacks)
        return any(feedback.value is True for feedback in feedbacks)

    custom = scorer(judge) if decorated else CustomScorer()
    if ensemble:
        custom = make_scorer_ensemble(name="tolerant", scorers=[custom], ensemble_fn=tolerant)
    sleeps = []
    with (
        eval_retry_context(),
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as inner_sleep,
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter._get_provider_instance",
            return_value=_mock_provider(),
        ),
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post",
            side_effect=[failure, failure, success] if recovers else [failure] * 9,
        ) as post,
    ):
        if recovers or ensemble:
            result = call_with_retry(
                lambda: custom.run(outputs="evaluate this"),
                NoOpRateLimiter(),
                max_retries=2,
                sleep=sleeps.append,
            )
            assert (result.value if ensemble else result) is recovers
        else:
            with pytest.raises(MlflowException, match="Temporarily unavailable"):
                call_with_retry(
                    lambda: custom.run(outputs="evaluate this"),
                    NoOpRateLimiter(),
                    max_retries=2,
                    sleep=sleeps.append,
                )
    assert post.call_count == 3
    assert inner_sleep.call_count == 2
    assert sleeps == []
    if ensemble:
        assert len(reduced_feedbacks) == 1
        if recovers:
            assert reduced_feedbacks[0].value is True
        else:
            assert "Temporarily unavailable" in reduced_feedbacks[0].error.error_message


@pytest.mark.parametrize("entry_point", ["job", "online"])
@pytest.mark.parametrize("max_retries", [0, 2])
@pytest.mark.parametrize("recovers", [False, True])
def test_gateway_session_scoring_uses_evaluation_retry_budget(
    entry_point, max_retries, recovers, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_RETRIES", str(max_retries))
    sleeps = []
    monkeypatch.setattr(
        "mlflow.genai.evaluation.session_utils.call_with_retry",
        partial(call_with_retry, sleep=sleeps.append),
    )
    failure = mock.Mock(status_code=429)
    failure.json.return_value = {"error": {"message": "Temporarily unavailable"}}
    success = mock.Mock(status_code=200)
    success.json.return_value = _chat_response('{"result": "yes", "rationale": "Complete"}')
    trace = Trace(
        info=TraceInfo(
            trace_id="tr-session",
            trace_location=TraceLocation.from_experiment_id("0"),
            request_time=1000,
            state=TraceState.OK,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-1"},
        ),
        data=TraceData(spans=[]),
    )
    judge = ConversationCompleteness(model="openai:/gpt-4o")

    with (
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post",
            side_effect=[failure, success] if recovers else None,
            return_value=failure,
        ) as post,
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as inner_sleep,
        mock.patch("mlflow.genai.evaluation.harness._log_assessments") as log_assessments,
    ):
        if entry_point == "job":
            result = _score_session_traces(judge, [trace], log_assessments=False)
            assessment = result[trace.info.trace_id].assessments[0]["feedback"]
            value = assessment.get("value")
            error = assessment.get("error")
        else:
            loader = mock.Mock()
            loader.fetch_trace_infos_in_range.return_value = [trace.info]
            loader.fetch_traces.return_value = [trace]
            processor = OnlineSessionScoringProcessor(
                trace_loader=loader,
                checkpoint_manager=mock.Mock(),
                sampler=OnlineScorerSampler([]),
                experiment_id="0",
                tracking_store=mock.Mock(),
            )
            processor._score_session(
                SessionScoringTask(
                    session=CompletedSession("session-1", 1000, 1000), scorers=[judge]
                )
            )
            feedback = log_assessments.call_args.kwargs["assessments"][0]
            value = feedback.value
            error = feedback.error

    recovered = recovers and max_retries > 0
    assert value == ("yes" if recovered else None)
    assert (error is None) is recovered
    assert post.call_count == (2 if recovered else max_retries + 1)
    assert sleeps == ([1] if recovered else [2**i for i in range(max_retries)])
    inner_sleep.assert_not_called()


@pytest.mark.parametrize("reducer", ["tolerant", "majority_vote", "nested"])
@pytest.mark.parametrize("throttled_models", [("b",), ("b", "c")])
@pytest.mark.parametrize("max_retries", [0, 2])
@pytest.mark.parametrize("recovers", [False, True])
def test_gateway_ensemble_retries_only_throttled_member(
    reducer, throttled_models, max_retries, recovers, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    attempts = Counter()
    reduced_feedbacks = []
    failure = mock.Mock(status_code=429)
    message = "HTTP 429" if reducer == "majority_vote" else "Temporarily unavailable"
    failure.json.return_value = {"error": {"message": message}}
    success = mock.Mock(status_code=200)
    success.json.return_value = _chat_response('{"result": true, "rationale": "Supported"}')

    def request(*args, **kwargs):
        model = kwargs["json"]["model"]
        attempts[model] += 1
        if model in throttled_models and (not recovers or attempts[model] == 1):
            return failure
        return success

    def tolerant(feedbacks):
        reduced_feedbacks.extend(feedbacks)
        return any(feedback.value is True for feedback in feedbacks)

    judges = [
        make_judge(
            name=name,
            instructions="Check {{ outputs }}",
            model=f"openai:/{name}",
            feedback_value_type=bool,
        )
        for name in ["a", "b", "c"]
    ]
    ensemble = make_scorer_ensemble(
        name="ensemble",
        scorers=judges,
        ensemble_fn="majority_vote" if reducer == "majority_vote" else tolerant,
    )
    if reducer == "nested":
        ensemble = make_scorer_ensemble(
            name="outer", scorers=[ensemble], ensemble_fn="majority_vote"
        )

    sleeps = []
    limiter = mock.Mock(wraps=NoOpRateLimiter())
    recovered = recovers and max_retries > 0
    with (
        eval_retry_context(),
        mock.patch("mlflow.genai.judges.adapters.utils.requests.post", side_effect=request),
        mock.patch("mlflow.genai.judges.adapters.utils._sleep_with_backoff") as inner_sleep,
    ):
        if reducer == "majority_vote" and not recovered:
            with pytest.raises(MlflowException, match="HTTP 429"):
                call_with_retry(
                    lambda: ensemble.run(outputs="answer"),
                    limiter,
                    max_retries,
                    sleep=sleeps.append,
                )
        else:
            result = call_with_retry(
                lambda: ensemble.run(outputs="answer"),
                limiter,
                max_retries,
                sleep=sleeps.append,
            )
            assert result.value is True

    assert attempts == {
        name: (2 if recovered else max_retries + 1) if name in throttled_models else 1
        for name in ["a", "b", "c"]
    }
    assert sleeps == ([1] if recovered else [2**i for i in range(max_retries)]) * len(
        throttled_models
    )
    assert limiter.acquire.call_count == sum(attempts.values())
    assert limiter.report_throttle.call_count == sum(
        attempts[name] - int(recovered) for name in throttled_models
    )
    assert limiter.report_success.call_count == 3 - (0 if recovered else len(throttled_models))
    inner_sleep.assert_not_called()
    if reducer != "majority_vote":
        assert [feedback.value for feedback in reduced_feedbacks] == [
            True if recovered or name not in throttled_models else None for name in ["a", "b", "c"]
        ]
        assert (reduced_feedbacks[1].error is None) is recovered


@pytest.mark.parametrize("recovers", [False, True])
def test_gateway_ensemble_retry_budget_does_not_leak_after_invocation(recovers, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    failure = mock.Mock(status_code=429)
    failure.json.return_value = {"error": {"message": "Temporarily unavailable"}}
    success = mock.Mock(status_code=200)
    success.json.return_value = _chat_response('{"result": true, "rationale": "Supported"}')
    judge = make_judge(
        name="judge",
        instructions="Check {{ outputs }}",
        model="openai:/gpt-4o",
        feedback_value_type=bool,
    )
    ensemble = make_scorer_ensemble(name="ensemble", scorers=[judge], ensemble_fn="majority_vote")
    sleeps = []
    with (
        eval_retry_context(),
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post",
            side_effect=[failure, success, failure] if recovers else None,
            return_value=failure,
        ) as post,
    ):
        if recovers:
            result = call_with_retry(
                lambda: ensemble.run(outputs="answer"), NoOpRateLimiter(), 2, sleep=sleeps.append
            )
            assert result.value is True
        else:
            with pytest.raises(MlflowException, match="Temporarily unavailable"):
                call_with_retry(
                    lambda: ensemble.run(outputs="answer"),
                    NoOpRateLimiter(),
                    2,
                    sleep=sleeps.append,
                )
        completed_attempts = post.call_count
        with pytest.raises(MlflowException, match="Temporarily unavailable"):
            ensemble.run(outputs="another answer")
        assert post.call_count == completed_attempts + 1

    assert sleeps == ([1] if recovers else [1, 2])
