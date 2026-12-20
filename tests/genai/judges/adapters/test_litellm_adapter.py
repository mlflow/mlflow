from unittest import mock

import litellm
import pytest
from litellm import RetryPolicy
from litellm.types.utils import ModelResponse
from pydantic import BaseModel, Field, ValidationError

from mlflow.entities.trace import Trace
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_state import TraceState
from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import MLFLOW_GATEWAY_CALLER_HEADER
from mlflow.genai.judges.adapters.base_adapter import AdapterInvocationInput
from mlflow.genai.judges.adapters.litellm_adapter import (
    _MODEL_RESPONSE_FORMAT_CAPABILITIES,
    _invoke_litellm,
    _remove_oldest_tool_call_pair,
)
from mlflow.genai.judges.tools.get_span_image import SpanImageResult
from mlflow.genai.judges.utils.telemetry_utils import (
    _record_judge_model_usage_failure_databricks_telemetry,
    _record_judge_model_usage_success_databricks_telemetry,
)
from mlflow.types.llm import ChatMessage


@pytest.fixture(autouse=True)
def clear_model_capabilities_cache():
    _MODEL_RESPONSE_FORMAT_CAPABILITIES.clear()


@pytest.fixture
def mock_trace():
    trace_info = TraceInfo(
        trace_id="test-trace",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=1234567890,
        state=TraceState.OK,
    )
    return Trace(info=trace_info, data=None)


def test_invoke_litellm_basic():
    mock_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "Good"}'}}]
    )

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        result = _invoke_litellm(
            litellm_model="openai/gpt-4",
            messages=[litellm.Message(role="user", content="Test")],
            tools=[],
            num_retries=5,
            response_format=None,
            include_response_format=False,
        )

    assert result == mock_response
    mock_litellm.assert_called_once()
    call_kwargs = mock_litellm.call_args.kwargs
    assert call_kwargs["model"] == "openai/gpt-4"
    assert call_kwargs["tools"] is None
    assert call_kwargs["tool_choice"] is None
    assert call_kwargs["max_retries"] == 0
    assert call_kwargs["drop_params"] is True
    assert "response_format" not in call_kwargs
    assert "api_base" not in call_kwargs
    assert "api_key" not in call_kwargs


def test_invoke_litellm_with_tools():
    mock_response = ModelResponse(choices=[{"message": {"content": "response"}}])
    tools = [{"name": "test_tool", "description": "A test tool"}]

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        result = _invoke_litellm(
            litellm_model="openai/gpt-4",
            messages=[litellm.Message(role="user", content="Test")],
            tools=tools,
            num_retries=3,
            response_format=None,
            include_response_format=False,
        )

    assert result == mock_response
    call_kwargs = mock_litellm.call_args.kwargs
    assert call_kwargs["tools"] == tools
    assert call_kwargs["tool_choice"] == "auto"


def test_invoke_litellm_with_response_format():
    class TestSchema(BaseModel):
        result: str = Field(description="The result")

    mock_response = ModelResponse(choices=[{"message": {"content": '{"result": "yes"}'}}])

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        result = _invoke_litellm(
            litellm_model="openai/gpt-4",
            messages=[litellm.Message(role="user", content="Test")],
            tools=[],
            num_retries=3,
            response_format=TestSchema,
            include_response_format=True,
        )

    assert result == mock_response
    call_kwargs = mock_litellm.call_args.kwargs
    assert "response_format" in call_kwargs
    assert call_kwargs["response_format"] == TestSchema


def test_invoke_litellm_exception_propagation():
    with mock.patch(
        "litellm.completion",
        side_effect=litellm.RateLimitError(
            message="Rate limit exceeded", model="openai/gpt-4", llm_provider="openai"
        ),
    ):
        with pytest.raises(litellm.RateLimitError, match="Rate limit exceeded"):
            _invoke_litellm(
                litellm_model="openai/gpt-4",
                messages=[litellm.Message(role="user", content="Test")],
                tools=[],
                num_retries=3,
                response_format=None,
                include_response_format=False,
            )


def test_invoke_litellm_retry_policy_configured():
    mock_response = ModelResponse(choices=[{"message": {"content": "test"}}])

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        _invoke_litellm(
            litellm_model="openai/gpt-4",
            messages=[litellm.Message(role="user", content="Test")],
            tools=[],
            num_retries=7,
            response_format=None,
            include_response_format=False,
        )

    call_kwargs = mock_litellm.call_args.kwargs
    retry_policy = call_kwargs["retry_policy"]
    assert isinstance(retry_policy, RetryPolicy)
    assert retry_policy.TimeoutErrorRetries == 7
    assert retry_policy.RateLimitErrorRetries == 7
    assert retry_policy.InternalServerErrorRetries == 7
    assert retry_policy.BadRequestErrorRetries == 0
    assert retry_policy.AuthenticationErrorRetries == 0


def test_invoke_litellm_with_gateway_params():
    mock_response = ModelResponse(choices=[{"message": {"content": '{"result": "yes"}'}}])

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        _invoke_litellm(
            litellm_model="my-endpoint",
            messages=[litellm.Message(role="user", content="Test")],
            tools=[],
            num_retries=3,
            response_format=None,
            include_response_format=False,
            api_base="http://localhost:5000/gateway/mlflow/v1/",
            api_key="mlflow-gateway-auth",
        )

    call_kwargs = mock_litellm.call_args.kwargs
    assert call_kwargs["model"] == "my-endpoint"
    assert call_kwargs["api_base"] == "http://localhost:5000/gateway/mlflow/v1/"
    assert call_kwargs["api_key"] == "mlflow-gateway-auth"


def test_invoke_litellm_and_handle_tools_with_context_window_exceeded_direct_provider(mock_trace):
    # For direct providers (non-gateway), use token-counting based pruning
    context_error = litellm.ContextWindowExceededError(
        message="Context window exceeded", model="openai/gpt-4", llm_provider="openai"
    )

    success_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "OK"}'}}]
    )

    with (
        mock.patch(
            "litellm.completion",
            side_effect=[context_error, success_response],
        ) as mock_litellm,
        mock.patch(
            "mlflow.genai.judges.adapters.litellm_adapter._prune_messages_exceeding_context_window_length"
        ) as mock_prune,
        mock.patch("litellm.get_model_info", return_value={"max_input_tokens": 8000}),
    ):
        mock_prune.return_value = [litellm.Message(role="user", content="Pruned")]

        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        output = _invoke_litellm_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="Very long message" * 100)],
            trace=None,
            num_retries=3,
        )

    assert mock_litellm.call_count == 2
    mock_prune.assert_called_once()
    assert output.response == '{"result": "yes", "rationale": "OK"}'
    assert output.cost is None


def test_invoke_litellm_and_handle_tools_with_context_window_exceeded_gateway_provider():
    # For gateway provider, use DSPy-style reactive truncation
    context_error = litellm.ContextWindowExceededError(
        message="Context window exceeded", model="my-endpoint", llm_provider="openai"
    )

    success_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "OK"}'}}]
    )

    with (
        mock.patch(
            "litellm.completion",
            side_effect=[context_error, success_response],
        ) as mock_litellm,
        mock.patch(
            "mlflow.genai.judges.adapters.litellm_adapter._remove_oldest_tool_call_pair"
        ) as mock_truncate,
        mock.patch(
            "mlflow.genai.utils.gateway_utils.get_tracking_uri",
            return_value="http://localhost:5000",
        ),
    ):
        mock_truncate.return_value = [litellm.Message(role="user", content="Truncated")]

        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        output = _invoke_litellm_and_handle_tools(
            provider="gateway",
            model_name="my-endpoint",
            messages=[ChatMessage(role="user", content="Very long message" * 100)],
            trace=None,
            num_retries=3,
        )

    assert mock_litellm.call_count == 2
    mock_truncate.assert_called_once()
    assert output.response == '{"result": "yes", "rationale": "OK"}'
    assert output.cost is None


def test_invoke_litellm_and_handle_tools_gateway_context_window_no_tool_calls_to_truncate():
    # For gateway provider, when there are no tool calls to truncate, raise an error
    context_error = litellm.ContextWindowExceededError(
        message="Context window exceeded", model="my-endpoint", llm_provider="openai"
    )

    with (
        mock.patch("litellm.completion", side_effect=context_error),
        mock.patch(
            "mlflow.genai.judges.adapters.litellm_adapter._remove_oldest_tool_call_pair",
            return_value=None,  # No tool calls to truncate
        ),
        mock.patch(
            "mlflow.genai.utils.gateway_utils.get_tracking_uri",
            return_value="http://localhost:5000",
        ),
    ):
        from mlflow.exceptions import MlflowException
        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        with pytest.raises(MlflowException, match="no tool calls to truncate"):
            _invoke_litellm_and_handle_tools(
                provider="gateway",
                model_name="my-endpoint",
                messages=[ChatMessage(role="user", content="Very long message")],
                trace=None,
                num_retries=3,
            )


def test_invoke_litellm_and_handle_tools_integration(mock_trace):
    tool_call_response = ModelResponse(
        choices=[
            {
                "message": {
                    "tool_calls": [
                        {"id": "call_123", "function": {"name": "test_tool", "arguments": "{}"}}
                    ],
                    "content": None,
                }
            }
        ]
    )
    tool_call_response._hidden_params = {"response_cost": 0.05}

    final_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "Good"}'}}]
    )
    final_response._hidden_params = {"response_cost": 0.15}

    with (
        mock.patch(
            "litellm.completion",
            side_effect=[tool_call_response, final_response],
        ) as mock_litellm,
        mock.patch("mlflow.genai.judges.tools.list_judge_tools") as mock_list_tools,
        mock.patch("mlflow.genai.judges.tools.registry._judge_tool_registry.invoke") as mock_invoke,
    ):
        mock_tool = mock.Mock()
        mock_tool.get_definition.return_value.to_dict.return_value = {"name": "test_tool"}
        mock_list_tools.return_value = [mock_tool]
        mock_invoke.return_value = {"trace_data": "some data"}

        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        output = _invoke_litellm_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="Test with trace")],
            trace=mock_trace,
            num_retries=3,
        )

    assert mock_litellm.call_count == 2
    mock_invoke.assert_called_once()
    assert output.response == '{"result": "yes", "rationale": "Good"}'
    assert output.cost == pytest.approx(0.20)

    second_call_messages = mock_litellm.call_args_list[1].kwargs["messages"]
    assert len(second_call_messages) == 3
    assert second_call_messages[1].role == "assistant"
    assert second_call_messages[2].role == "tool"
    assert "trace_data" in second_call_messages[2].content


def test_invoke_litellm_and_handle_tools_sums_token_usage_across_iterations(mock_trace):
    tool_call_response = ModelResponse(
        choices=[
            {
                "message": {
                    "tool_calls": [
                        {"id": "call_123", "function": {"name": "test_tool", "arguments": "{}"}}
                    ],
                    "content": None,
                }
            }
        ],
        usage={"prompt_tokens": 1848, "completion_tokens": 17, "total_tokens": 1865},
    )
    final_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "Good"}'}}],
        usage={"prompt_tokens": 2224, "completion_tokens": 45, "total_tokens": 2269},
    )

    with (
        mock.patch(
            "litellm.completion",
            side_effect=[tool_call_response, final_response],
        ) as mock_litellm,
        mock.patch("mlflow.genai.judges.tools.list_judge_tools") as mock_list_tools,
        mock.patch(
            "mlflow.genai.judges.tools.registry._judge_tool_registry.invoke",
            return_value={"trace_data": "some data"},
        ) as mock_invoke,
    ):
        mock_tool = mock.Mock()
        mock_tool.get_definition.return_value.to_dict.return_value = {"name": "test_tool"}
        mock_list_tools.return_value = [mock_tool]

        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        output = _invoke_litellm_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="Test with trace")],
            trace=mock_trace,
            num_retries=3,
        )

    assert mock_litellm.call_count == 2
    mock_list_tools.assert_called_once()
    mock_invoke.assert_called_once()
    assert output.num_prompt_tokens == 4072
    assert output.num_completion_tokens == 62


def test_gateway_provider_integration():
    mock_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "Good"}'}}]
    )

    with (
        mock.patch("litellm.completion", return_value=mock_response) as mock_litellm,
        mock.patch("mlflow.genai.utils.gateway_utils.get_tracking_uri") as mock_get_uri,
    ):
        mock_get_uri.return_value = "http://localhost:5000"

        from mlflow.genai.judges.adapters.litellm_adapter import (
            _invoke_litellm_and_handle_tools,
        )

        output = _invoke_litellm_and_handle_tools(
            provider="gateway",
            model_name="my-endpoint",
            messages=[ChatMessage(role="user", content="Test")],
            trace=None,
            num_retries=3,
        )

    assert output.response == '{"result": "yes", "rationale": "Good"}'

    call_kwargs = mock_litellm.call_args.kwargs
    assert call_kwargs["model"] == "openai/my-endpoint"
    assert call_kwargs["api_base"] == "http://localhost:5000/gateway/mlflow/v1/"
    assert call_kwargs["api_key"] == "mlflow-gateway-auth"
    assert call_kwargs["extra_headers"][MLFLOW_GATEWAY_CALLER_HEADER] == "judge"


def test_gateway_provider_attributes_calls_to_the_feature_in_context():
    from mlflow.gateway.constants import GatewayCaller
    from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools
    from mlflow.genai.utils.gateway_utils import gateway_caller

    mock_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "Good"}'}}]
    )

    with (
        mock.patch("litellm.completion", return_value=mock_response) as mock_litellm,
        mock.patch(
            "mlflow.genai.utils.gateway_utils.get_tracking_uri",
            return_value="http://localhost:5000",
        ),
        gateway_caller(GatewayCaller.ISSUE_DETECTION),
    ):
        _invoke_litellm_and_handle_tools(
            provider="gateway",
            model_name="my-endpoint",
            messages=[ChatMessage(role="user", content="Test")],
            trace=None,
            num_retries=3,
        )

    assert mock_litellm.call_args.kwargs["extra_headers"][MLFLOW_GATEWAY_CALLER_HEADER] == (
        "issue_detection"
    )


def test_gateway_provider_requires_http_tracking_uri():
    from mlflow.exceptions import MlflowException
    from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

    with mock.patch("mlflow.genai.utils.gateway_utils.get_tracking_uri", return_value="databricks"):
        with pytest.raises(MlflowException, match="Gateway provider requires an HTTP"):
            _invoke_litellm_and_handle_tools(
                provider="gateway",
                model_name="my-endpoint",
                messages=[ChatMessage(role="user", content="Test")],
                trace=None,
                num_retries=3,
            )


def test_remove_oldest_tool_call_pair_removes_oldest():
    messages = [
        litellm.Message(role="user", content="Hello"),
        litellm.Message(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_1", "function": {"name": "tool1", "arguments": "{}"}}],
        ),
        litellm.Message(role="tool", content="Result 1", tool_call_id="call_1"),
        litellm.Message(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_2", "function": {"name": "tool2", "arguments": "{}"}}],
        ),
        litellm.Message(role="tool", content="Result 2", tool_call_id="call_2"),
    ]

    result = _remove_oldest_tool_call_pair(messages)

    assert result is not None
    assert len(result) == 3
    assert result[0].role == "user"
    assert result[1].role == "assistant"
    assert result[1].tool_calls[0]["id"] == "call_2"
    assert result[2].role == "tool"
    assert result[2].tool_call_id == "call_2"


def test_remove_oldest_tool_call_pair_returns_none_when_no_tool_calls():
    messages = [
        litellm.Message(role="user", content="Hello"),
        litellm.Message(role="assistant", content="Hi there!"),
    ]

    result = _remove_oldest_tool_call_pair(messages)

    assert result is None


def test_remove_oldest_tool_call_pair_handles_multiple_tool_calls_in_single_message():
    messages = [
        litellm.Message(role="user", content="Hello"),
        litellm.Message(
            role="assistant",
            content=None,
            tool_calls=[
                {"id": "call_1", "function": {"name": "tool1", "arguments": "{}"}},
                {"id": "call_2", "function": {"name": "tool2", "arguments": "{}"}},
            ],
        ),
        litellm.Message(role="tool", content="Result 1", tool_call_id="call_1"),
        litellm.Message(role="tool", content="Result 2", tool_call_id="call_2"),
    ]

    result = _remove_oldest_tool_call_pair(messages)

    assert result is not None
    assert len(result) == 1
    assert result[0].role == "user"


def test_remove_oldest_tool_call_pair_preserves_non_tool_messages():
    messages = [
        litellm.Message(role="system", content="You are helpful"),
        litellm.Message(role="user", content="Hello"),
        litellm.Message(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_1", "function": {"name": "tool1", "arguments": "{}"}}],
        ),
        litellm.Message(role="tool", content="Result", tool_call_id="call_1"),
        litellm.Message(role="user", content="Thanks"),
    ]

    result = _remove_oldest_tool_call_pair(messages)

    assert result is not None
    assert len(result) == 3
    assert result[0].role == "system"
    assert result[1].role == "user"
    assert result[1].content == "Hello"
    assert result[2].role == "user"
    assert result[2].content == "Thanks"


def test_invoke_litellm_with_extra_headers():
    mock_response = ModelResponse(choices=[{"message": {"content": '{"result": "yes"}'}}])

    headers = {"X-Custom-Auth": "token123", "X-Request-ID": "req-456"}

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        _invoke_litellm(
            litellm_model="openai/gpt-4",
            messages=[litellm.Message(role="user", content="Test")],
            tools=[],
            num_retries=3,
            response_format=None,
            include_response_format=False,
            extra_headers=headers,
        )

    mock_litellm.assert_called_once()
    call_kwargs = mock_litellm.call_args.kwargs
    assert call_kwargs["extra_headers"] == headers


def test_invoke_litellm_without_extra_headers_omits_key():
    mock_response = ModelResponse(choices=[{"message": {"content": '{"result": "yes"}'}}])

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        _invoke_litellm(
            litellm_model="openai/gpt-4",
            messages=[litellm.Message(role="user", content="Test")],
            tools=[],
            num_retries=3,
            response_format=None,
            include_response_format=False,
        )

    mock_litellm.assert_called_once()
    call_kwargs = mock_litellm.call_args.kwargs
    assert "extra_headers" not in call_kwargs


def test_invoke_litellm_and_handle_tools_with_base_url():
    mock_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "OK"}'}}]
    )

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        output = _invoke_litellm_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="Test")],
            trace=None,
            num_retries=3,
            base_url="http://my-proxy:8080/v1",
        )

    mock_litellm.assert_called_once()
    call_kwargs = mock_litellm.call_args.kwargs
    assert call_kwargs["api_base"] == "http://my-proxy:8080/v1"
    assert "api_key" not in call_kwargs
    assert output.response == '{"result": "yes", "rationale": "OK"}'


def test_invoke_litellm_and_handle_tools_with_extra_headers():
    mock_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "OK"}'}}]
    )

    headers = {"X-Api-Key": "secret", "X-Org": "my-org"}

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        output = _invoke_litellm_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="Test")],
            trace=None,
            num_retries=3,
            extra_headers=headers,
        )

    mock_litellm.assert_called_once()
    call_kwargs = mock_litellm.call_args.kwargs
    assert call_kwargs["extra_headers"] == headers
    assert output.response == '{"result": "yes", "rationale": "OK"}'


def test_invoke_litellm_and_handle_tools_with_base_url_and_extra_headers():
    mock_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "OK"}'}}]
    )

    headers = {"Authorization": "Bearer xyz"}

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        output = _invoke_litellm_and_handle_tools(
            provider="anthropic",
            model_name="claude-3",
            messages=[ChatMessage(role="user", content="Test")],
            trace=None,
            num_retries=3,
            base_url="http://proxy:9090",
            extra_headers=headers,
        )

    mock_litellm.assert_called_once()
    call_kwargs = mock_litellm.call_args.kwargs
    assert call_kwargs["api_base"] == "http://proxy:9090"
    assert "api_key" not in call_kwargs
    assert call_kwargs["extra_headers"] == headers
    assert output.response == '{"result": "yes", "rationale": "OK"}'


def test_invoke_litellm_and_handle_tools_base_url_ignored_for_gateway():
    # When provider is 'gateway', base_url is ignored because gateway has its own routing
    mock_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "yes", "rationale": "OK"}'}}]
    )

    with (
        mock.patch("litellm.completion", return_value=mock_response) as mock_litellm,
        mock.patch(
            "mlflow.genai.utils.gateway_utils.get_tracking_uri",
            return_value="http://localhost:5000",
        ),
    ):
        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        _invoke_litellm_and_handle_tools(
            provider="gateway",
            model_name="my-endpoint",
            messages=[ChatMessage(role="user", content="Test")],
            trace=None,
            num_retries=3,
            base_url="http://proxy:9090",
        )

    mock_litellm.assert_called_once()
    call_kwargs = mock_litellm.call_args.kwargs
    # Gateway uses its own api_base, not the base_url
    assert call_kwargs["api_base"] == "http://localhost:5000/gateway/mlflow/v1/"
    assert call_kwargs["api_key"] == "mlflow-gateway-auth"


@pytest.mark.parametrize("model_provider", ["databricks", "endpoints"])
def test_litellm_adapter_rejects_base_url_for_databricks(model_provider):
    from mlflow.genai.judges.adapters.litellm_adapter import LiteLLMAdapter

    adapter = LiteLLMAdapter()
    input_params = AdapterInvocationInput(
        prompt="test prompt",
        assessment_name="test",
        model_uri=f"{model_provider}:/test-endpoint",
        trace=None,
        num_retries=3,
        base_url="http://proxy:8080",
    )

    with pytest.raises(MlflowException, match="base_url and extra_headers are not supported"):
        adapter.invoke(input_params)


@pytest.mark.parametrize("model_provider", ["databricks", "endpoints"])
def test_litellm_adapter_rejects_extra_headers_for_databricks(model_provider):
    from mlflow.genai.judges.adapters.litellm_adapter import LiteLLMAdapter

    adapter = LiteLLMAdapter()
    input_params = AdapterInvocationInput(
        prompt="test prompt",
        assessment_name="test",
        model_uri=f"{model_provider}:/test-endpoint",
        trace=None,
        num_retries=3,
        extra_headers={"X-Key": "val"},
    )

    with pytest.raises(MlflowException, match="base_url and extra_headers are not supported"):
        adapter.invoke(input_params)


def test_record_success_telemetry_with_databricks_agents():
    mock_telemetry_module = mock.MagicMock()
    mock_record = mock.MagicMock()
    mock_telemetry_module.record_judge_model_usage_success = mock_record

    with (
        mock.patch(
            "mlflow.tracking.fluent._get_experiment_id",
            return_value="exp-123",
        ) as mock_experiment_id,
        mock.patch(
            "mlflow.utils.databricks_utils.get_workspace_id",
            return_value="ws-456",
        ) as mock_workspace_id,
        mock.patch(
            "mlflow.utils.databricks_utils.get_job_id",
            return_value="job-789",
        ) as mock_job_id,
        mock.patch(
            "mlflow.utils.databricks_utils.get_job_run_id",
            return_value="run-101",
        ) as mock_job_run_id,
        mock.patch.dict(
            "sys.modules",
            {"databricks.agents.telemetry": mock_telemetry_module},
        ),
    ):
        _record_judge_model_usage_success_databricks_telemetry(
            request_id="req-123",
            model_provider="databricks",
            endpoint_name="test-endpoint",
            num_prompt_tokens=10,
            num_completion_tokens=5,
        )

        mock_record.assert_called_once_with(
            request_id="req-123",
            experiment_id="exp-123",
            job_id="job-789",
            job_run_id="run-101",
            workspace_id="ws-456",
            model_provider="databricks",
            endpoint_name="test-endpoint",
            num_prompt_tokens=10,
            num_completion_tokens=5,
        )
        mock_experiment_id.assert_called_once()
        mock_workspace_id.assert_called_once()
        mock_job_id.assert_called_once()
        mock_job_run_id.assert_called_once()


def test_record_success_telemetry_without_databricks_agents():
    with (
        mock.patch.dict("sys.modules", {"databricks.agents.telemetry": None}),
        mock.patch("mlflow.genai.judges.utils.telemetry_utils._logger") as mock_logger,
    ):
        _record_judge_model_usage_success_databricks_telemetry(
            request_id="req-123",
            model_provider="databricks",
            endpoint_name="test-endpoint",
            num_prompt_tokens=10,
            num_completion_tokens=5,
        )

        mock_logger.debug.assert_called_once()
        assert "databricks-agents needs to be installed" in str(mock_logger.debug.call_args)


def test_record_failure_telemetry_with_databricks_agents():
    mock_telemetry_module = mock.MagicMock()
    mock_record = mock.MagicMock()
    mock_telemetry_module.record_judge_model_usage_failure = mock_record

    with (
        mock.patch(
            "mlflow.tracking.fluent._get_experiment_id",
            return_value="exp-123",
        ) as mock_experiment_id,
        mock.patch(
            "mlflow.utils.databricks_utils.get_workspace_id",
            return_value="ws-456",
        ) as mock_workspace_id,
        mock.patch(
            "mlflow.utils.databricks_utils.get_job_id",
            return_value="job-789",
        ) as mock_job_id,
        mock.patch(
            "mlflow.utils.databricks_utils.get_job_run_id",
            return_value="run-101",
        ) as mock_job_run_id,
        mock.patch.dict(
            "sys.modules",
            {"databricks.agents.telemetry": mock_telemetry_module},
        ),
    ):
        _record_judge_model_usage_failure_databricks_telemetry(
            model_provider="databricks",
            endpoint_name="test-endpoint",
            error_code="TIMEOUT",
            error_message="Request timed out",
        )

        mock_record.assert_called_once_with(
            experiment_id="exp-123",
            job_id="job-789",
            job_run_id="run-101",
            workspace_id="ws-456",
            model_provider="databricks",
            endpoint_name="test-endpoint",
            error_code="TIMEOUT",
            error_message="Request timed out",
        )
        mock_experiment_id.assert_called_once()
        mock_workspace_id.assert_called_once()
        mock_job_id.assert_called_once()
        mock_job_run_id.assert_called_once()


def test_record_failure_telemetry_without_databricks_agents():
    with (
        mock.patch.dict("sys.modules", {"databricks.agents.telemetry": None}),
        mock.patch("mlflow.genai.judges.utils.telemetry_utils._logger") as mock_logger,
    ):
        _record_judge_model_usage_failure_databricks_telemetry(
            model_provider="databricks",
            endpoint_name="test-endpoint",
            error_code="TIMEOUT",
            error_message="Request timed out",
        )

        mock_logger.debug.assert_called_once()
        assert "databricks-agents needs to be installed" in str(mock_logger.debug.call_args)


def test_litellm_image_turn_rewrap_is_accepted_and_preserves_multimodal_content(mock_trace):
    """An image tool result must re-wrap into a litellm-acceptable message (a plain dict
    with multimodal list content) rather than a litellm.Message (which rejects list content).
    """

    data_url = "data:image/png;base64,QUJD"

    tool_call_response = ModelResponse(
        choices=[
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_img",
                            "function": {"name": "get_span_image", "arguments": "{}"},
                        }
                    ],
                    "content": None,
                }
            }
        ]
    )
    final_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "red", "rationale": "saw it"}'}}]
    )

    with (
        mock.patch(
            "litellm.completion",
            side_effect=[tool_call_response, final_response],
        ) as mock_litellm,
        mock.patch("mlflow.genai.judges.tools.list_judge_tools") as mock_list_tools,
        mock.patch("mlflow.genai.judges.tools.registry._judge_tool_registry.invoke") as mock_invoke,
    ):
        mock_tool = mock.Mock()
        mock_tool.get_definition.return_value.to_dict.return_value = {"name": "get_span_image"}
        mock_list_tools.return_value = [mock_tool]
        mock_invoke.return_value = SpanImageResult(
            span_id="span-1", content_type="image/png", data_url=data_url
        )

        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        # Must not raise (the bug turned this into an MlflowException on every image fetch).
        output = _invoke_litellm_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="Judge the image in the trace")],
            trace=mock_trace,
            num_retries=3,
        )

    assert output.response == '{"result": "red", "rationale": "saw it"}'
    assert mock_litellm.call_count == 2

    # The second completion call carries: original user, assistant tool-call, tool ack,
    # and the injected image user-turn as a plain dict with multimodal list content.
    second_call_messages = mock_litellm.call_args_list[1].kwargs["messages"]
    image_turns = [
        m
        for m in second_call_messages
        if isinstance(m, dict) and isinstance(m.get("content"), list)
    ]
    assert len(image_turns) == 1
    image_turn = image_turns[0]
    assert image_turn["role"] == "user"
    assert image_turn["content"] == [
        {"type": "text", "text": "Fetched image for span span-1:"},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]

    # Sanity: this multimodal content genuinely cannot go through the strict
    # litellm.Message pydantic model (content: str) that caused the original bug,
    # which is exactly why the image turn is emitted as a plain dict instead.
    with pytest.raises(ValidationError, match="content"):
        litellm.Message(role="user", content=image_turn["content"])


def test_litellm_forwarded_messages_contain_no_internal_keys(mock_trace):
    """Regression: no mlflow-internal key may leak into the messages forwarded to
    litellm.completion. The image-turn ↔ tool_call association is tracked out-of-band
    (an instance attribute), so strict OpenAI endpoints cannot 400 on an unknown key.
    """

    allowed_keys = {"role", "content", "tool_call_id", "name", "tool_calls"}

    tool_call_response = ModelResponse(
        choices=[
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_img",
                            "function": {"name": "get_span_image", "arguments": "{}"},
                        }
                    ],
                    "content": None,
                }
            }
        ]
    )
    final_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "red", "rationale": "ok"}'}}]
    )

    with (
        mock.patch(
            "litellm.completion",
            side_effect=[tool_call_response, final_response],
        ) as mock_litellm,
        mock.patch("mlflow.genai.judges.tools.list_judge_tools") as mock_list_tools,
        mock.patch("mlflow.genai.judges.tools.registry._judge_tool_registry.invoke") as mock_invoke,
    ):
        mock_tool = mock.Mock()
        mock_tool.get_definition.return_value.to_dict.return_value = {"name": "get_span_image"}
        mock_list_tools.return_value = [mock_tool]
        mock_invoke.return_value = SpanImageResult(
            span_id="span-1", content_type="image/png", data_url="data:image/png;base64,QUJD"
        )

        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        _invoke_litellm_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content="Judge the image in the trace")],
            trace=mock_trace,
            num_retries=3,
        )

    forwarded = mock_litellm.call_args_list[1].kwargs["messages"]
    # No message may carry the mlflow-internal pruning tag as a real key.
    for msg in forwarded:
        keys = set(msg.keys()) if isinstance(msg, dict) else set(msg.model_dump().keys())
        assert "_mlflow_image_turn_tool_call_id" not in keys

    # The dict image turn (the case that previously leaked) exposes ONLY OpenAI keys.
    dict_turns = [m for m in forwarded if isinstance(m, dict)]
    assert len(dict_turns) == 1
    assert set(dict_turns[0].keys()) <= allowed_keys


def test_remove_oldest_tool_call_pair_drops_litellm_image_dict_turn():
    """The pruner must drop an injected image turn (the provider-safe _ImageTurnDict,
    tagged out-of-band with its tool_call_id) along with its tool-call pair, and not
    crash on untagged dict messages.
    """
    from mlflow.genai.judges.utils.tool_calling_utils import (
        _ImageTurnDict,
        _tag_image_turn,
    )

    image_turn = _ImageTurnDict(
        role="user",
        content=[
            {"type": "text", "text": "Fetched image for span span-1:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        ],
    )
    _tag_image_turn(image_turn, "call_img")
    # The out-of-band tag must not appear as a dict key (provider-payload safety).
    assert set(image_turn.keys()) == {"role", "content"}

    # An untagged plain dict message must survive and must not crash the pruner.
    untagged_dict = {"role": "user", "content": "plain dict, no tag"}

    messages = [
        litellm.Message(role="user", content="analyze this trace"),
        untagged_dict,
        litellm.Message(
            role="assistant",
            content=None,
            tool_calls=[
                {"id": "call_img", "function": {"name": "get_span_image", "arguments": "{}"}}
            ],
        ),
        litellm.Message(
            role="tool", content="image fetched, see next message", tool_call_id="call_img"
        ),
        image_turn,
        litellm.Message(role="assistant", content="final answer"),
    ]

    result = _remove_oldest_tool_call_pair(messages)

    assert result is not None
    # The assistant tool-call, its tool ack, AND the image dict turn are all removed.
    assert image_turn not in result
    assert all(not (isinstance(m, dict) and isinstance(m.get("content"), list)) for m in result)
    assert all(getattr(m, "role", None) != "tool" for m in result if not isinstance(m, dict))
    # Untagged dict + unrelated user/final assistant survive.
    assert untagged_dict in result
    roles = [m["role"] if isinstance(m, dict) else m.role for m in result]
    assert roles == ["user", "user", "assistant"]


def test_initial_message_with_list_content_is_forwarded_as_dict():
    # ChatMessage.content may be a multimodal list; the initial-message conversion must
    # send such a message as a plain dict rather than constructing litellm.Message (which
    # rejects list content) and raising.
    from mlflow.types.llm import ChatMessage

    content = [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
    ]
    mock_response = ModelResponse(
        choices=[{"message": {"content": '{"result": "ok", "rationale": "done"}'}}]
    )

    with mock.patch("litellm.completion", return_value=mock_response) as mock_litellm:
        from mlflow.genai.judges.adapters.litellm_adapter import _invoke_litellm_and_handle_tools

        # Must not raise (previously litellm.Message(content=<list>) raised ValidationError).
        output = _invoke_litellm_and_handle_tools(
            provider="openai",
            model_name="gpt-4",
            messages=[ChatMessage(role="user", content=content)],
            trace=None,
            num_retries=1,
        )

    assert output.response == '{"result": "ok", "rationale": "done"}'
    forwarded = mock_litellm.call_args.kwargs["messages"]
    assert len(forwarded) == 1
    assert isinstance(forwarded[0], dict)
    assert forwarded[0] == {"role": "user", "content": content}
