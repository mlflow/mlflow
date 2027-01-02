import contextlib
import json
from types import SimpleNamespace
from unittest import mock

import pytest
from pydantic import BaseModel, Field

from mlflow.entities.assessment import AssessmentSourceType
from mlflow.entities.trace import Trace
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_state import TraceState
from mlflow.exceptions import MlflowException
from mlflow.gateway.config import Provider
from mlflow.genai.judges import make_judge
from mlflow.genai.judges.adapters.gateway_adapter import InvokeOutput
from mlflow.genai.judges.model_api import ModelAPI
from mlflow.genai.judges.utils.invocation_utils import (
    FieldExtraction,
    _invoke_databricks_structured_output,
    get_chat_completions_with_structured_output,
    invoke_judge_model,
)
from mlflow.genai.scorers import make_scorer_ensemble
from mlflow.types.llm import ChatMessage
from mlflow.utils.providers import _CORE_PROVIDER_ENV_VARS, provider_credential_env_vars
from mlflow.utils.validation import _can_use_litellm

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

_MOCK_JSON = json.dumps({"result": "yes", "rationale": "The response meets all criteria."})


@pytest.fixture
def mock_trace():
    trace_info = TraceInfo(
        trace_id="test-trace",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=1234567890,
        state=TraceState.OK,
    )
    return Trace(info=trace_info, data=None)


# ---------------------------------------------------------------------------
# Routing tests
# ---------------------------------------------------------------------------


def test_invoke_judge_model_routes_to_gateway_for_openai():
    mock_output = InvokeOutput(
        response=_MOCK_JSON, request_id=None, num_prompt_tokens=None, num_completion_tokens=None
    )
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ) as mock_invoke:
        feedback = invoke_judge_model(
            model_uri="openai:/gpt-4",
            prompt="Evaluate this response",
            assessment_name="quality_check",
        )

    mock_invoke.assert_called_once()
    assert mock_invoke.call_args.kwargs["provider"] == "openai"
    assert mock_invoke.call_args.kwargs["model_name"] == "gpt-4"
    assert feedback.name == "quality_check"
    assert feedback.value == "yes"
    assert feedback.source.source_type == AssessmentSourceType.LLM_JUDGE
    assert feedback.source.source_id == "openai:/gpt-4"


def test_invoke_judge_model_routes_databricks_uri_to_gateway():
    mock_output = InvokeOutput(
        response=_MOCK_JSON, request_id=None, num_prompt_tokens=None, num_completion_tokens=None
    )
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ) as mock_invoke:
        feedback = invoke_judge_model(
            model_uri="databricks:/test-model",
            prompt="Test prompt",
            assessment_name="test_assessment",
        )

    mock_invoke.assert_called_once()
    assert mock_invoke.call_args.kwargs["provider"] == "databricks"
    assert mock_invoke.call_args.kwargs["model_name"] == "test-model"
    assert feedback.name == "test_assessment"
    assert feedback.value == "yes"
    assert feedback.source.source_id == "databricks:/test-model"


def test_invoke_judge_model_routes_endpoints_uri_to_gateway():
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter._invoke_via_gateway",
        return_value=_MOCK_JSON,
    ) as mock_invoke:
        feedback = invoke_judge_model(
            model_uri="endpoints:/my-endpoint",
            prompt="Test prompt",
            assessment_name="test_assessment",
        )

    mock_invoke.assert_called_once()
    assert mock_invoke.call_args[0][0] == "endpoints:/my-endpoint"
    assert feedback.name == "test_assessment"
    assert feedback.value == "yes"
    assert feedback.source.source_id == "endpoints:/my-endpoint"


def test_invoke_judge_model_with_unsupported_provider():
    with (
        mock.patch(
            "mlflow.genai.judges.adapters.litellm_adapter._is_litellm_available",
            return_value=False,
        ),
        pytest.raises(MlflowException, match=r"No suitable adapter found"),
    ):
        invoke_judge_model(
            model_uri="unsupported:/model", prompt="Test prompt", assessment_name="test"
        )


# ---------------------------------------------------------------------------
# String prompt path (score_model_on_payload)
# ---------------------------------------------------------------------------


def test_invoke_judge_model_string_prompt():
    mock_output = InvokeOutput(
        response=_MOCK_JSON, request_id=None, num_prompt_tokens=None, num_completion_tokens=None
    )
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ) as mock_invoke:
        feedback = invoke_judge_model(
            model_uri="openai:/gpt-4",
            prompt="Evaluate this response",
            assessment_name="quality_check",
        )

    mock_invoke.assert_called_once()
    call_kwargs = mock_invoke.call_args.kwargs
    assert call_kwargs["provider"] == "openai"
    assert call_kwargs["model_name"] == "gpt-4"
    messages = call_kwargs["messages"]
    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].content == "Evaluate this response"
    assert call_kwargs["inference_params"] is None
    assert feedback.name == "quality_check"
    assert feedback.value == "yes"
    assert feedback.rationale == "The response meets all criteria."
    assert feedback.trace_id is None


@pytest.mark.parametrize(
    "inference_params",
    [
        None,
        {"temperature": 0},
        {"temperature": 0.5, "max_tokens": 100},
    ],
)
def test_invoke_judge_model_inference_params_passed_through(inference_params):
    mock_output = InvokeOutput(
        response=_MOCK_JSON, request_id=None, num_prompt_tokens=None, num_completion_tokens=None
    )
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ) as mock_invoke:
        invoke_judge_model(
            model_uri="openai:/gpt-4",
            prompt="Evaluate this",
            assessment_name="test",
            inference_params=inference_params,
        )

    assert mock_invoke.call_args.kwargs["inference_params"] == inference_params


# ---------------------------------------------------------------------------
# Chat message prompt path (_call_llm_provider_api)
# ---------------------------------------------------------------------------


def test_invoke_judge_model_with_chat_messages():
    messages = [
        ChatMessage(role="system", content="You are a helpful assistant"),
        ChatMessage(role="user", content="Evaluate this response"),
    ]
    mock_output = InvokeOutput(
        response=_MOCK_JSON, request_id=None, num_prompt_tokens=None, num_completion_tokens=None
    )
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ) as mock_invoke:
        feedback = invoke_judge_model(
            model_uri="openai:/gpt-4",
            prompt=messages,
            assessment_name="quality_check",
        )

    mock_invoke.assert_called_once()
    call_kwargs = mock_invoke.call_args.kwargs
    assert call_kwargs["provider"] == "openai"
    assert call_kwargs["model_name"] == "gpt-4"
    assert feedback.name == "quality_check"
    assert feedback.value == "yes"


# ---------------------------------------------------------------------------
# Trace / tool-calling path (send_chat_request)
# ---------------------------------------------------------------------------


def test_invoke_judge_model_with_trace(mock_trace):
    mock_output = InvokeOutput(
        response=_MOCK_JSON,
        request_id="req-123",
        num_prompt_tokens=10,
        num_completion_tokens=5,
    )

    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ):
        feedback = invoke_judge_model(
            model_uri="openai:/gpt-4",
            prompt="Test prompt",
            assessment_name="test",
            trace=mock_trace,
        )

    assert feedback.value == "yes"
    assert feedback.trace_id == "test-trace"


def test_invoke_judge_model_with_trace_uses_tool_calling(mock_trace):
    mock_output = InvokeOutput(
        response=_MOCK_JSON,
        request_id="req-456",
        num_prompt_tokens=15,
        num_completion_tokens=8,
    )

    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ) as mock_invoke:
        feedback = invoke_judge_model(
            model_uri="openai:/gpt-4",
            prompt="Evaluate this response",
            assessment_name="quality_check",
            trace=mock_trace,
        )

    mock_invoke.assert_called_once()
    call_kwargs = mock_invoke.call_args.kwargs
    assert call_kwargs["provider"] == "openai"
    assert call_kwargs["model_name"] == "gpt-4"
    assert call_kwargs["trace"] is mock_trace
    assert feedback.trace_id == "test-trace"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_invoke_judge_model_invalid_json_response():
    mock_output = InvokeOutput(
        response="This is not valid JSON",
        request_id=None,
        num_prompt_tokens=None,
        num_completion_tokens=None,
    )
    with (
        mock.patch(
            "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
            return_value=mock_output,
        ),
        pytest.raises(MlflowException, match=r"Failed to parse"),
    ):
        invoke_judge_model(model_uri="openai:/gpt-4", prompt="Test prompt", assessment_name="test")


# ---------------------------------------------------------------------------
# Endpoint restrictions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra_kwargs",
    [
        {"base_url": "http://proxy:8080"},
        {"extra_headers": {"Authorization": "Bearer token"}},
        {"base_url": "http://proxy:8080", "extra_headers": {"Authorization": "Bearer token"}},
    ],
)
def test_invoke_judge_model_base_url_and_extra_headers_not_supported_for_endpoints(extra_kwargs):
    with pytest.raises(MlflowException, match="not supported for deployment endpoints"):
        invoke_judge_model(
            model_uri="endpoints:/my-endpoint",
            prompt="Evaluate this",
            assessment_name="test",
            **extra_kwargs,
        )


def test_invoke_judge_model_rejects_responses_api_for_unsupported_provider():
    with pytest.raises(MlflowException, match="not supported for anthropic"):
        invoke_judge_model(
            model_uri="anthropic:/claude-x",
            prompt="Evaluate this",
            assessment_name="test",
            model_api=ModelAPI.RESPONSES,
        )


# ---------------------------------------------------------------------------
# get_chat_completions_with_structured_output
# ---------------------------------------------------------------------------


def test_get_chat_completions_with_structured_output():
    class FieldExtraction(BaseModel):
        inputs: str = Field(description="The user's original request")
        outputs: str = Field(description="The system's final response")

    mock_output = InvokeOutput(
        response='{"inputs": "What is MLflow?", "outputs": "MLflow is a platform"}',
        request_id="req-1",
        num_prompt_tokens=10,
        num_completion_tokens=5,
    )

    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ):
        result = get_chat_completions_with_structured_output(
            model_uri="openai:/gpt-4",
            messages=[
                ChatMessage(role="system", content="Extract fields"),
                ChatMessage(role="user", content="Find inputs and outputs"),
            ],
            output_schema=FieldExtraction,
        )

    assert isinstance(result, FieldExtraction)
    assert result.inputs == "What is MLflow?"
    assert result.outputs == "MLflow is a platform"


def test_get_chat_completions_with_structured_output_with_trace(mock_trace):
    class FieldExtraction(BaseModel):
        inputs: str = Field(description="The user's original request")
        outputs: str = Field(description="The system's final response")

    mock_output = InvokeOutput(
        response='{"inputs": "question from trace", "outputs": "answer from trace"}',
        request_id="req-2",
        num_prompt_tokens=15,
        num_completion_tokens=8,
    )

    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=mock_output,
    ):
        result = get_chat_completions_with_structured_output(
            model_uri="openai:/gpt-4",
            messages=[
                ChatMessage(role="system", content="Extract fields"),
                ChatMessage(role="user", content="Find inputs and outputs"),
            ],
            output_schema=FieldExtraction,
            trace=mock_trace,
        )

    assert isinstance(result, FieldExtraction)
    assert result.inputs == "question from trace"
    assert result.outputs == "answer from trace"


# ---------------------------------------------------------------------------
# _invoke_databricks_structured_output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("input_messages", "mock_response", "has_existing_system_message"),
    [
        pytest.param(
            [
                ChatMessage(role="system", content="You are a helpful assistant."),
                ChatMessage(role="user", content="Extract the outputs"),
            ],
            '{"outputs": "test result"}',
            True,
            id="with_existing_system_message",
        ),
        pytest.param(
            [
                ChatMessage(role="user", content="Extract the outputs"),
            ],
            '{"outputs": "test result"}',
            False,
            id="without_system_message",
        ),
    ],
)
def test_structured_output_schema_injection(
    input_messages, mock_response, has_existing_system_message
):
    class TestSchema(BaseModel):
        outputs: str = Field(description="The outputs")

    captured_messages = []

    def mock_loop(messages, trace, on_final_answer):
        captured_messages.extend(messages)
        return on_final_answer(mock_response)

    with mock.patch(
        "mlflow.genai.judges.utils.invocation_utils._run_databricks_agentic_loop",
        side_effect=mock_loop,
    ):
        result = _invoke_databricks_structured_output(
            messages=input_messages,
            output_schema=TestSchema,
            trace=None,
        )

    expected_message_count = len(input_messages) + (0 if has_existing_system_message else 1)
    assert len(captured_messages) == expected_message_count
    assert captured_messages[0].role == "system"
    assert "You must return your response as JSON matching this schema:" in (
        captured_messages[0].content
    )
    assert '"outputs"' in captured_messages[0].content

    if has_existing_system_message:
        assert "You are a helpful assistant." in captured_messages[0].content
    else:
        assert captured_messages[1].role == "user"
        assert captured_messages[1].content == "Extract the outputs"

    assert isinstance(result, TestSchema)
    assert result.outputs == "test result"


_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
_BEDROCK_URL = "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.m/invoke"
# Where a judge on each built-in provider that can run judges sends its request.
_NATIVE_JUDGE_URLS = {
    "amazon-bedrock": _BEDROCK_URL,
    "anthropic": "https://api.anthropic.com/v1/messages",
    "azure": "https://azure.test/openai/deployments/m/chat/completions?api-version=v1",
    "bedrock": _BEDROCK_URL,
    "databricks": "https://databricks.com/serving-endpoints/chat/completions",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/m:generateContent",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "mistral": "https://api.mistral.ai/v1/chat/completions",
    "ollama": "http://localhost:11434/v1/chat/completions",
    "openai": _OPENAI_URL,
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "sap-ai-core": "https://sap.test/",
    "togetherai": "https://api.together.xyz/v1/chat/completions",
    "typesafe": "https://api.typesafe.ai/v1/systemone",
    "vertex_ai": (
        "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/"
        "publishers/google/models/m:generateContent"
    ),
    "xai": "https://api.x.ai/v1/chat/completions",
}
# Built-in providers that run judges, but whose structured output call stops before any request.
_NO_STRUCTURED_OUTPUT = {
    "amazon-bedrock": "AmazonBedrockProvider does not implement get_endpoint_url",
    "bedrock": "AmazonBedrockProvider does not implement get_endpoint_url",
    "typesafe": "Provider 'typesafe' is not supported for evaluation",
}
_JUDGE_CALLS = ["judge", "ensemble", "structured_output"]


@pytest.fixture
def provider_settings(monkeypatch):
    for provider in _CORE_PROVIDER_ENV_VARS:
        for name in provider_credential_env_vars(provider):
            monkeypatch.setenv(name, "test-key")
    for name, value in {
        "AWS_REGION": "us-east-1",
        "AZURE_API_BASE": "https://azure.test",
        "AZURE_API_VERSION": "v1",
        "DATABRICKS_HOST": "https://databricks.com",
        "DATABRICKS_TOKEN": "test-key",
        "MLFLOW_GENAI_JUDGE_BASE_URL": "https://sap.test",
        # Don't download model prices, so that the only requests are the ones to a model.
        "MLFLOW_MODEL_CATALOG_URI": "",
        "VERTEX_LOCATION": "us-central1",
        "VERTEX_PROJECT": "p",
    }.items():
        monkeypatch.setenv(name, value)
    # Vertex AI signs in before it calls the model.
    with mock.patch(
        "mlflow.gateway.providers.vertex_ai.VertexAIProvider._get_credentials",
        return_value=SimpleNamespace(token="test-token"),
    ):
        yield


@contextlib.contextmanager
def _failing_model_clients():
    """Fail every model call. Yields the LiteLLM mock and the URLs requested without LiteLLM."""
    urls = []

    def send(request, **kwargs):
        urls.append(request.url)
        raise RuntimeError("request failed")

    with (
        mock.patch("litellm.completion", side_effect=RuntimeError) as mock_completion,
        mock.patch("requests.Session.send", side_effect=send),
        mock.patch("botocore.httpsession.URLLib3Session.send", side_effect=send),
    ):
        yield mock_completion, urls


def _make_judge(provider, call):
    model = f"{provider}:/{'anthropic.m' if 'bedrock' in provider else 'm'}"
    judge = make_judge(
        name="judge", instructions="Is {{ outputs }} polite?", model=model, feedback_value_type=bool
    )
    if call == "ensemble":
        native_judge = make_judge(
            name="native_judge", instructions="Is {{ outputs }} polite?", model="openai:/m"
        )
        judge = make_scorer_ensemble(
            name="ensemble", scorers=[native_judge, judge], ensemble_fn="majority_vote"
        )
    return model, judge


def _call_judge(model, judge, call):
    if call != "structured_output":
        return judge(outputs="Hello")
    return get_chat_completions_with_structured_output(
        model_uri=model,
        messages=[ChatMessage(role="user", content="Hello")],
        output_schema=FieldExtraction,
    )


@pytest.mark.parametrize("call", _JUDGE_CALLS)
@pytest.mark.parametrize("provider", ["huggingface", "hosted_vllm", "endpoints"])
def test_scorer_validation_knows_which_judges_use_litellm(provider, call, provider_settings):
    model, judge = _make_judge(provider, call)
    with _failing_model_clients() as (mock_completion, _), contextlib.suppress(Exception):
        _call_judge(model, judge, call)
    mock_completion.assert_called()
    assert _can_use_litellm(judge.model_dump())


@pytest.mark.parametrize(
    ("provider", "call"),
    [
        (provider, call)
        for provider in _NATIVE_JUDGE_URLS
        for call in _JUDGE_CALLS
        if call != "structured_output" or provider not in _NO_STRUCTURED_OUTPUT
    ],
)
def test_scorer_validation_knows_which_judges_call_their_provider(
    provider, call, provider_settings
):
    model, judge = _make_judge(provider, call)
    error = "failed to aggregate" if call == "ensemble" else "request failed"
    with _failing_model_clients() as (mock_completion, urls), pytest.raises(Exception, match=error):
        _call_judge(model, judge, call)
    # Count the requests to the judge's own URL: a Databricks judge can also send a usage event,
    # and the ensemble's other judge calls OpenAI.
    url = _NATIVE_JUDGE_URLS[provider]
    assert urls.count(url) == (2 if call == "ensemble" and url == _OPENAI_URL else 1)
    mock_completion.assert_not_called()
    assert not _can_use_litellm(judge.model_dump())


@pytest.mark.parametrize(
    ("provider", "call", "error"),
    [
        *(
            (provider, call, f"Provider '{provider}' is not supported for evaluation")
            for provider in sorted(Provider.values() - {"litellm", *_NATIVE_JUDGE_URLS})
            for call in _JUDGE_CALLS
        ),
        *(
            (provider, "structured_output", error)
            for provider, error in _NO_STRUCTURED_OUTPUT.items()
        ),
    ],
)
def test_scorer_validation_knows_which_judges_stop_before_any_request(
    provider, call, error, provider_settings
):
    model, judge = _make_judge(provider, call)
    # An ensemble reports that one of its judges failed, not why.
    error = "failed to aggregate" if call == "ensemble" else error
    with _failing_model_clients() as (mock_completion, urls), pytest.raises(Exception, match=error):
        _call_judge(model, judge, call)
    # The ensemble's other judge calls OpenAI
    assert urls == ([_OPENAI_URL] if call == "ensemble" else [])
    mock_completion.assert_not_called()
    assert not _can_use_litellm(judge.model_dump())
