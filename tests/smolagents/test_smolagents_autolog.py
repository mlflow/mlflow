from types import SimpleNamespace
from unittest.mock import patch

import pytest
from smolagents import ChatMessage, CodeAgent, DuckDuckGoSearchTool, InferenceClientModel
from smolagents.local_python_executor import LocalPythonExecutor
from smolagents.monitoring import TokenUsage

import mlflow
from mlflow.entities.span import SpanType
from mlflow.tracing.constant import SpanAttributeKey

from tests.tracing.helper import get_traces

_DUMMY_INPUT = "Explain quantum mechanics in simple terms."


def clear_autolog_state():
    from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS

    for key in AUTOLOGGING_INTEGRATIONS.keys():
        AUTOLOGGING_INTEGRATIONS[key].clear()
    mlflow.utils.import_hooks._post_import_hooks = {}


def _assert_agent_trace(status):
    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == status
    # TODO: Trace _step_stream and generate. Agent runs bypass the step and __call__
    # patches, so the trace currently lacks child spans and token usage.
    assert len(traces[0].data.spans) == 1
    root = traces[0].data.spans[0]
    assert root.name == "CodeAgent.run"
    assert root.span_type == SpanType.AGENT
    assert root.parent_id is None
    assert root.inputs["task"] == _DUMMY_INPUT


def test_run_autolog():
    _DUMMY_OUTPUT = ChatMessage(
        role="user",
        content='[{"type": "text", "text": "Explain quantum mechanics in simple terms."}]',
    )
    _DUMMY_OUTPUT.raw = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=18,
            total_tokens=28,
        )
    )

    clear_autolog_state()
    agent = CodeAgent(
        tools=[],
        model=InferenceClientModel(model_id="gpt-3.5-turbo", token="test_id"),
        max_steps=2,
    )
    with patch(
        "smolagents.InferenceClientModel.generate",
        return_value=_DUMMY_OUTPUT,
    ) as mock_generate:
        mlflow.smolagents.autolog()
        agent.run(_DUMMY_INPUT)

    mock_generate.assert_called()
    _assert_agent_trace(status="OK")

    clear_autolog_state()


def test_run_failure():
    clear_autolog_state()
    mlflow.smolagents.autolog()
    agent = CodeAgent(
        tools=[],
        model=InferenceClientModel(model_id="gpt-3.5-turbo", token="test_id"),
        max_steps=1,
    )
    with patch(
        "smolagents.InferenceClientModel.generate",
        side_effect=Exception("error"),
    ) as mock_generate:
        with pytest.raises(Exception, match="error"):
            agent.run(_DUMMY_INPUT)

    mock_generate.assert_called()
    _assert_agent_trace(status="ERROR")

    clear_autolog_state()


def test_run_autolog_with_configured_tool():
    _DUMMY_OUTPUT = ChatMessage(
        role="user",
        content='[{"type": "text", "text": "Explain quantum mechanics in simple terms."}]',
    )
    _DUMMY_OUTPUT.raw = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=18,
            total_tokens=28,
        )
    )
    clear_autolog_state()
    agent = CodeAgent(
        tools=[
            DuckDuckGoSearchTool(),
        ],
        model=InferenceClientModel(model_id="gpt-3.5-turbo", token="test_id"),
        max_steps=1,
    )
    with patch(
        "smolagents.InferenceClientModel.generate",
        return_value=_DUMMY_OUTPUT,
    ) as mock_generate:
        mlflow.smolagents.autolog()
        agent.run(_DUMMY_INPUT)

    mock_generate.assert_called()
    _assert_agent_trace(status="OK")

    clear_autolog_state()


def test_model_credentials_not_logged():
    _DUMMY_OUTPUT = ChatMessage(
        role="assistant",
        content="This is a test response.",
    )
    _DUMMY_OUTPUT.raw = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=5,
            completion_tokens=8,
            total_tokens=13,
        )
    )

    clear_autolog_state()
    # Create a model with credentials
    model = InferenceClientModel(
        model_id="gpt-3.5-turbo",
        token="hf_test_secret_token_12345",
    )
    # Simulate client_kwargs containing secrets (as smolagents models may have)
    model.client_kwargs = {"api_key": "sk-test-secret-in-kwargs"}

    with patch(
        "smolagents.InferenceClientModel.generate",
        return_value=_DUMMY_OUTPUT,
    ) as mock_generate:
        mlflow.smolagents.autolog()
        model()

    mock_generate.assert_called_once()
    traces = get_traces()
    assert len(traces) >= 1

    # Find the model call span
    model_span = None
    for trace in traces:
        for span in trace.data.spans:
            if span.span_type == SpanType.CHAT_MODEL:
                model_span = span
                break

    assert model_span is not None, "Model span not found"

    # Get all span attributes as a single string for easier searching
    attributes_str = str(model_span.attributes)

    # Verify secrets don't appear in span attributes
    assert "hf_test_secret_token_12345" not in attributes_str, (
        "Token credential leaked into span attributes"
    )
    assert "sk-test-secret-in-kwargs" not in attributes_str, (
        "API key from client_kwargs leaked into span attributes"
    )

    # Verify non-secret attributes are still logged
    assert "gpt-3.5-turbo" in attributes_str, "Model ID should be logged"

    clear_autolog_state()


def test_model_call_logs_token_usage_when_raw_is_dict():
    # TransformersModel, VLLMModel, MLXModel and AmazonBedrockModel return a dict in `raw`
    # and report the counts only in `token_usage`.
    output = ChatMessage(
        role="assistant",
        content="hi",
        raw={"out": "hi"},
        token_usage=TokenUsage(input_tokens=10, output_tokens=18),
    )

    clear_autolog_state()
    with patch("smolagents.InferenceClientModel.generate", return_value=output) as mock_generate:
        mlflow.smolagents.autolog()
        InferenceClientModel(model_id="gpt-3.5-turbo", token="test_id")([])

    mock_generate.assert_called_once()
    traces = get_traces()
    assert len(traces) == 1
    span = traces[0].data.spans[0]
    assert span.span_type == SpanType.CHAT_MODEL
    expected_usage = {"input_tokens": 10, "output_tokens": 18, "total_tokens": 28}
    assert span.get_attribute(SpanAttributeKey.CHAT_USAGE) == expected_usage
    assert traces[0].info.token_usage == expected_usage

    clear_autolog_state()


def test_agent_executor_kwargs_not_logged():
    final_answer = ChatMessage(
        role="assistant",
        content="Thought: done\n<code>\nfinal_answer('ok')\n</code>",
    )

    clear_autolog_state()
    agent = CodeAgent(
        tools=[],
        model=InferenceClientModel(model_id="gpt-3.5-turbo", token="test_id"),
        executor_type="e2b",
        executor=LocalPythonExecutor([]),
        executor_kwargs={"api_key": "e2b-test-secret"},
        max_steps=1,
    )
    with patch(
        "smolagents.InferenceClientModel.generate", return_value=final_answer
    ) as mock_generate:
        mlflow.smolagents.autolog()
        agent.run(_DUMMY_INPUT)

    mock_generate.assert_called_once()
    root = next(
        span for trace in get_traces() for span in trace.data.spans if span.name == "CodeAgent.run"
    )
    assert "executor_kwargs" not in root.attributes
    assert "e2b-test-secret" not in str(root.attributes)
    assert root.attributes["executor_type"] == "e2b"

    clear_autolog_state()


def test_model_call_logs_only_generation_kwargs():
    output = ChatMessage(role="assistant", content="hi")

    clear_autolog_state()
    model = InferenceClientModel(
        model_id="gpt-3.5-turbo",
        token="test_id",
        temperature=0.5,
        max_tokens=128,
        aws_secret_access_key="aws-test-secret",
        extra_headers={"Authorization": "Bearer header-test-secret"},
    )
    model.model_kwargs = {"token": "hf-test-secret"}
    model.load_kwargs = {"tokenizer_config": {"token": "mlx-test-secret"}}
    with patch("smolagents.InferenceClientModel.generate", return_value=output) as mock_generate:
        mlflow.smolagents.autolog()
        model([])

    mock_generate.assert_called_once()
    traces = get_traces()
    assert len(traces) == 1
    span = traces[0].data.spans[0]
    assert span.span_type == SpanType.CHAT_MODEL
    assert span.attributes["kwargs"] == str({"temperature": 0.5, "max_tokens": 128})
    assert "model_kwargs" not in span.attributes
    assert "load_kwargs" not in span.attributes
    attributes = str(span.attributes)
    assert "aws-test-secret" not in attributes
    assert "header-test-secret" not in attributes
    assert "hf-test-secret" not in attributes
    assert "mlx-test-secret" not in attributes

    clear_autolog_state()


@pytest.mark.parametrize(
    "generation_kwargs",
    [
        # AmazonBedrockModel
        {"inferenceConfig": {"maxTokens": 3000, "temperature": 0.2}},
        # TransformersModel
        {"do_sample": True, "repetition_penalty": 1.2, "temperature": 0.7, "max_new_tokens": 3},
        {"num_beams": 2, "max_length": 64},
    ],
)
def test_model_call_logs_provider_specific_generation_kwargs(generation_kwargs):
    output = ChatMessage(role="assistant", content="hi")

    clear_autolog_state()
    model = InferenceClientModel(model_id="gpt-3.5-turbo", token="test_id", **generation_kwargs)
    with patch("smolagents.InferenceClientModel.generate", return_value=output) as mock_generate:
        mlflow.smolagents.autolog()
        model([])

    mock_generate.assert_called_once()
    span = get_traces()[0].data.spans[0]
    assert span.attributes["kwargs"] == str(generation_kwargs)

    clear_autolog_state()


def test_model_call_omits_kwargs_without_generation_kwargs():
    output = ChatMessage(role="assistant", content="hi")

    clear_autolog_state()
    model = InferenceClientModel(
        model_id="gpt-3.5-turbo", token="test_id", aws_secret_access_key="aws-test-secret"
    )
    with patch("smolagents.InferenceClientModel.generate", return_value=output) as mock_generate:
        mlflow.smolagents.autolog()
        model([])

    mock_generate.assert_called_once()
    span = get_traces()[0].data.spans[0]
    assert "kwargs" not in span.attributes
    assert "aws-test-secret" not in str(span.attributes)

    clear_autolog_state()
