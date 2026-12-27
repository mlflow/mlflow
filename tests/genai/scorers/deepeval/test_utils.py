from unittest.mock import Mock

import pytest

import mlflow
from mlflow.entities.document import Document
from mlflow.entities.span import Span, SpanAttributeKey, SpanType
from mlflow.exceptions import MlflowException
from mlflow.genai.scorers.deepeval.models import create_deepeval_model
from mlflow.genai.scorers.deepeval.utils import (
    _convert_to_deepeval_tool_calls,
    _extract_tool_calls_from_trace,
    map_scorer_inputs_to_deepeval_test_case,
    map_session_to_deepeval_conversational_test_case,
)


def test_create_deepeval_model_databricks():
    model = create_deepeval_model("databricks")
    assert model.__class__.__name__ == "MlflowDeepEvalLLM"
    assert model.get_model_name() == "databricks"


def test_create_deepeval_model_databricks_serving_endpoint():
    model = create_deepeval_model("databricks:/my-endpoint")
    assert model.__class__.__name__ == "MlflowDeepEvalLLM"
    assert model.get_model_name() == "databricks/my-endpoint"


def test_create_deepeval_model_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    model = create_deepeval_model("openai:/gpt-4")
    assert model.__class__.__name__ == "MlflowDeepEvalLLM"
    assert model.get_model_name() == "openai/gpt-4"


def test_create_deepeval_model_rejects_provider_no_slash():
    with pytest.raises(MlflowException, match="Malformed model uri"):
        create_deepeval_model("openai:gpt-4")


def test_create_deepeval_model_rejects_model_name_only():
    with pytest.raises(MlflowException, match="Malformed model uri"):
        create_deepeval_model("gpt-4")


def test_convert_to_deepeval_tool_calls():
    tool_call_dicts = [
        {
            "name": "search",
            "description": "Search the web",
            "reasoning": "Need to find information",
            "output": "Search results",
            "input_parameters": {"query": "MLflow"},
        },
        {
            "name": "calculator",
            "output": "42",
            "input_parameters": {"expression": "6*7"},
        },
    ]

    tool_calls = _convert_to_deepeval_tool_calls(tool_call_dicts)

    assert len(tool_calls) == 2
    assert tool_calls[0].name == "search"
    assert tool_calls[0].description == "Search the web"
    assert tool_calls[0].output == "Search results"
    assert tool_calls[0].input_parameters == {"query": "MLflow"}
    assert tool_calls[1].name == "calculator"


def test_extract_tool_calls_from_trace():
    span1 = Mock(spec=Span)
    span1.name = "search_tool"
    span1.attributes = {
        SpanAttributeKey.INPUTS: {"query": "test"},
        SpanAttributeKey.OUTPUTS: {"results": ["result1", "result2"]},
    }

    trace = Mock()
    trace.search_spans.return_value = [span1]

    tool_calls = _extract_tool_calls_from_trace(trace)

    assert len(tool_calls) == 1
    assert tool_calls[0].name == "search_tool"
    assert tool_calls[0].input_parameters == {"query": "test"}
    assert tool_calls[0].output == {"results": ["result1", "result2"]}
    trace.search_spans.assert_called_once_with(span_type=SpanType.TOOL)


def test_extract_tool_calls_from_trace_skips_google_adk_merged_tool_span():
    with mlflow.start_span(name="root") as root_span:
        with mlflow.start_span(name="execute_tool log_food", span_type=SpanType.TOOL) as span:
            span.set_attribute("gen_ai.tool.name", "log_food")
            span.set_inputs({"food": "bread"})
        with mlflow.start_span(name="execute_tool (merged)", span_type=SpanType.TOOL) as span:
            span.set_attribute("gen_ai.tool.name", "(merged tools)")
            span.set_inputs("N/A")

    trace = mlflow.get_trace(root_span.trace_id)
    tool_calls = _extract_tool_calls_from_trace(trace)

    assert [tool_call.name for tool_call in tool_calls] == ["log_food"]
    assert tool_calls[0].input_parameters == {"food": "bread"}


def test_extract_tool_calls_from_trace_normalizes_llama_index_tool_span():
    with mlflow.start_span(name="root") as root_span:
        with mlflow.start_span(
            name="FunctionTool.acall",
            span_type=SpanType.TOOL,
            attributes={"name": "get_weather"},
        ) as span:
            span.set_inputs({"kwargs": {"location": "Paris"}})

    trace = mlflow.get_trace(root_span.trace_id)
    [tool_call] = _extract_tool_calls_from_trace(trace)

    assert tool_call.name == "get_weather"
    assert tool_call.input_parameters == {"location": "Paris"}


def test_extract_tool_calls_from_trace_returns_none_when_no_tools():
    trace = Mock()
    trace.search_spans.return_value = []
    assert _extract_tool_calls_from_trace(trace) is None


def test_map_mlflow_to_test_case_basic():
    test_case = map_scorer_inputs_to_deepeval_test_case(
        metric_name="AnswerRelevancy",
        inputs="What is MLflow?",
        outputs="MLflow is a platform",
    )

    assert test_case.input == "What is MLflow?"
    assert test_case.actual_output == "MLflow is a platform"
    assert test_case.expected_output is None
    assert test_case.retrieval_context == []


def test_map_mlflow_to_test_case_retrieval_context_has_one_text_per_document():
    with mlflow.start_span(name="root") as root_span:
        with mlflow.start_span(name="retrieve_1", span_type=SpanType.RETRIEVER) as span:
            span.set_outputs([
                Document(page_content="Berlin", metadata={"doc_uri": "doc://berlin"}),
                Document(page_content="Paris", metadata={"doc_uri": "doc://paris"}),
            ])
        with mlflow.start_span(name="retrieve_2", span_type=SpanType.RETRIEVER) as span:
            span.set_outputs([
                {"metadata": {"doc_uri": "doc://no-text"}},
                {"page_content": "Madrid"},
            ])
        with mlflow.start_span(name="retrieve_3", span_type=SpanType.RETRIEVER) as span:
            span.set_outputs([])
    trace = mlflow.get_trace(root_span.trace_id)

    test_case = map_scorer_inputs_to_deepeval_test_case(
        metric_name="ContextualPrecision", trace=trace
    )

    assert test_case.retrieval_context == ["Berlin", "Paris", "Madrid"]


def test_map_mlflow_to_test_case_with_expectations():
    expectations = {
        "expected_output": "MLflow is an open source platform",
        "other_key": "other_value",
    }

    test_case = map_scorer_inputs_to_deepeval_test_case(
        metric_name="AnswerRelevancy",
        inputs="What is MLflow?",
        outputs="MLflow is a platform",
        expectations=expectations,
    )

    assert test_case.expected_output == "MLflow is an open source platform"
    assert "expected_output: MLflow is an open source platform" in test_case.context


def test_map_mlflow_to_test_case_with_expected_tool_calls():
    expectations = {
        "expected_tool_calls": [
            {"name": "search", "input_parameters": {"query": "test"}},
        ]
    }

    test_case = map_scorer_inputs_to_deepeval_test_case(
        metric_name="ToolCorrectness",
        inputs="Search for test",
        outputs="Found results",
        expectations=expectations,
    )

    assert test_case.expected_tools is not None
    assert len(test_case.expected_tools) == 1
    assert test_case.expected_tools[0].name == "search"


def _trace_with_tools(user_message, reply, tools=()):
    with mlflow.start_span(name="root") as root_span:
        root_span.set_inputs(user_message)
        for tool_name, tool_inputs, tool_outputs in tools:
            with mlflow.start_span(name=tool_name, span_type=SpanType.TOOL) as tool_span:
                tool_span.set_inputs(tool_inputs)
                tool_span.set_outputs(tool_outputs)
        root_span.set_outputs(reply)
    return mlflow.get_trace(root_span.trace_id)


def test_map_session_to_conversational_test_case_includes_tool_calls():
    session = [
        _trace_with_tools(
            "How much is left?",
            "1,344 kcal left.",
            tools=[("get_remaining", {"day": "today"}, {"remaining_kcal": 1344})],
        ),
        _trace_with_tools("Thanks", "You're welcome."),
    ]

    test_case = map_session_to_deepeval_conversational_test_case(session)

    assert [turn.role for turn in test_case.turns] == ["user", "assistant", "user", "assistant"]
    tool_calls = test_case.turns[1].tools_called
    assert [call.name for call in tool_calls] == ["get_remaining"]
    assert tool_calls[0].input_parameters == {"day": "today"}
    assert tool_calls[0].output == {"remaining_kcal": 1344}
    assert test_case.turns[0].tools_called is None
    assert test_case.turns[3].tools_called is None


def test_map_session_to_conversational_test_case_with_multiple_tool_calls_in_turn():
    session = [
        _trace_with_tools(
            "Log 2 eggs and tell me what's left",
            "Logged. 1,188 kcal left.",
            tools=[
                ("log_food", {"food": "egg", "qty": 2}, {"kcal": 156}),
                ("get_remaining", {"day": "today"}, {"remaining_kcal": 1188}),
            ],
        ),
    ]

    test_case = map_session_to_deepeval_conversational_test_case(session)

    tool_calls = test_case.turns[1].tools_called
    assert [call.name for call in tool_calls] == ["log_food", "get_remaining"]
    assert [call.input_parameters for call in tool_calls] == [
        {"food": "egg", "qty": 2},
        {"day": "today"},
    ]
    assert [call.output for call in tool_calls] == [{"kcal": 156}, {"remaining_kcal": 1188}]


def test_map_session_to_conversational_test_case_with_string_tool_inputs():
    session = [
        _trace_with_tools(
            "What's the weather in SF?",
            "Sunny.",
            tools=[("weather", "weather in SF", "sunny")],
        ),
    ]

    test_case = map_session_to_deepeval_conversational_test_case(session)

    tool_calls = test_case.turns[1].tools_called
    assert [call.name for call in tool_calls] == ["weather"]
    assert tool_calls[0].input_parameters == {"input": "weather in SF"}
    assert tool_calls[0].output == "sunny"
