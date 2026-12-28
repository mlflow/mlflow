import pytest
from langchain_core.documents import Document
from ragas.dataset_schema import MultiTurnSample, SingleTurnSample
from ragas.messages import AIMessage, HumanMessage, ToolCall

import mlflow
from mlflow.entities.span import SpanType
from mlflow.genai.scorers.ragas.utils import (
    create_mlflow_error_message_from_ragas_param,
    extract_reference_tool_calls_from_expectations,
    map_scorer_inputs_to_ragas_sample,
    map_session_to_ragas_messages,
    map_trace_to_ragas_messages,
)


@pytest.fixture
def sample_trace():
    with mlflow.start_span(name="root", span_type=SpanType.CHAIN) as root:
        root.set_inputs({"messages": [{"role": "user", "content": "Hello"}]})
        with mlflow.start_span(name="retrieve", span_type=SpanType.RETRIEVER) as r:
            r.set_outputs([
                Document(page_content="Document 1"),
                Document(page_content="Document 2"),
            ])
        with mlflow.start_span(name="tool", span_type=SpanType.TOOL) as t:
            t.set_inputs({"x": 1})
            t.set_outputs({"y": 2})
        root.set_outputs("Response")
    return mlflow.get_trace(root.trace_id)


def test_map_scorer_inputs_to_ragas_sample_basic():
    sample = map_scorer_inputs_to_ragas_sample(
        inputs="What is MLflow?",
        outputs="MLflow is a platform",
    )

    assert sample.user_input == "What is MLflow?"
    assert sample.response == "MLflow is a platform"
    assert sample.reference is None
    assert sample.retrieved_contexts is None


def test_map_scorer_inputs_to_ragas_sample_with_expectations():
    expectations = {
        "expected_output": "MLflow is an open source platform",
    }

    sample = map_scorer_inputs_to_ragas_sample(
        inputs="What is MLflow?",
        outputs="MLflow is a platform",
        expectations=expectations,
    )

    assert sample.reference == "MLflow is an open source platform"


def test_map_scorer_inputs_to_ragas_sample_with_trace(sample_trace):
    sample = map_scorer_inputs_to_ragas_sample(
        inputs="What is MLflow?",
        outputs="MLflow is a platform",
        trace=sample_trace,
    )

    assert sample.retrieved_contexts is not None
    assert len(sample.retrieved_contexts) == 2
    assert "Document 1" in str(sample.retrieved_contexts)
    assert "Document 2" in str(sample.retrieved_contexts)


def test_map_scorer_inputs_retrieved_contexts_are_document_text_only():
    with mlflow.start_span(name="retrieve", span_type=SpanType.RETRIEVER) as r:
        r.set_outputs([
            Document(page_content="Paris is in France.", metadata={"doc_uri": "doc://paris"}),
        ])
    trace = mlflow.get_trace(r.trace_id)

    sample = map_scorer_inputs_to_ragas_sample(trace=trace)

    assert sample.retrieved_contexts == ["Paris is in France."]


def test_map_scorer_inputs_reference_contexts_come_from_expectations(sample_trace):
    expectations = {
        "expected_retrieved_context": [
            {"content": "Expected 1", "doc_uri": "doc://1"},
            "Expected 2",
        ],
        "expected_output": "An answer",
    }

    sample = map_scorer_inputs_to_ragas_sample(
        outputs="Response", expectations=expectations, trace=sample_trace
    )

    assert sample.reference_contexts == ["Expected 1", "Expected 2"]
    assert sample.retrieved_contexts == ["Document 1", "Document 2"]
    # The expected contexts must not leak into the free-text reference
    assert sample.reference == "An answer"


@pytest.mark.parametrize("expected_contexts", ["Expected", {"content": "Expected"}, ["Expected"]])
def test_map_scorer_inputs_reference_contexts_accepts_single_document(expected_contexts):
    sample = map_scorer_inputs_to_ragas_sample(
        expectations={"expected_retrieved_context": expected_contexts}
    )

    assert sample.reference_contexts == ["Expected"]


def test_map_scorer_inputs_reference_contexts_not_reused_from_trace(sample_trace):
    sample = map_scorer_inputs_to_ragas_sample(
        outputs="Response", expectations={"expected_output": "An answer"}, trace=sample_trace
    )

    assert sample.retrieved_contexts == ["Document 1", "Document 2"]
    assert sample.reference_contexts is None


def test_map_scorer_inputs_with_rubrics():
    rubrics_dict = {
        "0": "Poor response",
        "1": "Good response",
    }
    expectations = {
        "rubrics": rubrics_dict,
        "expected_output": "MLflow is a platform",
    }

    sample = map_scorer_inputs_to_ragas_sample(
        inputs="What is MLflow?",
        outputs="MLflow is a platform",
        expectations=expectations,
    )

    assert sample.rubrics == rubrics_dict
    assert sample.reference == "MLflow is a platform"
    assert sample.user_input == "What is MLflow?"
    assert sample.response == "MLflow is a platform"


def test_map_scorer_inputs_with_only_rubrics():
    rubrics_dict = {
        "0": "Incorrect answer",
        "1": "Correct answer",
    }
    expectations = {"rubrics": rubrics_dict}

    sample = map_scorer_inputs_to_ragas_sample(
        inputs="What is MLflow?",
        outputs="MLflow is a platform",
        expectations=expectations,
    )

    assert sample.rubrics == rubrics_dict
    assert sample.reference is None


@pytest.mark.parametrize(
    ("ragas_param", "expected_mlflow_param", "expected_guidance"),
    [
        ("user_input", "inputs", "judge(inputs='What is MLflow?'"),
        ("response", "outputs", "judge(inputs='...', outputs='MLflow is a platform'"),
        (
            "reference",
            "expectations['expected_output']",
            "expectations={'expected_output':",
        ),
        ("retrieved_contexts", "trace with retrieval spans", "retrieval spans"),
        (
            "reference_contexts",
            "expectations['expected_retrieved_context']",
            "expectations={'expected_retrieved_context':",
        ),
        (
            "reference_contexts",
            "expectations['expected_retrieved_context']",
            "entries with only a 'doc_uri' are ignored",
        ),
        ("rubrics", "expectations['rubrics']", "expectations={'rubrics':"),
        (
            "reference_tool_calls",
            "expectations['expected_tool_calls']",
            "expected_tool_calls",
        ),
    ],
)
def test_create_mlflow_error_message_from_ragas_param(
    ragas_param, expected_mlflow_param, expected_guidance
):
    metric_name = "TestMetric"
    error_message = create_mlflow_error_message_from_ragas_param(ragas_param, metric_name)

    assert metric_name in error_message
    assert expected_mlflow_param in error_message
    assert expected_guidance in error_message


@pytest.mark.parametrize(
    ("is_agentic_or_multiturn", "expected_type"),
    [
        (True, MultiTurnSample),
        (False, SingleTurnSample),
    ],
)
def test_map_scorer_inputs_sample_type_based_on_is_agentic_or_multiturn(
    is_agentic_or_multiturn, expected_type
):
    sample = map_scorer_inputs_to_ragas_sample(
        inputs="What is the weather?",
        outputs="It's sunny today.",
        is_agentic_or_multiturn=is_agentic_or_multiturn,
    )
    assert isinstance(sample, expected_type)


@pytest.mark.parametrize(
    ("expectations", "assertion_fn"),
    [
        (
            {
                "expected_tool_calls": [
                    {"name": "weather_check", "arguments": {"location": "Paris"}},
                ]
            },
            lambda s: (
                len(s.reference_tool_calls) == 1
                and s.reference_tool_calls[0].name == "weather_check"
                and s.reference_tool_calls[0].args == {"location": "Paris"}
            ),
        ),
        (
            {"expected_output": "Table booked at a Chinese restaurant for 8pm"},
            lambda s: s.reference == "Table booked at a Chinese restaurant for 8pm",
        ),
        (
            {"reference_topics": ["machine learning", "data science", "MLflow"]},
            lambda s: s.reference_topics == ["machine learning", "data science", "MLflow"],
        ),
    ],
)
def test_map_scorer_inputs_agentic_with_expectations(expectations, assertion_fn):
    sample = map_scorer_inputs_to_ragas_sample(
        is_agentic_or_multiturn=True,
        expectations=expectations,
    )

    assert isinstance(sample, MultiTurnSample)
    assert assertion_fn(sample)


@pytest.mark.parametrize(
    ("expectations", "expected_result"),
    [
        (None, []),
        ({}, []),
        ({"expected_output": "some output"}, []),
        ({"expected_tool_calls": []}, []),
        (
            {"expected_tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]},
            [ToolCall(name="get_weather", args={"city": "Paris"})],
        ),
        (
            {
                "expected_tool_calls": [
                    {"name": "search", "arguments": {"query": "MLflow"}},
                    {"name": "fetch", "arguments": {"url": "https://mlflow.org"}},
                ]
            },
            [
                ToolCall(name="search", args={"query": "MLflow"}),
                ToolCall(name="fetch", args={"url": "https://mlflow.org"}),
            ],
        ),
        ({"expected_tool_calls": [{"arguments": {"x": 1}}]}, []),
        ({"expected_tool_calls": [{"name": "tool1"}]}, [ToolCall(name="tool1", args={})]),
        (
            {"expected_tool_calls": [{"name": "tool1", "arguments": {}}]},
            [ToolCall(name="tool1", args={})],
        ),
    ],
)
def test_extract_reference_tool_calls_from_expectations(expectations, expected_result):
    result = extract_reference_tool_calls_from_expectations(expectations)

    assert len(result) == len(expected_result)
    for actual, expected in zip(result, expected_result):
        assert actual.name == expected.name
        assert actual.args == expected.args


def test_map_trace_to_ragas_messages_with_tool_call(sample_trace):
    messages = map_trace_to_ragas_messages(sample_trace)

    assert len(messages) == 2
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert len(messages[1].tool_calls) == 1
    assert messages[1].tool_calls[0].name == "tool"


@pytest.mark.parametrize(
    ("span_name", "attributes", "inputs"),
    [
        pytest.param("get_time", {}, {}, id="plain"),
        pytest.param("get_time", {}, {"tool_name": "get_time", "tool_args": {}}, id="crewai"),
        pytest.param("FunctionTool.acall", {"name": "get_time"}, {"kwargs": {}}, id="llama_index"),
    ],
)
def test_map_trace_to_ragas_messages_keeps_tool_call_without_arguments(
    span_name, attributes, inputs
):
    with mlflow.start_span(name="root") as root:
        root.set_inputs("What time is it?")
        with mlflow.start_span(
            name=span_name, span_type=SpanType.TOOL, attributes=attributes
        ) as tool:
            tool.set_inputs(inputs)
        root.set_outputs("Noon")

    messages = map_trace_to_ragas_messages(mlflow.get_trace(root.trace_id))

    assert messages[-1].tool_calls == [ToolCall(name="get_time", args={})]


def test_map_session_to_ragas_messages_multi_turn(sample_trace):
    messages = map_session_to_ragas_messages([sample_trace, sample_trace])

    assert len(messages) == 4  # 2 turns * 2 messages each
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert isinstance(messages[2], HumanMessage)
    assert isinstance(messages[3], AIMessage)
