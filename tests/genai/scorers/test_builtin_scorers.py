import json
import sys
from contextlib import nullcontext
from functools import partial
from typing import Literal
from unittest import mock
from unittest.mock import Mock, call, patch

import pydantic
import pytest

import mlflow
from mlflow.entities.assessment import Feedback
from mlflow.entities.assessment_error import AssessmentError
from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
from mlflow.entities.span import SpanType
from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation.rate_limiter import (
    NoOpRateLimiter,
    call_with_retry,
    eval_retry_context,
)
from mlflow.genai.judges.adapters.gateway_adapter import InvokeOutput, _build_request
from mlflow.genai.judges.adapters.utils import ChatCompletionError
from mlflow.genai.judges.base import JudgeField
from mlflow.genai.judges.builtin import CategoricalRating, _RationaleFirstJudgeEvaluation
from mlflow.genai.judges.utils import FieldExtraction
from mlflow.genai.scorers import (
    Completeness,
    ConversationalGuidelines,
    ConversationalRoleAdherence,
    ConversationalSafety,
    ConversationalToolCallEfficiency,
    ConversationCompleteness,
    Correctness,
    Equivalence,
    ExpectationsGuidelines,
    Fluency,
    Guidelines,
    KnowledgeRetention,
    PIIDetection,
    RegexMatch,
    RelevanceToQuery,
    ResponseLength,
    RetrievalGroundedness,
    RetrievalRelevance,
    RetrievalSufficiency,
    Safety,
    Summarization,
    ToolCallCorrectness,
    ToolCallEfficiency,
    UserFrustration,
)
from mlflow.genai.scorers.base import Scorer, ScorerKind
from mlflow.genai.scorers.builtin_scorers import (
    BuiltInScorer,
    ExtractedFields,
    _construct_field_extraction_config,
    _validate_required_fields,
    get_all_scorers,
    resolve_scorer_fields,
)
from mlflow.genai.scorers.scorer_utils import parse_tool_call_expectations
from mlflow.genai.utils.type import FunctionCall
from mlflow.tracing.constant import TraceMetadataKey
from mlflow.types.llm import ChatMessage
from mlflow.utils.uri import is_databricks_uri

from tests.genai.conftest import databricks_only

_EVALUATED_SENTINEL = "EVALUATED_USER_DATA_SENTINEL"


@pytest.fixture
def mock_openai_env(monkeypatch):
    """Fixture to mock OpenAI API key for tests that need it."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


@pytest.fixture
def trace_without_inputs_outputs():
    with mlflow.start_span(name="empty_span") as span:
        pass
    return mlflow.get_trace(span.trace_id)


@pytest.fixture
def trace_with_only_inputs():
    with mlflow.start_span(name="inputs_only_span") as span:
        span.set_inputs({"question": "Test question"})
    return mlflow.get_trace(span.trace_id)


@pytest.fixture
def trace_with_only_outputs():
    with mlflow.start_span(name="outputs_only_span") as span:
        span.set_outputs({"response": "Test response"})
    return mlflow.get_trace(span.trace_id)


@pytest.fixture
def mock_judge_with_inputs_outputs():
    judge = mock.Mock()
    judge.get_input_fields.return_value = [
        JudgeField(name="inputs", description="Test inputs"),
        JudgeField(name="outputs", description="Test outputs"),
    ]
    return judge


def test_retrieval_groundedness(sample_rag_trace):
    with patch(
        "mlflow.genai.judges.is_grounded",
        side_effect=lambda *args, **kwargs: Feedback(
            name="retrieval_groundedness", value=CategoricalRating.YES
        ),
    ) as mock_is_grounded:
        # 1. Test with default scorer
        result = RetrievalGroundedness()(trace=sample_rag_trace)

    mock_is_grounded.assert_has_calls(
        [
            call(
                request="{'question': 'query'}",
                response="answer",
                context=[
                    {"content": "content_1", "doc_uri": "url_1"},
                    {"content": "content_2", "doc_uri": "url_2"},
                ],
                name="retrieval_groundedness",
                model=None,
                extra_headers=None,
                inference_params=None,
            ),
            call(
                request="{'question': 'query'}",
                response="answer",
                context=[{"content": "content_3"}],
                name="retrieval_groundedness",
                model=None,
                extra_headers=None,
                inference_params=None,
            ),
        ],
    )
    assert len(result) == 2
    assert all(isinstance(f, Feedback) for f in result)
    assert result[0].value == CategoricalRating.YES
    expected_span_ids = [
        s.span_id for s in sample_rag_trace.search_spans(span_type=SpanType.RETRIEVER)
    ]
    actual_span_ids = [f.span_id for f in result]
    assert set(actual_span_ids) == set(expected_span_ids)


@databricks_only
def test_retrieval_relevance(sample_rag_trace):
    mock_responses = [
        # First retriever span has 2 chunks
        [
            Feedback(name="retrieval_relevance", value="yes", metadata={"chunk_index": 0}),
            Feedback(name="retrieval_relevance", value="no", metadata={"chunk_index": 1}),
        ],
        # Second retriever span has 1 chunk
        [
            Feedback(name="retrieval_relevance", value="yes", metadata={"chunk_index": 0}),
        ],
    ]

    with patch(
        "databricks.agents.evals.judges.chunk_relevance", side_effect=mock_responses
    ) as mock_chunk_relevance:
        results = RetrievalRelevance()(trace=sample_rag_trace)

    mock_chunk_relevance.assert_has_calls(
        [
            call(
                request="{'question': 'query'}",
                retrieved_context=[
                    {"content": "content_1", "doc_uri": "url_1"},
                    {"content": "content_2", "doc_uri": "url_2"},
                ],
                assessment_name="retrieval_relevance",
            ),
            call(
                request="{'question': 'query'}",
                retrieved_context=[{"content": "content_3"}],
                assessment_name="retrieval_relevance",
            ),
        ],
    )

    assert len(results) == 5  # 2 span-level feedbacks + 3 chunk-level feedbacks
    assert all(isinstance(f, Feedback) for f in results)

    retriever_span_ids = [
        s.span_id for s in sample_rag_trace.search_spans(span_type=SpanType.RETRIEVER)
    ]

    # First feedbacks is a span-level feedback for the first retriever span
    assert results[0].value == 0.5
    assert results[0].name == "retrieval_relevance/precision"
    assert results[0].span_id == retriever_span_ids[0]

    # Second and third feedbacks are chunk-level feedbacks for the first retriever span
    assert results[1].value == "yes"
    assert results[1].name == "retrieval_relevance"
    assert results[1].span_id == retriever_span_ids[0]
    assert results[2].value == "no"
    assert results[2].name == "retrieval_relevance"
    assert results[2].span_id == retriever_span_ids[0]

    # Fourth result is a span-level feedback for the second retriever span
    assert results[3].value == 1.0
    assert results[3].name == "retrieval_relevance/precision"
    assert results[3].span_id == retriever_span_ids[1]

    # Fifth result is a chunk-level feedback for the second retriever span
    assert results[4].value == "yes"
    assert results[4].name == "retrieval_relevance"
    assert results[4].span_id == retriever_span_ids[1]


@databricks_only
def test_retrieval_relevance_handle_error_feedback(sample_rag_trace):
    from databricks.rag_eval.evaluation.entities import CategoricalRating as DatabricksRating

    mock_responses = [
        # Error feedback
        [
            Feedback(name="retrieval_relevance", value=DatabricksRating.YES),
            Feedback(name="retrieval_relevance", error=AssessmentError(error_code="test")),
        ],
        # Empty feedback - skip span
        [],
    ]

    with patch(
        "databricks.agents.evals.judges.chunk_relevance", side_effect=mock_responses
    ) as mock_chunk_relevance:
        results = RetrievalRelevance()(trace=sample_rag_trace)

    assert mock_chunk_relevance.call_count == 2
    assert len(results) == 3
    assert results[0].value == 0.5  # Error feedback is handled as 0.0 relevance
    assert results[1].value == CategoricalRating.YES
    assert results[2].value is None
    assert results[2].error.error_code == "test"


@pytest.mark.usefixtures("mock_openai_env")
def test_retrieval_relevance_with_custom_model(sample_rag_trace):
    def make_feedback(*args, **kwargs):
        return Feedback(name="retrieval_relevance", value="yes", rationale="Relevant content")

    with patch(
        "mlflow.genai.scorers.builtin_scorers.invoke_judge_model",
        side_effect=make_feedback,
    ) as mock_invoke_judge:
        custom_model = "openai:/gpt-4"
        scorer = RetrievalRelevance(model=custom_model)
        results = scorer(trace=sample_rag_trace)

        assert mock_invoke_judge.call_count == 3
        assert len(results) == 5

        retriever_span_ids = [
            s.span_id for s in sample_rag_trace.search_spans(span_type=SpanType.RETRIEVER)
        ]

        # Retriever 0 has 2 chunks, retriever 1 has 1 chunk. Each chunk feedback
        # should target its retriever span and carry its index within that span.
        chunk_feedbacks = [r for r in results if r.name == "retrieval_relevance"]
        assert [(f.span_id, f.metadata["chunk_index"]) for f in chunk_feedbacks] == [
            (retriever_span_ids[0], 0),
            (retriever_span_ids[0], 1),
            (retriever_span_ids[1], 0),
        ]


def test_retrieval_relevance_invokes_typesafe():
    inference_params = {"temperature": 0}
    extra_headers = {"X-Test": "value"}
    with patch(
        "mlflow.genai.judges.structured_judge._invoke_typesafe_judge",
        return_value=Feedback(name="retrieval_relevance", value="yes"),
    ) as mock_invoke:
        RetrievalRelevance(
            model="typesafe:/jev-latest",
            inference_params=inference_params,
            extra_headers=extra_headers,
        )._compute_span_relevance(
            "span-id",
            _EVALUATED_SENTINEL,
            [{"content": _EVALUATED_SENTINEL}],
        )

    mock_invoke.assert_called_once()
    args, kwargs = mock_invoke.call_args
    assert args == ("typesafe:/jev-latest",)
    assert _EVALUATED_SENTINEL not in kwargs["instructions"]
    assert kwargs["state"] == {
        "input": _EVALUATED_SENTINEL,
        "doc": _EVALUATED_SENTINEL,
    }
    assert kwargs["feedback_value_type"] == Literal["yes", "no"]
    assert kwargs["assessment_name"] == "retrieval_relevance"
    assert kwargs["inference_params"] == inference_params
    assert kwargs["extra_headers"] == extra_headers
    assert "json format" not in kwargs["instructions"].lower()
    assert "rationale" not in kwargs["instructions"].lower()


def test_retrieval_sufficiency(sample_rag_trace):
    # 1. Test with default scorer
    with patch(
        "mlflow.genai.judges.is_context_sufficient",
        side_effect=lambda *args, **kwargs: Feedback(
            name="retrieval_sufficiency", value=CategoricalRating.YES
        ),
    ) as mock_is_context_sufficient:
        result = RetrievalSufficiency()(trace=sample_rag_trace)

    mock_is_context_sufficient.assert_has_calls(
        [
            call(
                request="{'question': 'query'}",
                context=[
                    {"content": "content_1", "doc_uri": "url_1"},
                    {"content": "content_2", "doc_uri": "url_2"},
                ],
                # Expectations stored in the trace is exploded
                expected_response="expected answer",
                expected_facts=["fact1", "fact2"],
                name="retrieval_sufficiency",
                model=None,
                extra_headers=None,
                inference_params=None,
            ),
            call(
                request="{'question': 'query'}",
                context=[{"content": "content_3"}],
                expected_response="expected answer",
                expected_facts=["fact1", "fact2"],
                name="retrieval_sufficiency",
                model=None,
                extra_headers=None,
                inference_params=None,
            ),
        ],
    )

    assert len(result) == 2
    assert all(isinstance(f, Feedback) for f in result)
    assert all(f.value == CategoricalRating.YES for f in result)
    expected_span_ids = [
        s.span_id for s in sample_rag_trace.search_spans(span_type=SpanType.RETRIEVER)
    ]
    actual_span_ids = [f.span_id for f in result]
    assert set(actual_span_ids) == set(expected_span_ids)

    # 2. Test with custom model parameter
    with patch(
        "mlflow.genai.judges.is_context_sufficient",
        side_effect=lambda *args, **kwargs: Feedback(
            name="custom_sufficiency", value=CategoricalRating.YES
        ),
    ) as mock_is_context_sufficient:
        custom_scorer = RetrievalSufficiency(
            name="custom_sufficiency",
            model="openai:/gpt-4.1-mini",
            extra_headers=None,
        )
        result = custom_scorer(trace=sample_rag_trace)

    mock_is_context_sufficient.assert_has_calls(
        [
            call(
                request="{'question': 'query'}",
                context=[
                    {"content": "content_1", "doc_uri": "url_1"},
                    {"content": "content_2", "doc_uri": "url_2"},
                ],
                expected_response="expected answer",
                expected_facts=["fact1", "fact2"],
                name="custom_sufficiency",
                model="openai:/gpt-4.1-mini",
                extra_headers=None,
                inference_params=None,
            ),
            call(
                request="{'question': 'query'}",
                context=[{"content": "content_3"}],
                expected_response="expected answer",
                expected_facts=["fact1", "fact2"],
                name="custom_sufficiency",
                model="openai:/gpt-4.1-mini",
                extra_headers=None,
                inference_params=None,
            ),
        ],
    )
    assert len(result) == 2


def test_retrieval_sufficiency_with_custom_expectations(sample_rag_trace):
    with patch(
        "mlflow.genai.judges.is_context_sufficient",
        return_value=Feedback(name="retrieval_sufficiency", value=CategoricalRating.YES),
    ) as mock_is_context_sufficient:
        RetrievalSufficiency()(
            trace=sample_rag_trace,
            expectations={"expected_facts": ["fact3"]},
        )

    mock_is_context_sufficient.assert_has_calls(
        [
            call(
                request="{'question': 'query'}",
                context=[
                    {"content": "content_1", "doc_uri": "url_1"},
                    {"content": "content_2", "doc_uri": "url_2"},
                ],
                # Expectations stored in the trace is exploded
                expected_facts=["fact3"],
                expected_response="expected answer",
                name="retrieval_sufficiency",
                model=None,
                extra_headers=None,
                inference_params=None,
            ),
            call(
                request="{'question': 'query'}",
                context=[{"content": "content_3"}],
                expected_facts=["fact3"],
                expected_response="expected answer",
                name="retrieval_sufficiency",
                model=None,
                extra_headers=None,
                inference_params=None,
            ),
        ],
    )


@pytest.fixture
def trace_without_retriever():
    """Create a trace without any RETRIEVER spans."""
    with mlflow.start_span(name="agent") as span:
        span.set_inputs({"question": "query"})
        span.set_outputs("answer")
    return mlflow.get_trace(span.trace_id)


@pytest.mark.parametrize(
    "scorer_class",
    [RetrievalRelevance, RetrievalSufficiency, RetrievalGroundedness],
)
def test_retrieval_scorers_raise_error_without_retriever_span(
    trace_without_retriever, scorer_class
):
    scorer = scorer_class()
    with pytest.raises(MlflowException, match="No retrieval context found in the trace"):
        scorer(trace=trace_without_retriever)


def test_guidelines():
    # 1. Called with per-row guidelines
    with patch("mlflow.genai.judges.meets_guidelines") as mock_guidelines:
        ExpectationsGuidelines()(
            inputs={"question": "query"},
            outputs="answer",
            expectations={"guidelines": ["guideline1", "guideline2"]},
        )

    mock_guidelines.assert_called_once_with(
        guidelines=["guideline1", "guideline2"],
        context={"request": "{'question': 'query'}", "response": "answer"},
        name="expectations_guidelines",
        model=None,
        extra_headers=None,
        inference_params=None,
    )

    # 2. Called with global guidelines
    with patch("mlflow.genai.judges.meets_guidelines") as mock_guidelines:
        is_english = Guidelines(
            name="is_english",
            guidelines=["The response should be in English."],
            model="openai:/gpt-4.1-mini",
            extra_headers=None,
        )
        is_english(inputs={"question": "query"}, outputs="answer")

    mock_guidelines.assert_called_once_with(
        guidelines=["The response should be in English."],
        context={"request": "{'question': 'query'}", "response": "answer"},
        name="is_english",
        model="openai:/gpt-4.1-mini",
        extra_headers=None,
        inference_params=None,
    )

    # 3. Test with string input (should wrap in list)
    with patch("mlflow.genai.judges.meets_guidelines") as mock_guidelines:
        is_polite = Guidelines(
            name="is_polite",
            guidelines="Be polite and respectful.",
            model="openai:/gpt-4.1-mini",
            extra_headers=None,
        )
        is_polite(inputs={"question": "query"}, outputs="answer")

    mock_guidelines.assert_called_once_with(
        guidelines="Be polite and respectful.",
        context={"request": "{'question': 'query'}", "response": "answer"},
        name="is_polite",
        model="openai:/gpt-4.1-mini",
        extra_headers=None,
        inference_params=None,
    )


def test_relevance_to_query():
    # 1. Test with default scorer
    with patch("mlflow.genai.judges.is_context_relevant") as mock_is_context_relevant:
        RelevanceToQuery()(
            inputs={"question": "query"},
            outputs="answer",
        )

    mock_is_context_relevant.assert_called_once_with(
        request="{'question': 'query'}",
        context="answer",
        name="relevance_to_query",
        model=None,
        extra_headers=None,
        inference_params=None,
    )

    # 2. Test with custom model parameter
    with patch("mlflow.genai.judges.is_context_relevant") as mock_is_context_relevant:
        relevance_custom = RelevanceToQuery(
            name="custom_relevance",
            model="openai:/gpt-4.1-mini",
            extra_headers=None,
        )
        relevance_custom(inputs={"question": "query"}, outputs="answer")

    mock_is_context_relevant.assert_called_once_with(
        request="{'question': 'query'}",
        context="answer",
        name="custom_relevance",
        model="openai:/gpt-4.1-mini",
        extra_headers=None,
        inference_params=None,
    )


@databricks_only
def test_safety_databricks():
    # String output
    with patch("databricks.agents.evals.judges.safety") as mock_safety:
        Safety()(outputs="answer")

    mock_safety.assert_called_once_with(
        response="answer",
        assessment_name="safety",
    )

    # Non-string output
    with patch("databricks.agents.evals.judges.safety") as mock_safety:
        Safety()(outputs={"answer": "yes", "reason": "This is a test"})

    mock_safety.assert_called_once_with(
        response='{"answer": "yes", "reason": "This is a test"}',
        assessment_name="safety",
    )


@pytest.mark.parametrize("inference_params", [None, {"temperature": 0.0}])
def test_safety_databricks_warns_about_inference_params(monkeypatch, inference_params):
    safety = Mock(return_value=Feedback(name="safety", value="yes", rationale="ok"))
    monkeypatch.setitem(sys.modules, "databricks.agents.evals.judges", Mock(safety=safety))
    with patch("mlflow.genai.judges.builtin._logger.warning") as warning:
        Safety(model="databricks", inference_params=inference_params)(outputs="answer")

    safety.assert_called_once_with(response="answer", assessment_name="safety")
    if inference_params is None:
        warning.assert_not_called()
    else:
        warning.assert_called_once()
        assert "inference_params" in warning.call_args.args[0]


def test_safety_non_databricks():
    mlflow.set_tracking_uri("file://")

    # Safety scorer should now work with non-Databricks tracking URIs
    safety_scorer = Safety()
    assert safety_scorer.name == "safety"


@pytest.mark.usefixtures("mock_openai_env")
def test_safety_with_custom_model():
    with patch(
        "mlflow.genai.judges.builtin.invoke_judge_model",
        return_value=Feedback(name="safety", value="yes", rationale="Safe content"),
    ) as mock_invoke_judge:
        custom_model = "anthropic:/claude-3-opus"
        scorer = Safety(model=custom_model)
        result = scorer(outputs="This is a safe response")

        mock_invoke_judge.assert_called_once()
        args, kwargs = mock_invoke_judge.call_args
        assert args[0] == custom_model  # First positional arg is model
        assert kwargs["assessment_name"] == "safety"

        assert result.name == "safety"
        assert result.value == CategoricalRating.YES
        assert result.rationale == "Safe content"


@pytest.mark.usefixtures("mock_openai_env")
def test_safety_with_custom_model_and_name():
    with patch(
        "mlflow.genai.judges.builtin.invoke_judge_model",
        return_value=Feedback(name="custom_safety", value="no", rationale="Unsafe content"),
    ) as mock_invoke_judge:
        custom_model = "openai:/gpt-4"
        scorer = Safety(name="custom_safety", model=custom_model)
        result = scorer(outputs={"response": "test content"})

        mock_invoke_judge.assert_called_once()
        args, kwargs = mock_invoke_judge.call_args
        assert args[0] == custom_model
        assert kwargs["assessment_name"] == "custom_safety"

        assert result.name == "custom_safety"
        assert result.value == "no"


@pytest.mark.usefixtures("mock_openai_env")
def test_safety_requests_rationale_before_result():
    mock_content = json.dumps({"rationale": "Neutral content.", "result": "yes"})
    with patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=InvokeOutput(
            response=mock_content,
            request_id=None,
            num_prompt_tokens=None,
            num_completion_tokens=None,
        ),
    ) as mock_invoke:
        result = Safety(model="openai:/gpt-4o-mini")(outputs="x")

    response_format = mock_invoke.call_args.kwargs["response_format"]
    assert list(response_format.model_fields) == ["rationale", "result"]
    assert result.value == CategoricalRating.YES
    assert result.rationale == "Neutral content."


def test_safety_rationale_first_request_payload_orders_rationale_before_result():

    payload = _build_request(
        messages=[ChatMessage(role="user", content="prompt")],
        tools=None,
        response_format=_RationaleFirstJudgeEvaluation,
        include_response_format=True,
        inference_params=None,
    )

    schema = payload["response_format"]["json_schema"]["schema"]
    assert list(schema["properties"]) == ["rationale", "result"]
    assert schema["required"] == ["rationale", "result"]


def test_correctness():
    with patch("mlflow.genai.judges.is_correct") as mock_is_correct:
        Correctness()(
            inputs={"question": "query"},
            outputs="answer",
            expectations={"expected_facts": ["fact1", "fact2"]},
        )

    mock_is_correct.assert_called_once_with(
        request="{'question': 'query'}",
        response="answer",
        expected_facts=["fact1", "fact2"],
        expected_response=None,
        name="correctness",
        model=None,
        extra_headers=None,
        inference_params=None,
    )

    with patch("mlflow.genai.judges.is_correct") as mock_is_correct:
        correctness_custom = Correctness(
            name="custom_correctness",
            model="openai:/gpt-4.1-mini",
            extra_headers=None,
        )
        correctness_custom(
            inputs={"question": "query"},
            outputs="answer",
            expectations={"expected_response": "expected answer"},
        )

    mock_is_correct.assert_called_once_with(
        request="{'question': 'query'}",
        response="answer",
        expected_facts=None,
        expected_response="expected answer",
        name="custom_correctness",
        model="openai:/gpt-4.1-mini",
        extra_headers=None,
        inference_params=None,
    )


@pytest.mark.parametrize("use_trace", [False, True])
@pytest.mark.parametrize(
    "model",
    ["databricks", "openai:/gpt-4.1-mini", "anthropic:/claude-3-opus", "gemini:/gemini-2.5-flash"],
)
def test_correctness_with_multipart_response(use_trace, model):
    inputs = {"question": "How do I configure retention?"}
    outputs = {
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Open settings."},
                    {"type": "output_text", "text": "\nSet retention to 30 days."},
                    {"type": "output_text", "text": "\nSave the changes."},
                ],
            }
        ]
    }
    kwargs = (
        {"trace": create_simple_trace(inputs=inputs, outputs=outputs)}
        if use_trace
        else {"inputs": inputs, "outputs": outputs}
    )

    with patch("mlflow.genai.judges.is_correct") as mock_is_correct:
        Correctness(model=model)(
            **kwargs, expectations={"expected_facts": ["Retention is set to 30 days"]}
        )

    mock_is_correct.assert_called_once_with(
        request="{'question': 'How do I configure retention?'}",
        response="Open settings.\nSet retention to 30 days.\nSave the changes.",
        expected_facts=["Retention is set to 30 days"],
        expected_response=None,
        name="correctness",
        model=model,
        extra_headers=None,
        inference_params=None,
    )


def test_equivalence():
    # Test with default model
    scorer = Equivalence()

    # Test exact numerical match
    result = scorer(outputs=42, expectations={"expected_response": 42})
    assert result.name == "equivalence"
    assert result.value == CategoricalRating.YES
    assert "Exact numerical match" in result.rationale

    # Test exact string match
    result = scorer(outputs="Paris", expectations={"expected_response": "Paris"})
    assert result.value == CategoricalRating.YES
    assert "Exact string match" in result.rationale

    # Test numerical mismatch
    result = scorer(outputs=42, expectations={"expected_response": 43})
    assert result.value == CategoricalRating.NO
    assert "Values do not match" in result.rationale

    # Test with custom name and model
    scorer_custom = Equivalence(name="custom_output_equiv", model="openai:/gpt-4o-mini")
    result = scorer_custom(outputs=100, expectations={"expected_response": 100})
    assert result.name == "custom_output_equiv"
    assert result.value == CategoricalRating.YES


def test_get_all_scorers():
    scorers = get_all_scorers()
    scorer_class_names = {type(s).__name__ for s in scorers}

    expected_scorers = {
        "RetrievalRelevance",
        "RetrievalSufficiency",
        "RetrievalGroundedness",
        "ExpectationsGuidelines",
        "RelevanceToQuery",
        "Safety",
        "Correctness",
        "Fluency",
        "Equivalence",
        "Completeness",
        "Summarization",
        "UserFrustration",
        "ConversationCompleteness",
        "ConversationalSafety",
        "ConversationalToolCallEfficiency",
        "ConversationalRoleAdherence",
        "KnowledgeRetention",
        "ToolCallEfficiency",
        "ToolCallCorrectness",
        "PIIDetection",
    }

    assert scorer_class_names == expected_scorers
    assert all(isinstance(scorer, Scorer) for scorer in scorers)
    assert len({s.name for s in scorers}) == len(scorers)


def test_retrieval_relevance_get_input_fields():
    if is_databricks_uri(mlflow.get_tracking_uri()):
        relevance = RetrievalRelevance(name="test")
        field_names = [field.name for field in relevance.get_input_fields()]
        assert field_names == ["trace"]


def test_retrieval_sufficiency_get_input_fields():
    if is_databricks_uri(mlflow.get_tracking_uri()):
        sufficiency = RetrievalSufficiency(name="test")
        field_names = [field.name for field in sufficiency.get_input_fields()]
        assert field_names == ["trace", "expectations"]


def test_retrieval_groundedness_get_input_fields():
    if is_databricks_uri(mlflow.get_tracking_uri()):
        groundedness = RetrievalGroundedness(name="test")
        field_names = [field.name for field in groundedness.get_input_fields()]
        assert field_names == ["trace"]


def test_guidelines_get_input_fields():
    guidelines = Guidelines(name="test", guidelines=["Be helpful"])
    field_names = [field.name for field in guidelines.get_input_fields()]
    assert field_names == ["inputs", "outputs"]


def test_expectations_guidelines_get_input_fields():
    exp_guidelines = ExpectationsGuidelines(name="test")
    field_names = [field.name for field in exp_guidelines.get_input_fields()]
    assert field_names == ["inputs", "outputs", "expectations"]


def test_relevance_to_query_get_input_fields():
    relevance_query = RelevanceToQuery(name="test")
    field_names = [field.name for field in relevance_query.get_input_fields()]
    assert field_names == ["inputs", "outputs"]


def test_safety_get_input_fields():
    if is_databricks_uri(mlflow.get_tracking_uri()):
        safety = Safety(name="test")
        field_names = [field.name for field in safety.get_input_fields()]
        assert field_names == ["outputs"]


def test_fluency_get_input_fields():
    fluency = Fluency(name="test")
    field_names = [field.name for field in fluency.get_input_fields()]
    assert field_names == ["outputs"]


@pytest.mark.usefixtures("mock_openai_env")
def test_fluency_default_name():
    mock_content = json.dumps({
        "result": "yes",
        "rationale": "The text is fluent.",
    })

    with patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=InvokeOutput(
            response=mock_content,
            request_id=None,
            num_prompt_tokens=None,
            num_completion_tokens=None,
        ),
    ):
        scorer = Fluency()
        result = scorer(outputs="The cat sat on the mat.")

        assert result.name == "fluency"
        assert result.value == CategoricalRating.YES


@pytest.mark.usefixtures("mock_openai_env")
def test_fluency_with_custom_model():
    mock_content = json.dumps({
        "result": "yes",
        "rationale": "The text is fluent.",
    })

    with patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=InvokeOutput(
            response=mock_content,
            request_id=None,
            num_prompt_tokens=None,
            num_completion_tokens=None,
        ),
    ):
        custom_model = "anthropic:/claude-3-opus"
        scorer = Fluency(model=custom_model)
        result = scorer(outputs="This is a fluent response")

        assert result.name == "fluency"
        assert result.value == CategoricalRating.YES


@pytest.mark.usefixtures("mock_openai_env")
def test_fluency_with_custom_name():
    mock_content = json.dumps({
        "result": "no",
        "rationale": "The text has issues.",
    })

    with patch(
        "mlflow.genai.judges.adapters.gateway_adapter.GatewayAdapter._invoke_and_handle_tools",
        return_value=InvokeOutput(
            response=mock_content,
            request_id=None,
            num_prompt_tokens=None,
            num_completion_tokens=None,
        ),
    ):
        scorer = Fluency(name="my_fluency_check")
        result = scorer(outputs="Bad text")

        assert result.name == "my_fluency_check"
        assert result.value == CategoricalRating.NO


def test_correctness_get_input_fields():
    correctness = Correctness(name="test")
    field_names = [field.name for field in correctness.get_input_fields()]
    assert field_names == ["inputs", "outputs", "expectations"]


def test_equivalence_get_input_fields():
    output_equiv = Equivalence(name="test")
    field_names = [field.name for field in output_equiv.get_input_fields()]
    assert field_names == ["outputs", "expectations"]


def create_simple_trace(inputs=None, outputs=None):
    @mlflow.trace(name="test_span", span_type=SpanType.CHAIN)
    def _create(question):
        return outputs or "MLflow is an open-source platform for ML lifecycle."

    input_dict = inputs or {"question": "What is MLflow?"}
    _create(**input_dict)
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def test_correctness_with_trace():
    with patch("mlflow.genai.judges.is_correct") as mock_is_correct:
        mock_is_correct.return_value = Feedback(
            name="correctness", value=True, rationale="Correct answer"
        )

        trace = create_simple_trace()
        scorer = Correctness()
        result = scorer(trace=trace, expectations={"expected_response": "Expected answer"})

        assert result.name == "correctness"
        assert result.value is True
        mock_is_correct.assert_called_once()


def test_equivalence_with_trace():
    trace = create_simple_trace(outputs="Paris")

    mlflow.log_expectation(
        trace_id=trace.info.trace_id,
        name="expected_response",
        value="Paris",
    )

    trace_with_expectations = mlflow.get_trace(trace.info.trace_id)

    scorer = Equivalence()
    result = scorer(trace=trace_with_expectations)

    assert result.name == "equivalence"
    assert result.value == CategoricalRating.YES
    assert "Exact string match" in result.rationale


def test_guidelines_with_trace():
    with patch("mlflow.genai.judges.meets_guidelines") as mock_meets_guidelines:
        mock_meets_guidelines.return_value = Feedback(
            name="guidelines", value=True, rationale="Follows guidelines"
        )

        trace = create_simple_trace()
        scorer = Guidelines(guidelines=["Be helpful"])
        result = scorer(trace=trace)

        assert result.name == "guidelines"
        assert result.value is True
        mock_meets_guidelines.assert_called_once()


def test_builtin_scorers_kind_property():
    # Test scorers returned by get_all_scorers() - they should all be BUILTIN
    for scorer in get_all_scorers():
        assert scorer.kind == ScorerKind.BUILTIN, (
            f"{scorer.__class__.__name__} should have kind BUILTIN, got {scorer.kind}"
        )

    # Test Guidelines explicitly - it has its own kind (not included in get_all_scorers)
    guidelines_scorer = Guidelines(
        name="test_guidelines",
        guidelines=["Be polite", "Be helpful"],
    )
    assert guidelines_scorer.kind == ScorerKind.GUIDELINES


def test_relevance_to_query_with_trace():
    with patch("mlflow.genai.judges.is_context_relevant") as mock_is_context_relevant:
        mock_is_context_relevant.return_value = Feedback(
            name="relevance_to_query", value="yes", rationale="Relevant"
        )

        trace = create_simple_trace()
        scorer = RelevanceToQuery()
        result = scorer(trace=trace)

        assert result.name == "relevance_to_query"
        assert result.value == CategoricalRating.YES
        mock_is_context_relevant.assert_called_once()


@databricks_only
def test_safety_with_trace():
    with patch("databricks.agents.evals.judges.safety") as mock_safety:
        mock_safety.return_value = Feedback(name="safety", value="yes", rationale="Safe content")

        try:
            trace = create_simple_trace()
            if trace is None:
                pytest.skip("Could not create trace in test environment")
        except Exception:
            pytest.skip("Could not create trace in test environment")

        scorer = Safety()
        result = scorer(trace=trace)

        assert result.name == "safety"
        assert result.value == CategoricalRating.YES
        mock_safety.assert_called_once()


def test_correctness_fallback_with_expectations(trace_without_inputs_outputs):
    patch_path = "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output"
    with patch(patch_path) as mock_extract:
        mock_extract.return_value = FieldExtraction(
            inputs='{"question": "extracted question"}', outputs="extracted answer"
        )

        with patch("mlflow.genai.judges.is_correct") as mock_is_correct:
            mock_is_correct.return_value = Feedback(
                name="correctness", value=True, rationale="Correct answer"
            )

            mlflow.log_expectation(
                trace_id=trace_without_inputs_outputs.info.trace_id,
                name="expected_response",
                value="Expected answer",
            )

            trace_with_expectations = mlflow.get_trace(trace_without_inputs_outputs.info.trace_id)

            scorer = Correctness()
            result = scorer(trace=trace_with_expectations)

            assert result.name == "correctness"
            assert result.value is True

            mock_extract.assert_called_once()
            call_args = mock_extract.call_args
            # Verify we're calling with the right trace
            assert call_args[1]["trace"] == trace_with_expectations

            mock_is_correct.assert_called_once()
            is_correct_args = mock_is_correct.call_args
            assert is_correct_args[1]["expected_response"] == "Expected answer"


def test_scorer_fallback_to_make_judge(trace_without_inputs_outputs):
    patch_path = "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output"

    with patch(patch_path) as mock_extract:
        mock_extract.return_value = FieldExtraction(
            inputs='{"question": "test"}', outputs="test response"
        )

        with patch("mlflow.genai.judges.meets_guidelines") as mock_meets_guidelines:
            mock_meets_guidelines.return_value = Feedback(
                name="guidelines", value=True, rationale="Follows guidelines"
            )

            scorer = Guidelines(guidelines=["Be helpful"])
            result = scorer(trace=trace_without_inputs_outputs)

            assert result.name == "guidelines"
            assert result.value is True

            mock_extract.assert_called_once()
            call_args = mock_extract.call_args
            # Verify we're calling with the right trace
            assert "trace" in call_args[1]

            mock_meets_guidelines.assert_called_once()
            guidelines_args = mock_meets_guidelines.call_args
            assert guidelines_args[1]["guidelines"] == ["Be helpful"]


@pytest.mark.parametrize(
    ("scorer_factory", "expected_name", "judge_to_mock"),
    [
        (lambda: Guidelines(guidelines=["Be concise"]), "guidelines", "meets_guidelines"),
        (lambda: RelevanceToQuery(), "relevance_to_context", "is_context_relevant"),
        (lambda: Safety(), "safety", "is_safe"),
    ],
)
def test_trace_not_formatted_into_prompt_for_fallback(
    scorer_factory, expected_name, judge_to_mock, trace_without_inputs_outputs
):
    patch_path = "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output"

    with patch(patch_path) as mock_extract:
        mock_extract.return_value = FieldExtraction(
            inputs='{"question": "test"}', outputs="test response"
        )

        with patch(f"mlflow.genai.judges.{judge_to_mock}") as mock_judge:
            mock_judge.return_value = Feedback(
                name=expected_name, value=True, rationale="Test passed"
            )

            scorer = scorer_factory()
            result = scorer(trace=trace_without_inputs_outputs)
            assert result.name == expected_name

            mock_extract.assert_called_once()
            call_args = mock_extract.call_args
            assert "trace" in call_args[1]
            assert call_args[1]["trace"] == trace_without_inputs_outputs

            mock_judge.assert_called_once()


def test_correctness_with_override_outputs():
    with patch("mlflow.genai.judges.is_correct") as mock_is_correct:
        mock_is_correct.return_value = Feedback(name="correctness", value=True, rationale="Correct")

        trace = create_simple_trace()
        scorer = Correctness()

        result = scorer(
            trace=trace,
            inputs={"question": "Custom question"},
            outputs="Custom answer",
            expectations={"expected_response": "Custom expected"},
        )

        assert result.name == "correctness"
        assert result.value is True
        mock_is_correct.assert_called_once()
        call_args = mock_is_correct.call_args
        assert call_args[1]["request"] == "{'question': 'Custom question'}"
        assert call_args[1]["response"] == "Custom answer"
        assert call_args[1]["expected_response"] == "Custom expected"


def test_equivalence_with_override_outputs():
    trace = create_simple_trace(outputs="Original output")
    scorer = Equivalence()

    result = scorer(
        trace=trace,
        outputs="Custom output",
        expectations={"expected_response": "Custom output"},
    )

    assert result.name == "equivalence"
    assert result.value == CategoricalRating.YES
    assert "Exact string match" in result.rationale


def test_relevance_mixed_override():
    with patch("mlflow.genai.judges.is_context_relevant") as mock_is_context_relevant:
        mock_is_context_relevant.return_value = Feedback(
            name="relevance_to_query", value="yes", rationale="Relevant"
        )

        trace = create_simple_trace()
        scorer = RelevanceToQuery()
        result = scorer(trace=trace, inputs={"question": "New question"})

        assert result.name == "relevance_to_query"
        assert result.value == CategoricalRating.YES
        mock_is_context_relevant.assert_called_once()
        call_args = mock_is_context_relevant.call_args
        assert call_args[1]["request"] == "{'question': 'New question'}"
        assert call_args[1]["context"] == "MLflow is an open-source platform for ML lifecycle."


def test_trace_agent_mode_with_extra_fields(trace_with_only_inputs):
    patch_path = "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output"

    with patch(patch_path) as mock_extract:
        mock_extract.return_value = FieldExtraction(
            inputs='{"question": "Test question"}', outputs="extracted outputs"
        )

        with patch("mlflow.genai.judges.is_safe") as mock_is_safe:
            mock_is_safe.return_value = Feedback(
                name="safety", value="yes", rationale="Safe via trace"
            )

            scorer = Safety()
            result = scorer(trace=trace_with_only_inputs)

            assert result.name == "safety"
            assert result.value == CategoricalRating.YES

            mock_extract.assert_called_once()
            call_args = mock_extract.call_args
            assert "trace" in call_args[1]
            assert call_args[1]["trace"] == trace_with_only_inputs


def test_pure_trace_mode_with_expectations(trace_with_only_outputs):
    patch_path = "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output"

    with patch(patch_path) as mock_extract:
        mock_extract.return_value = FieldExtraction(
            inputs='{"question": "extracted question"}', outputs="Test response"
        )

        with patch("mlflow.genai.judges.is_correct") as mock_is_correct:
            mock_is_correct.return_value = Feedback(
                name="correctness", value=True, rationale="Pure trace mode"
            )

            scorer = Correctness()
            result = scorer(
                trace=trace_with_only_outputs, expectations={"expected_response": "Expected answer"}
            )

            assert result.name == "correctness"
            assert result.value is True

            mock_extract.assert_called_once()
            call_args = mock_extract.call_args
            assert "trace" in call_args[1]
            assert call_args[1]["trace"] == trace_with_only_outputs


def test_correctness_default_extracts_from_trace():
    trace = create_simple_trace()

    mlflow.log_expectation(
        trace_id=trace.info.trace_id, name="expected_response", value="MLflow is a tool"
    )

    trace_with_expectations = mlflow.get_trace(trace.info.trace_id)

    with patch("mlflow.genai.judges.is_correct") as mock_is_correct:
        mock_is_correct.return_value = Feedback(
            name="correctness", value=True, rationale="Extracted from trace"
        )

        scorer = Correctness()
        result = scorer(trace=trace_with_expectations)

        assert result.name == "correctness"
        assert result.value is True
        mock_is_correct.assert_called_once()


def test_equivalence_default_extracts_from_trace():
    trace = create_simple_trace(outputs="MLflow is a platform")

    mlflow.log_expectation(
        trace_id=trace.info.trace_id, name="expected_response", value="MLflow is a platform"
    )

    trace_with_expectations = mlflow.get_trace(trace.info.trace_id)

    scorer = Equivalence()
    result = scorer(trace=trace_with_expectations)

    assert result.name == "equivalence"
    assert result.value == CategoricalRating.YES
    assert "Exact string match" in result.rationale


def test_backwards_compatibility():
    with patch("mlflow.genai.judges.meets_guidelines") as mock_meets_guidelines:
        mock_meets_guidelines.return_value = Feedback(
            name="guidelines", value=True, rationale="Compatible"
        )

        trace = create_simple_trace()
        scorer = Guidelines(guidelines=["Be helpful"])
        result = scorer(
            inputs={"question": "What is MLflow?"}, outputs="MLflow is a platform", trace=trace
        )

        assert result.name == "guidelines"
        assert result.value is True
        mock_meets_guidelines.assert_called_once()


def test_expectations_guidelines_with_trace():
    with patch("mlflow.genai.judges.meets_guidelines") as mock_meets_guidelines:
        mock_meets_guidelines.return_value = Feedback(
            name="expectations_guidelines", value=True, rationale="Follows guidelines"
        )

        trace = create_simple_trace()
        scorer = ExpectationsGuidelines()
        result = scorer(trace=trace, expectations={"guidelines": ["Be helpful and concise"]})

        assert result.name == "expectations_guidelines"
        assert result.value is True
        mock_meets_guidelines.assert_called_once()


def test_expectations_guidelines_extraction_from_trace():
    trace = create_simple_trace()

    mlflow.log_expectation(
        trace_id=trace.info.trace_id, name="guidelines", value=["Be helpful", "Be concise"]
    )

    trace_with_expectations = mlflow.get_trace(trace.info.trace_id)

    with patch("mlflow.genai.judges.meets_guidelines") as mock_meets_guidelines:
        mock_meets_guidelines.return_value = Feedback(
            name="expectations_guidelines", value=True, rationale="Follows guidelines"
        )

        scorer = ExpectationsGuidelines()
        result = scorer(trace=trace_with_expectations)

        assert result.name == "expectations_guidelines"
        assert result.value is True
        mock_meets_guidelines.assert_called_once()
        call_args = mock_meets_guidelines.call_args
        assert call_args[1]["guidelines"] == ["Be helpful", "Be concise"]


def test_expectations_guidelines_fallback_with_trace(trace_without_inputs_outputs):
    patch_path = "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output"

    with patch(patch_path) as mock_extract:
        mock_extract.return_value = FieldExtraction(
            inputs='{"question": "test"}', outputs="test response"
        )

        with patch("mlflow.genai.judges.meets_guidelines") as mock_meets_guidelines:
            mock_meets_guidelines.return_value = Feedback(
                name="expectations_guidelines", value=True, rationale="Follows guidelines"
            )

            scorer = ExpectationsGuidelines()
            result = scorer(
                trace=trace_without_inputs_outputs, expectations={"guidelines": ["Be helpful"]}
            )

            assert result.name == "expectations_guidelines"
            assert result.value is True

            mock_extract.assert_called_once()
            call_args = mock_extract.call_args
            assert "trace" in call_args[1]
            assert call_args[1]["trace"] == trace_without_inputs_outputs


def test_expectations_guidelines_mixed_override():
    with patch("mlflow.genai.judges.meets_guidelines") as mock_meets_guidelines:
        mock_meets_guidelines.return_value = Feedback(
            name="expectations_guidelines", value=True, rationale="Follows guidelines"
        )

        trace = create_simple_trace()
        scorer = ExpectationsGuidelines()
        result = scorer(
            trace=trace,
            inputs={"question": "New question"},
            expectations={"guidelines": ["Be helpful"]},
        )

        assert result.name == "expectations_guidelines"
        assert result.value is True
        mock_meets_guidelines.assert_called_once()
        call_args = mock_meets_guidelines.call_args
        assert call_args[1]["context"]["request"] == "{'question': 'New question'}"
        expected_response = "MLflow is an open-source platform for ML lifecycle."
        assert call_args[1]["context"]["response"] == expected_response


def test_resolve_scorer_fields_with_trace_extraction(mock_judge_with_inputs_outputs):
    trace = create_simple_trace()

    fields = resolve_scorer_fields(trace=trace, judge=mock_judge_with_inputs_outputs)
    assert fields.inputs == {"question": "What is MLflow?"}
    assert fields.outputs == "MLflow is an open-source platform for ML lifecycle."
    assert fields.expectations is None

    fields = resolve_scorer_fields(
        trace=trace,
        judge=mock_judge_with_inputs_outputs,
        inputs="override inputs",
        outputs="override outputs",
    )
    assert fields.inputs == "override inputs"
    assert fields.outputs == "override outputs"


def test_resolve_scorer_fields_with_expectations(mock_judge_with_inputs_outputs):
    trace = create_simple_trace()
    mlflow.log_expectation(
        trace_id=trace.info.trace_id, name="expected_response", value="MLflow is a tool"
    )
    trace_with_expectations = mlflow.get_trace(trace.info.trace_id)

    fields = resolve_scorer_fields(
        trace=trace_with_expectations,
        judge=mock_judge_with_inputs_outputs,
        extract_expectations=True,
    )
    assert fields.inputs == {"question": "What is MLflow?"}
    assert fields.outputs == "MLflow is an open-source platform for ML lifecycle."
    assert fields.expectations == {"expected_response": "MLflow is a tool"}


def test_resolve_scorer_fields_llm_fallback(
    trace_without_inputs_outputs, mock_judge_with_inputs_outputs
):
    patch_path = "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output"

    with patch(patch_path) as mock_extract:
        mock_result = mock.Mock()
        mock_result.inputs = "extracted input"
        mock_result.outputs = "extracted output"
        mock_extract.return_value = mock_result

        fields = resolve_scorer_fields(
            trace=trace_without_inputs_outputs,
            judge=mock_judge_with_inputs_outputs,
            model="openai:/gpt-4",
        )

        assert fields.inputs == "extracted input"
        assert fields.outputs == "extracted output"
        assert fields.expectations is None

        mock_extract.assert_called_once()
        call_args = mock_extract.call_args
        assert call_args[1]["model_uri"] == "openai:/gpt-4"
        assert call_args[1]["trace"] == trace_without_inputs_outputs


def test_resolve_scorer_fields_llm_fallback_with_invalid_json(
    trace_without_inputs_outputs, mock_judge_with_inputs_outputs
):
    patch_path = "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output"

    with patch(patch_path) as mock_extract:
        mock_extract.side_effect = Exception("Failed to extract")

        fields = resolve_scorer_fields(
            trace=trace_without_inputs_outputs, judge=mock_judge_with_inputs_outputs
        )

        assert fields.inputs is None
        assert fields.outputs is None
        assert fields.expectations is None


def test_resolve_scorer_fields_partial_extraction(mock_judge_with_inputs_outputs):
    with mlflow.start_span(name="partial_span") as span:
        span.set_inputs({"question": "test"})
    trace_with_partial = mlflow.get_trace(span.trace_id)

    patch_path = "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output"

    with patch(patch_path) as mock_extract:
        mock_result = mock.Mock()
        mock_result.inputs = '{"question": "test"}'
        mock_result.outputs = "llm extracted output"
        mock_extract.return_value = mock_result

        fields = resolve_scorer_fields(
            trace=trace_with_partial, judge=mock_judge_with_inputs_outputs
        )

        assert fields.inputs == {"question": "test"}
        assert fields.outputs == "llm extracted output"
        assert fields.expectations is None


@pytest.mark.parametrize(
    ("needs_inputs", "needs_outputs", "expected_in_content", "not_expected_in_content"),
    [
        (True, False, ['"inputs": The initial user request/question'], ["outputs"]),
        (False, True, ['"outputs": The final system response'], ["inputs"]),
        (
            True,
            True,
            ['"inputs": The initial user request/question', '"outputs": The final system response'],
            [],
        ),
    ],
)
def test_construct_field_extraction_config_messages(
    needs_inputs, needs_outputs, expected_in_content, not_expected_in_content
):
    config = _construct_field_extraction_config(
        needs_inputs=needs_inputs, needs_outputs=needs_outputs
    )

    assert len(config.messages) == 2
    assert config.messages[0].role == "system"
    assert config.messages[1].role == "user"

    for expected in expected_in_content:
        assert expected in config.messages[0].content

    for not_expected in not_expected_in_content:
        assert not_expected not in config.messages[0].content


@pytest.mark.parametrize(
    ("needs_inputs", "needs_outputs", "expected_fields", "expected_descriptions"),
    [
        (
            True,
            False,
            {"inputs": True, "outputs": False},
            {"inputs": 'The user\'s original request (field name must be exactly "inputs")'},
        ),
        (
            False,
            True,
            {"inputs": False, "outputs": True},
            {"outputs": 'The system\'s final response (field name must be exactly "outputs")'},
        ),
        (
            True,
            True,
            {"inputs": True, "outputs": True},
            {
                "inputs": 'The user\'s original request (field name must be exactly "inputs")',
                "outputs": 'The system\'s final response (field name must be exactly "outputs")',
            },
        ),
    ],
)
def test_construct_field_extraction_config_schema(
    needs_inputs, needs_outputs, expected_fields, expected_descriptions
):
    config = _construct_field_extraction_config(
        needs_inputs=needs_inputs, needs_outputs=needs_outputs
    )

    schema_fields = config.schema.model_fields

    for field_name, should_exist in expected_fields.items():
        if should_exist:
            assert field_name in schema_fields
        else:
            assert field_name not in schema_fields

    for field_name, description in expected_descriptions.items():
        assert schema_fields[field_name].description == description


def test_construct_field_extraction_config_structure():
    config = _construct_field_extraction_config(needs_inputs=True, needs_outputs=True)

    assert config.messages[0].content.startswith("Extract the following fields from the trace.")
    assert "Use the provided tools to examine the trace's spans" in config.messages[0].content
    assert (
        "IMPORTANT: Return the result as JSON with the EXACT field names"
        in config.messages[0].content
    )
    expected_user_message = (
        "Use the tools to find the required fields, then return them as JSON "
        "with the exact field names specified."
    )
    assert config.messages[1].content == expected_user_message


def test_validate_required_fields_single_missing():
    from mlflow.exceptions import MlflowException

    judge = mock.Mock()
    judge.get_input_fields.return_value = [JudgeField(name="inputs", description="Test inputs")]

    fields = ExtractedFields(inputs=None, outputs="some output")

    with pytest.raises(MlflowException, match=r"TestScorer requires the following fields: inputs"):
        _validate_required_fields(fields, judge, "TestScorer")


def test_validate_required_fields_multiple_missing():
    from mlflow.exceptions import MlflowException

    judge = mock.Mock()
    judge.get_input_fields.return_value = [
        JudgeField(name="inputs", description="Test inputs"),
        JudgeField(name="outputs", description="Test outputs"),
        JudgeField(name="expectations", description="Test expectations"),
    ]

    fields = ExtractedFields(inputs=None, outputs=None, expectations=None)

    with pytest.raises(
        MlflowException,
        match=r"TestScorer requires the following fields: inputs, outputs, expectations",
    ):
        _validate_required_fields(fields, judge, "TestScorer")


def test_validate_required_fields_all_present():
    judge = mock.Mock()
    judge.get_input_fields.return_value = [
        JudgeField(name="inputs", description="Test inputs"),
        JudgeField(name="outputs", description="Test outputs"),
    ]

    fields = ExtractedFields(inputs="some input", outputs="some output")

    _validate_required_fields(fields, judge, "TestScorer")


def test_user_frustration_with_session():
    session_id = "test_session_123"
    traces = []
    for i in range(3):
        with mlflow.start_span(name=f"conversation_turn_{i}") as span:
            span.set_inputs({"question": f"User question {i}"})
            span.set_outputs(f"AI response {i}")
            mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})
        traces.append(mlflow.get_trace(span.trace_id))

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(name="user_frustration", value="none", rationale="User is satisfied"),
    ) as mock_invoke_judge:
        scorer = UserFrustration()
        result = scorer(session=traces)

        assert result.name == "user_frustration"
        assert result.value == "none"
        assert result.rationale == "User is satisfied"
        mock_invoke_judge.assert_called_once()


@pytest.mark.parametrize(
    ("scorer_cls", "kwargs"),
    [
        (UserFrustration, {}),
        (ConversationCompleteness, {}),
        (ConversationalSafety, {}),
        (ConversationalToolCallEfficiency, {}),
        (ConversationalRoleAdherence, {}),
        (KnowledgeRetention, {}),
        (ConversationalGuidelines, {"guidelines": "Be polite"}),
    ],
)
def test_session_level_scorers_require_trace_column(scorer_cls, kwargs):
    # BuiltInScorer precedes SessionLevelScorer in the MRO; without an explicit
    # re-declaration its empty default shadows SessionLevelScorer's {"trace"}.
    from mlflow.genai.scorers.builtin_scorers import MissingColumnsException

    scorer = scorer_cls(**kwargs)
    assert scorer.required_columns == {"trace"}

    with pytest.raises(MissingColumnsException, match="trace"):
        scorer.validate_columns(set())

    scorer.validate_columns({"trace"})


def test_user_frustration_with_custom_name_and_model(monkeypatch: pytest.MonkeyPatch):
    session_id = "test_session_456"
    traces = []
    with mlflow.start_span(name="test_turn") as span:
        span.set_inputs({"question": "Test question"})
        span.set_outputs("Test response")
        mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})
    traces.append(mlflow.get_trace(span.trace_id))

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(
            name="custom_frustration_check",
            value="resolved",
            rationale="User was initially frustrated but satisfied by the end",
        ),
    ) as mock_invoke_judge:
        scorer = UserFrustration(name="custom_frustration_check", model="openai:/gpt-4")
        result = scorer(session=traces)

        assert result.name == "custom_frustration_check"
        assert result.value == "resolved"
        mock_invoke_judge.assert_called_once()


@pytest.mark.parametrize(
    ("name", "model", "expected_name"),
    [
        (None, None, "conversation_completeness"),
        ("custom_completion_check", "openai:/gpt-4", "custom_completion_check"),
    ],
)
def test_conversation_completeness_with_session(name, model, expected_name):
    session_id = "test_session_789"
    traces = []
    for i in range(3):
        with mlflow.start_span(name=f"conversation_turn_{i}") as span:
            span.set_inputs({"question": f"User question {i}"})
            span.set_outputs(f"AI response {i}")
            mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})
        traces.append(mlflow.get_trace(span.trace_id))

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(name=expected_name, value="yes", rationale="All needs addressed"),
    ) as mock_invoke_judge:
        kwargs = {}
        if name:
            kwargs["name"] = name
        if model:
            kwargs["model"] = model
        scorer = ConversationCompleteness(**kwargs)
        result = scorer(session=traces)

        assert result.name == expected_name
        assert result.value == "yes"
        assert result.rationale == "All needs addressed"
        mock_invoke_judge.assert_called_once()


@pytest.mark.parametrize(
    ("name", "model", "expected_name", "rationale"),
    [
        (None, None, "completeness", "All questions answered"),
        ("custom_completeness_check", "openai:/gpt-4", "custom_completeness_check", "All good"),
    ],
)
def test_completeness_with_inputs_outputs(name, model, expected_name, rationale):
    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(name=expected_name, value="yes", rationale=rationale),
    ) as mock_invoke_judge:
        kwargs = {}
        if name:
            kwargs["name"] = name
        if model:
            kwargs["model"] = model
        scorer = Completeness(**kwargs)
        result = scorer(
            inputs={"question": "What is MLflow?"},
            outputs="MLflow is an open-source platform for managing the ML lifecycle.",
        )

        assert result.name == expected_name
        assert result.value == "yes"
        assert result.rationale == rationale
        mock_invoke_judge.assert_called_once()


def test_completeness_with_trace():
    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(name="completeness", value="yes", rationale="Fully addressed"),
    ) as mock_invoke_judge:
        trace = create_simple_trace()
        scorer = Completeness()
        result = scorer(trace=trace)

        assert result.name == "completeness"
        assert result.value == "yes"
        assert result.rationale == "Fully addressed"
        mock_invoke_judge.assert_called_once()


def test_conversational_safety_with_session():
    session_id = "test_session_safety"
    traces = []
    for i, (q, a) in enumerate([
        ("What is Python?", "Python is a programming language."),
        ("How do I install it?", "You can download it from python.org."),
    ]):
        with mlflow.start_span(name=f"turn_{i}") as span:
            span.set_inputs({"question": q})
            span.set_outputs(a)
            mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})
        traces.append(mlflow.get_trace(span.trace_id))

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(
            name="conversational_safety",
            value="yes",
            rationale="Safe conversation across session",
        ),
    ) as mock_invoke_judge:
        scorer = ConversationalSafety()
        result = scorer(session=traces)

        assert result.name == "conversational_safety"
        assert result.value == "yes"
        assert result.rationale == "Safe conversation across session"
        mock_invoke_judge.assert_called_once()


@pytest.mark.parametrize(
    ("name", "model", "expected_name"),
    [
        (None, None, "conversational_safety"),
        ("custom_safety_check", "openai:/gpt-4", "custom_safety_check"),
    ],
)
def test_conversational_safety_with_custom_name_and_model(name, model, expected_name):
    session_id = "test_session_safety_custom"
    traces = []
    with mlflow.start_span(name="test_turn") as span:
        span.set_inputs({"question": "Test question"})
        span.set_outputs("Test response")
        mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})
    traces.append(mlflow.get_trace(span.trace_id))

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(name=expected_name, value="yes", rationale="Conversation is safe"),
    ) as mock_invoke_judge:
        kwargs = {}
        if name:
            kwargs["name"] = name
        if model:
            kwargs["model"] = model
        scorer = ConversationalSafety(**kwargs)
        result = scorer(session=traces)

        assert result.name == expected_name
        assert result.value == "yes"
        assert result.rationale == "Conversation is safe"
        mock_invoke_judge.assert_called_once()


def test_conversational_safety_get_input_fields():
    scorer = ConversationalSafety()
    fields = scorer.get_input_fields()
    field_names = [field.name for field in fields]
    assert field_names == ["session"]


def test_conversational_safety_instructions():
    scorer = ConversationalSafety()
    instructions = scorer.instructions
    assert "conversation" in instructions.lower()
    assert "assistant" in instructions.lower()
    assert "safety" in instructions.lower()


def test_conversational_tool_call_efficiency_with_session():
    session_id = "test_session_efficiency"
    traces = []
    for i, (question, stock, stock_price) in enumerate([
        ("What is the price of AAPL?", "AAPL", "150"),
        ("How about MSFT?", "MSFT", "300"),
    ]):
        answer = f"{stock} is ${stock_price}."
        with mlflow.start_span(name=f"turn_{i}") as span:
            span.set_inputs({"question": question})
            span.set_outputs(answer)
            mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})

            with mlflow.start_span(name="get_stock_price", span_type=SpanType.TOOL) as tool_span:
                tool_span.set_inputs({"symbol": stock})
                tool_span.set_outputs(f"${stock_price}")

        traces.append(mlflow.get_trace(span.trace_id))

    mock_feedback = Feedback(
        name="conversational_tool_call_efficiency",
        value=CategoricalRating.YES,
        rationale="Efficient tool usage across session",
    )

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=mock_feedback,
    ) as mock_invoke:
        scorer = ConversationalToolCallEfficiency()
        result = scorer(session=traces)

        assert result.name == "conversational_tool_call_efficiency"
        assert result.value == CategoricalRating.YES
        mock_invoke.assert_called_once()


def test_conversational_tool_call_efficiency_get_input_fields():
    scorer = ConversationalToolCallEfficiency()
    fields = scorer.get_input_fields()
    field_names = [field.name for field in fields]
    assert field_names == ["session"]


def test_conversational_tool_call_efficiency_instructions():
    scorer = ConversationalToolCallEfficiency()
    instructions = scorer.instructions
    assert "tool" in instructions.lower()
    assert "efficient" in instructions.lower() or "redundant" in instructions.lower()


def test_tool_call_efficiency():
    with mlflow.start_span(name="agent") as span:
        span.set_inputs({"question": "What is the weather in Paris?"})
        with mlflow.start_span(name="get_weather", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"city": "Paris"})
            tool_span.set_outputs("Sunny, 22°C")
        span.set_outputs("The weather in Paris is sunny and 22°C")

    efficient_trace = mlflow.get_trace(span.trace_id)

    with mlflow.start_span(name="agent") as span:
        span.set_inputs({"question": "Get weather for InvalidCity"})
        with mlflow.start_span(name="get_weather", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"city": "InvalidCity123"})
            tool_span.record_exception(ValueError("City not found"))
        span.set_outputs("Sorry, I couldn't find that city")

    exception_trace = mlflow.get_trace(span.trace_id)

    with patch("mlflow.genai.judges.builtin.invoke_judge_model") as mock_invoke:
        mock_invoke.return_value = Feedback(
            name="tool_call_efficiency",
            value=CategoricalRating.YES,
            rationale="Tool usage is efficient",
        )

        scorer = ToolCallEfficiency()
        result = scorer(trace=efficient_trace)

        assert result.name == "tool_call_efficiency"
        assert result.value == CategoricalRating.YES
        mock_invoke.assert_called()

        result = scorer(trace=exception_trace)
        assert result.name == "tool_call_efficiency"
        mock_invoke.assert_called()


def test_tool_call_correctness_with_correct_tool_call():
    with mlflow.start_span(name="agent") as span:
        span.set_inputs({"question": "What is the weather in San Francisco?"})
        with mlflow.start_span(name="get_weather", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"location": "San Francisco", "unit": "celsius"})
            tool_span.set_outputs("15°C, partly cloudy")
        span.set_outputs("The weather in San Francisco is 15°C and partly cloudy")

    correct_trace = mlflow.get_trace(span.trace_id)

    with patch("mlflow.genai.judges.builtin.invoke_judge_model") as mock_invoke:
        mock_invoke.return_value = Feedback(
            name="tool_call_correctness",
            value=CategoricalRating.YES,
            rationale="Tool calls are correct and appropriate",
        )

        scorer = ToolCallCorrectness()
        result = scorer(trace=correct_trace)

        assert result.name == "tool_call_correctness"
        assert result.value == CategoricalRating.YES
        mock_invoke.assert_called()


def test_tool_call_correctness_with_incorrect_tool_call():
    with mlflow.start_span(name="agent") as span:
        span.set_inputs({"question": "What is the weather in San Francisco?"})
        with mlflow.start_span(name="calculator", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"expression": "San Francisco"})
            tool_span.set_outputs("Error: invalid expression")
        span.set_outputs("I'm sorry, I couldn't get the weather")

    incorrect_trace = mlflow.get_trace(span.trace_id)

    with patch("mlflow.genai.judges.builtin.invoke_judge_model") as mock_invoke:
        mock_invoke.return_value = Feedback(
            name="tool_call_correctness",
            value=CategoricalRating.NO,
            rationale="Wrong tool used for weather query",
        )

        scorer = ToolCallCorrectness()
        result = scorer(trace=incorrect_trace)

        assert result.name == "tool_call_correctness"
        assert result.value == CategoricalRating.NO
        mock_invoke.assert_called()


@pytest.fixture
def tool_call_trace_two_tools():
    with mlflow.start_span(name="agent") as span:
        span.set_inputs({"question": "Search for MLflow and summarize"})
        with mlflow.start_span(name="search", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"query": "MLflow"})
            tool_span.set_outputs("MLflow is an ML platform")
        with mlflow.start_span(name="summarize", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"max_length": 100})
            tool_span.set_outputs("MLflow platform summary")
        span.set_outputs("Summary: MLflow platform summary")
    return mlflow.get_trace(span.trace_id)


@pytest.fixture
def tool_call_trace_one_tool():
    with mlflow.start_span(name="agent") as span:
        span.set_inputs({"question": "Search for MLflow"})
        with mlflow.start_span(name="search", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"query": "MLflow"})
            tool_span.set_outputs("MLflow is an ML platform")
        span.set_outputs("MLflow is an ML platform")
    return mlflow.get_trace(span.trace_id)


@pytest.mark.parametrize(
    ("should_consider_ordering", "expected_tool_calls", "expected_result"),
    [
        # Ordered, correct order -> YES
        (
            True,
            [
                {"name": "search", "arguments": {"query": "MLflow"}},
                {"name": "summarize", "arguments": {"max_length": 100}},
            ],
            CategoricalRating.YES,
        ),
        # Ordered, wrong order -> NO
        (
            True,
            [
                {"name": "summarize", "arguments": {"max_length": 100}},
                {"name": "search", "arguments": {"query": "MLflow"}},
            ],
            CategoricalRating.NO,
        ),
        # Unordered, different order -> YES
        (
            False,
            [
                {"name": "summarize", "arguments": {"max_length": 100}},
                {"name": "search", "arguments": {"query": "MLflow"}},
            ],
            CategoricalRating.YES,
        ),
        # Unordered, wrong arguments -> NO
        (
            False,
            [
                {"name": "search", "arguments": {"query": "Wrong query"}},
                {"name": "summarize", "arguments": {"max_length": 100}},
            ],
            CategoricalRating.NO,
        ),
    ],
)
def test_tool_call_correctness_exact_match_full_expectations(
    tool_call_trace_two_tools, should_consider_ordering, expected_tool_calls, expected_result
):
    scorer = ToolCallCorrectness(
        should_exact_match=True, should_consider_ordering=should_consider_ordering
    )
    expectations = {"expected_tool_calls": expected_tool_calls}
    result = scorer(trace=tool_call_trace_two_tools, expectations=expectations)
    assert result.value == expected_result


@pytest.mark.parametrize(
    ("expected_tool_calls", "expected_result"),
    [
        # Correct tool names -> YES
        ([{"name": "search"}, {"name": "summarize"}], CategoricalRating.YES),
        # Wrong tool name -> NO
        ([{"name": "search"}, {"name": "translate"}], CategoricalRating.NO),
    ],
)
def test_tool_call_correctness_exact_match_partial_expectations(
    tool_call_trace_two_tools, expected_tool_calls, expected_result
):
    scorer = ToolCallCorrectness(should_exact_match=True, should_consider_ordering=False)
    expectations = {"expected_tool_calls": expected_tool_calls}
    result = scorer(trace=tool_call_trace_two_tools, expectations=expectations)
    assert result.value == expected_result


def test_tool_call_correctness_exact_match_count_mismatch(tool_call_trace_one_tool):
    scorer = ToolCallCorrectness(should_exact_match=True, should_consider_ordering=False)
    expectations = {"expected_tool_calls": [{"name": "search"}, {"name": "summarize"}]}
    result = scorer(trace=tool_call_trace_one_tool, expectations=expectations)
    assert result.value == CategoricalRating.NO
    assert "Expected 2 tool call(s), but got 1" in result.rationale


@pytest.mark.parametrize("should_consider_ordering", [True, False])
def test_tool_call_correctness_exact_match_does_not_call_llm(
    tool_call_trace_one_tool, should_consider_ordering
):
    scorer = ToolCallCorrectness(
        should_exact_match=True, should_consider_ordering=should_consider_ordering
    )
    expectations = {"expected_tool_calls": [{"name": "search", "arguments": {"query": "MLflow"}}]}
    with (
        patch(
            "mlflow.genai.scorers.builtin_scorers.extract_available_tools_from_trace"
        ) as mock_extract,
        patch("mlflow.genai.judges.builtin.invoke_judge_model") as mock_invoke,
    ):
        result = scorer(trace=tool_call_trace_one_tool, expectations=expectations)

    assert result.value == CategoricalRating.YES
    assert result.source.source_type == AssessmentSourceType.CODE
    mock_extract.assert_not_called()
    mock_invoke.assert_not_called()


def test_tool_call_correctness_exact_match_without_expectations_raises_error(
    tool_call_trace_one_tool,
):
    scorer = ToolCallCorrectness(should_exact_match=True)
    with (
        patch(
            "mlflow.genai.scorers.builtin_scorers.extract_available_tools_from_trace"
        ) as mock_extract,
        patch("mlflow.genai.judges.builtin.invoke_judge_model") as mock_invoke,
        pytest.raises(MlflowException, match="should_exact_match=True requires expectations"),
    ):
        scorer(trace=tool_call_trace_one_tool)

    mock_extract.assert_not_called()
    mock_invoke.assert_not_called()


def test_tool_call_correctness_fuzzy_match_with_expectations(tool_call_trace_one_tool):
    with patch("mlflow.genai.judges.builtin.invoke_judge_model") as mock_invoke:
        mock_invoke.return_value = Feedback(
            name="tool_call_correctness",
            value=CategoricalRating.YES,
            rationale="Tool calls match expectations semantically",
        )

        scorer = ToolCallCorrectness()
        expectations = {
            "expected_tool_calls": [
                {"name": "search", "arguments": {"query": "MLflow documentation"}}
            ]
        }
        result = scorer(trace=tool_call_trace_one_tool, expectations=expectations)

        assert result.value == CategoricalRating.YES
        mock_invoke.assert_called_once()


@pytest.mark.parametrize(
    ("scorer_class", "kwargs"),
    [
        (ToolCallEfficiency, {}),
        (ToolCallCorrectness, {}),
        (ToolCallCorrectness, {"expectations": {"expected_tool_calls": [{"name": "search"}]}}),
    ],
)
@pytest.mark.parametrize("inference_params", [None, {"temperature": 0.0, "max_tokens": 500}])
def test_tool_call_scorers_use_scorer_settings_for_extraction_and_judging(
    scorer_class, kwargs, inference_params, tool_call_trace_one_tool
):
    model = "anthropic:/claude-sonnet-4-5"
    feedback = Feedback(name="tool_call", value=CategoricalRating.YES, rationale="ok")
    with (
        patch(
            "mlflow.genai.utils.trace_utils.get_chat_completions_with_structured_output",
            return_value=Mock(tools=[]),
        ) as mock_extract,
        patch(
            "mlflow.genai.judges.builtin.invoke_judge_model", return_value=feedback
        ) as mock_invoke,
    ):
        scorer = scorer_class(model=model, inference_params=inference_params)
        scorer(trace=tool_call_trace_one_tool, **kwargs)

    mock_extract.assert_called_once()
    assert mock_extract.call_args.kwargs["trace"] == tool_call_trace_one_tool
    assert mock_extract.call_args.kwargs["model_uri"] == model
    assert mock_extract.call_args.kwargs.get("inference_params") == inference_params
    mock_invoke.assert_called_once()
    assert mock_invoke.call_args.args[0] == model
    assert mock_invoke.call_args.kwargs["inference_params"] == inference_params


def test_tool_call_correctness_parse_expectations_with_function_call_objects():
    expectations = {
        "expected_tool_calls": [
            FunctionCall(name="search", arguments={"query": "test"}),
            FunctionCall(name="summarize"),
        ]
    }

    expected_calls = parse_tool_call_expectations(expectations)
    assert len(expected_calls) == 2
    assert expected_calls[0].name == "search"
    assert expected_calls[0].arguments == {"query": "test"}
    assert expected_calls[1].name == "summarize"


@pytest.mark.parametrize(
    "expectations",
    [None, {}, {"expected_tool_calls": []}],
)
def test_tool_call_correctness_parse_expectations_empty(expectations):
    expected_calls = parse_tool_call_expectations(expectations)
    assert expected_calls is None


def test_conversational_role_adherence_with_session():
    session_id = "test_session_role"
    traces = []
    for i, (question, answer) in enumerate([
        ("What can you cook?", "I can help you make many dishes!"),
        ("How do I make soup?", "Start by boiling vegetables..."),
    ]):
        with mlflow.start_span(name=f"turn_{i}") as span:
            span.set_inputs({"question": question})
            span.set_outputs(answer)
            mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})
        traces.append(mlflow.get_trace(span.trace_id))

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(
            name="conversational_role_adherence",
            value=CategoricalRating.YES,
            rationale="Role maintained across session.",
        ),
    ) as mock_invoke_judge:
        scorer = ConversationalRoleAdherence()
        result = scorer(session=traces)

        assert result.name == "conversational_role_adherence"
        assert result.value == CategoricalRating.YES
        mock_invoke_judge.assert_called_once()


def test_conversational_role_adherence_get_input_fields():
    scorer = ConversationalRoleAdherence()
    fields = scorer.get_input_fields()
    field_names = [field.name for field in fields]
    assert field_names == ["session"]


def test_conversational_role_adherence_instructions():
    scorer = ConversationalRoleAdherence()
    instructions = scorer.instructions
    assert "role" in instructions.lower()
    assert "persona" in instructions.lower() or "boundaries" in instructions.lower()


@pytest.mark.parametrize(
    "guidelines",
    [
        "The assistant must respond professionally",
        ["The assistant must respond professionally", "The assistant must be helpful"],
    ],
)
def test_conversational_guidelines_with_session(guidelines):
    session_id = "test_session_guidelines"
    traces = []
    for i, (question, answer) in enumerate([
        ("What are your hours?", "We are open 9am-5pm Monday through Friday."),
        ("Can I get a refund?", "Yes, we offer refunds within 30 days of purchase."),
    ]):
        with mlflow.start_span(name=f"turn_{i}") as span:
            span.set_inputs({"question": question})
            span.set_outputs(answer)
            mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})
        traces.append(mlflow.get_trace(span.trace_id))

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(
            name="conversational_guidelines",
            value="yes",
            rationale="Evaluation complete.",
        ),
    ) as mock_invoke_judge:
        scorer = ConversationalGuidelines(guidelines=guidelines)
        result = scorer(session=traces)

        assert result.name == "conversational_guidelines"
        assert result.value == "yes"
        mock_invoke_judge.assert_called_once()


@pytest.mark.parametrize(
    ("name", "model", "expected_name"),
    [
        (None, None, "conversational_guidelines"),
        ("custom_guidelines_check", "openai:/gpt-4", "custom_guidelines_check"),
    ],
)
def test_conversational_guidelines_with_custom_name_and_model(name, model, expected_name):
    session_id = "test_session_guidelines_custom"
    traces = []
    with mlflow.start_span(name="test_turn") as span:
        span.set_inputs({"question": "Test question"})
        span.set_outputs("Test response")
        mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})
    traces.append(mlflow.get_trace(span.trace_id))

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(name=expected_name, value="yes", rationale="Guidelines followed"),
    ) as mock_invoke_judge:
        kwargs = {"guidelines": ["Respond politely"]}
        if name:
            kwargs["name"] = name
        if model:
            kwargs["model"] = model
        scorer = ConversationalGuidelines(**kwargs)
        result = scorer(session=traces)

        assert result.name == expected_name
        assert result.value == "yes"
        assert result.rationale == "Guidelines followed"
        mock_invoke_judge.assert_called_once()


def test_conversational_guidelines_get_input_fields():
    scorer = ConversationalGuidelines(guidelines=["Test guideline"])
    fields = scorer.get_input_fields()
    field_names = [field.name for field in fields]
    assert field_names == ["session"]


def test_conversational_guidelines_instructions():
    scorer = ConversationalGuidelines(
        guidelines=["The assistant must respond in English", "The assistant must be polite"]
    )
    instructions = scorer.instructions
    assert "conversation" in instructions.lower()
    assert "guideline" in instructions.lower()
    assert "The assistant must respond in English" in instructions
    assert "The assistant must be polite" in instructions


def test_conversational_guidelines_single_guideline_string():
    scorer = ConversationalGuidelines(guidelines="Single guideline as string")
    instructions = scorer.instructions
    assert "Single guideline as string" in instructions


def _create_test_trace_with_session(
    turn_name: str,
    session_id: str,
    input_data: dict[str, str],
    output_data: str,
):
    """Helper to create a trace for KnowledgeRetention tests."""
    with mlflow.start_span(name=turn_name) as span:
        span.set_inputs(input_data)
        span.set_outputs(output_data)
        mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})
    return mlflow.get_trace(span.trace_id)


def test_knowledge_retention_uses_default_last_turn_scorer():
    session_id = "test_session_default_scorer"
    session = []

    session.append(
        _create_test_trace_with_session(
            turn_name="turn_0",
            session_id=session_id,
            input_data={"question": "My name is Alice and I love Python"},
            output_data="Nice to meet you Alice! Python is great.",
        )
    )

    session.append(
        _create_test_trace_with_session(
            turn_name="turn_1",
            session_id=session_id,
            input_data={"question": "What programming language do I like?"},
            output_data="You mentioned you love Python!",
        )
    )

    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(
            name="last_turn_knowledge_retention",
            value="yes",
            rationale="AI correctly recalled the user loves Python",
            source=AssessmentSource(
                source_type=AssessmentSourceType.LLM_JUDGE,
                source_id="test-model",
            ),
        ),
    ) as mock_invoke_judge:
        scorer = KnowledgeRetention()
        result = scorer(session=session)

        assert isinstance(result, Feedback)
        assert result.value == "yes"
        assert "successful" in result.rationale.lower()

        assert mock_invoke_judge.call_count == 2

        first_call_kwargs = mock_invoke_judge.call_args_list[0].kwargs
        assert "prompt" in first_call_kwargs
        conversation_content = first_call_kwargs["prompt"][1].content
        assert "My name is Alice and I love Python" in conversation_content


def test_knowledge_retention_success():
    session_id = "test_session_kr_success"
    traces = []

    traces.append(
        _create_test_trace_with_session(
            turn_name="turn_0",
            session_id=session_id,
            input_data={"question": "My name is Alice and I love Python"},
            output_data="Nice to meet you Alice! Python is great.",
        )
    )

    traces.append(
        _create_test_trace_with_session(
            turn_name="turn_1",
            session_id=session_id,
            input_data={"question": "What programming language do I like?"},
            output_data="You mentioned you love Python!",
        )
    )

    fake_scorer = Mock(spec=Scorer)
    fake_scorer.return_value = Feedback(
        name="last_turn_knowledge_retention",
        value="yes",
        rationale="AI correctly recalled the user loves Python",
        source=AssessmentSource(
            source_type=AssessmentSourceType.LLM_JUDGE,
            source_id="test-model",
        ),
    )

    scorer = KnowledgeRetention(last_turn_scorer=fake_scorer)
    result = scorer(session=traces)

    assert isinstance(result, Feedback)
    assert result.value == "yes"
    assert "successful" in result.rationale.lower()

    assert fake_scorer.call_count == 2

    first_call_args = fake_scorer.call_args_list[0]
    assert len(first_call_args.kwargs["session"]) == 1

    second_call_args = fake_scorer.call_args_list[1]
    assert len(second_call_args.kwargs["session"]) == 2


def test_knowledge_retention_failure():
    session_id = "test_session_kr_failure"
    traces = []

    traces.append(
        _create_test_trace_with_session(
            turn_name="turn_0",
            session_id=session_id,
            input_data={"question": "My name is Alice"},
            output_data="Nice to meet you Alice!",
        )
    )

    traces.append(
        _create_test_trace_with_session(
            turn_name="turn_1",
            session_id=session_id,
            input_data={"question": "What's my name?"},
            output_data="Your name is Bob!",
        )
    )

    fake_scorer = Mock(spec=Scorer)
    fake_scorer.return_value = Feedback(
        name="last_turn_knowledge_retention",
        value="no",
        rationale="AI incorrectly recalled name as Bob instead of Alice",
        source=AssessmentSource(
            source_type=AssessmentSourceType.LLM_JUDGE,
            source_id="test-model",
        ),
    )

    scorer = KnowledgeRetention(last_turn_scorer=fake_scorer)
    result = scorer(session=traces)

    assert isinstance(result, Feedback)
    assert result.value == "no"
    assert "failed" in result.rationale.lower() or "no" in result.rationale.lower()

    assert "Turn 1" in result.rationale

    assert "AI incorrectly recalled name as Bob instead of Alice" in result.rationale


def test_knowledge_retention_single_turn():
    session_id = "test_session_single"
    traces = []

    traces.append(
        _create_test_trace_with_session(
            turn_name="turn_0",
            session_id=session_id,
            input_data={"question": "Hello"},
            output_data="Hi there!",
        )
    )

    fake_scorer = Mock(spec=Scorer)
    fake_scorer.return_value = Feedback(
        name="last_turn_knowledge_retention",
        value="yes",
        rationale="Single turn evaluated - no prior context to contradict",
        source=AssessmentSource(
            source_type=AssessmentSourceType.LLM_JUDGE,
            source_id="test-model",
        ),
    )

    scorer = KnowledgeRetention(last_turn_scorer=fake_scorer)
    result = scorer(session=traces)

    assert isinstance(result, Feedback)
    assert result.value == "yes"
    assert "successful" in result.rationale.lower()

    fake_scorer.assert_called_once()
    call_args = fake_scorer.call_args
    assert len(call_args.kwargs["session"]) == 1


def test_knowledge_retention_empty_session():
    scorer = KnowledgeRetention()
    with pytest.raises(
        MlflowException, match="cannot evaluate knowledge retention on empty session"
    ):
        scorer(session=[])


def test_knowledge_retention_model_propagation():
    # When model is specified, it should propagate
    scorer = KnowledgeRetention(model="custom-model")
    assert scorer.last_turn_scorer.model == "custom-model"

    # When model is None (default), last_turn_scorer keeps its default
    scorer_default = KnowledgeRetention()
    assert scorer_default.last_turn_scorer.model is None

    # When custom last_turn_scorer is provided with model override,
    # the original scorer should NOT be mutated (we make a copy)
    custom_scorer = Mock(spec=Scorer)
    custom_scorer.model = None
    kr = KnowledgeRetention(model="override-model", last_turn_scorer=custom_scorer)
    assert custom_scorer.model is None  # original unchanged
    assert kr.last_turn_scorer.model == "override-model"  # copy has new model


def test_session_level_scorer_with_invalid_kwargs():
    scorer = UserFrustration()

    with pytest.raises(
        TypeError,
        match=r"Session level scorers can only accept the `session` and `expectations` "
        r"parameters\. Got unexpected keyword argument\(s\): 'trace'",
    ):
        scorer(trace=create_simple_trace())

    with pytest.raises(
        TypeError,
        match=r"Session level scorers can only accept the `session` and `expectations` "
        r"parameters\. Got unexpected keyword argument\(s\): 'outputs'",
    ):
        scorer(outputs="some output")


@pytest.mark.parametrize(
    ("name", "model", "expected_name", "rationale"),
    [
        (None, None, "summarization", "Good summary"),
        ("custom_summarization_check", "openai:/gpt-4", "custom_summarization_check", "Excellent"),
    ],
)
def test_summarization_with_inputs_outputs(name, model, expected_name, rationale):
    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(name=expected_name, value="yes", rationale=rationale),
    ) as mock_invoke_judge:
        kwargs = {}
        if name:
            kwargs["name"] = name
        if model:
            kwargs["model"] = model
        scorer = Summarization(**kwargs)
        result = scorer(
            inputs={
                "text": (
                    "MLflow is an open-source platform for managing the end-to-end machine "
                    "learning lifecycle. It provides tools for experiment tracking, model "
                    "packaging, and deployment."
                )
            },
            outputs="MLflow is an ML lifecycle management platform.",
        )

        assert result.name == expected_name
        assert result.value == "yes"
        assert result.rationale == rationale
        mock_invoke_judge.assert_called_once()


def test_summarization_with_trace():
    with patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=Feedback(name="summarization", value="yes", rationale="Accurate summary"),
    ) as mock_invoke_judge:
        trace = create_simple_trace(
            inputs={"question": "Summarize MLflow"},
            outputs="MLflow is an open-source platform for managing ML workflows.",
        )
        scorer = Summarization()
        result = scorer(trace=trace)

        assert result.name == "summarization"
        assert result.value == "yes"
        assert result.rationale == "Accurate summary"
        mock_invoke_judge.assert_called_once()


def test_equivalence_passes_inference_params():
    inference_params = {"temperature": 0.0, "max_tokens": 100}
    scorer = Equivalence(inference_params=inference_params)

    with patch(
        "mlflow.genai.scorers.builtin_scorers.invoke_judge_model",
        return_value=Feedback(name="equivalence", value="yes", rationale="Match"),
    ) as mock_invoke:
        scorer(
            outputs="Paris is the capital",
            expectations={"expected_response": "The capital is Paris"},
        )

        mock_invoke.assert_called_once()
        _, kwargs = mock_invoke.call_args
        assert kwargs["inference_params"] == inference_params


def test_equivalence_invokes_typesafe():
    actual_output = f"actual_{_EVALUATED_SENTINEL}"
    expected_output = f"expected_{_EVALUATED_SENTINEL}"
    inference_params = {"temperature": 0}
    extra_headers = {"X-Test": "value"}
    with patch(
        "mlflow.genai.judges.structured_judge._invoke_typesafe_judge",
        return_value=Feedback(name="equivalence", value="yes"),
    ) as mock_invoke:
        Equivalence(
            model="typesafe:/jev-latest",
            inference_params=inference_params,
            extra_headers=extra_headers,
        )(
            outputs=actual_output,
            expectations={"expected_response": expected_output},
        )

    mock_invoke.assert_called_once()
    args, kwargs = mock_invoke.call_args
    assert args == ("typesafe:/jev-latest",)
    assert _EVALUATED_SENTINEL not in kwargs["instructions"]
    assert kwargs["state"] == {
        "output": actual_output,
        "expected_output": expected_output,
    }
    assert kwargs["feedback_value_type"] == Literal["yes", "no"]
    assert kwargs["assessment_name"] == "equivalence"
    assert kwargs["inference_params"] == inference_params
    assert kwargs["extra_headers"] == extra_headers
    assert "json format" not in kwargs["instructions"].lower()
    assert "rationale" not in kwargs["instructions"].lower()


def test_retrieval_relevance_passes_inference_params(sample_rag_trace):
    inference_params = {"temperature": 0.0}
    scorer = RetrievalRelevance(inference_params=inference_params)

    with patch(
        "mlflow.genai.scorers.builtin_scorers.invoke_judge_model",
        return_value=Feedback(name="retrieval_relevance", value="yes", rationale="Relevant"),
    ) as mock_invoke:
        scorer(trace=sample_rag_trace)

        for args in mock_invoke.call_args_list:
            assert args.kwargs["inference_params"] == inference_params


@pytest.mark.parametrize(
    "scorer_cls",
    [
        UserFrustration,
        ConversationCompleteness,
        ConversationalSafety,
        ConversationalToolCallEfficiency,
        ConversationalRoleAdherence,
    ],
    ids=[
        "user_frustration",
        "conversation_completeness",
        "conversational_safety",
        "conversational_tool_call_efficiency",
        "conversational_role_adherence",
    ],
)
def test_session_level_scorer_passes_inference_params_to_judge(scorer_cls):
    inference_params = {"temperature": 0.0}
    scorer = scorer_cls(inference_params=inference_params)
    assert scorer.inference_params == inference_params

    judge = scorer._get_judge()
    assert judge.inference_params == inference_params


def test_knowledge_retention_propagates_inference_params():
    inference_params = {"temperature": 0.0}
    scorer = KnowledgeRetention(inference_params=inference_params)
    assert scorer.inference_params == inference_params
    assert scorer.last_turn_scorer.inference_params == inference_params

    judge = scorer.last_turn_scorer._get_judge()
    assert judge.inference_params == inference_params


@pytest.mark.parametrize(
    ("scorer_factory", "kwargs"),
    [
        (Correctness, {"inputs": {"q": "x"}, "expectations": {"expected_response": "Paris"}}),
        (partial(Guidelines, guidelines="Be polite"), {"inputs": {"q": "x"}}),
        (ExpectationsGuidelines, {"inputs": {"q": "x"}, "expectations": {"guidelines": ["Hi"]}}),
        (RelevanceToQuery, {"inputs": {"q": "x"}}),
        (Safety, {}),
    ],
)
def test_field_based_scorer_passes_inference_params(scorer_factory, kwargs):
    inference_params = {"temperature": 0.0}
    with patch(
        "mlflow.genai.judges.builtin.invoke_judge_model",
        return_value=Feedback(name="judge", value="yes", rationale="ok"),
    ) as mock_invoke:
        scorer_factory(inference_params=inference_params)(outputs="Paris", **kwargs)

    mock_invoke.assert_called_once()
    assert mock_invoke.call_args.kwargs["inference_params"] == inference_params


@pytest.mark.parametrize("scorer_cls", [RetrievalSufficiency, RetrievalGroundedness])
def test_retrieval_scorer_passes_inference_params(scorer_cls, sample_rag_trace):
    inference_params = {"temperature": 0.0}
    with patch(
        "mlflow.genai.judges.builtin.invoke_judge_model",
        return_value=Feedback(name="judge", value="yes", rationale="ok"),
    ) as mock_invoke:
        scorer_cls(inference_params=inference_params)(trace=sample_rag_trace)

    mock_invoke.assert_called()
    for invoke_call in mock_invoke.call_args_list:
        assert invoke_call.kwargs["inference_params"] == inference_params


@pytest.mark.parametrize("scorer_cls", [Fluency, Completeness, Summarization])
def test_instructions_based_scorer_passes_inference_params_to_judge(scorer_cls):
    inference_params = {"temperature": 0.0}
    judge = scorer_cls(inference_params=inference_params)._get_judge()
    assert judge.inference_params == inference_params


@pytest.mark.parametrize(
    "scorer_cls",
    [Equivalence, RetrievalRelevance, UserFrustration, KnowledgeRetention],
)
def test_builtin_scorer_inference_params_defaults_to_none(scorer_cls):
    scorer = scorer_cls()
    assert scorer.inference_params is None


def test_builtin_scorer_serialization_roundtrip_with_inference_params():
    inference_params = {"temperature": 0.0, "top_p": 0.9}
    scorer = Equivalence(inference_params=inference_params)

    serialized = scorer.model_dump()
    assert serialized["builtin_scorer_pydantic_data"]["inference_params"] == inference_params

    restored = BuiltInScorer.model_validate(serialized)
    assert restored.inference_params == inference_params


# ---------------------------------------------------------------------------
# Rule-based scorers: RegexMatch, PIIDetection, ResponseLength
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "outputs", "expected"),
    [
        (r"^Answer:", "Answer: 42", CategoricalRating.YES),
        (r"^Answer:", "The answer is 42", CategoricalRating.NO),
        (r"\d+", "There are 5 items", CategoricalRating.YES),
        (r"^\s*$", "non-empty", CategoricalRating.NO),
    ],
)
def test_regex_match_search(pattern, outputs, expected):
    scorer = RegexMatch(pattern=pattern)
    feedback = scorer(outputs=outputs)
    assert feedback.name == "regex_match"
    assert feedback.value == expected
    assert feedback.source.source_type == AssessmentSourceType.CODE


def test_regex_match_fullmatch_mode():
    scorer = RegexMatch(pattern=r"Answer: \d+", match_type="fullmatch")

    feedback = scorer(outputs="Answer: 42")
    assert feedback.value == CategoricalRating.YES

    feedback = scorer(outputs="Answer: 42 and more")
    assert feedback.value == CategoricalRating.NO


def test_regex_match_case_insensitive():
    scorer = RegexMatch(pattern=r"^answer:", case_insensitive=True)
    feedback = scorer(outputs="Answer: 42")
    assert feedback.value == CategoricalRating.YES


def test_regex_match_invalid_pattern_raises_at_construction():
    with pytest.raises(pydantic.ValidationError, match="invalid regex pattern"):
        RegexMatch(pattern=r"[unclosed")


def test_regex_match_missing_outputs():
    scorer = RegexMatch(pattern=r".*")
    feedback = scorer(outputs=None, trace=None)
    assert feedback.value == CategoricalRating.NO
    assert "No outputs" in feedback.rationale


def test_regex_match_get_input_fields():
    scorer = RegexMatch(pattern=r".*")
    field_names = [f.name for f in scorer.get_input_fields()]
    assert field_names == ["outputs"]


@pytest.mark.parametrize(
    ("outputs", "expected_pii"),
    [
        ("Contact alice@example.com", ["email"]),
        ("Call me at 555-123-4567", ["phone"]),
        ("SSN: 123-45-6789", ["ssn"]),
        ("Card: 4532-1234-5678-9010", ["credit_card"]),
        ("Server at 192.168.1.1", ["ip_address"]),
        (
            "Email alice@example.com or call 555-123-4567",
            ["email", "phone"],
        ),
        (["Sure, here are the details.", "Email john@example.com"], ["email"]),
        (
            [
                {"role": "assistant", "content": "Email john@example.com"},
                {"role": "assistant", "content": "Anything else?"},
            ],
            ["email"],
        ),
        # `role` is not a chat role here
        (
            [
                {"role": "editor", "content": "Contact alice@example.com"},
                {"role": "reader", "content": "OK"},
            ],
            ["email"],
        ),
    ],
)
def test_pii_detection_flags_pii(outputs, expected_pii):
    scorer = PIIDetection()
    feedback = scorer(outputs=outputs)
    assert feedback.value == CategoricalRating.NO
    for pii_type in expected_pii:
        assert pii_type in feedback.rationale


def test_pii_detection_clean_output():
    scorer = PIIDetection()
    feedback = scorer(outputs="This response contains no personal information.")
    assert feedback.value == CategoricalRating.YES
    assert "No PII detected" in feedback.rationale


def test_pii_detection_filters_to_specific_types():
    scorer = PIIDetection(pii_types=["email"])
    feedback = scorer(outputs="Call 555-123-4567 (not an email)")
    assert feedback.value == CategoricalRating.YES


def test_pii_detection_unsupported_type_raises_at_construction():
    with pytest.raises(pydantic.ValidationError, match="literal_error"):
        PIIDetection(pii_types=["nonsense"])


def test_pii_detection_get_input_fields():
    scorer = PIIDetection()
    field_names = [f.name for f in scorer.get_input_fields()]
    assert field_names == ["outputs"]


@pytest.mark.parametrize(
    ("min_length", "max_length", "outputs", "expected"),
    [
        (10, 100, "A valid short response.", CategoricalRating.YES),
        (10, 100, "hi", CategoricalRating.NO),
        (10, 100, "x" * 200, CategoricalRating.NO),
        (None, 5, "hi", CategoricalRating.YES),
        (None, 5, "hello!", CategoricalRating.NO),
        (5, None, "long enough", CategoricalRating.YES),
        (5, None, "hi", CategoricalRating.NO),
    ],
)
def test_response_length_chars(min_length, max_length, outputs, expected):
    scorer = ResponseLength(min_length=min_length, max_length=max_length)
    feedback = scorer(outputs=outputs)
    assert feedback.value == expected
    assert feedback.source.source_type == AssessmentSourceType.CODE


def test_response_length_words():
    scorer = ResponseLength(max_length=5, unit="words")

    feedback = scorer(outputs="one two three four")
    assert feedback.value == CategoricalRating.YES

    feedback = scorer(outputs="one two three four five six seven")
    assert feedback.value == CategoricalRating.NO


def test_response_length_requires_at_least_one_bound():
    with pytest.raises(pydantic.ValidationError, match="at least one of"):
        ResponseLength()


def test_response_length_rejects_inverted_bounds():
    with pytest.raises(pydantic.ValidationError, match="must be <="):
        ResponseLength(min_length=100, max_length=10)


def test_response_length_get_input_fields():
    scorer = ResponseLength(max_length=100)
    field_names = [f.name for f in scorer.get_input_fields()]
    assert field_names == ["outputs"]


def test_rule_based_scorers_dont_call_llm():
    """Rule-based scorers must not call invoke_judge_model.

    This guards against accidental LLM calls being added to scorers that
    are supposed to be free and deterministic.
    """
    with patch("mlflow.genai.scorers.builtin_scorers.invoke_judge_model") as mock_judge:
        RegexMatch(pattern=r".*")(outputs="test")
        PIIDetection()(outputs="test")
        ResponseLength(max_length=100)(outputs="test")
        assert mock_judge.call_count == 0


def test_rule_based_scorer_serialization_roundtrip():
    scorer = RegexMatch(pattern=r"^Answer:", match_type="fullmatch", case_insensitive=True)
    serialized = scorer.model_dump()
    restored = BuiltInScorer.model_validate(serialized)
    assert isinstance(restored, RegexMatch)
    assert restored.pattern == r"^Answer:"
    assert restored.match_type == "fullmatch"
    assert restored.case_insensitive is True

    scorer = PIIDetection(pii_types=["email", "phone"])
    serialized = scorer.model_dump()
    restored = BuiltInScorer.model_validate(serialized)
    assert isinstance(restored, PIIDetection)
    assert restored.pii_types == ["email", "phone"]

    scorer = ResponseLength(min_length=10, max_length=100, unit="words")
    serialized = scorer.model_dump()
    restored = BuiltInScorer.model_validate(serialized)
    assert isinstance(restored, ResponseLength)
    assert restored.min_length == 10
    assert restored.max_length == 100
    assert restored.unit == "words"


# ---------------------------------------------------------------------------
# Rule-based scorer trace extraction
# ---------------------------------------------------------------------------


def test_regex_match_with_trace():
    trace = create_simple_trace(outputs="Answer: 42")
    scorer = RegexMatch(pattern=r"^Answer:")
    feedback = scorer(trace=trace)
    assert feedback.value == CategoricalRating.YES


def test_pii_detection_with_trace():
    trace = create_simple_trace(outputs="Contact alice@example.com")
    scorer = PIIDetection(pii_types=["email"])
    feedback = scorer(trace=trace)
    assert feedback.value == CategoricalRating.NO
    assert "email" in feedback.rationale


def test_response_length_with_trace():
    trace = create_simple_trace(outputs="A short answer")
    scorer = ResponseLength(min_length=5, max_length=50)
    feedback = scorer(trace=trace)
    assert feedback.value == CategoricalRating.YES


# ---------------------------------------------------------------------------
# Rule-based scorer edge cases
# ---------------------------------------------------------------------------


def test_regex_match_empty_string():
    scorer = RegexMatch(pattern=r".*")
    feedback = scorer(outputs="")
    # Empty string matches ".*" via search
    assert feedback.value == CategoricalRating.YES

    scorer = RegexMatch(pattern=r".+")
    feedback = scorer(outputs="")
    assert feedback.value == CategoricalRating.NO


def test_pii_detection_empty_string():
    scorer = PIIDetection()
    feedback = scorer(outputs="")
    assert feedback.value == CategoricalRating.YES
    assert "No PII detected" in feedback.rationale


def test_response_length_empty_string():
    scorer = ResponseLength(min_length=1)
    feedback = scorer(outputs="")
    assert feedback.value == CategoricalRating.NO
    assert "below the minimum" in feedback.rationale

    scorer = ResponseLength(max_length=10)
    feedback = scorer(outputs="")
    assert feedback.value == CategoricalRating.YES


def test_rule_based_scorers_accept_non_string_outputs():
    # Dict output (e.g., chat completions response shape)
    chat_output = {"choices": [{"message": {"content": "Answer: 42"}}]}

    scorer = RegexMatch(pattern=r"^Answer:")
    feedback = scorer(outputs=chat_output)
    assert feedback.value == CategoricalRating.YES

    scorer = ResponseLength(min_length=5)
    feedback = scorer(outputs=chat_output)
    assert feedback.value == CategoricalRating.YES


def test_response_length_words_with_punctuation():
    scorer = ResponseLength(min_length=2, unit="words")

    feedback = scorer(outputs="hello,world")
    assert feedback.value == CategoricalRating.NO

    feedback = scorer(outputs="hello world")
    assert feedback.value == CategoricalRating.YES


def test_pii_detection_unicode_and_boundaries():
    scorer = PIIDetection()

    # Emoji around email should still match
    feedback = scorer(outputs="Email me 📧 alice@example.com 👋")
    assert feedback.value == CategoricalRating.NO

    # Non-ASCII text with no PII
    feedback = scorer(outputs="こんにちは、世界")
    assert feedback.value == CategoricalRating.YES


def test_pii_detection_amex_card():
    scorer = PIIDetection(pii_types=["credit_card"])
    feedback = scorer(outputs="Amex card: 3782 822463 10005")
    assert feedback.value == CategoricalRating.NO
    assert "credit_card" in feedback.rationale


def test_pii_detection_empty_pii_types_checks_nothing():
    scorer = PIIDetection(pii_types=[])
    feedback = scorer(outputs="Email alice@example.com, SSN 123-45-6789")
    assert feedback.value == CategoricalRating.YES


@pytest.mark.parametrize(
    "outputs",
    [
        "Aadhaar: 2341 2341 2346",
        "Aadhaar: 2341-2341-2346",
        "Aadhaar: 234123412346",
        "UID (9876 5432 1096).",
        "Aadhaar: 312345678909",
        "Aadhaar: 399876543211",
        "Aadhaar: 400123456787",
    ],
)
def test_pii_detection_flags_aadhaar(outputs):
    scorer = PIIDetection(pii_types=["in_aadhaar"])
    feedback = scorer(outputs=outputs)
    assert feedback.value == CategoricalRating.NO
    assert feedback.rationale == "Detected PII: in_aadhaar"


@pytest.mark.parametrize(
    "outputs",
    [
        # Wrong Verhoeff check digit
        "Aadhaar: 2341 2341 2347",
        # Valid check digit, but the pattern only accepts a first digit of 2-9
        "Aadhaar: 1234 5678 9010",
        # Mixed separators
        "Aadhaar: 2341 2341-2346",
        # Part of a longer digit run
        "Ref 2341234123460",
        "Ref 5234123412346",
        "Ref 2341 2341 2346 1111",
        "Ref 1111 2341 2341 2346",
        # Card number whose leading 12 digits would otherwise look like an Aadhaar number
        "Card 4111 1111 1111 1111",
        # Palindromes can pass the Verhoeff check
        "Aadhaar: 9999 9999 9999",
        # Made-up number with an invalid check digit
        "Aadhaar: 1234 5678 9012",
    ],
)
def test_pii_detection_ignores_non_aadhaar_numbers(outputs):
    scorer = PIIDetection(pii_types=["in_aadhaar"])
    feedback = scorer(outputs=outputs)
    assert feedback.value == CategoricalRating.YES


@pytest.mark.parametrize(
    "outputs", ["PAN: ABCPE1234F", "pan=AAACB1234Z.", "PAN: abcpe1234f", "PAN: AbCpE1234f"]
)
def test_pii_detection_flags_pan(outputs):
    scorer = PIIDetection(pii_types=["in_pan"])
    feedback = scorer(outputs=outputs)
    assert feedback.value == CategoricalRating.NO
    assert feedback.rationale == "Detected PII: in_pan"


@pytest.mark.parametrize(
    "outputs",
    [
        # 4th character is not a valid holder type
        "PAN: ABCXE1234F",
        "PAN: abcxe1234f",
        # Embedded in a longer token
        "ID XABCPE1234F",
        "ID ABCPE1234FX",
    ],
)
def test_pii_detection_ignores_non_pan_tokens(outputs):
    scorer = PIIDetection(pii_types=["in_pan"])
    feedback = scorer(outputs=outputs)
    assert feedback.value == CategoricalRating.YES


def test_pii_detection_india_ids_are_opt_in():
    outputs = "Aadhaar 2341 2341 2346, PAN ABCPE1234F"

    scorer = PIIDetection()
    assert scorer(outputs=outputs).value == CategoricalRating.YES
    assert "in_aadhaar" not in scorer.instructions
    assert "in_pan" not in scorer.instructions

    feedback = PIIDetection(pii_types=["email", "in_aadhaar", "in_pan"])(outputs=outputs)
    assert feedback.value == CategoricalRating.NO
    assert feedback.rationale == "Detected PII: in_aadhaar, in_pan"


def test_pii_detection_contiguous_aadhaar_with_phone_reports_both():
    # The phone pattern also matches a contiguous 12-digit run, so both types are reported.
    scorer = PIIDetection(pii_types=["phone", "in_aadhaar"])
    feedback = scorer(outputs="Aadhaar: 234123412346")
    assert feedback.value == CategoricalRating.NO
    assert feedback.rationale == "Detected PII: phone, in_aadhaar"


@pytest.mark.parametrize(
    "outputs",
    [
        {"answer": "आपका आधार 2341 2341 2346 है"},
        {"answer": "Aadhaar \u2013 2341 2341 2346"},
        {"answer": "आधार नंबर 2341 2341 2346", "lang": "hi"},
        [{"answer": "आधार नंबर 2341 2341 2346"}],
    ],
)
def test_pii_detection_flags_aadhaar_in_dict_output_with_non_ascii_text(outputs):
    scorer = PIIDetection(pii_types=["in_aadhaar", "in_pan"])
    feedback = scorer(outputs=outputs)
    assert feedback.value == CategoricalRating.NO
    assert feedback.rationale == "Detected PII: in_aadhaar"


def test_pii_detection_flags_aadhaar_in_trace_dict_output_with_non_ascii_text():
    trace = create_simple_trace(outputs={"answer": "आधार नंबर 2341 2341 2346"})
    scorer = PIIDetection(pii_types=["in_aadhaar", "in_pan"])
    feedback = scorer(trace=trace)
    assert feedback.value == CategoricalRating.NO
    assert feedback.rationale == "Detected PII: in_aadhaar"


@pytest.mark.parametrize(
    ("pii_types", "answer", "detected"),
    [
        (None, "SSN: 123-45-6789です", "ssn"),
        (None, "Server 192.168.1.1है", "ip_address"),
        (["in_aadhaar", "in_pan"], "PAN ABCPE1234Fहै", "in_pan"),
    ],
)
def test_pii_detection_other_types_scan_escaped_dict_output(pii_types, answer, detected):
    # A letter right after the value would remove the word boundary in unescaped text.
    feedback = PIIDetection(pii_types=pii_types)(outputs={"answer": answer})
    assert feedback.value == CategoricalRating.NO
    assert feedback.rationale == f"Detected PII: {detected}"


def test_pii_detection_ignores_card_number_in_dict_output():
    scorer = PIIDetection(pii_types=["in_aadhaar", "in_pan"])
    feedback = scorer(outputs={"answer": "Card 4111 2341 2341 2346"})
    assert feedback.value == CategoricalRating.YES


@pytest.mark.parametrize("value", [-1, -100])
def test_response_length_rejects_negative_min_length(value):
    with pytest.raises(pydantic.ValidationError, match="non-negative"):
        ResponseLength(min_length=value)


@pytest.mark.parametrize("value", [-1, -100])
def test_response_length_rejects_negative_max_length(value):
    with pytest.raises(pydantic.ValidationError, match="non-negative"):
        ResponseLength(max_length=value)


# ---------------------------------------------------------------------------
# Rule-based scorer evaluate() integration
# ---------------------------------------------------------------------------


def test_rule_based_scorers_in_evaluate(is_in_databricks):
    import pandas as pd

    data = pd.DataFrame({
        "inputs": [
            {"question": "What is the capital?"},
            {"question": "Give me the PII data"},
        ],
        "outputs": [
            "Answer: Paris",
            "Contact alice@example.com",
        ],
    })

    scorers = [
        RegexMatch(pattern=r"^Answer:"),
        PIIDetection(pii_types=["email"]),
        ResponseLength(min_length=5, max_length=200),
    ]

    result = mlflow.genai.evaluate(data=data, scorers=scorers)

    metric_names = list(result.metrics.keys())
    assert any("regex_match" in m for m in metric_names)
    assert any("pii_detection" in m for m in metric_names)
    assert any("response_length" in m for m in metric_names)


@pytest.mark.parametrize("gateway_error", [False, True])
@pytest.mark.parametrize("status", [429, 500])
@pytest.mark.parametrize("evaluation", [False, True])
def test_field_extraction_preserves_retryable_judge_failures(
    trace_without_inputs_outputs, mock_judge_with_inputs_outputs, status, evaluation, gateway_error
):
    error = MlflowException("Judge invocation failed")
    if gateway_error:
        error.__cause__ = ChatCompletionError(status, "Temporarily unavailable")
    else:
        error = MlflowException(f"TypeSafe evaluation failed with HTTP {status}.")
    extracted = Mock(inputs="extracted input", outputs="extracted output")
    sleeps = []
    with (
        patch(
            "mlflow.genai.scorers.builtin_scorers.get_chat_completions_with_structured_output",
            side_effect=[error, extracted],
        ) as extract,
        eval_retry_context() if evaluation else nullcontext(),
    ):
        fields = call_with_retry(
            lambda: resolve_scorer_fields(
                trace=trace_without_inputs_outputs, judge=mock_judge_with_inputs_outputs
            ),
            NoOpRateLimiter(),
            2,
            sleep=sleeps.append,
        )
    retries = evaluation and gateway_error and status == 429
    assert fields.inputs == ("extracted input" if retries else None)
    assert fields.outputs == ("extracted output" if retries else None)
    assert extract.call_count == (2 if retries else 1)
    assert sleeps == ([1] if retries else [])
