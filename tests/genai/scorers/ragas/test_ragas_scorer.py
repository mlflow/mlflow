from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel
from ragas.embeddings.base import BaseRagasEmbedding

import mlflow
from mlflow.entities.assessment import Feedback
from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.entities.span import SpanType
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.utils import CategoricalRating
from mlflow.genai.scorers import FRAMEWORK_METADATA_KEY
from mlflow.genai.scorers.base import Scorer, ScorerKind
from mlflow.genai.scorers.ragas import (
    AgentGoalAccuracyWithoutReference,
    AgentGoalAccuracyWithReference,
    AnswerRelevancy,
    AspectCritic,
    BleuScore,
    ChrfScore,
    ContextEntityRecall,
    ContextPrecision,
    ContextRecall,
    ContextUtilization,
    DiscreteMetric,
    ExactMatch,
    FactualCorrectness,
    Faithfulness,
    InstanceSpecificRubrics,
    NoiseSensitivity,
    RagasScorer,
    RougeScore,
    RubricsScore,
    SemanticSimilarity,
    StringPresence,
    SummarizationScore,
    ToolCallAccuracy,
    ToolCallF1,
    TopicAdherence,
    get_scorer,
)
from mlflow.telemetry.client import TelemetryClient
from mlflow.telemetry.events import GenAIEvaluateEvent, ScorerCallEvent

from tests.telemetry.helper_functions import validate_telemetry_record


def make_mock_ascore(return_value=1.0, error=None):
    async def mock_ascore(response=None, reference=None):
        if error:
            raise error
        return return_value

    return mock_ascore


@pytest.fixture(autouse=True)
def mock_get_telemetry_client(mock_telemetry_client: TelemetryClient):
    with patch(
        "mlflow.telemetry.track.get_telemetry_client",
        return_value=mock_telemetry_client,
    ):
        yield


def test_ragas_scorer_with_exact_match_metric():
    judge = get_scorer("ExactMatch")
    result = judge(
        inputs="What is MLflow?",
        outputs="MLflow is a platform",
        expectations={"expected_output": "MLflow is a platform"},
    )

    assert isinstance(result, Feedback)
    assert result.name == "ExactMatch"
    assert result.value == 1.0
    assert result.source.source_type == AssessmentSourceType.CODE
    assert result.source.source_id == "ExactMatch"
    assert result.metadata[FRAMEWORK_METADATA_KEY] == "ragas"


def test_ragas_scorer_handles_failure_with_exact_match():
    judge = get_scorer("ExactMatch")
    result = judge(
        inputs="What is MLflow?",
        outputs="MLflow is different",
        expectations={"expected_output": "MLflow is a platform"},
    )

    assert result.value == 0.0


def test_evaluate_scores_rows_without_outputs_as_empty_response():
    expectations = {"expected_output": "Paris"}
    data = [
        {"inputs": {"question": "answered"}, "outputs": "Paris", "expectations": expectations},
        {"inputs": {"question": "none"}, "outputs": None, "expectations": expectations},
        {"inputs": {"question": "missing"}, "expectations": expectations},
    ]

    result = mlflow.genai.evaluate(data=data, scorers=[StringPresence()])

    assert result.metrics == {"StringPresence/mean": pytest.approx(1 / 3)}


def test_deterministic_metric_does_not_require_model():
    judge = get_scorer("ExactMatch")
    result = judge(
        outputs="test",
        expectations={"expected_output": "test"},
    )

    assert result.value == 1.0


def test_ragas_scorer_with_threshold_returns_categorical():
    judge = get_scorer("ExactMatch", threshold=0.5)

    with patch.object(judge._metric, "ascore", make_mock_ascore(0.8)):
        result = judge(
            inputs="What is MLflow?",
            outputs="MLflow is a platform",
            expectations={"expected_output": "MLflow is a platform"},
        )
        assert result.value == CategoricalRating.YES
        assert result.metadata["score"] == 0.8
        assert result.metadata["threshold"] == 0.5


def test_ragas_scorer_with_threshold_returns_no_when_below():
    judge = get_scorer("ExactMatch", threshold=0.5)

    with patch.object(judge._metric, "ascore", make_mock_ascore(0.0)):
        result = judge(
            inputs="What is MLflow?",
            outputs="Databricks is a company",
            expectations={"expected_output": "MLflow is a platform"},
        )

        assert result.value == CategoricalRating.NO
        assert result.metadata["score"] == 0.0
        assert result.metadata["threshold"] == 0.5


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, CategoricalRating.YES),
        (0.3, CategoricalRating.YES),
        (0.67, CategoricalRating.NO),
    ],
)
@pytest.mark.parametrize("name", ["NoiseSensitivity", "renamed_on_registration"])
def test_noise_sensitivity_threshold_is_maximum_passing_score(name, score, expected):
    judge = NoiseSensitivity(model="openai:/gpt-4", threshold=0.3)
    judge.name = name

    with patch.object(judge._metric, "ascore", make_mock_ascore(score)):
        result = judge(
            inputs="What is MLflow?",
            outputs="MLflow is a platform",
            expectations={"expected_output": "MLflow is a platform"},
        )

    assert result.value == expected
    assert result.metadata["score"] == score
    assert result.metadata["threshold"] == 0.3


def test_ragas_scorer_without_threshold_returns_float():
    judge = get_scorer("ExactMatch")
    result = judge(
        outputs="test",
        expectations={"expected_output": "test"},
    )
    assert isinstance(result.value, float)
    assert result.value == 1.0
    assert "threshold" not in result.metadata


def test_ragas_scorer_returns_error_feedback_on_exception():
    judge = get_scorer("ExactMatch")

    with patch.object(judge._metric, "ascore", make_mock_ascore(error=RuntimeError("Test error"))):
        result = judge(inputs="What is MLflow?", outputs="Test output")

    assert isinstance(result, Feedback)
    assert result.name == "ExactMatch"
    assert result.value is None
    assert result.error is not None
    assert result.error.error_code == "RuntimeError"
    assert result.error.error_message == "Test error"
    assert result.source.source_type == AssessmentSourceType.CODE


def test_unknown_metric_raises_error():
    with pytest.raises(MlflowException, match="Unknown RAGAS metric: 'NonExistentMetric'"):
        get_scorer("NonExistentMetric")


def test_missing_reference_parameter_returns_mlflow_error():
    judge = get_scorer("ContextPrecision")
    result = judge(
        inputs="What is MLflow?",
        expectations={"expected_output": "MLflow is a platform"},
    )
    assert isinstance(result, Feedback)
    assert result.error is not None
    assert "ContextPrecision" in result.error.error_message  # metric name
    assert "trace with retrieval spans" in result.error.error_message  # mlflow error message


@pytest.fixture
def retrieval_trace():
    with mlflow.start_span(name="retrieve", span_type=SpanType.RETRIEVER) as span:
        span.set_outputs([
            {"page_content": "The Eiffel Tower is in Paris.", "metadata": {"doc_uri": "doc://a"}},
            {"page_content": "Bananas are rich in potassium.", "metadata": {"doc_uri": "doc://b"}},
        ])
    return mlflow.get_trace(span.trace_id)


@pytest.mark.parametrize(
    "scorer_name", ["NonLLMContextRecall", "NonLLMContextPrecisionWithReference"]
)
@pytest.mark.parametrize(
    ("expected_context", "expected_score"),
    [
        ("MLflow is an open-source platform for the ML lifecycle.", 0.0),
        ("The Eiffel Tower is in Paris.", 1.0),
    ],
)
def test_non_llm_context_scorers_use_expected_retrieved_context(
    retrieval_trace, scorer_name, expected_context, expected_score
):
    pytest.importorskip("rapidfuzz")
    result = get_scorer(scorer_name)(
        trace=retrieval_trace,
        expectations={"expected_retrieved_context": [{"content": expected_context}]},
    )

    assert result.error is None
    assert result.value == pytest.approx(expected_score)
    assert "threshold" not in result.metadata


def test_non_llm_context_recall_returns_partial_score(retrieval_trace):
    pytest.importorskip("rapidfuzz")
    result = get_scorer("NonLLMContextRecall")(
        trace=retrieval_trace,
        expectations={
            "expected_retrieved_context": [
                {"content": "The Eiffel Tower is in Paris."},
                {"content": "MLflow is an open-source platform for the ML lifecycle."},
            ]
        },
    )

    assert result.error is None
    assert result.value == pytest.approx(0.5)


@pytest.mark.parametrize(
    "scorer_name", ["NonLLMContextRecall", "NonLLMContextPrecisionWithReference"]
)
def test_non_llm_context_scorers_with_threshold_return_categorical(retrieval_trace, scorer_name):
    pytest.importorskip("rapidfuzz")
    result = get_scorer(scorer_name, threshold=0.5)(
        trace=retrieval_trace,
        expectations={"expected_retrieved_context": [{"content": "The Eiffel Tower is in Paris."}]},
    )

    assert result.error is None
    assert result.value == CategoricalRating.YES
    assert result.metadata["threshold"] == 0.5
    assert result.metadata["score"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "scorer_name", ["NonLLMContextRecall", "NonLLMContextPrecisionWithReference"]
)
def test_non_llm_context_scorers_require_expected_retrieved_context(retrieval_trace, scorer_name):
    pytest.importorskip("rapidfuzz")
    result = get_scorer(scorer_name)(trace=retrieval_trace)

    assert result.value is None
    assert result.error is not None
    assert scorer_name in result.error.error_message
    assert "expectations['expected_retrieved_context']" in result.error.error_message


@pytest.mark.parametrize(
    ("scorer_class", "expected_metric_name", "metric_kwargs"),
    [
        # RAG Metrics
        (ContextPrecision, "ContextPrecision", {}),
        (ContextUtilization, "ContextUtilization", {}),
        (ContextRecall, "ContextRecall", {}),
        (ContextEntityRecall, "ContextEntityRecall", {}),
        (NoiseSensitivity, "NoiseSensitivity", {}),
        (Faithfulness, "Faithfulness", {}),
        # Comparison Metrics
        (FactualCorrectness, "FactualCorrectness", {}),
        (BleuScore, "BleuScore", {}),
        (ChrfScore, "ChrfScore", {}),
        (RougeScore, "RougeScore", {}),
        (StringPresence, "StringPresence", {}),
        (ExactMatch, "ExactMatch", {}),
        # General Purpose Metrics
        (AspectCritic, "AspectCritic", {"name": "test", "definition": "test"}),
        (DiscreteMetric, "DiscreteMetric", {"name": "test", "prompt": "test"}),
        (RubricsScore, "RubricsScore", {}),
        (InstanceSpecificRubrics, "InstanceSpecificRubrics", {}),
        # Summarization Metrics
        (SummarizationScore, "SummarizationScore", {}),
        # Agentic Metrics
        (TopicAdherence, "TopicAdherence", {}),
        (ToolCallAccuracy, "ToolCallAccuracy", {}),
        (ToolCallF1, "ToolCallF1", {}),
        (AgentGoalAccuracyWithReference, "AgentGoalAccuracyWithReference", {}),
        (AgentGoalAccuracyWithoutReference, "AgentGoalAccuracyWithoutReference", {}),
        # Embeddings-based Metrics
        (
            AnswerRelevancy,
            "AnswerRelevancy",
            {"embeddings": MagicMock(spec=BaseRagasEmbedding)},
        ),
        (
            SemanticSimilarity,
            "SemanticSimilarity",
            {"embeddings": MagicMock(spec=BaseRagasEmbedding)},
        ),
    ],
)
def test_namespaced_class_properly_instantiates(scorer_class, expected_metric_name, metric_kwargs):
    assert issubclass(scorer_class, RagasScorer)
    assert scorer_class.metric_name == expected_metric_name
    scorer = scorer_class(**metric_kwargs)
    assert isinstance(scorer, RagasScorer)
    assert scorer.name == expected_metric_name


def test_ragas_scorer_kind_property():
    scorer = get_scorer("ExactMatch")
    assert scorer.kind == ScorerKind.THIRD_PARTY


def test_ragas_scorer_register_blocked_on_databricks(tmp_path):
    scorer = get_scorer("ExactMatch")
    with patch(
        "mlflow.genai.scorers.base.is_databricks_uri",
        return_value=True,
    ) as mock_is_dbx:
        with pytest.raises(MlflowException, match="Third-party scorer registration"):
            scorer.register(name="exact_match")
        mock_is_dbx.assert_called()


def test_ragas_scorer_serialization_round_trip():
    scorer = ExactMatch()
    dump = scorer.model_dump()
    assert dump["third_party_scorer_data"] == {
        "module": ExactMatch.__module__,
        "class": "ExactMatch",
        "metric_name": "ExactMatch",
        "model": None,
        "kwargs": {},
    }
    restored = Scorer.model_validate(dump)
    assert isinstance(restored, ExactMatch)
    assert restored.name == "ExactMatch"
    assert restored.kind == ScorerKind.THIRD_PARTY

    fb = restored(outputs="Paris", expectations={"expected_output": "Paris"})
    assert fb.value == 1.0


def test_ragas_scorer_serialization_round_trip_preserves_register_name():
    scorer = ExactMatch()
    renamed = scorer._create_copy()
    renamed.name = "exact_match_v1"
    dump = renamed.model_dump()
    # metric_name stays bound to the RAGAS class, not the registered name.
    assert dump["third_party_scorer_data"]["metric_name"] == "ExactMatch"

    restored = Scorer.model_validate(dump)
    assert restored.name == "exact_match_v1"
    assert isinstance(restored, ExactMatch)


def test_ragas_scorer_llm_metric_serialization_round_trip():
    scorer = Faithfulness(model="openai:/gpt-4o")
    dump = scorer.model_dump()
    assert dump["third_party_scorer_data"]["metric_name"] == "Faithfulness"
    assert dump["third_party_scorer_data"]["model"] == "openai:/gpt-4o"

    restored = Scorer.model_validate(dump)
    assert isinstance(restored, Faithfulness)
    assert restored._model == "openai:/gpt-4o"


def test_ragas_scorer_align_not_supported():
    scorer = get_scorer("ExactMatch")

    with pytest.raises(MlflowException, match="'align\\(\\)' is not supported"):
        scorer.align()


def test_ragas_scorer_kind_property_with_llm_metric():
    scorer = Faithfulness()
    assert scorer.kind == ScorerKind.THIRD_PARTY


@pytest.mark.parametrize(
    ("scorer_factory", "expected_class"),
    [
        (lambda: ExactMatch(), "Ragas:ExactMatch"),
        (lambda: get_scorer("ExactMatch"), "Ragas:ExactMatch"),
    ],
    ids=["direct_instantiation", "get_scorer"],
)
def test_ragas_scorer_telemetry_direct_call(
    enable_telemetry_in_tests,
    mock_requests,
    mock_telemetry_client,
    scorer_factory,
    expected_class,
):
    ragas_scorer = scorer_factory()

    with patch.object(ragas_scorer._metric, "ascore", make_mock_ascore(1.0)):
        result = ragas_scorer(
            inputs="What is MLflow?",
            outputs="MLflow is a platform",
            expectations={"expected_output": "MLflow is a platform"},
        )

    assert result.value == 1.0

    mock_telemetry_client.flush()

    validate_telemetry_record(
        mock_telemetry_client,
        mock_requests,
        ScorerCallEvent.name,
        {
            "scorer_class": expected_class,
            "scorer_kind": "third_party",
            "scope": "trace",
            "callsite": "direct_scorer_call",
            "has_feedback_error": False,
        },
    )


@pytest.mark.parametrize(
    ("scorer_factory", "expected_class"),
    [
        (lambda: ExactMatch(), "Ragas:ExactMatch"),
        (lambda: get_scorer("ExactMatch"), "Ragas:ExactMatch"),
    ],
    ids=["direct_instantiation", "get_scorer"],
)
def test_ragas_scorer_telemetry_in_genai_evaluate(
    enable_telemetry_in_tests,
    mock_requests,
    mock_telemetry_client,
    scorer_factory,
    expected_class,
):
    ragas_scorer = scorer_factory()

    data = [
        {
            "inputs": {"question": "What is MLflow?"},
            "outputs": "MLflow is a platform",
            "expectations": {"expected_output": "MLflow is a platform"},
        }
    ]

    with patch.object(ragas_scorer._metric, "ascore", make_mock_ascore(1.0)):
        mlflow.genai.evaluate(data=data, scorers=[ragas_scorer])

    validate_telemetry_record(
        mock_telemetry_client,
        mock_requests,
        GenAIEvaluateEvent.name,
        {
            "predict_fn_provided": False,
            "scorer_info": [
                {"class": expected_class, "kind": "third_party", "scope": "trace"},
            ],
            "eval_data_type": "list[dict]",
            "eval_data_size": 1,
            "eval_data_provided_fields": ["expectations", "inputs", "outputs"],
        },
    )


@pytest.mark.parametrize(
    ("scorer_class", "expectations", "sample_assertion"),
    [
        (
            ToolCallAccuracy,
            {
                "expected_tool_calls": [
                    {"name": "weather_check", "arguments": {"location": "Paris"}},
                ]
            },
            lambda sample: sample.reference_tool_calls is not None,
        ),
        (
            TopicAdherence,
            {"reference_topics": ["machine learning", "data science"]},
            lambda sample: sample.reference_topics == ["machine learning", "data science"],
        ),
        (
            AgentGoalAccuracyWithReference,
            {"expected_output": "Table booked at a Chinese restaurant for 8pm"},
            lambda sample: sample.reference == "Table booked at a Chinese restaurant for 8pm",
        ),
    ],
)
def test_agentic_scorer_with_expectations(scorer_class, expectations, sample_assertion):
    scorer = scorer_class()

    async def mock_ascore(sample):
        assert sample_assertion(sample)
        return 0.9

    with patch.object(scorer._metric, "ascore", mock_ascore):
        result = scorer(expectations=expectations)

    assert isinstance(result, Feedback)
    assert result.name == scorer_class.metric_name


# --- Model adapter tests ---


def test_gateway_ragas_llm_generate():
    from mlflow.genai.scorers.llm_backend import ScorerLLMClient
    from mlflow.genai.scorers.ragas.models import MlflowRagasLLM

    class TestOutput(BaseModel):
        score: int
        reason: str

    with patch("mlflow.genai.scorers.llm_backend._get_provider_instance") as mock_gpi:
        adapter = MlflowRagasLLM(ScorerLLMClient("openai:/gpt-4"))
    mock_gpi.assert_called_once()

    with patch(
        "mlflow.genai.scorers.llm_backend._call_llm_provider_api",
        return_value='{"score": 5, "reason": "Excellent"}',
    ) as mock_call:
        result = adapter.generate("Rate this", response_model=TestOutput)

    assert isinstance(result, TestOutput)
    assert result.score == 5
    assert result.reason == "Excellent"
    mock_call.assert_called_once()


def test_gateway_ragas_llm_get_model_name():
    from mlflow.genai.scorers.llm_backend import ScorerLLMClient
    from mlflow.genai.scorers.ragas.models import MlflowRagasLLM

    with patch("mlflow.genai.scorers.llm_backend._get_provider_instance") as mock_gpi:
        adapter = MlflowRagasLLM(ScorerLLMClient("anthropic:/claude-3"))
    mock_gpi.assert_called_once()
    assert adapter.get_model_name() == "anthropic/claude-3"


@pytest.mark.parametrize(
    ("model_uri", "env_var"),
    [
        ("openai:/gpt-4", "OPENAI_API_KEY"),
        ("anthropic:/claude-3", "ANTHROPIC_API_KEY"),
    ],
)
def test_create_ragas_model_uses_gateway_for_supported_providers(model_uri, env_var, monkeypatch):
    from mlflow.genai.scorers.ragas.models import MlflowRagasLLM, create_ragas_model

    monkeypatch.setenv(env_var, "test-key")
    model = create_ragas_model(model_uri)
    assert isinstance(model, MlflowRagasLLM)


def test_create_ragas_model_falls_back_to_litellm_for_unsupported_provider():
    pytest.importorskip("litellm")
    from ragas.llms.litellm_llm import LiteLLMStructuredLLM

    from mlflow.genai.scorers.ragas.models import create_ragas_model

    model = create_ragas_model("some_unknown:/model")
    assert isinstance(model, LiteLLMStructuredLLM)


def test_create_ragas_model_uses_gateway_for_gateway_uri():
    from mlflow.genai.scorers.ragas.models import MlflowRagasLLM, create_ragas_model

    with patch("mlflow.genai.scorers.llm_backend._get_provider_instance"):
        model = create_ragas_model("gateway:/my-endpoint")

    assert isinstance(model, MlflowRagasLLM)


def test_create_ragas_model_uses_databricks_for_bare_uri():
    from mlflow.genai.scorers.ragas.models import MlflowRagasLLM, create_ragas_model

    model = create_ragas_model("databricks")
    assert isinstance(model, MlflowRagasLLM)


@pytest.mark.parametrize("provider", ["cohere", "mosaicml", "palm"])
def test_create_ragas_model_registered_but_unsupported_falls_back_to_litellm(provider):
    pytest.importorskip("litellm")
    from ragas.llms.litellm_llm import LiteLLMStructuredLLM

    from mlflow.genai.scorers.ragas.models import create_ragas_model

    model = create_ragas_model(f"{provider}:/my-model")
    assert isinstance(model, LiteLLMStructuredLLM)


def test_high_level_scorer_call_chain():
    """Exercises the full call chain as recommended in docs/blogs:
    Faithfulness(model=...) → scorer(inputs=..., outputs=..., expectations=...)
    """
    scorer = Faithfulness(model="openai:/gpt-4", threshold=0.7)

    with patch.object(scorer._metric, "ascore", make_mock_ascore(0.9)):
        feedback = scorer(
            inputs="What is MLflow?",
            outputs="MLflow is an open-source platform.",
            expectations={"context": "MLflow is an open-source platform for ML."},
        )

    assert isinstance(feedback, Feedback)
    assert feedback.name == "Faithfulness"
    assert feedback.value == CategoricalRating.YES
    assert feedback.source.source_type == AssessmentSourceType.LLM_JUDGE
    assert feedback.source.source_id == "openai:/gpt-4"
