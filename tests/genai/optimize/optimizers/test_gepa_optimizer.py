import json
import sys
import weakref
from collections import deque
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest
import requests

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.genai.optimize.optimizers.gepa_optimizer import (
    GepaPromptOptimizer,
    _ReflectionCallTracker,
    _TrackedReflectionStrategy,
)
from mlflow.genai.optimize.types import EvaluationResultRecord, PromptOptimizerOutput
from mlflow.genai.utils.llm_utils import _call_llm
from mlflow.protos.databricks_pb2 import REQUEST_LIMIT_EXCEEDED


@pytest.fixture
def sample_train_data():
    return [
        {
            "inputs": {"question": "What is 2+2?"},
            "outputs": "4",
        },
        {
            "inputs": {"question": "What is the capital of France?"},
            "outputs": "Paris",
        },
        {
            "inputs": {"question": "What is 3*3?"},
            "outputs": "9",
        },
        {
            "inputs": {"question": "What color is the sky?"},
            "outputs": "Blue",
        },
    ]


@pytest.fixture
def sample_target_prompts():
    return {
        "system_prompt": "You are a helpful assistant.",
        "instruction": "Answer the following question: {{question}}",
    }


@pytest.fixture
def mock_eval_fn():
    def eval_fn(candidate_prompts: dict[str, str], dataset: list[dict[str, Any]]):
        return [
            EvaluationResultRecord(
                inputs=record["inputs"],
                outputs="outputs",
                expectations=record["outputs"],
                score=0.8,
                trace={"info": "mock trace"},
                rationales={"score": "mock rationale"},
                individual_scores={"accuracy": 0.9, "relevance": 0.7},
            )
            for record in dataset
        ]

    return eval_fn


def test_gepa_optimizer_initialization():
    optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")
    assert optimizer.reflection_model == "openai:/gpt-4o"
    assert optimizer.max_metric_calls == 100
    assert optimizer.display_progress_bar is False
    assert optimizer.gepa_kwargs == {}


def test_gepa_optimizer_initialization_with_custom_params():
    optimizer = GepaPromptOptimizer(
        reflection_model="openai:/gpt-4o",
        max_metric_calls=100,
        display_progress_bar=True,
    )
    assert optimizer.reflection_model == "openai:/gpt-4o"
    assert optimizer.max_metric_calls == 100
    assert optimizer.display_progress_bar is True
    assert optimizer.gepa_kwargs == {}


def test_gepa_optimizer_initialization_with_gepa_kwargs():
    gepa_kwargs_example = {"foo": "bar"}
    optimizer = GepaPromptOptimizer(
        reflection_model="openai:/gpt-4o",
        gepa_kwargs=gepa_kwargs_example,
    )
    assert optimizer.reflection_model == "openai:/gpt-4o"
    assert optimizer.max_metric_calls == 100
    assert optimizer.display_progress_bar is False
    assert optimizer.gepa_kwargs == gepa_kwargs_example


def test_gepa_optimizer_optimize(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    mock_gepa_module = MagicMock()
    mock_lm_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
        "gepa.lm": mock_lm_module,
    }
    mock_result = Mock()
    mock_result.best_candidate = {
        "system_prompt": "You are a highly skilled assistant.",
        "instruction": "Please answer this question carefully: {{question}}",
    }
    mock_result.val_aggregate_scores = [0.5, 0.6, 0.8, 0.9]  # Mock scores for testing
    mock_result.val_aggregate_subscores = [
        {"accuracy": 0.4, "relevance": 0.6},  # Initial (index 0)
        {"accuracy": 0.5, "relevance": 0.7},  # Index 1
        {"accuracy": 0.7, "relevance": 0.9},  # Index 2
        {"accuracy": 0.85, "relevance": 0.95},  # Final best (index 3, max score)
    ]
    mock_gepa_module.optimize.return_value = mock_result
    mock_gepa_module.EvaluationBatch = MagicMock()
    optimizer = GepaPromptOptimizer(
        reflection_model="openai:/gpt-4o-mini", max_metric_calls=50, display_progress_bar=True
    )

    with patch.dict(sys.modules, mock_modules):
        result = optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=sample_train_data,
            target_prompts=sample_target_prompts,
        )

    # Verify result
    assert isinstance(result, PromptOptimizerOutput)
    assert result.optimized_prompts == mock_result.best_candidate
    assert "system_prompt" in result.optimized_prompts
    assert "instruction" in result.optimized_prompts
    # Verify aggregated scores are extracted
    assert result.initial_eval_score == 0.5  # First score
    assert result.final_eval_score == 0.9  # Max score
    # Verify per-scorer scores are extracted
    assert result.initial_eval_score_per_scorer == {"accuracy": 0.4, "relevance": 0.6}
    assert result.final_eval_score_per_scorer == {"accuracy": 0.85, "relevance": 0.95}

    # Verify GEPA was called with correct parameters
    mock_gepa_module.optimize.assert_called_once()
    call_kwargs = mock_gepa_module.optimize.call_args.kwargs

    assert call_kwargs["seed_candidate"] == sample_target_prompts
    assert call_kwargs["adapter"] is not None
    assert call_kwargs["max_metric_calls"] == 50
    mock_lm_module.LM.assert_called_once_with("openai/gpt-4o-mini")
    mock_lm_module.LM.return_value.return_value = "Improved instruction"
    assert call_kwargs["reflection_lm"]("Reflect on these examples") == "Improved instruction"
    assert call_kwargs["display_progress_bar"] is True
    assert len(call_kwargs["trainset"]) == 4


def test_gepa_optimizer_optimize_with_custom_reflection_model(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    mock_gepa_module = MagicMock()
    mock_lm_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
        "gepa.lm": mock_lm_module,
    }
    mock_result = Mock()
    mock_result.best_candidate = sample_target_prompts
    mock_result.val_aggregate_scores = []
    mock_result.val_aggregate_subscores = None
    mock_gepa_module.optimize.return_value = mock_result
    mock_gepa_module.EvaluationBatch = MagicMock()

    optimizer = GepaPromptOptimizer(
        reflection_model="anthropic:/claude-3-5-sonnet-20241022",
    )

    with patch.dict(sys.modules, mock_modules):
        optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=sample_train_data,
            target_prompts=sample_target_prompts,
        )

    mock_lm_module.LM.assert_called_once_with("anthropic/claude-3-5-sonnet-20241022")


def test_gepa_optimizer_optimize_with_custom_gepa_params(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    mock_gepa_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
    }
    mock_result = Mock()
    mock_result.best_candidate = sample_target_prompts
    mock_result.val_aggregate_scores = []
    mock_result.val_aggregate_subscores = None
    mock_gepa_module.optimize.return_value = mock_result
    mock_gepa_module.EvaluationBatch = MagicMock()

    optimizer = GepaPromptOptimizer(
        reflection_model="openai:/gpt-4o-mini", gepa_kwargs={"foo": "bar"}
    )

    with patch.dict(sys.modules, mock_modules):
        optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=sample_train_data,
            target_prompts=sample_target_prompts,
        )

    call_kwargs = mock_gepa_module.optimize.call_args.kwargs
    assert call_kwargs["foo"] == "bar"


def test_gepa_optimizer_optimize_model_name_parsing(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    mock_gepa_module = MagicMock()
    mock_lm_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
        "gepa.lm": mock_lm_module,
    }
    mock_result = Mock()
    mock_result.best_candidate = sample_target_prompts
    mock_result.val_aggregate_scores = []
    mock_result.val_aggregate_subscores = None
    mock_gepa_module.optimize.return_value = mock_result
    mock_gepa_module.EvaluationBatch = MagicMock()

    optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")

    with patch.dict(sys.modules, mock_modules):
        optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=sample_train_data,
            target_prompts=sample_target_prompts,
        )

    mock_lm_module.LM.assert_called_once_with("openai/gpt-4o")


def test_gepa_optimizer_import_error(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    with patch.dict("sys.modules", {"gepa": None}):
        optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")

        with pytest.raises(ImportError, match="GEPA >= 0.0.26 is required"):
            optimizer.optimize(
                eval_fn=mock_eval_fn,
                train_data=sample_train_data,
                target_prompts=sample_target_prompts,
            )


def test_gepa_optimizer_requires_train_data(
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    from mlflow.exceptions import MlflowException

    optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")

    with pytest.raises(
        MlflowException,
        match="GEPA optimizer requires `train_data` to be provided",
    ):
        optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=[],
            target_prompts=sample_target_prompts,
        )


def test_gepa_optimizer_single_record_dataset(
    sample_target_prompts: dict[str, str], mock_eval_fn: Any
):
    single_record_data = [
        {
            "inputs": {"question": "What is 2+2?"},
            "outputs": "4",
        }
    ]

    mock_gepa_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
    }
    mock_result = Mock()
    mock_result.best_candidate = sample_target_prompts
    mock_result.val_aggregate_scores = []
    mock_result.val_aggregate_subscores = None
    mock_gepa_module.optimize.return_value = mock_result
    mock_gepa_module.EvaluationBatch = MagicMock()

    optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")

    with patch.dict(sys.modules, mock_modules):
        optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=single_record_data,
            target_prompts=sample_target_prompts,
        )

    call_kwargs = mock_gepa_module.optimize.call_args.kwargs
    assert len(call_kwargs["trainset"]) == 1


def test_gepa_optimizer_custom_adapter_evaluate(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    mock_gepa_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
    }
    mock_result = Mock()
    mock_result.best_candidate = sample_target_prompts
    mock_result.val_aggregate_scores = []
    mock_result.val_aggregate_subscores = None
    mock_gepa_module.optimize.return_value = mock_result
    mock_gepa_module.EvaluationBatch = MagicMock()

    optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")

    with patch.dict(sys.modules, mock_modules):
        result = optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=sample_train_data,
            target_prompts=sample_target_prompts,
        )

    call_kwargs = mock_gepa_module.optimize.call_args.kwargs
    assert "adapter" in call_kwargs
    assert call_kwargs["adapter"] is not None
    assert result.optimized_prompts == sample_target_prompts


def test_make_reflective_dataset_with_traces(
    sample_target_prompts: dict[str, str], mock_eval_fn: Any
):
    mock_gepa_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
    }
    mock_gepa_module.EvaluationBatch = MagicMock()
    mock_gepa_module.GEPAAdapter = object
    optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")

    with patch.dict(sys.modules, mock_modules):
        captured_adapter = None

        def mock_optimize_fn(**kwargs):
            nonlocal captured_adapter
            captured_adapter = kwargs["adapter"]
            mock_result = Mock()
            mock_result.best_candidate = sample_target_prompts
            mock_result.val_aggregate_scores = []
            mock_result.val_aggregate_subscores = None
            return mock_result

        mock_gepa_module.optimize = mock_optimize_fn

        # Call optimize to create the inner adapter
        optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=[{"inputs": {"question": "test"}, "outputs": "test"}],
            target_prompts=sample_target_prompts,
        )

    # Now test make_reflective_dataset with the captured adapter
    mock_trace = Mock()
    mock_span1 = Mock()
    mock_span1.name = "llm_call"
    mock_span1.inputs = {"prompt": "What is 2+2?"}
    mock_span1.outputs = {"response": "4"}

    mock_span2 = Mock()
    mock_span2.name = "retrieval"
    mock_span2.inputs = {"query": "math"}
    mock_span2.outputs = {"documents": ["doc1", "doc2"]}

    mock_trace.data.spans = [mock_span1, mock_span2]

    # Create mock trajectories
    mock_trajectory1 = Mock()
    mock_trajectory1.trace = mock_trace
    mock_trajectory1.inputs = {"question": "What is 2+2?"}
    mock_trajectory1.outputs = "4"
    mock_trajectory1.expectations = {"expected_response": "4"}

    mock_trajectory2 = Mock()
    mock_trajectory2.trace = None
    mock_trajectory2.inputs = {"question": "What is the capital of France?"}
    mock_trajectory2.outputs = "Paris"
    mock_trajectory2.expectations = {"expected_response": "Paris"}

    # Create mock evaluation batch
    mock_eval_batch = Mock()
    mock_eval_batch.trajectories = [mock_trajectory1, mock_trajectory2]
    mock_eval_batch.scores = [0.9, 0.7]

    # Test make_reflective_dataset
    candidate = {"system_prompt": "You are helpful"}
    components_to_update = ["system_prompt", "instruction"]

    result = captured_adapter.make_reflective_dataset(
        candidate, mock_eval_batch, components_to_update
    )

    # Verify result structure
    assert isinstance(result, dict)
    assert "system_prompt" in result
    assert "instruction" in result

    system_data = result["system_prompt"]
    assert len(system_data) == 2
    assert system_data[0]["component_name"] == "system_prompt"
    assert all("current_text" not in record for record in system_data)
    assert system_data[0]["score"] == 0.9
    assert system_data[0]["inputs"] == {"question": "What is 2+2?"}
    assert system_data[0]["outputs"] == "4"
    assert system_data[0]["expectations"] == {"expected_response": "4"}
    assert system_data[0]["index"] == 0

    # Verify trace spans
    assert len(system_data[0]["trace"]) == 2
    assert system_data[0]["trace"][0]["name"] == "llm_call"
    assert system_data[0]["trace"][0]["inputs"] == {"prompt": "What is 2+2?"}
    assert system_data[0]["trace"][0]["outputs"] == {"response": "4"}
    assert system_data[0]["trace"][1]["name"] == "retrieval"

    # Verify second record (no trace)
    assert system_data[1]["trace"] == []
    assert system_data[1]["score"] == 0.7
    assert system_data[1]["inputs"] == {"question": "What is the capital of France?"}
    assert system_data[1]["outputs"] == "Paris"
    assert system_data[1]["expectations"] == {"expected_response": "Paris"}


@pytest.mark.parametrize("enable_tracking", [True, False])
def test_gepa_optimizer_passes_use_mlflow(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
    enable_tracking: bool,
):
    mock_gepa_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
    }
    mock_result = Mock()
    mock_result.best_candidate = sample_target_prompts
    mock_result.val_aggregate_scores = []
    mock_result.val_aggregate_subscores = None
    mock_gepa_module.optimize.return_value = mock_result
    mock_gepa_module.EvaluationBatch = MagicMock()

    optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")

    with patch.dict(sys.modules, mock_modules):
        optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=sample_train_data,
            target_prompts=sample_target_prompts,
            enable_tracking=enable_tracking,
        )

    call_kwargs = mock_gepa_module.optimize.call_args.kwargs
    assert "use_mlflow" in call_kwargs
    assert call_kwargs["use_mlflow"] == enable_tracking


def test_gepa_optimizer_logs_prompt_candidates(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    mock_gepa_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
    }
    mock_gepa_module.EvaluationBatch = MagicMock()
    mock_gepa_module.GEPAAdapter = object

    optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")

    logged_artifacts = []
    logged_tables = []
    logged_metrics = []

    with patch.dict(sys.modules, mock_modules):
        captured_adapter = None

        def mock_optimize_fn(**kwargs):
            nonlocal captured_adapter
            captured_adapter = kwargs["adapter"]
            mock_result = Mock()
            mock_result.best_candidate = sample_target_prompts
            mock_result.val_aggregate_scores = [0.8]
            mock_result.val_aggregate_subscores = None
            return mock_result

        mock_gepa_module.optimize = mock_optimize_fn

        with mlflow.start_run():
            with (
                patch(
                    "mlflow.genai.optimize.optimizers.gepa_optimizer.mlflow.log_artifact"
                ) as mock_log_artifact,
                patch(
                    "mlflow.genai.optimize.optimizers.gepa_optimizer.mlflow.log_table"
                ) as mock_log_table,
                patch(
                    "mlflow.genai.optimize.optimizers.gepa_optimizer.mlflow.log_metrics"
                ) as mock_log_metrics,
            ):

                def capture_artifact(path, artifact_path=None):
                    with open(path) as f:
                        logged_artifacts.append({
                            "path": str(path),
                            "artifact_path": artifact_path,
                            "content": f.read(),
                        })

                def capture_table(data, artifact_file):
                    logged_tables.append({"data": data, "artifact_file": artifact_file})

                def capture_metrics(metrics, step=None):
                    logged_metrics.append({"metrics": metrics, "step": step})

                mock_log_artifact.side_effect = capture_artifact
                mock_log_table.side_effect = capture_table
                mock_log_metrics.side_effect = capture_metrics

                optimizer.optimize(
                    eval_fn=mock_eval_fn,
                    train_data=sample_train_data,
                    target_prompts=sample_target_prompts,
                    enable_tracking=True,
                )

                # First: minibatch evaluation (should NOT log any artifacts)
                minibatch = sample_train_data[:2]
                captured_adapter.evaluate(
                    minibatch, {"system_prompt": "Test"}, capture_traces=False
                )

                # Second: full dataset validation (should log artifacts)
                candidate = {"system_prompt": "Optimized prompt", "instruction": "New instruction"}
                captured_adapter.evaluate(sample_train_data, candidate, capture_traces=False)

    # Verify scores.json was logged
    scores_artifact = next((a for a in logged_artifacts if "scores.json" in a["path"]), None)
    assert scores_artifact is not None
    assert scores_artifact["artifact_path"] == "prompt_candidates/iteration_0"
    scores_content = json.loads(scores_artifact["content"])
    assert scores_content["aggregate"] == 0.8
    assert scores_content["per_scorer"] == {"accuracy": 0.9, "relevance": 0.7}

    # Verify prompt text files were logged
    prompt_artifacts = [a for a in logged_artifacts if a["path"].endswith(".txt")]
    assert len(prompt_artifacts) == 2  # system_prompt.txt and instruction.txt
    for a in prompt_artifacts:
        assert a["artifact_path"] == "prompt_candidates/iteration_0"
    prompt_contents = {Path(a["path"]).stem: a["content"] for a in prompt_artifacts}
    assert prompt_contents["system_prompt"] == "Optimized prompt"
    assert prompt_contents["instruction"] == "New instruction"

    # Verify eval results table was logged
    assert len(logged_tables) == 1
    table = logged_tables[0]
    assert table["artifact_file"] == "prompt_candidates/iteration_0/eval_results.json"
    data = table["data"]
    assert "inputs" in data
    assert "output" in data
    assert "expectation" in data
    assert "aggregate_score" in data
    assert "accuracy" in data
    assert "relevance" in data
    assert len(data["inputs"]) == len(sample_train_data)
    assert all(score == 0.9 for score in data["accuracy"])
    assert all(score == 0.7 for score in data["relevance"])

    # Verify metrics were logged with step for time progression
    assert len(logged_metrics) == 1
    metrics = logged_metrics[0]
    assert metrics["step"] == 0
    assert metrics["metrics"]["eval_score"] == 0.8
    assert metrics["metrics"]["eval_score.accuracy"] == 0.9
    assert metrics["metrics"]["eval_score.relevance"] == 0.7


@pytest.mark.parametrize(
    ("val_aggregate_scores", "val_aggregate_subscores", "expected"),
    [
        # No scores at all
        ([], None, (None, None, {}, {})),
        (None, None, (None, None, {}, {})),
        # Only aggregate scores, no subscores
        ([0.5, 0.7, 0.9], None, (0.5, 0.9, {}, {})),
        # Both aggregate and per-scorer scores
        (
            [0.5, 0.7, 0.9],
            [
                {"Correctness": 0.4, "Safety": 0.6},
                {"Correctness": 0.6, "Safety": 0.8},
                {"Correctness": 0.85, "Safety": 0.95},
            ],
            (0.5, 0.9, {"Correctness": 0.4, "Safety": 0.6}, {"Correctness": 0.85, "Safety": 0.95}),
        ),
        # Empty subscores dict at index 0
        (
            [0.5, 0.9],
            [{}, {"Correctness": 0.9}],
            (0.5, 0.9, {}, {"Correctness": 0.9}),
        ),
        # Best score not at last index
        (
            [0.5, 0.95, 0.8],
            [
                {"A": 0.4},
                {"A": 0.95},  # Best score at index 1
                {"A": 0.7},
            ],
            (0.5, 0.95, {"A": 0.4}, {"A": 0.95}),
        ),
    ],
)
def test_extract_eval_scores_per_scorer(val_aggregate_scores, val_aggregate_subscores, expected):
    optimizer = GepaPromptOptimizer(reflection_model="openai:/gpt-4o")
    mock_result = Mock()
    mock_result.val_aggregate_scores = val_aggregate_scores
    mock_result.val_aggregate_subscores = val_aggregate_subscores

    result = optimizer._extract_eval_scores(mock_result)
    assert result == expected


def test_gepa_optimizer_routes_gateway_reflection_model_through_the_gateway(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    from mlflow.gateway.constants import GatewayCaller

    mock_gepa_module = MagicMock()
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
    }
    mock_result = Mock()
    mock_result.best_candidate = sample_target_prompts
    mock_result.val_aggregate_scores = []
    mock_result.val_aggregate_subscores = None
    mock_gepa_module.optimize.return_value = mock_result
    mock_gepa_module.EvaluationBatch = MagicMock()

    optimizer = GepaPromptOptimizer(
        reflection_model="gateway:/my-endpoint",
        gepa_kwargs={"reflection_lm_kwargs": {"temperature": 0.2}},
    )

    with patch.dict(sys.modules, mock_modules):
        optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=sample_train_data,
            target_prompts=sample_target_prompts,
        )

    # LiteLLM cannot route a "gateway/<endpoint>" string, so GEPA gets a callable instead.
    reflection_lm = mock_gepa_module.optimize.call_args.kwargs["reflection_lm"]
    assert callable(reflection_lm)

    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = "Improved instruction"
    with patch("mlflow.genai.utils.llm_utils._call_llm", return_value=response) as mock_call:
        assert reflection_lm("Reflect on these examples") == "Improved instruction"

    args, kwargs = mock_call.call_args
    assert args == (
        "gateway:/my-endpoint",
        [{"role": "user", "content": "Reflect on these examples"}],
    )
    assert kwargs == {
        "inference_params": {"temperature": 0.2},
        "gateway_caller": GatewayCaller.PROMPT_OPTIMIZATION,
    }


def _run_gepa(
    sample_train_data,
    sample_target_prompts,
    mock_eval_fn,
    call_llm,
    *,
    reflection_model="gateway:/my-endpoint",
    best_candidate=None,
    iterations=2,
    gepa_kwargs=None,
    extra_modules=None,
    resumed_candidates=None,
    resumed_trace=None,
):
    mock_gepa_module = MagicMock()
    mock_result = Mock()
    mock_result.best_candidate = best_candidate or sample_target_prompts
    mock_result.val_aggregate_scores = []
    mock_result.val_aggregate_subscores = None
    gepa_kwargs = gepa_kwargs or {}
    # With `module_selector="all"`, GEPA reflects on all prompts in one reflection.
    if gepa_kwargs.get("module_selector") == "all":
        components = list(sample_target_prompts)
    else:
        components = list(sample_target_prompts)[:1]

    def fake_optimize(**kwargs):
        # Like GEPA: check the stop callbacks before each iteration. Log a failed reflection
        # and reflect again once in the same iteration. Evaluate the new candidate of a
        # reflection. A `reflection_strategy` or a `custom_candidate_proposer` replaces the
        # reflection model, and GEPA continues with the strategy that each reflection returns.
        strategy = kwargs.get("reflection_strategy")
        proposer = kwargs.get("custom_candidate_proposer")
        state = SimpleNamespace(
            program_candidates=resumed_candidates or [sample_target_prompts],
            full_program_trace=list(resumed_trace or []),
        )

        def reflect():
            nonlocal strategy
            if strategy is not None:
                proposal, strategy = strategy.reflect(sample_target_prompts, {}, components)
                return proposal.new_texts
            if proposer is not None:
                return proposer(sample_target_prompts, {}, components)
            return {
                name: kwargs["reflection_lm"]("Reflect on these examples") for name in components
            }

        for _ in range(iterations):
            if any(stop(state) for stop in kwargs.get("stop_callbacks", [])):
                break
            state.full_program_trace.append({})
            for _attempt in range(2):
                try:
                    new_texts = reflect()
                except Exception:
                    continue
                kwargs["adapter"].evaluate(sample_train_data[:1], sample_target_prompts | new_texts)
                state.full_program_trace[-1]["new_subsample_scores"] = [0.8]
                break
        return mock_result

    mock_gepa_module.optimize.side_effect = fake_optimize
    mock_gepa_module.EvaluationBatch = MagicMock()
    # The real adapter records each new candidate, so it must not be a mock.
    mock_gepa_module.GEPAAdapter = object
    mock_modules = {
        "gepa": mock_gepa_module,
        "gepa.core": MagicMock(),
        "gepa.core.adapter": MagicMock(),
        **(extra_modules or {}),
    }
    optimizer = GepaPromptOptimizer(reflection_model=reflection_model, gepa_kwargs=gepa_kwargs)
    with (
        patch.dict(sys.modules, mock_modules),
        patch("mlflow.genai.utils.llm_utils._call_llm", side_effect=call_llm),
    ):
        result = optimizer.optimize(
            eval_fn=mock_eval_fn,
            train_data=sample_train_data,
            target_prompts=sample_target_prompts,
        )
    return result, mock_gepa_module


def _reflection_response(content):
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = content
    return response


_BUDGET_REJECTION = MlflowException(
    "Budget limit exceeded. Request rejected.", error_code=REQUEST_LIMIT_EXCEEDED
)


def test_gepa_optimizer_raises_when_no_gateway_reflection_call_succeeds(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    with pytest.raises(MlflowException, match="GEPA made no new prompt") as exc_info:
        _run_gepa(
            sample_train_data, sample_target_prompts, mock_eval_fn, call_llm=_BUDGET_REJECTION
        )

    assert "the reflection model 'gateway:/my-endpoint' failed" in str(exc_info.value)
    assert "Budget limit exceeded" in str(exc_info.value)
    assert exc_info.value.error_code == "REQUEST_LIMIT_EXCEEDED"


def test_gepa_optimizer_keeps_the_http_status_of_a_litellm_rejection(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    # Like `litellm.RateLimitError`, which LiteLLM raises when the gateway rejects a request.
    class RateLimitError(Exception):
        status_code = 429

    with pytest.raises(MlflowException, match="GEPA made no new prompt") as exc_info:
        _run_gepa(
            sample_train_data,
            sample_target_prompts,
            mock_eval_fn,
            call_llm=RateLimitError("Budget limit exceeded. Request rejected."),
        )

    assert exc_info.value.get_http_status_code() == 429


def test_gepa_optimizer_keeps_gateway_rejection_status_without_litellm(
    monkeypatch, sample_train_data, sample_target_prompts, mock_eval_fn
):
    monkeypatch.setenv("MLFLOW_GATEWAY_URI", "http://127.0.0.1:5000")
    response = requests.Response()
    response.status_code = 429
    response._content = b'{"error": "Budget limit exceeded"}'

    with (
        patch("mlflow.genai.utils.llm_utils._is_litellm_available", return_value=False),
        patch("requests.post", return_value=response) as post,
        pytest.raises(MlflowException, match="Budget limit exceeded") as exc_info,
    ):
        _run_gepa(
            sample_train_data,
            sample_target_prompts,
            mock_eval_fn,
            call_llm=partial(_call_llm, num_retries=0),
        )

    post.assert_called()
    assert exc_info.value.get_http_status_code() == 429


@pytest.mark.parametrize(
    "choices",
    [[], [Mock(message=Mock(content=None))], [Mock(message=Mock(content="\n"))]],
)
def test_gepa_optimizer_raises_when_gateway_reflection_returns_no_content(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
    choices: list[Any],
):
    response = Mock()
    response.choices = choices

    with pytest.raises(MlflowException, match="returned no content"):
        _run_gepa(
            sample_train_data,
            sample_target_prompts,
            mock_eval_fn,
            call_llm=lambda *a, **k: response,
        )


def test_gepa_optimizer_tolerates_some_failed_gateway_reflection_calls(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    call_llm = Mock(
        side_effect=[
            MlflowException("Temporarily unavailable"),
            _reflection_response("Improved instruction"),
        ]
    )

    result, _ = _run_gepa(
        sample_train_data, sample_target_prompts, mock_eval_fn, call_llm=call_llm, iterations=1
    )

    assert call_llm.call_count == 2
    assert result.optimized_prompts == sample_target_prompts


def test_gepa_optimizer_raises_when_every_reflection_has_a_failed_call(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    # The call for the first prompt succeeds, and the call for the second prompt fails, so
    # GEPA drops each proposal.
    call_llm = Mock(side_effect=[_reflection_response("Improved"), _BUDGET_REJECTION] * 10)

    with pytest.raises(MlflowException, match="GEPA made no new prompt"):
        _run_gepa(
            sample_train_data,
            sample_target_prompts,
            mock_eval_fn,
            call_llm=call_llm,
            iterations=10,
            gepa_kwargs={"module_selector": "all"},
        )

    # 2 reflections in each of 2 iterations, then the stop callback stops GEPA.
    assert call_llm.call_count == 8


def test_gepa_optimizer_keeps_resumed_candidates_when_gateway_reflection_fails(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    resumed_best = {
        name: f"{template} Be concise." for name, template in sample_target_prompts.items()
    }

    result, _ = _run_gepa(
        sample_train_data,
        sample_target_prompts,
        mock_eval_fn,
        call_llm=_BUDGET_REJECTION,
        best_candidate=resumed_best,
    )

    assert result.optimized_prompts == resumed_best


def test_gepa_optimizer_stops_gepa_when_reflections_fail_before_a_new_candidate(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    call_llm = Mock(side_effect=_BUDGET_REJECTION)

    with pytest.raises(MlflowException, match="GEPA made no new prompt"):
        _run_gepa(
            sample_train_data,
            sample_target_prompts,
            mock_eval_fn,
            call_llm=call_llm,
            iterations=10,
        )

    # 2 failed calls in each of 2 iterations, then the stop callback stops GEPA.
    assert call_llm.call_count == 4


@pytest.mark.parametrize("history", ["candidates", "evaluations"])
def test_gepa_optimizer_keeps_resumed_progress_when_seed_is_best(
    sample_train_data, sample_target_prompts, mock_eval_fn, history
):
    call_llm = Mock(side_effect=_BUDGET_REJECTION)
    result, _ = _run_gepa(
        sample_train_data,
        sample_target_prompts,
        mock_eval_fn,
        call_llm=call_llm,
        iterations=10,
        resumed_candidates=(
            [sample_target_prompts, dict.fromkeys(sample_target_prompts, "Worse instruction")]
            if history == "candidates"
            else None
        ),
        resumed_trace=[{"new_subsample_scores": [0.5]}] if history == "evaluations" else None,
    )

    assert call_llm.call_count == 20
    assert result.optimized_prompts == sample_target_prompts


def test_gepa_optimizer_keeps_a_successful_unchanged_proposal(
    sample_train_data, sample_target_prompts, mock_eval_fn
):
    original_template = next(iter(sample_target_prompts.values()))
    call_llm = Mock(
        side_effect=[_reflection_response(original_template)] + [_BUDGET_REJECTION] * 18
    )

    result, _ = _run_gepa(
        sample_train_data,
        sample_target_prompts,
        mock_eval_fn,
        call_llm=call_llm,
        iterations=10,
    )

    assert call_llm.call_count == 19
    assert result.optimized_prompts == sample_target_prompts


def test_gepa_optimizer_checks_progress_when_user_callback_stops_the_run(
    sample_train_data, sample_target_prompts, mock_eval_fn
):
    call_llm = Mock(side_effect=[_BUDGET_REJECTION, _reflection_response("Improved instruction")])
    user_stopper = Mock(side_effect=[False, True])

    result, _ = _run_gepa(
        sample_train_data,
        sample_target_prompts,
        mock_eval_fn,
        call_llm=call_llm,
        gepa_kwargs={"stop_callbacks": user_stopper},
    )

    assert call_llm.call_count == 2
    assert user_stopper.call_count == 2
    assert result.optimized_prompts == sample_target_prompts


@pytest.mark.parametrize("resume", [False, True])
def test_gepa_optimizer_keeps_unchanged_proposals_with_real_gepa(
    tmp_path, sample_train_data, resume
):
    pytest.importorskip("gepa")
    target_prompts = {"instruction": "Original instruction"}
    iterations_seen = []

    def evaluate(candidate, batch):
        return [
            EvaluationResultRecord(
                inputs=record["inputs"],
                outputs="answer",
                expectations=record["outputs"],
                score=0.5,
                trace=None,
                rationales={},
            )
            for record in batch
        ]

    def optimize(iterations):
        def stop(state):
            iterations_seen.append(len(state.full_program_trace))
            return iterations_seen[-1] >= iterations

        return GepaPromptOptimizer(
            reflection_model="gateway:/my-endpoint",
            gepa_kwargs={
                "run_dir": str(tmp_path / "gepa"),
                "reflection_minibatch_size": 1,
                "stop_callbacks": stop,
            },
        ).optimize(evaluate, sample_train_data, target_prompts, enable_tracking=False)

    response = _reflection_response(target_prompts["instruction"])
    if resume:
        with patch("mlflow.genai.utils.llm_utils._call_llm", return_value=response) as reflection:
            assert optimize(1).optimized_prompts == target_prompts
        assert reflection.call_count == 1

    responses = [_BUDGET_REJECTION] * 10
    if not resume:
        responses.insert(0, response)
    with patch("mlflow.genai.utils.llm_utils._call_llm", side_effect=responses) as reflection:
        result = optimize(6)

    # The completed no-op proposal is rejected by GEPA's strict acceptance rule, leaving the
    # seed best. Later failures must neither abort the run nor trigger MLflow's early stopper.
    assert result.optimized_prompts == target_prompts
    assert iterations_seen[-1] == 6
    assert reflection.call_count >= 5


def test_gepa_optimizer_does_not_stop_gepa_after_a_new_candidate(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    call_llm = Mock(
        side_effect=[_reflection_response("Improved instruction")] + [_BUDGET_REJECTION] * 18
    )

    result, _ = _run_gepa(
        sample_train_data,
        sample_target_prompts,
        mock_eval_fn,
        call_llm=call_llm,
        iterations=10,
    )

    # A run that made a new candidate can return a better prompt, so all 10 iterations run.
    assert call_llm.call_count == 19
    assert result.optimized_prompts == sample_target_prompts


@pytest.mark.parametrize("make_stop_callbacks", [lambda s: s, lambda s: deque([s])])
def test_gepa_optimizer_keeps_the_stop_callbacks_from_gepa_kwargs(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
    make_stop_callbacks: Callable[[Any], Any],
):
    user_stopper = Mock(return_value=False)

    _, mock_gepa_module = _run_gepa(
        sample_train_data,
        sample_target_prompts,
        mock_eval_fn,
        call_llm=lambda *a, **k: _reflection_response("Improved instruction"),
        gepa_kwargs={"stop_callbacks": make_stop_callbacks(user_stopper)},
    )

    stop_callbacks = mock_gepa_module.optimize.call_args.kwargs["stop_callbacks"]
    assert stop_callbacks[0] is user_stopper
    assert len(stop_callbacks) == 2
    user_stopper.assert_called()


def test_gepa_optimizer_raises_when_no_direct_reflection_call_succeeds(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    mock_lm_module = MagicMock()
    mock_lm_module.LM.return_value.side_effect = RuntimeError("Invalid API key")
    call_llm = Mock()

    with pytest.raises(MlflowException, match="GEPA made no new prompt") as exc_info:
        _run_gepa(
            sample_train_data,
            sample_target_prompts,
            mock_eval_fn,
            call_llm=call_llm,
            reflection_model="openai:/gpt-4o",
            gepa_kwargs={"reflection_lm_kwargs": {"temperature": 0.2}},
            extra_modules={"gepa.lm": mock_lm_module},
        )

    assert "the reflection model 'openai:/gpt-4o' failed" in str(exc_info.value)
    assert "Invalid API key" in str(exc_info.value)
    mock_lm_module.LM.assert_called_once_with("openai/gpt-4o", temperature=0.2)
    call_llm.assert_not_called()


def test_gepa_optimizer_raises_when_no_direct_reflection_call_succeeds_with_older_gepa(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    call_llm = Mock()
    # A `None` entry makes `import gepa.lm` fail, like GEPA before 0.1.2, even when the real
    # `gepa.lm` was imported earlier in the session.
    with patch("litellm.completion", side_effect=RuntimeError("Invalid API key")) as completion:
        with pytest.raises(MlflowException, match="Invalid API key"):
            _run_gepa(
                sample_train_data,
                sample_target_prompts,
                mock_eval_fn,
                call_llm=call_llm,
                reflection_model="openai:/gpt-4o",
                gepa_kwargs={"reflection_lm_kwargs": {"temperature": 0.2}},
                extra_modules={"gepa.lm": None},
            )

    completion.assert_called_with(
        model="openai/gpt-4o",
        messages=[{"role": "user", "content": "Reflect on these examples"}],
        num_retries=3,
        temperature=0.2,
    )
    call_llm.assert_not_called()


def test_reflection_call_tracker_exposes_the_cost_of_a_gepa_lm():
    gepa_lm = Mock(return_value="Improved instruction", total_cost=1.5)

    assert _ReflectionCallTracker("openai:/gpt-4o", gepa_lm).total_cost == 1.5
    # GEPA wraps a reflection model without `total_cost` to estimate its tokens.
    assert not hasattr(
        _ReflectionCallTracker("gateway:/x", lambda prompt: "Improved"), "total_cost"
    )


def test_reflection_call_tracker_records_batched_reflection_calls():
    gepa_lm = Mock(total_cost=0.0)
    error = RuntimeError("Invalid API key")
    gepa_lm.batch_complete.side_effect = error
    tracker = _ReflectionCallTracker("openai:/gpt-4o", gepa_lm)
    messages_list = [[{"role": "user", "content": "Reflect on these examples"}]] * 2

    with pytest.raises(RuntimeError, match="Invalid API key"):
        tracker.batch_complete(messages_list)
    assert tracker.failures == 1
    assert tracker.first_error is error

    gepa_lm.batch_complete.side_effect = None
    gepa_lm.batch_complete.return_value = ["Improved", "Improved"]
    assert tracker.batch_complete(messages_list) == ["Improved", "Improved"]
    assert tracker.failures == 1
    # GEPA sends one prompt at a time to a reflection model without `batch_complete`.
    assert not hasattr(
        _ReflectionCallTracker("gateway:/x", lambda prompt: "Improved"), "batch_complete"
    )


@pytest.mark.parametrize("contents", [["", "  "], ["", "Improved"]])
def test_reflection_call_tracker_fails_a_batch_with_an_empty_reflection(contents):
    gepa_lm = Mock(total_cost=0.0)
    gepa_lm.batch_complete.return_value = contents
    tracker = _ReflectionCallTracker("openai:/gpt-4o", gepa_lm)

    # GEPA would make an empty prompt from an empty reflection. After the error, GEPA reflects
    # again once for each candidate.
    with pytest.raises(MlflowException, match="returned no content"):
        tracker.batch_complete([[{"role": "user", "content": "Reflect"}]] * 2)
    assert tracker.failures == 1


def test_reflection_call_tracker_reports_the_request_error_of_a_failed_batch():
    # `litellm.batch_completion` returns a failed request as an exception, and GEPA's `LM`
    # then fails when it reads `choices` from it.
    request_error = RuntimeError("Connection error")
    gepa_lm = Mock(total_cost=0.0)
    gepa_lm.batch_complete.side_effect = AttributeError(
        "'RuntimeError' object has no attribute 'choices'", name="choices", obj=request_error
    )
    tracker = _ReflectionCallTracker("openai:/gpt-4o", gepa_lm)

    with pytest.raises(RuntimeError, match="Connection error"):
        tracker.batch_complete([[{"role": "user", "content": "Reflect"}]] * 2)
    assert tracker.first_error is request_error


def _stateful_strategy(outcomes):
    """
    A reflection strategy that returns a new strategy after each reflection, like GEPA's
    stateful reflectors. Each strategy reflects with the next outcome.
    """
    strategy = Mock(spec=["reflect"])

    def reflect(candidate, reflective_dataset, components_to_update):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome, _stateful_strategy(outcomes)

    strategy.reflect.side_effect = reflect
    return strategy


def test_tracked_reflection_strategy_records_the_strategies_that_it_returns():
    tracker = _ReflectionCallTracker("gateway:/my-endpoint", Mock())
    proposal = Mock()
    strategy = _TrackedReflectionStrategy(
        _stateful_strategy([proposal, RuntimeError("Invalid API key")]), tracker
    )

    result, next_strategy = strategy.reflect({}, {}, [])
    assert result is proposal
    assert tracker.failures == 0

    # GEPA reflects next with the returned strategy. Its failure must be recorded too.
    with pytest.raises(RuntimeError, match="Invalid API key"):
        next_strategy.reflect({}, {}, [])
    assert tracker.failures == 1
    assert str(tracker.first_error) == "Invalid API key"
    assert not hasattr(strategy, "reflect_many")


def test_tracked_reflection_strategy_records_batched_reflections():
    tracker = _ReflectionCallTracker("gateway:/my-endpoint", Mock())
    returned_strategy = Mock(spec=["reflect"])
    batch_strategy = Mock(spec=["reflect", "reflect_many"])
    batch_strategy.reflect_many.side_effect = [
        RuntimeError("Invalid API key"),
        [(Mock(), returned_strategy)],
    ]
    strategy = _TrackedReflectionStrategy(batch_strategy, tracker)

    with pytest.raises(RuntimeError, match="Invalid API key"):
        strategy.reflect_many([])
    assert tracker.failures == 1

    [(_, next_strategy)] = strategy.reflect_many([])
    assert isinstance(next_strategy, _TrackedReflectionStrategy)


def test_gepa_optimizer_raises_when_no_reflection_strategy_call_succeeds(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    call_llm = Mock()
    rejection = RuntimeError("Invalid API key")
    strategy = _stateful_strategy([rejection] * 4)

    with pytest.raises(MlflowException, match="Invalid API key") as exc_info:
        _run_gepa(
            sample_train_data,
            sample_target_prompts,
            mock_eval_fn,
            call_llm=call_llm,
            gepa_kwargs={"reflection_strategy": strategy},
        )

    assert "the `reflection_strategy` in `gepa_kwargs` failed" in str(exc_info.value)
    assert strategy.reflect.call_count == 4
    call_llm.assert_not_called()


def test_gepa_optimizer_keeps_the_result_of_a_reflection_strategy_that_works(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    call_llm = Mock()
    name = next(iter(sample_target_prompts))
    proposal = Mock(new_texts={name: "Improved instruction"})
    strategy = _stateful_strategy([RuntimeError("Invalid API key"), proposal])

    result, _ = _run_gepa(
        sample_train_data,
        sample_target_prompts,
        mock_eval_fn,
        call_llm=call_llm,
        iterations=1,
        gepa_kwargs={"reflection_strategy": strategy},
    )

    assert result.optimized_prompts == sample_target_prompts
    call_llm.assert_not_called()


def test_gepa_optimizer_raises_when_no_custom_candidate_proposer_call_succeeds(
    sample_train_data: list[dict[str, Any]],
    sample_target_prompts: dict[str, str],
    mock_eval_fn: Any,
):
    call_llm = Mock()
    proposer = Mock(side_effect=RuntimeError("Invalid API key"))

    with pytest.raises(MlflowException, match="Invalid API key") as exc_info:
        _run_gepa(
            sample_train_data,
            sample_target_prompts,
            mock_eval_fn,
            call_llm=call_llm,
            gepa_kwargs={"custom_candidate_proposer": proposer},
        )

    assert "the `custom_candidate_proposer` in `gepa_kwargs` failed" in str(exc_info.value)
    assert proposer.call_count == 4
    call_llm.assert_not_called()


def test_reflection_call_tracker_releases_the_local_variables_of_the_first_error():
    class Payload:
        pass

    payload_refs = []

    def failing_reflection_lm(prompt):
        payload = Payload()
        payload_refs.append(weakref.ref(payload))
        raise RuntimeError("Budget limit exceeded")

    tracker = _ReflectionCallTracker("gateway:/my-endpoint", failing_reflection_lm)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Budget limit exceeded"):
            tracker("Reflect on these examples")

    assert payload_refs[0]() is None
    assert tracker.first_error.__traceback__ is not None


def test_reflection_call_tracker_releases_the_local_variables_of_a_chained_error():
    class Payload:
        pass

    payload_refs = []

    def send_request(prompt):
        payload = Payload()
        payload_refs.append(weakref.ref(payload))
        raise ConnectionError("Connection reset")

    def failing_reflection_lm(prompt):
        # Like LiteLLM, raise a client error from the error of the request.
        try:
            send_request(prompt)
        except ConnectionError as e:
            raise RuntimeError("Budget limit exceeded") from e

    tracker = _ReflectionCallTracker("gateway:/my-endpoint", failing_reflection_lm)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Budget limit exceeded"):
            tracker("Reflect on these examples")

    assert payload_refs[0]() is None
    assert tracker.first_error.__cause__.__traceback__ is not None
