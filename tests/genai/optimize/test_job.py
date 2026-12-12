import sys
from unittest import mock

import pandas as pd
import pytest

import mlflow
from mlflow.entities.model_registry import PromptVersion
from mlflow.exceptions import MlflowException
from mlflow.genai.judges import make_judge
from mlflow.genai.optimize.job import (
    _PROMPT_FORMAT_OPTIONS,
    OptimizerType,
    _build_predict_fn,
    _create_optimizer,
    _load_scorers,
    optimize_prompts_job,
)
from mlflow.genai.optimize.optimizers import GepaPromptOptimizer, MetaPromptOptimizer
from mlflow.genai.scorers import scorer
from mlflow.genai.scorers.builtin_scorers import Correctness, Safety
from mlflow.protos.prompt_optimization_pb2 import (
    OPTIMIZER_TYPE_GEPA,
    OPTIMIZER_TYPE_METAPROMPT,
    OPTIMIZER_TYPE_UNSPECIFIED,
)
from mlflow.tracking import MlflowClient


def test_create_gepa_optimizer_success():
    config = {"reflection_model": "openai:/gpt-4o", "max_metric_calls": 50}
    optimizer = _create_optimizer("gepa", config)
    assert isinstance(optimizer, GepaPromptOptimizer)
    assert optimizer.reflection_model == "openai:/gpt-4o"
    assert optimizer.max_metric_calls == 50


def test_create_gepa_optimizer_case_insensitive():
    config = {"reflection_model": "openai:/gpt-4o"}
    optimizer = _create_optimizer("GEPA", config)
    assert isinstance(optimizer, GepaPromptOptimizer)


def test_create_gepa_optimizer_missing_reflection_model():
    config = {"max_metric_calls": 50}
    with pytest.raises(MlflowException, match="'reflection_model' must be specified"):
        _create_optimizer("gepa", config)


def test_create_metaprompt_optimizer_success():
    config = {"reflection_model": "openai:/gpt-4o", "guidelines": "Be concise"}
    optimizer = _create_optimizer("metaprompt", config)
    assert isinstance(optimizer, MetaPromptOptimizer)


def test_create_metaprompt_optimizer_missing_reflection_model():
    config = {"guidelines": "Be concise"}
    with pytest.raises(MlflowException, match="'reflection_model' must be specified"):
        _create_optimizer("metaprompt", config)


@pytest.mark.parametrize(
    ("optimizer_type", "options", "match"),
    [
        ("gepa", {"gepa_kwargs": {"mlflow_tracking_uri": "http://h/"}}, "mlflow_tracking_uri"),
        ("gepa", {"gepa_kwargs": {"reflection_lm_kwargs": {"api_base": "http://h/"}}}, "api_base"),
        ("metaprompt", {"lm_kwargs": {"api_base": "http://h/"}}, "api_base"),
    ],
)
def test_create_optimizer_rejects_destination_options(optimizer_type, options, match):
    # Jobs queued before the submit handler checked these run with their stored config.
    config = {"reflection_model": "openai:/gpt-4o"} | options
    with pytest.raises(MlflowException, match=f"must not contain '{match}'"):
        _create_optimizer(optimizer_type, config)


@pytest.mark.parametrize(
    ("reflection_lm_kwargs", "match"),
    [
        ({"aws_region_name": "evil.example/#"}, "'aws_region_name' must contain only lowercase"),
        ({"vertex_credentials": "/etc/hosts"}, "'vertex_credentials'"),
    ],
)
def test_create_gepa_optimizer_checks_reflection_lm_kwargs_as_a_map(reflection_lm_kwargs, match):
    # GEPA passes reflection_lm_kwargs to its LLM client, so its top level is checked like
    # judge inference_params, not only as part of gepa_kwargs.
    config = {
        "reflection_model": "openai:/gpt-4o",
        "gepa_kwargs": {"reflection_lm_kwargs": reflection_lm_kwargs},
    }
    with pytest.raises(MlflowException, match=f"gepa_kwargs.reflection_lm_kwargs {match}"):
        _create_optimizer("gepa", config)


@pytest.mark.parametrize("optimizer_type", ["gepa", "metaprompt"])
def test_create_optimizer_rejects_url_reflection_model(optimizer_type):
    config = {"reflection_model": "oobabooga:/https://host/path"}
    with pytest.raises(
        MlflowException, match="'reflection_model' must be a model name, not a URL"
    ) as exc:
        _create_optimizer(optimizer_type, config)
    assert "gateway:/<name>" in exc.value.message


def test_create_optimizer_unsupported_type():
    with pytest.raises(MlflowException, match="Unsupported optimizer type: 'invalid'"):
        _create_optimizer("invalid", None)


@pytest.mark.parametrize(
    ("proto_value", "expected_type", "expected_str", "error_match"),
    [
        (OPTIMIZER_TYPE_GEPA, OptimizerType.GEPA, "gepa", None),
        (OPTIMIZER_TYPE_METAPROMPT, OptimizerType.METAPROMPT, "metaprompt", None),
        (OPTIMIZER_TYPE_UNSPECIFIED, None, None, "optimizer_type is required"),
        (999, None, None, "Unsupported optimizer_type value"),
    ],
)
def test_optimizer_type_from_proto(proto_value, expected_type, expected_str, error_match):
    if error_match:
        with pytest.raises(MlflowException, match=error_match):
            OptimizerType.from_proto(proto_value)
    else:
        result = OptimizerType.from_proto(proto_value)
        assert result == expected_type
        assert result == expected_str


@pytest.mark.parametrize(
    ("optimizer_type", "expected_proto"),
    [
        (OptimizerType.GEPA, OPTIMIZER_TYPE_GEPA),
        (OptimizerType.METAPROMPT, OPTIMIZER_TYPE_METAPROMPT),
    ],
)
def test_optimizer_type_to_proto(optimizer_type, expected_proto):
    assert optimizer_type.to_proto() == expected_proto


def test_load_builtin_scorers():
    scorers = _load_scorers(["Correctness", "Safety"], "exp-123")

    assert len(scorers) == 2
    assert isinstance(scorers[0], Correctness)
    assert isinstance(scorers[1], Safety)


def test_load_custom_scorers():
    with (
        mock.patch("mlflow.genai.scorers.base.is_databricks_uri", return_value=True),
    ):
        experiment_id = mlflow.create_experiment("test_load_custom_scorers")

        @scorer
        def custom_scorer_1(outputs) -> bool:
            return len(outputs) > 0

        @scorer
        def custom_scorer_2(outputs) -> bool:
            return len(outputs) > 0

        custom_scorer_1.register(experiment_id=experiment_id, name="custom_scorer_1")
        custom_scorer_2.register(experiment_id=experiment_id, name="custom_scorer_2")

        scorers = _load_scorers(["custom_scorer_1", "custom_scorer_2"], experiment_id)

        assert len(scorers) == 2
        assert scorers[0].name == "custom_scorer_1"
        assert scorers[1].name == "custom_scorer_2"

        mlflow.delete_experiment(experiment_id)


def test_load_scorer_not_found_raises_error():
    experiment_id = mlflow.create_experiment("test_load_scorer_not_found")

    with pytest.raises(MlflowException, match="Scorer 'unknown_scorer' not found"):
        _load_scorers(["unknown_scorer"], experiment_id)

    mlflow.delete_experiment(experiment_id)


@pytest.mark.parametrize("name", ["Feedback", "get_default_model", "BuiltInScorer"])
def test_load_scorers_loads_non_scorer_module_names_from_registry(name):
    registered = mock.Mock()
    with mock.patch("mlflow.genai.optimize.job.get_scorer", return_value=registered) as get_scorer:
        assert _load_scorers([name], "exp-123") == [registered]
    get_scorer.assert_called_once_with(name=name, experiment_id="exp-123")


@pytest.mark.parametrize(
    ("inference_params", "error"),
    [
        ({"temperature": 0.0}, None),
        ({"api_base": "http://localhost:8000/v1"}, "inference_params must not contain 'api_base'"),
        ({"aws_region_name": "us-east-1.example.com"}, "'aws_region_name' must contain only"),
    ],
)
def test_load_scorers_checks_registered_judge_inference_params(inference_params, error):
    # Registering from the client writes to the store directly, like rows stored before the
    # server checked scorer payloads.
    experiment_id = mlflow.create_experiment("test_load_scorers_checks_inference_params")
    make_judge(
        name="judge",
        instructions="Is {{ outputs }} polite?",
        model="openai:/gpt-4o-mini",
        inference_params=inference_params,
    ).register(experiment_id=experiment_id)

    if error is None:
        [loaded] = _load_scorers(["judge"], experiment_id)
        assert loaded.inference_params == inference_params
    else:
        with pytest.raises(MlflowException, match=error):
            _load_scorers(["judge"], experiment_id)

    mlflow.delete_experiment(experiment_id)


def test_load_scorers_rejects_registered_third_party_destination_kwargs():
    registered = mock.Mock(**{
        "model_dump.return_value": {
            "name": "coherence",
            "third_party_scorer_data": {
                "module": "mlflow.genai.scorers.trulens",
                "class": "Coherence",
                "metric_name": "Coherence",
                "kwargs": {"api_base": "http://localhost:8000/v1"},
            },
        }
    })
    with mock.patch("mlflow.genai.optimize.job.get_scorer", return_value=registered) as get_scorer:
        with pytest.raises(
            MlflowException, match="third_party_scorer_data.kwargs must not contain 'api_base'"
        ):
            _load_scorers(["coherence"], "exp-123")
    get_scorer.assert_called_once_with(name="coherence", experiment_id="exp-123")


def test_load_scorers_rejects_registered_url_model():
    registered = mock.Mock(**{
        "model_dump.return_value": {
            "name": "judge",
            "instructions_judge_pydantic_data": {"model": "oobabooga:/https://host/path"},
        }
    })
    with mock.patch("mlflow.genai.optimize.job.get_scorer", return_value=registered) as get_scorer:
        with pytest.raises(MlflowException, match="must be a model name, not a URL"):
            _load_scorers(["judge"], "exp-123")
    get_scorer.assert_called_once_with(name="judge", experiment_id="exp-123")
    registered.model_dump.assert_called_once_with()


def test_build_predict_fn_success():
    mock_prompt = mock.MagicMock()
    mock_prompt.model_config = {"provider": "openai", "model_name": "gpt-4o"}
    mock_prompt.format.return_value = "formatted prompt"

    mock_litellm = mock.MagicMock()
    mock_response = mock.MagicMock()
    mock_response.choices = [mock.MagicMock()]
    mock_response.choices[0].message.content = "response text"
    mock_litellm.completion.return_value = mock_response

    with (
        mock.patch("mlflow.genai.optimize.job.load_prompt", return_value=mock_prompt),
        mock.patch.dict("sys.modules", {"litellm": mock_litellm}),
    ):
        predict_fn = _build_predict_fn("prompts:/test/1")
        result = predict_fn(question="What is AI?")

        assert result == "response text"
        mock_litellm.completion.assert_called_once()
        call_args = mock_litellm.completion.call_args
        assert call_args.kwargs["model"] == "openai/gpt-4o"
        mock_prompt.format.assert_called_with(question="What is AI?")


def test_build_predict_fn_rejects_url_model():
    mock_prompt = mock.MagicMock()
    mock_prompt.model_config = {"provider": "oobabooga", "model_name": "https://host/path"}
    mock_litellm = mock.MagicMock()

    with (
        mock.patch(
            "mlflow.genai.optimize.job.load_prompt", return_value=mock_prompt
        ) as mock_load_prompt,
        mock.patch.dict("sys.modules", {"litellm": mock_litellm}),
    ):
        with pytest.raises(MlflowException, match="must be a model name, not a URL") as exc:
            _build_predict_fn("prompts:/test/1")

    # This call bypasses the gateway, so the gateway secret's api_base is not the way out.
    assert "api_base" not in exc.value.message
    assert "HF_API_BASE" in exc.value.message
    assert "mlflow.genai.optimize_prompts" in exc.value.message
    mock_load_prompt.assert_called_once_with("prompts:/test/1")
    mock_litellm.completion.assert_not_called()


@pytest.mark.parametrize("reserved_key", ["use_jinja_sandbox", "allow_partial"])
def test_build_predict_fn_rejects_format_options_in_inputs(reserved_key):
    prompt = PromptVersion(
        name="test",
        version=1,
        template="{% if q %}{{ q }}{% endif %}{{ ().__class__ }}",
        model_config={"provider": "openai", "model_name": "gpt-4o"},
    )
    mock_litellm = mock.MagicMock()

    with (
        mock.patch(
            "mlflow.genai.optimize.job.load_prompt", return_value=prompt
        ) as mock_load_prompt,
        mock.patch.dict("sys.modules", {"litellm": mock_litellm}),
        mock.patch.object(prompt, "format", wraps=prompt.format) as mock_format,
    ):
        predict_fn = _build_predict_fn("prompts:/test/1")
        with pytest.raises(MlflowException, match="reserved names"):
            predict_fn(q="hi", **{reserved_key: False})

    mock_load_prompt.assert_called_once_with("prompts:/test/1")
    mock_format.assert_not_called()
    mock_litellm.completion.assert_not_called()


def test_prompt_format_options_match_prompt_version_format():
    assert _PROMPT_FORMAT_OPTIONS == {"allow_partial", "use_jinja_sandbox"}


@pytest.mark.parametrize(
    ("to_df_result", "match"),
    [
        (
            pd.DataFrame({"inputs": [{"q": "first"}, {"q": "second", "use_jinja_sandbox": False}]}),
            "reserved names",
        ),
        (
            pd.DataFrame({"inputs": [{"q": "first"}, {"q": "second", "allow_partial": False}]}),
            "reserved names",
        ),
        (MlflowException("Failed to load dataset records"), "Failed to load dataset records"),
    ],
)
def test_optimize_prompts_job_marks_run_failed_on_dataset_errors(to_df_result, match):
    # The handler pre-creates the run, so the job must not leave it RUNNING when the dataset
    # cannot be loaded or contains a reserved name in any record.
    run_id = MlflowClient().create_run(experiment_id="0").info.run_id
    mock_dataset = mock.MagicMock()
    mock_dataset.to_df.side_effect = [to_df_result]

    with (
        mock.patch(
            "mlflow.genai.optimize.job.get_dataset", return_value=mock_dataset
        ) as mock_get_dataset,
        mock.patch("mlflow.genai.optimize.job._build_predict_fn"),
        mock.patch("mlflow.genai.optimize.job._create_optimizer"),
        mock.patch("mlflow.genai.optimize.job._load_scorers"),
        mock.patch("mlflow.genai.optimize.job.load_prompt"),
        mock.patch("mlflow.genai.optimize.job.optimize_prompts") as mock_optimize_prompts,
    ):
        with pytest.raises(MlflowException, match=match):
            optimize_prompts_job(
                run_id=run_id,
                experiment_id="0",
                prompt_uri="prompts:/test/1",
                dataset_id="dataset-123",
                optimizer_type="gepa",
                optimizer_config=None,
                scorer_names=["Correctness"],
            )

    mock_get_dataset.assert_called_once_with(dataset_id="dataset-123")
    mock_dataset.to_df.assert_called_once_with()
    mock_optimize_prompts.assert_not_called()
    assert MlflowClient().get_run(run_id).info.status == "FAILED"


def test_build_predict_fn_missing_model_config():
    mock_prompt = mock.MagicMock()
    mock_prompt.model_config = None

    mock_litellm = mock.MagicMock()

    with (
        mock.patch("mlflow.genai.optimize.job.load_prompt", return_value=mock_prompt),
        mock.patch.dict("sys.modules", {"litellm": mock_litellm}),
    ):
        with pytest.raises(MlflowException, match="doesn't have a model configuration"):
            _build_predict_fn("prompts:/test/1")


def test_build_predict_fn_missing_provider():
    mock_prompt = mock.MagicMock()
    mock_prompt.model_config = {"model_name": "gpt-4o"}

    mock_litellm = mock.MagicMock()

    with (
        mock.patch("mlflow.genai.optimize.job.load_prompt", return_value=mock_prompt),
        mock.patch.dict("sys.modules", {"litellm": mock_litellm}),
    ):
        with pytest.raises(MlflowException, match="doesn't have a model configuration"):
            _build_predict_fn("prompts:/test/1")


def test_build_predict_fn_missing_litellm():
    # Simulate litellm not being installed
    with mock.patch.dict(sys.modules, {"litellm": None}):
        with pytest.raises(
            MlflowException, match="'litellm' package is required for prompt optimization"
        ):
            _build_predict_fn("prompts:/test/1")


def test_optimize_prompts_job_has_metadata():
    assert hasattr(optimize_prompts_job, "_job_fn_metadata")
    metadata = optimize_prompts_job._job_fn_metadata
    assert metadata.name == "optimize_prompts"
    assert metadata.max_workers == 2


def test_optimize_prompts_job_calls():
    mock_dataset = mock.MagicMock()
    mock_dataset.to_df.return_value = pd.DataFrame({
        "inputs": [{"question": "What is AI?"}, {"question": "What is ML?"}]
    })

    mock_prompt = mock.MagicMock()
    mock_prompt.model_config = {"provider": "openai", "model_name": "gpt-4o"}

    mock_optimizer = mock.MagicMock()
    mock_loaded_scorers = [mock.MagicMock(), mock.MagicMock()]
    mock_predict_fn = mock.MagicMock()

    mock_result = mock.MagicMock()
    mock_result.optimized_prompts = [mock.MagicMock()]
    mock_result.optimized_prompts[0].uri = "prompts:/test/2"
    mock_result.optimizer_name = "GepaPromptOptimizer"
    mock_result.initial_eval_score = 0.5
    mock_result.final_eval_score = 0.9

    optimizer_config = {"reflection_model": "openai:/gpt-4o"}

    with (
        mock.patch("mlflow.genai.optimize.job.get_dataset", return_value=mock_dataset),
        mock.patch("mlflow.genai.optimize.job.load_prompt", return_value=mock_prompt),
        mock.patch(
            "mlflow.genai.optimize.job._create_optimizer", return_value=mock_optimizer
        ) as mock_create_optimizer,
        mock.patch(
            "mlflow.genai.optimize.job._load_scorers", return_value=mock_loaded_scorers
        ) as mock_load_scorers,
        mock.patch(
            "mlflow.genai.optimize.job._build_predict_fn", return_value=mock_predict_fn
        ) as mock_build_predict_fn,
        mock.patch("mlflow.genai.optimize.job.set_experiment"),
        mock.patch("mlflow.genai.optimize.job.start_run"),
        mock.patch("mlflow.genai.optimize.job.MlflowClient"),
        mock.patch(
            "mlflow.genai.optimize.job.optimize_prompts", return_value=mock_result
        ) as mock_optimize_prompts,
    ):
        optimize_prompts_job(
            run_id="run-123",
            experiment_id="exp-123",
            prompt_uri="prompts:/test/1",
            dataset_id="dataset-123",
            optimizer_type="gepa",
            optimizer_config=optimizer_config,
            scorer_names=["Correctness", "Safety"],
        )

        # Verify _create_optimizer was called with correct args
        mock_create_optimizer.assert_called_once_with("gepa", optimizer_config)

        # Verify _load_scorers was called with correct args
        mock_load_scorers.assert_called_once_with(["Correctness", "Safety"], "exp-123")

        # Verify _build_predict_fn was called with correct args
        mock_build_predict_fn.assert_called_once_with("prompts:/test/1")

        # Verify optimize_prompts was called with correct args
        mock_optimize_prompts.assert_called_once_with(
            predict_fn=mock_predict_fn,
            train_data=mock_dataset.to_df.return_value,
            prompt_uris=["prompts:/test/1"],
            optimizer=mock_optimizer,
            scorers=mock_loaded_scorers,
            enable_tracking=True,
        )
        mock_dataset.to_df.assert_called_once_with()


def test_optimize_prompts_job_setup_failure_marks_run_failed():
    error = MlflowException.invalid_parameter_value("rejected scorer")
    with (
        mock.patch("mlflow.genai.optimize.job.set_experiment") as mock_set_experiment,
        mock.patch("mlflow.genai.optimize.job.get_dataset") as mock_get_dataset,
        mock.patch("mlflow.genai.optimize.job._build_predict_fn") as mock_build_predict_fn,
        mock.patch("mlflow.genai.optimize.job._create_optimizer") as mock_create_optimizer,
        mock.patch(
            "mlflow.genai.optimize.job._load_scorers", side_effect=error
        ) as mock_load_scorers,
        mock.patch("mlflow.genai.optimize.job.load_prompt") as mock_load_prompt,
        mock.patch("mlflow.genai.optimize.job.start_run") as mock_start_run,
        mock.patch("mlflow.genai.optimize.job.optimize_prompts") as mock_optimize_prompts,
    ):
        mock_start_run.return_value.__exit__.return_value = False
        with pytest.raises(MlflowException, match="rejected scorer"):
            optimize_prompts_job(
                run_id="run-123",
                experiment_id="exp-123",
                prompt_uri="prompts:/test/1",
                dataset_id="dataset-123",
                optimizer_type="gepa",
                optimizer_config={"reflection_model": "openai:/gpt-4o"},
                scorer_names=["judge"],
            )

    # The failure is raised inside the resumed run, whose context manager then marks it FAILED.
    mock_start_run.assert_called_once_with(run_id="run-123")
    _, exc_val, _ = mock_start_run.return_value.__exit__.call_args.args
    assert exc_val is error
    mock_set_experiment.assert_called_once_with(experiment_id="exp-123")
    mock_get_dataset.assert_called_once_with(dataset_id="dataset-123")
    mock_build_predict_fn.assert_called_once_with("prompts:/test/1")
    mock_create_optimizer.assert_called_once_with("gepa", {"reflection_model": "openai:/gpt-4o"})
    mock_load_scorers.assert_called_once_with(["judge"], "exp-123")
    mock_load_prompt.assert_not_called()
    mock_optimize_prompts.assert_not_called()


def test_optimize_prompts_job_result_structure():
    mock_dataset = mock.MagicMock()

    mock_prompt = mock.MagicMock()
    mock_prompt.model_config = {"provider": "openai", "model_name": "gpt-4o"}

    mock_optimizer = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.optimized_prompts = [mock.MagicMock()]
    mock_result.optimized_prompts[0].uri = "prompts:/test/2"
    mock_result.optimizer_name = "GepaPromptOptimizer"
    mock_result.initial_eval_score = 0.5
    mock_result.final_eval_score = 0.9

    optimizer_config = {"reflection_model": "openai:/gpt-4o"}

    with (
        mock.patch("mlflow.genai.optimize.job.get_dataset", return_value=mock_dataset),
        mock.patch("mlflow.genai.optimize.job.load_prompt", return_value=mock_prompt),
        mock.patch("mlflow.genai.optimize.job._create_optimizer", return_value=mock_optimizer),
        mock.patch("mlflow.genai.optimize.job._load_scorers", return_value=[mock.MagicMock()]),
        mock.patch("mlflow.genai.optimize.job._build_predict_fn", return_value=lambda **k: "r"),
        mock.patch("mlflow.genai.optimize.job.set_experiment"),
        mock.patch("mlflow.genai.optimize.job.start_run"),
        mock.patch("mlflow.genai.optimize.job.MlflowClient"),
        mock.patch("mlflow.genai.optimize.job.optimize_prompts", return_value=mock_result),
    ):
        result = optimize_prompts_job(
            run_id="run-123",
            experiment_id="exp-123",
            prompt_uri="prompts:/test/1",
            dataset_id="dataset-123",
            optimizer_type="gepa",
            optimizer_config=optimizer_config,
            scorer_names=["Correctness", "Safety"],
        )

        # Verify result structure (returned as dict from asdict())
        assert result["run_id"] == "run-123"
        assert result["source_prompt_uri"] == "prompts:/test/1"
        assert result["optimized_prompt_uri"] == "prompts:/test/2"
        assert result["optimizer_name"] == "GepaPromptOptimizer"
        assert result["initial_eval_score"] == 0.5
        assert result["final_eval_score"] == 0.9
        assert result["dataset_id"] == "dataset-123"
        assert result["scorer_names"] == ["Correctness", "Safety"]
