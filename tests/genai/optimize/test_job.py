import importlib.metadata
import inspect
import json
import sys
from unittest import mock

import pandas as pd
import pytest
from packaging.version import Version

import mlflow
from mlflow.entities.model_registry import PromptVersion
from mlflow.exceptions import MlflowException
from mlflow.genai.judges import make_judge
from mlflow.genai.optimize.job import (
    _ALLOWED_JOB_GEPA_KWARGS,
    _PROMPT_FORMAT_OPTIONS,
    OptimizerType,
    _build_predict_fn,
    _create_optimizer,
    _load_scorers,
    optimize_prompts_job,
)
from mlflow.genai.optimize.optimizers import GepaPromptOptimizer, MetaPromptOptimizer
from mlflow.genai.optimize.types import EvaluationResultRecord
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


@pytest.fixture
def mock_gepa():
    gepa = mock.MagicMock()
    gepa.optimize.return_value.val_aggregate_scores = [0.5]
    gepa.optimize.return_value.val_aggregate_subscores = None
    modules = {"gepa": gepa, "gepa.core": gepa.core, "gepa.core.adapter": gepa.core.adapter}
    with mock.patch.dict(sys.modules, modules):
        yield gepa


def _optimize_with_gepa_kwargs(gepa_kwargs):
    config = {"reflection_model": "openai:/gpt-4o", "gepa_kwargs": gepa_kwargs}
    _create_optimizer("gepa", config).optimize(
        eval_fn=mock.Mock(), train_data=[{"inputs": {}}], target_prompts={"prompt": "text"}
    )


@pytest.mark.parametrize(
    ("gepa_kwargs", "unsupported"),
    [
        ({"run_dir": "dir"}, "'run_dir'"),
        ({"tracking_key_prefix": "prefix"}, "'tracking_key_prefix'"),
        ({"unknown": 1}, "'unknown'"),
        ({"seed": 1, "use_wandb": True, "run_dir": "dir"}, "'run_dir', 'use_wandb'"),
    ],
)
def test_job_rejects_unsupported_gepa_kwargs(mock_gepa, gepa_kwargs, unsupported):
    with pytest.raises(MlflowException, match=rf"Unsupported gepa_kwargs: \[{unsupported}\]"):
        _optimize_with_gepa_kwargs(gepa_kwargs)
    mock_gepa.optimize.assert_not_called()


@pytest.mark.parametrize(
    "gepa_kwargs",
    [
        None,
        {},
        {**dict.fromkeys(_ALLOWED_JOB_GEPA_KWARGS, "x"), "reflection_lm_kwargs": {"seed": 1}},
    ],
)
def test_job_passes_allowed_gepa_kwargs(mock_gepa, gepa_kwargs):
    _optimize_with_gepa_kwargs(gepa_kwargs)
    mock_gepa.optimize.assert_called_once()
    expected = gepa_kwargs or {}
    assert mock_gepa.optimize.call_args.kwargs.items() >= expected.items()


def test_allowed_job_gepa_kwargs_are_gepa_parameters():
    gepa = pytest.importorskip("gepa")
    expected = _ALLOWED_JOB_GEPA_KWARGS
    if Version(importlib.metadata.version("gepa")) < Version("0.1.2"):
        expected -= {"acceptance_criterion", "max_reflection_cost", "reflection_lm_kwargs"}
    assert expected <= inspect.signature(gepa.optimize).parameters.keys()
    # GepaPromptOptimizer sets these itself.
    assert not _ALLOWED_JOB_GEPA_KWARGS & {
        "seed_candidate",
        "trainset",
        "adapter",
        "reflection_lm",
        "max_metric_calls",
        "display_progress_bar",
        "use_mlflow",
    }


def test_create_metaprompt_optimizer_success():
    config = {"reflection_model": "openai:/gpt-4o", "guidelines": "Be concise"}
    optimizer = _create_optimizer("metaprompt", config)
    assert isinstance(optimizer, MetaPromptOptimizer)


def test_create_metaprompt_optimizer_missing_reflection_model():
    config = {"guidelines": "Be concise"}
    with pytest.raises(MlflowException, match="'reflection_model' must be specified"):
        _create_optimizer("metaprompt", config)


@pytest.mark.parametrize("optimizer_type", ["gepa", "metaprompt"])
def test_create_optimizer_rejects_url_reflection_model(optimizer_type):
    # A job queued before the submit handler checked this runs with its stored config.
    with pytest.raises(MlflowException, match="'reflection_model' must be a model name, not a URL"):
        _create_optimizer(optimizer_type, {"reflection_model": "oobabooga:/http://127.0.0.1/x"})


def _optimizer_config(optimizer_type, llm_options, model="openai:/gpt-4o"):
    if optimizer_type == "gepa":
        options = {"gepa_kwargs": {"reflection_lm_kwargs": llm_options}, "max_metric_calls": 3}
    else:
        options = {"lm_kwargs": llm_options}
    return {"reflection_model": model, **options}


@pytest.mark.parametrize("optimizer_type", ["gepa", "metaprompt"])
@pytest.mark.parametrize(
    ("llm_options", "error"),
    [
        *(
            ({"temperature": 0.5, option: "x"}, f"does not support '{option}'")
            for option in [
                "anthropic_identity_source",
                "anthropic_keycloak_client_secret_ref",
                "anthropic_keycloak_token_url",
                "api_base",
                "api_key",
                "base_url",
                "context_window_fallback_dict",
                "fallbacks",
                "openai_identity_token_file",
                "response_format",
                "url",
                "vertex_ai_credentials",
                "vertex_credentials",
                "watsonx_credentials",
                "wx_credentials",
            ]
        ),
        ([["temperature", 0.5]], "must be a JSON object, got list"),
        ([], "must be a JSON object, got list"),
        ({"aws_region_name": "h.test/"}, "must contain only lowercase letters"),
        ({"aws_region_name": "s3"}, "must be an AWS region"),
        ({"aws_region_name": "s3-us-west-2"}, "must be an AWS region"),
        ({"vertex_location": "h.test/"}, "must contain only lowercase letters"),
        ({"vertex_ai_location": "h.test/"}, "must contain only lowercase letters"),
    ],
)
def test_create_optimizer_rejects_unsupported_llm_options(optimizer_type, llm_options, error):
    with pytest.raises(MlflowException, match=error):
        _create_optimizer(optimizer_type, _optimizer_config(optimizer_type, llm_options))


@pytest.mark.parametrize("optimizer_type", ["gepa", "metaprompt"])
@pytest.mark.parametrize(
    "region", ["us-east-1", "ap-southeast-2", "us-gov-west-1", "cn-north-1", "eusc-de-east-1"]
)
def test_create_optimizer_accepts_aws_regions(optimizer_type, region):
    options = {"aws_region_name": region}
    _create_optimizer(optimizer_type, _optimizer_config(optimizer_type, options))


@pytest.mark.parametrize("config", [[["lm_kwargs", {}]], {"gepa_kwargs": [["seed", 1]]}])
def test_create_optimizer_rejects_non_object_config(config):
    with pytest.raises(MlflowException, match="must be a JSON object, got list"):
        _create_optimizer("gepa", config)


@pytest.mark.parametrize("model", ["openai:/gpt-4o", "gateway:/my-endpoint"])
@pytest.mark.parametrize("optimizer_type", ["gepa", "metaprompt"])
def test_create_optimizer_passes_supported_llm_options(optimizer_type, model, monkeypatch):
    if optimizer_type == "gepa":
        pytest.importorskip("gepa.lm")
    monkeypatch.setenv("MLFLOW_GATEWAY_URI", "http://localhost:5000")
    options = {
        "aws_region_name": "us-east-1",
        "frequency_penalty": 0.1,
        "max_completion_tokens": 10,
        "max_retries": 1,
        "max_tokens": 10,
        "num_retries": 1,
        "presence_penalty": 0.1,
        "reasoning_effort": "low",
        "seed": 1,
        "stop": ["END"],
        "temperature": 0.5,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "timeout": 5,
        "top_k": 5,
        "top_p": 0.5,
        "vertex_ai_location": "us-central1",
        "vertex_location": "us-central1",
    }
    config = _optimizer_config(optimizer_type, options, model)
    row = {"inputs": {"base_url": "https://example.com"}, "expectations": {}}
    if optimizer_type == "gepa":
        config["gepa_kwargs"]["valset"] = [row]
    result = EvaluationResultRecord(
        inputs=row["inputs"], outputs="x", expectations={}, score=0.5, trace=None, rationales={}
    )
    message = mock.Mock(content='{"prompt": "Read {{base_url}}"}')
    response = mock.Mock(choices=[mock.Mock(message=message)], usage=None)

    with mock.patch("litellm.completion", return_value=response) as mock_completion:
        _create_optimizer(optimizer_type, config).optimize(
            lambda prompts, data, *args, **kwargs: [result] * len(data),
            [row],
            {"prompt": "Read {{base_url}}"},
            enable_tracking=False,
        )

    mock_completion.assert_called()
    for call in mock_completion.call_args_list:
        assert {k: call.kwargs.get(k) for k in options} == options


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
        ({"api_key": '{"url": "http://h/"}'}, "'api_key' must not be a JSON object"),
        ({"api_base": "http://localhost:8000/v1"}, "inference_params must not contain 'api_base'"),
        ({"aws_region_name": "us-east-1.example.com"}, "'aws_region_name' must contain only"),
        (
            {"oci_key_file": "/made/up/oci_api_key.pem"},
            "inference_params must not contain 'oci_key_file'",
        ),
        (
            {"chatgpt_auth_file": "/made/up/chatgpt/auth.json"},
            "inference_params must not contain 'chatgpt_auth_file'",
        ),
    ],
)
def test_load_scorers_checks_registered_judge_inference_params(
    inference_params, error, monkeypatch
):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    # Registering from the client writes to the store directly, like rows stored before the
    # server checked scorer payloads.
    experiment_id = mlflow.create_experiment("test_load_scorers_checks_inference_params")
    make_judge(
        name="judge",
        instructions="Is {{ outputs }} polite?",
        model="huggingface:/m",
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
            "instructions_judge_pydantic_data": {"model": "oobabooga:/http://127.0.0.1/x"},
        }
    })
    with mock.patch("mlflow.genai.optimize.job.get_scorer", return_value=registered):
        with pytest.raises(MlflowException, match="must be a model name, not a URL"):
            _load_scorers(["judge"], "exp-123")


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [("oobabooga", "http://127.0.0.1/x"), ("http:", "/127.0.0.1/x")],
)
def test_build_predict_fn_rejects_url_model(provider, model_name):
    prompt = mock.Mock(model_config={"provider": provider, "model_name": model_name})
    with (
        mock.patch("mlflow.genai.optimize.job.load_prompt", return_value=prompt),
        mock.patch.dict("sys.modules", {"litellm": mock.MagicMock()}),
        pytest.raises(MlflowException, match="must be a model name, not a URL") as exc,
    ):
        _build_predict_fn("prompts:/test/1")
    assert "prompts:/test/1" in exc.value.message
    assert "127.0.0.1" not in exc.value.message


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


@pytest.mark.parametrize(
    "failing_step",
    ["get_dataset", "_build_predict_fn", "_create_optimizer", "_load_scorers", "load_prompt"],
)
def test_optimize_prompts_job_marks_run_failed_on_setup_errors(failing_step):
    run_id = MlflowClient().create_run(experiment_id="0").info.run_id

    with (
        mock.patch.multiple(
            "mlflow.genai.optimize.job",
            get_dataset=mock.DEFAULT,
            _build_predict_fn=mock.DEFAULT,
            _create_optimizer=mock.DEFAULT,
            _load_scorers=mock.DEFAULT,
            load_prompt=mock.DEFAULT,
        ) as mock_steps,
        mock.patch("mlflow.genai.optimize.job.optimize_prompts") as mock_optimize_prompts,
    ):
        mock_steps[failing_step].side_effect = MlflowException(f"{failing_step} failed")
        with pytest.raises(MlflowException, match=f"^{failing_step} failed$"):
            optimize_prompts_job(
                run_id=run_id,
                experiment_id="0",
                prompt_uri="prompts:/test/1",
                dataset_id="dataset-123",
                optimizer_type="gepa",
                optimizer_config=None,
                scorer_names=["Correctness"],
            )

    mock_steps[failing_step].assert_called_once()
    mock_optimize_prompts.assert_not_called()
    run = MlflowClient().get_run(run_id)
    assert run.info.status == "FAILED"
    assert run.info.end_time is not None


def test_optimize_prompts_job_marks_run_finished_on_success():
    prompt = mlflow.genai.register_prompt(
        name="test", template="{{q}}", model_config={"provider": "openai", "model_name": "gpt-4o"}
    )
    run_id = MlflowClient().create_run(experiment_id="0").info.run_id

    with (
        mock.patch.dict(sys.modules, {"litellm": mock.MagicMock()}),
        mock.patch("mlflow.genai.optimize.job.optimize_prompts") as mock_optimize_prompts,
    ):
        optimize_prompts_job(
            run_id=run_id,
            experiment_id="0",
            prompt_uri=prompt.uri,
            dataset_id="",
            optimizer_type="gepa",
            optimizer_config={"reflection_model": "openai:/gpt-4o"},
            scorer_names=["Correctness"],
        )

    mock_optimize_prompts.assert_called_once()
    run = MlflowClient().get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.info.end_time is not None
    assert json.loads(run.data.tags["mlflow.linkedPrompts"]) == [{"name": "test", "version": "1"}]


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
