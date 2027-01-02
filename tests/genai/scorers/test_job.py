import json
import subprocess
import sys
from unittest import mock

import pytest

import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType, Trace, TraceData
from mlflow.entities.span import create_mlflow_span
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_state import TraceState
from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
from mlflow.exceptions import MlflowException
from mlflow.genai import scorer
from mlflow.genai.evaluation.entities import EvalItem, EvalResult
from mlflow.genai.scorers.base import SCORER_BACKEND_TRACKING, _in_job_executor
from mlflow.genai.scorers.job import (
    _fetch_traces_batch,
    _online_scorers_this_job_can_run,
    _plan_invoke_scorer_job_for_docker,
    _run_session_scorer,
    _score_single_turn_traces,
    invoke_scorer_job,
    run_online_session_scorer_job,
    run_online_trace_scorer_job,
)
from mlflow.genai.scorers.online.container_scoring import OnlineContainerScorer
from mlflow.genai.scorers.online.entities import OnlineScorer, OnlineScoringConfig
from mlflow.genai.scorers.online.session_processor import OnlineSessionScoringProcessor
from mlflow.genai.scorers.online.trace_processor import OnlineTraceScoringProcessor
from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR
from mlflow.server.jobs.utils import _load_function
from mlflow.tracing.constant import (
    AssessmentMetadataKey,
    SpansLocation,
    TraceMetadataKey,
    TraceTagKey,
)
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.workspace_context import WorkspaceContext

from tests.helper_functions import start_context_window_error_server
from tests.tracing.helper import create_mock_otel_span


@pytest.fixture(autouse=True)
def reset_session_level_online_warned(monkeypatch):
    """Isolate the once-per-process session_level warning set between tests."""
    monkeypatch.setattr("mlflow.genai.scorers.base._SESSION_LEVEL_ONLINE_WARNED", set())


def test_invoke_scorer_job_restores_registered_version():
    scorer = mock.MagicMock(is_session_level_scorer=False)

    with (
        mock.patch("mlflow.genai.scorers.job.Scorer.model_validate_json", return_value=scorer),
        mock.patch("mlflow.genai.scorers.job._get_tracking_store"),
        mock.patch("mlflow.genai.scorers.job._run_single_turn_scorer_batch", return_value={}),
    ):
        result = invoke_scorer_job(
            experiment_id="exp-123",
            serialized_scorer='{"name":"registered-judge"}',
            scorer_version=3,
            trace_ids=["trace-1"],
        )

    scorer._set_registration_metadata.assert_called_once_with(
        backend=SCORER_BACKEND_TRACKING,
        experiment_id="exp-123",
        sampling_config=None,
        scorer_version=3,
    )
    assert result == {}


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (
            {
                "model": "huggingface:/m",
                "inference_params": {
                    "enable_json_schema_validation": True,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "s", "schema": {"$ref": "definitions.json"}},
                    },
                },
            },
            "Invalid JSON schema in 'schema'",
        ),
        ({"model": "oobabooga:/http://127.0.0.1/x"}, "'model' must be a model name, not a URL"),
        (
            {"model": "oci:/m", "inference_params": {"oci_key_file": "/made/up/oci_api_key.pem"}},
            "inference_params must not contain 'oci_key_file'",
        ),
        (
            {
                "model": "chatgpt:/m",
                "inference_params": {"chatgpt_auth_file": "/made/up/chatgpt/auth.json"},
            },
            "inference_params must not contain 'chatgpt_auth_file'",
        ),
    ],
)
def test_invoke_scorer_job_checks_scorer_options_before_loading_it(options, error, monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    scorer = {
        "name": "judge",
        "instructions_judge_pydantic_data": {
            "instructions": "Is {{ outputs }} polite?",
            **options,
        },
    }
    with (
        mock.patch("mlflow.genai.scorers.job.Scorer.model_validate_json") as mock_validate,
        pytest.raises(MlflowException, match=error),
    ):
        invoke_scorer_job(
            experiment_id="exp-123", serialized_scorer=json.dumps(scorer), trace_ids=["trace-1"]
        )
    mock_validate.assert_not_called()


def test_run_session_scorer_warns_once_for_session_level():
    @scorer(session_level="episode")
    def session_scorer(session):
        return len(session)

    trace = Trace(
        info=TraceInfo(
            trace_id="tr-1",
            trace_location=TraceLocation.from_experiment_id("0"),
            request_time=1000,
            execution_duration=100,
            state=TraceState.OK,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: '["trip-2","ep-2"]'},
            tags={},
        ),
        data=TraceData(spans=[]),
    )
    eval_result = EvalResult(eval_item=EvalItem.from_trace(trace), assessments=[])

    with (
        mock.patch(
            "mlflow.genai.scorers.job._fetch_traces_batch", return_value={"tr-1": trace}
        ) as mock_fetch,
        mock.patch(
            "mlflow.genai.scorers.job.evaluate_session_level_scorers",
            return_value=eval_result,
        ) as mock_eval,
        mock.patch("mlflow.genai.scorers.base._logger.warning") as mock_warning,
    ):
        _run_session_scorer(
            session_scorer, ["tr-1"], mock.Mock(), log_assessments=False, experiment_id="0"
        )
        _run_session_scorer(
            session_scorer, ["tr-1"], mock.Mock(), log_assessments=False, experiment_id="0"
        )

    assert mock_fetch.call_args_list == [mock.call(["tr-1"], mock.ANY, "0")] * 2
    # The scorer itself runs on every invocation; the session_level warning fires once.
    assert mock_eval.call_count == 2
    warnings = [c for c in mock_warning.call_args_list if "session_level" in str(c)]
    assert len(warnings) == 1
    assert "not yet supported for online scoring" in str(warnings[0])


def test_run_session_scorer_passes_traces_in_chronological_order():
    received = []

    @scorer
    def record_order(session):
        received.extend(trace.info.trace_id for trace in session)
        return True

    traces = {
        trace_id: Trace(
            info=TraceInfo(
                trace_id=trace_id,
                trace_location=TraceLocation.from_experiment_id("0"),
                request_time=request_time,
                execution_duration=100,
                state=TraceState.OK,
                trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-1"},
                tags={},
            ),
            data=TraceData(spans=[]),
        )
        for trace_id, request_time in [("tr-3", 3000), ("tr-1", 1000), ("tr-2", 2000)]
    }

    with mock.patch(
        "mlflow.genai.scorers.job._fetch_traces_batch", return_value=traces
    ) as mock_fetch:
        result = _run_session_scorer(
            record_order, list(traces), mock.Mock(), log_assessments=False, experiment_id="0"
        )

    mock_fetch.assert_called_once()
    assert received == ["tr-1", "tr-2", "tr-3"]
    assert list(result) == ["tr-1"]


def test_run_session_scorer_breaks_request_time_ties_by_root_span_start():
    received = []

    @scorer
    def record_order(session):
        received.extend(trace.info.trace_id for trace in session)
        return True

    traces = {
        trace_id: Trace(
            info=TraceInfo(
                trace_id=trace_id,
                trace_location=TraceLocation.from_experiment_id("0"),
                request_time=1000,
                execution_duration=100,
                state=TraceState.OK,
                trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-1"},
                tags={},
            ),
            data=TraceData(
                spans=[
                    create_mlflow_span(
                        create_mock_otel_span(trace_id=1, span_id=1, start_time=start_time_ns),
                        trace_id,
                    )
                ]
            ),
        )
        for trace_id, start_time_ns in [("later", 1_000_600_000), ("early", 1_000_000_000)]
    }

    with mock.patch(
        "mlflow.genai.scorers.job._fetch_traces_batch", return_value=traces
    ) as mock_fetch:
        result = _run_session_scorer(
            record_order, list(traces), mock.Mock(), log_assessments=False, experiment_id="0"
        )

    mock_fetch.assert_called_once()
    assert received == ["early", "later"]
    assert list(result) == ["early"]


def _custom_scorer_json() -> str:
    @scorer
    def output_length(outputs) -> int:
        return len(str(outputs))

    return json.dumps(output_length.model_dump())


@pytest.fixture
def sqlite_tracking(db_uri, monkeypatch):
    mlflow.set_tracking_uri(db_uri)
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    experiment_id = mlflow.set_experiment("docker-plan").experiment_id
    trace_ids = []
    for i in range(2):
        with mlflow.start_span(name=f"span_{i}") as span:
            span.set_inputs({"question": i})
            span.set_outputs({"answer": "x" * (i + 1)})
        trace_ids.append(span.trace_id)
    with mock.patch("mlflow.genai.scorers.job._get_tracking_store", return_value=_get_store()):
        yield experiment_id, trace_ids


def _run_container_step(plan):
    # Same function the job container runs; it reads only the input file and returns its results.
    return json.loads(json.dumps(_load_function(plan.fn_fullname)(**plan.params)))


def test_docker_plan_scores_in_container_step_and_logs_on_host(sqlite_tracking, tmp_path):
    experiment_id, trace_ids = sqlite_tracking
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    plan = _plan_invoke_scorer_job_for_docker(
        params={
            "experiment_id": experiment_id,
            "serialized_scorer": _custom_scorer_json(),
            "trace_ids": trace_ids,
            "log_assessments": True,
        },
        input_dir=input_dir,
        container_input_dir=str(input_dir),
    )
    final = plan.finalize(_run_container_step(plan))

    assert set(final) == set(trace_ids)
    for i, trace_id in enumerate(trace_ids):
        assert final[trace_id]["failures"] == []
        assessments = mlflow.get_trace(trace_id).info.assessments
        assert [a.name for a in assessments] == ["output_length"]
        # The scorer gets the trace's outputs, as with mlflow.genai.evaluate. `json.dumps` tells
        # the int that the scorer returned from a float.
        expected = len(str({"answer": "x" * (i + 1)}))
        assert json.dumps(assessments[0].value) == json.dumps(expected)


def test_fetch_traces_batch_treats_traces_in_other_experiments_as_missing():
    def _trace(trace_id, experiment_id):
        return Trace(
            info=TraceInfo(
                trace_id=trace_id,
                trace_location=TraceLocation.from_experiment_id(experiment_id),
                request_time=1000,
                execution_duration=100,
                state=TraceState.OK,
            ),
            data=TraceData(spans=[]),
        )

    # The store returns the trace from another experiment to cover stores that ignore the scope.
    store = mock.Mock()
    store.batch_get_traces.return_value = [_trace("tr-1", "1"), _trace("tr-2", "2")]

    assert set(_fetch_traces_batch(["tr-1"], store, "1")) == {"tr-1"}
    store.batch_get_traces.assert_called_once_with(["tr-1"], experiment_ids=["1"])
    with pytest.raises(MlflowException, match=r"Traces not found: \['tr-2'\]"):
        _fetch_traces_batch(["tr-1", "tr-2"], store, "1")
    assert store.batch_get_traces.call_args_list == [
        mock.call(["tr-1"], experiment_ids=["1"]),
        mock.call(["tr-1", "tr-2"], experiment_ids=["1"]),
    ]
    store.batch_get_trace_infos.assert_not_called()


def test_fetch_traces_batch_does_not_download_artifact_spans_outside_its_experiment(
    sqlite_tracking,
):
    experiment_id, trace_ids = sqlite_tracking
    other_experiment_id = mlflow.create_experiment("other")
    store = _get_store()
    store.set_trace_tag(trace_ids[0], TraceTagKey.SPANS_LOCATION, SpansLocation.ARTIFACT_REPO)

    # Stores such as RestStore omit artifact-backed traces from batch_get_traces, which sends the
    # loader to its artifact fallback; the metadata lookup there still runs against SQL.
    with (
        mock.patch.object(store, "batch_get_traces", return_value=[]),
        mock.patch(
            "mlflow.genai.scorers.online.trace_loader.get_artifact_repository"
        ) as mock_get_repo,
    ):
        with pytest.raises(MlflowException, match="Traces not found"):
            _fetch_traces_batch(trace_ids[:1], store, other_experiment_id)
        mock_get_repo.assert_not_called()

        # Control: the same trace is read from the artifact repository in its own experiment.
        mock_get_repo.return_value.download_trace_data.return_value = {"spans": []}
        assert set(_fetch_traces_batch(trace_ids[:1], store, experiment_id)) == {trace_ids[0]}
        mock_get_repo.assert_called_once()


def test_invoke_scorer_job_does_not_read_traces_outside_its_experiment(sqlite_tracking):
    _, trace_ids = sqlite_tracking
    other_experiment_id = mlflow.create_experiment("other")

    with pytest.raises(MlflowException, match="Traces not found"):
        invoke_scorer_job(
            experiment_id=other_experiment_id,
            serialized_scorer=_custom_scorer_json(),
            trace_ids=trace_ids[:1],
            log_assessments=True,
        )

    assert mlflow.get_trace(trace_ids[0]).info.assessments == []


def test_docker_plan_does_not_read_traces_outside_its_experiment(sqlite_tracking, tmp_path):
    _, trace_ids = sqlite_tracking
    other_experiment_id = mlflow.create_experiment("other")

    with pytest.raises(MlflowException, match="Traces not found"):
        _plan_invoke_scorer_job_for_docker(
            params={
                "experiment_id": other_experiment_id,
                "serialized_scorer": _custom_scorer_json(),
                "trace_ids": trace_ids[:1],
            },
            input_dir=tmp_path,
            container_input_dir=str(tmp_path),
        )

    assert not (tmp_path / "traces.json").exists()


def test_docker_plan_does_not_log_when_log_assessments_is_false(sqlite_tracking, tmp_path):
    experiment_id, trace_ids = sqlite_tracking
    plan = _plan_invoke_scorer_job_for_docker(
        params={
            "experiment_id": experiment_id,
            "serialized_scorer": _custom_scorer_json(),
            "trace_ids": trace_ids,
            "log_assessments": False,
        },
        input_dir=tmp_path,
        container_input_dir=str(tmp_path),
    )
    final = plan.finalize(_run_container_step(plan))

    assert all(final[trace_id]["assessments"] for trace_id in trace_ids)
    assert all(not mlflow.get_trace(trace_id).info.assessments for trace_id in trace_ids)


def test_docker_plan_rejects_results_for_traces_outside_the_job(sqlite_tracking, tmp_path):
    experiment_id, trace_ids = sqlite_tracking
    plan = _plan_invoke_scorer_job_for_docker(
        params={
            "experiment_id": experiment_id,
            "serialized_scorer": _custom_scorer_json(),
            "trace_ids": trace_ids[:1],
        },
        input_dir=tmp_path,
        container_input_dir=str(tmp_path),
    )
    forged = {trace_ids[1]: {"assessments": [], "failures": []}}

    with pytest.raises(MlflowException, match="outside this job"):
        plan.finalize(forged)


@pytest.mark.parametrize(
    "serialized",
    [
        {"name": "safety", "builtin_scorer_class": "Safety"},
        {
            "name": "mixed",
            "ensemble_scorer_data": {
                "ensemble_fn": "majority",
                "scorers": [
                    {
                        "name": "custom",
                        "call_source": "return True",
                        "call_signature": "(outputs)",
                        "original_func_name": "custom",
                    },
                    {"name": "safety", "builtin_scorer_class": "Safety"},
                ],
            },
        },
    ],
)
def test_docker_plan_rejects_scorers_that_need_network_access(serialized, tmp_path):
    with pytest.raises(MlflowException, match="supports only custom @scorer scorers"):
        _plan_invoke_scorer_job_for_docker(
            params={
                "experiment_id": "0",
                "serialized_scorer": json.dumps(serialized),
                "trace_ids": ["tr-1"],
            },
            input_dir=tmp_path,
            container_input_dir=str(tmp_path),
        )


def _docker_plan(sqlite_tracking, tmp_path, log_assessments=True, scorer_version=None):
    experiment_id, trace_ids = sqlite_tracking
    return _plan_invoke_scorer_job_for_docker(
        params={
            "experiment_id": experiment_id,
            "serialized_scorer": _custom_scorer_json(),
            "trace_ids": trace_ids,
            "log_assessments": log_assessments,
            "scorer_version": scorer_version,
        },
        input_dir=tmp_path,
        container_input_dir=str(tmp_path),
    )


def test_docker_plan_cannot_override_or_spoof_existing_feedback(sqlite_tracking, tmp_path):
    _, trace_ids = sqlite_tracking
    human = mlflow.log_feedback(
        trace_id=trace_ids[0],
        name="quality",
        value="good",
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="reviewer"),
    )
    plan = _docker_plan(sqlite_tracking, tmp_path, scorer_version=3)
    forged = {
        "assessment_name": "quality",
        "assessment_id": "a-forged",
        "source": {"source_type": "HUMAN", "source_id": "reviewer"},
        "feedback": {"value": "bad"},
        "overrides": human.assessment_id,
        "valid": False,
        "metadata": {
            AssessmentMetadataKey.SOURCE_RUN_ID: "some-run",
            AssessmentMetadataKey.SCORER_NAME: "spoofed",
            AssessmentMetadataKey.SCORER_VERSION: "99",
            "user_key": "kept",
        },
    }

    final = plan.finalize({trace_ids[0]: {"assessments": [forged], "failures": []}})

    assessments = {a.assessment_id: a for a in mlflow.get_trace(trace_ids[0]).info.assessments}
    assert assessments[human.assessment_id].valid is not False
    assert "a-forged" not in assessments
    (logged,) = [a for a in assessments.values() if a.assessment_id != human.assessment_id]
    assert logged.source.source_type == AssessmentSourceType.CODE
    assert logged.overrides is None
    # Reserved metadata comes from the host: the submitted scorer and its registered version.
    assert logged.metadata == {
        AssessmentMetadataKey.SCORER_NAME: "output_length",
        AssessmentMetadataKey.SCORER_VERSION: "3",
        "user_key": "kept",
    }
    assert final[trace_ids[0]]["assessments"][0]["source"]["source_type"] == "CODE"


@pytest.mark.parametrize("log_assessments", [True, False])
def test_docker_plan_logs_nothing_when_any_entry_is_malformed(
    sqlite_tracking, tmp_path, log_assessments
):
    _, trace_ids = sqlite_tracking
    plan = _docker_plan(sqlite_tracking, tmp_path, log_assessments=log_assessments)
    valid = _run_container_step(plan)[trace_ids[0]]
    malformed = {"assessments": [{"bogus": 1}], "failures": []}

    with pytest.raises(MlflowException, match="malformed assessment"):
        plan.finalize({trace_ids[0]: valid, trace_ids[1]: malformed})
    assert all(not mlflow.get_trace(trace_id).info.assessments for trace_id in trace_ids)


@pytest.mark.parametrize(
    "trace_result",
    [
        "not a dict",
        {"assessments": "not a list"},
        {"failures": [{"error_code": 1, "error_message": "x"}]},
        {"assessments": [{"assessment_name": "a", "feedback": {"value": 1}, "rationale": 5}]},
        {"assessments": [{"assessment_name": "a", "feedback": {"error": {"error_code": 1}}}]},
        {
            "assessments": [
                {"assessment_name": "a", "feedback": {"value": 1, "serialized_value": "1"}}
            ]
        },
    ],
)
def test_docker_plan_rejects_malformed_trace_results(sqlite_tracking, tmp_path, trace_result):
    _, trace_ids = sqlite_tracking
    plan = _docker_plan(sqlite_tracking, tmp_path)

    with pytest.raises(MlflowException, match="malformed"):
        plan.finalize({trace_ids[0]: trace_result})


def test_docker_plan_session_scorer_keeps_trusted_session_marker(sqlite_tracking, tmp_path):
    experiment_id, _ = sqlite_tracking

    @scorer
    def turns(session) -> int:
        return len(session)

    session_ids = []
    for turn in range(2):
        with mlflow.start_span(name=f"turn_{turn}") as span:
            span.set_inputs({"turn": turn})
            span.set_outputs({"reply": turn})
            mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: "session-1"})
        session_ids.append(span.trace_id)
    plan = _plan_invoke_scorer_job_for_docker(
        params={
            "experiment_id": experiment_id,
            "serialized_scorer": json.dumps(turns.model_dump()),
            "trace_ids": session_ids,
        },
        input_dir=tmp_path,
        container_input_dir=str(tmp_path),
    )
    container_output = _run_container_step(plan)
    # The container's own copy of the session marker is not trusted.
    for result in container_output.values():
        for assessment in result["assessments"]:
            assessment["metadata"][TraceMetadataKey.TRACE_SESSION] = "forged-session"

    plan.finalize(container_output)

    (logged,) = mlflow.get_trace(session_ids[0]).info.assessments
    assert logged.value == 2
    assert logged.metadata[TraceMetadataKey.TRACE_SESSION] == "session-1"


def test_docker_plan_logs_assessments_in_the_job_workspace(db_uri, tmp_path, monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    mlflow.set_tracking_uri(db_uri)
    store = _get_store()
    with WorkspaceContext("team-a"):
        experiment_id = mlflow.set_experiment("docker-plan-team-a").experiment_id
        with mlflow.start_span(name="span") as span:
            span.set_inputs({"question": "q"})
            span.set_outputs({"answer": "a"})
        trace_id = span.trace_id

    def plan_and_finalize():
        plan = _plan_invoke_scorer_job_for_docker(
            params={
                "experiment_id": experiment_id,
                "serialized_scorer": _custom_scorer_json(),
                "trace_ids": [trace_id],
            },
            input_dir=tmp_path,
            container_input_dir=str(tmp_path),
        )
        return plan.finalize(_run_container_step(plan))

    with mock.patch("mlflow.genai.scorers.job._get_tracking_store", return_value=store):
        with WorkspaceContext("team-a"):
            plan_and_finalize()
            (logged,) = store.get_trace_info(trace_id).assessments
            assert logged.name == "output_length"
        # Another workspace cannot read the job's traces, so its job fails before scoring.
        with WorkspaceContext("team-b"):
            with pytest.raises(MlflowException, match=trace_id):
                plan_and_finalize()


@pytest.mark.parametrize(
    ("job_fn", "processor_cls"),
    [
        (run_online_trace_scorer_job, OnlineTraceScoringProcessor),
        (run_online_session_scorer_job, OnlineSessionScoringProcessor),
    ],
)
@pytest.mark.parametrize("backend", [None, "docker"])
def test_online_jobs_never_run_custom_scorer_code_in_their_own_process(
    backend, job_fn, processor_cls, monkeypatch
):
    if backend:
        monkeypatch.setenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", backend)
    else:
        monkeypatch.delenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", raising=False)
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    seen = {}

    def create(experiment_id, online_scorers, tracking_store, container_scorer=None):
        seen["may_run_scorer_code"] = _in_job_executor()
        seen["container_scorer"] = container_scorer
        seen["scorers"] = [s.name for s in online_scorers]
        return mock.Mock()

    custom_scorer = {
        "name": "output_length",
        "serialized_scorer": _custom_scorer_json(),
        "online_config": {
            "online_scoring_config_id": "c",
            "scorer_id": "s",
            "sample_rate": 1.0,
            "experiment_id": "exp-1",
            "filter_string": None,
        },
    }

    with (
        mock.patch.object(processor_cls, "create", side_effect=create),
        mock.patch("mlflow.genai.scorers.job._get_tracking_store"),
    ):
        job_fn(experiment_id="exp-1", online_scorers=[custom_scorer])

    assert seen["may_run_scorer_code"] is False
    if backend:
        assert isinstance(seen["container_scorer"], OnlineContainerScorer)
        assert seen["scorers"] == ["output_length"]
    else:
        assert seen["container_scorer"] is None
        # The job drops the custom scorer before its processor loads it.
        assert seen["scorers"] == []


def test_importing_the_scorer_jobs_first_registers_every_job_function():
    # The job utils load all job functions when first imported, so a module this one imports at
    # the top level must not import them while this module is only partly initialized.
    code = (
        "import mlflow.genai.scorers.job\n"
        "from mlflow.server.jobs import _SUPPORTED_JOB_FUNCTION_LIST\n"
        "from mlflow.server.jobs.utils import _job_name_to_fn_fullname_map\n"
        "assert sorted(_job_name_to_fn_fullname_map.values()) == sorted(\n"
        "    set(_SUPPORTED_JOB_FUNCTION_LIST)\n"
        "), _job_name_to_fn_fullname_map\n"
    )
    subprocess.check_call([sys.executable, "-c", code])


def test_loading_job_functions_does_not_import_the_evaluation_harness():
    # Every job runner and huey consumer loads all job functions at startup; the harness eagerly
    # imports heavy optional dependencies such as litellm, which those processes never use.
    code = (
        "import sys\n"
        "import mlflow.server.jobs._job_runner\n"
        "assert 'mlflow.genai.scorers.job' in sys.modules\n"
        "assert 'mlflow.genai.evaluation.harness' not in sys.modules\n"
    )
    subprocess.check_call([sys.executable, "-c", code])


@pytest.mark.parametrize(
    ("backend", "custom_scorers_enabled", "expected"),
    [
        # Without job containers, custom scorer code would run in the job's own process.
        (None, True, ["judge"]),
        ("docker", True, ["judge", "output_length"]),
        ("docker", False, ["judge"]),
    ],
)
def test_online_jobs_run_custom_scorers_only_in_job_containers(
    backend, custom_scorers_enabled, expected, monkeypatch
):
    if backend:
        monkeypatch.setenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", backend)
    else:
        monkeypatch.delenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", raising=False)
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", str(custom_scorers_enabled).lower())

    @scorer
    def output_length(outputs) -> int:
        return len(str(outputs))

    judge = json.dumps({
        "name": "judge",
        "instructions_judge_pydantic_data": {
            "model": "gateway:/ep",
            "instructions": "{{ outputs }}",
        },
    })
    config = OnlineScoringConfig(
        online_scoring_config_id="c",
        scorer_id="s",
        sample_rate=1.0,
        experiment_id="1",
        filter_string=None,
    )
    online_scorers = [
        OnlineScorer(name="judge", serialized_scorer=judge, online_config=config),
        OnlineScorer(
            name="output_length",
            serialized_scorer=json.dumps(output_length.model_dump()),
            online_config=config,
        ),
    ]

    runnable = _online_scorers_this_job_can_run(online_scorers)

    assert [s.name for s in runnable] == expected


def test_invoke_scorer_job_judge_cannot_choose_the_context_window_fallback_model(
    sqlite_tracking, monkeypatch
):
    experiment_id, [trace_id, _] = sqlite_tracking

    def invoke(**options):
        judge = {"instructions": "Is {{ outputs }} polite?", "model": "hosted_vllm:/m", **options}
        scorer = {"name": "judge", "instructions_judge_pydantic_data": judge}
        return invoke_scorer_job(experiment_id, json.dumps(scorer), [trace_id])

    with start_context_window_error_server() as (url, models):
        monkeypatch.setenv("HOSTED_VLLM_API_BASE", url)
        # By default, the judge retries after each context-window error.
        monkeypatch.setenv("MLFLOW_JUDGE_MAX_ITERATIONS", "1")
        assert invoke()[trace_id]["failures"]
        assert models == ["m"]

        option = {"context_window_fallback_dict": {"hosted_vllm/m": "hosted_vllm/big"}}
        with pytest.raises(MlflowException, match="'context_window_fallback_dict'"):
            invoke(inference_params=option)
        assert models == ["m"]


def test_scorer_jobs_pass_the_trace_inputs_and_outputs_to_scorers(sqlite_tracking):
    _, trace_ids = sqlite_tracking

    @scorer
    def echo(inputs, outputs) -> str:
        return json.dumps({"inputs": inputs, "outputs": outputs})

    trace_map = {trace_id: mlflow.get_trace(trace_id) for trace_id in trace_ids}
    results = _score_single_turn_traces(echo, trace_map, log_assessments=False)

    for i, trace_id in enumerate(trace_ids):
        [assessment] = results[trace_id].assessments
        assert json.loads(assessment["feedback"]["value"]) == {
            "inputs": {"question": i},
            "outputs": {"answer": "x" * (i + 1)},
        }
