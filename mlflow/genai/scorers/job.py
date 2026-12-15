"""Huey job functions for async scorer invocation."""

import json
import logging
import os
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlflow.entities import AssessmentError, AssessmentSource, AssessmentSourceType, Feedback, Trace
from mlflow.entities.assessment import FeedbackValue
from mlflow.environment_variables import (
    _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN,
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_GENAI_EVAL_MAX_WORKERS,
    MLFLOW_SERVER_JUDGE_INVOKE_MAX_WORKERS,
    MLFLOW_SERVER_ONLINE_SCORING_MAX_WORKERS,
    MLFLOW_SERVER_SCORER_INVOKE_BATCH_SIZE,
)
from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation.entities import EvalItem
from mlflow.genai.evaluation.session_utils import (
    evaluate_session_level_scorers,
    get_first_trace_in_session,
)
from mlflow.genai.scorers.base import (
    SCORER_BACKEND_TRACKING,
    Scorer,
    _job_executor_scorer_context,
    _serialized_scorer_is_custom_code,
    warn_session_level_unsupported_online,
)
from mlflow.genai.scorers.online import (
    OnlineScorer,
    OnlineScoringConfig,
    OnlineSessionScoringProcessor,
    OnlineTraceScoringProcessor,
)
from mlflow.genai.scorers.online.trace_loader import OnlineTraceLoader
from mlflow.genai.scorers.online.trace_processor import DryRunTrace
from mlflow.genai.scorers.scorer_utils import (
    _parse_serialized_scorer,
    container_scoring_enabled,
    custom_scorer_execution_blocked,
)
from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR
from mlflow.server.handlers import _get_tracking_store
from mlflow.server.jobs import job, submit_job
from mlflow.store.tracking.abstract_store import AbstractStore
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import AssessmentMetadataKey, TraceMetadataKey
from mlflow.utils.validation import _validate_scorer_destination_options
from mlflow.utils.workspace_context import ServerWorkspaceContext

if TYPE_CHECKING:
    from mlflow.server.jobs.job_container import DockerJobPlan

_logger = logging.getLogger(__name__)

# Constants for job names that are referenced in multiple locations
INVOKE_SCORER_JOB_NAME = "invoke_scorer"
ONLINE_TRACE_SCORER_JOB_NAME = "run_online_trace_scorer"
ONLINE_SESSION_SCORER_JOB_NAME = "run_online_session_scorer"
ONLINE_TRACE_SCORER_DRY_RUN_JOB_NAME = "run_online_trace_scorer_dry_run"


@dataclass
class ScorerFailure:
    error_code: str
    error_message: str


@dataclass
class TraceResult:
    assessments: list[Any] = field(default_factory=list)
    failures: list[ScorerFailure] = field(default_factory=list)


@dataclass
class DryRunTraceResult(TraceResult):
    """One trace's result in a dry run (see ``run_online_trace_scorer_dry_run_job``).

    ``assessments`` are the feedbacks the online trace scoring job would log on the trace,
    including the error feedbacks it logs for a failure, which are also listed in ``failures``.
    """

    # OK, ERROR (the trace has failures), or NOT_SCORED (online scoring would not score the trace;
    # ``reason`` says why).
    status: str = "OK"
    reason: str | None = None


def _extract_failures_from_feedbacks(feedbacks: list[Any]) -> list[ScorerFailure]:
    return [
        ScorerFailure(
            error_code=feedback.error.error_code,
            error_message=feedback.error.error_message,
        )
        for feedback in feedbacks
        if feedback.error
    ]


def _online_scorer_skip_reason(online_scorer: OnlineScorer) -> str | None:
    """Why an online scoring job must not run this scorer, or None if it can run it.

    Online scoring runs custom scorers only in job containers, never in the job's own process, and
    only while custom scorers are enabled. The scheduler and the tracking store check this too,
    but a job can run on a job runner whose settings differ from the ones it was submitted with.
    Scorers whose options set where their LLM client sends requests are skipped as well: the
    register and invoke handlers reject those options, but scorers stored before those checks
    existed can still carry them.
    """
    serialized_data = _parse_serialized_scorer(online_scorer.serialized_scorer)
    try:
        # The reason is logged, so the stored values it rejects are left out of it.
        _validate_scorer_destination_options(serialized_data, show_value=False)
    except MlflowException as e:
        return e.message
    if not _serialized_scorer_is_custom_code(serialized_data):
        return None
    if not container_scoring_enabled():
        return (
            "online scoring runs custom scorers only in job containers "
            "(MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND=docker)."
        )
    if custom_scorer_execution_blocked(serialized_data):
        return (
            "custom scorer execution is disabled (set MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS to "
            "enable)."
        )
    return None


def _online_scorers_this_job_can_run(online_scorers: list[OnlineScorer]) -> list[OnlineScorer]:
    """Drop the scorers this online scoring job must not run (see _online_scorer_skip_reason)."""
    runnable = []
    for online_scorer in online_scorers:
        if reason := _online_scorer_skip_reason(online_scorer):
            kind = (
                "custom scorer"
                if _serialized_scorer_is_custom_code(online_scorer.serialized_scorer)
                else "scorer"
            )
            _logger.warning(f"Skipping {kind} '{online_scorer.name}': {reason}")
        else:
            runnable.append(online_scorer)
    return runnable


@job(
    name=ONLINE_TRACE_SCORER_JOB_NAME,
    max_workers=MLFLOW_SERVER_ONLINE_SCORING_MAX_WORKERS.get(),
    exclusive=["experiment_id"],
)
def run_online_trace_scorer_job(
    experiment_id: str,
    online_scorers: list[dict[str, Any]],
) -> None:
    """
    Job that fetches samples of individual traces and runs scorers on them.

    This job is exclusive per experiment_id to prevent duplicate scoring of the same
    experiment. Multiple jobs with different scorers for the same experiment will not
    run simultaneously, ensuring consistent checkpoint management.

    Args:
        experiment_id: The experiment ID to fetch traces from.
        online_scorers: List of OnlineScorer dicts specifying which scorers to run.
    """
    scorer_objects = [
        OnlineScorer(
            name=scorer_dict["name"],
            serialized_scorer=scorer_dict["serialized_scorer"],
            online_config=OnlineScoringConfig(**scorer_dict["online_config"]),
            scorer_version=scorer_dict.get("scorer_version"),
        )
        for scorer_dict in online_scorers
    ]

    # Lazy import: the container scoring module imports the job utils, which load this module's job
    # functions when imported.
    from mlflow.genai.scorers.online.container_scoring import OnlineContainerScorer

    scorer_objects = _online_scorers_this_job_can_run(scorer_objects)
    # Custom scorers run only in job containers, so their code is never loaded in this process.
    container_scorer = (
        OnlineContainerScorer(experiment_id, ONLINE_TRACE_SCORER_JOB_NAME)
        if container_scoring_enabled()
        else None
    )
    processor = OnlineTraceScoringProcessor.create(
        experiment_id, scorer_objects, _get_tracking_store(), container_scorer=container_scorer
    )
    processor.process_traces()


@job(
    name=ONLINE_SESSION_SCORER_JOB_NAME,
    max_workers=MLFLOW_SERVER_ONLINE_SCORING_MAX_WORKERS.get(),
    exclusive=["experiment_id"],
)
def run_online_session_scorer_job(
    experiment_id: str,
    online_scorers: list[dict[str, Any]],
) -> None:
    """
    Job that finds completed sessions and runs session-level scorers on them.

    This job is exclusive per experiment_id to prevent duplicate scoring of the same
    experiment. Multiple jobs with different scorers for the same experiment will not
    run simultaneously, ensuring consistent checkpoint management.

    Args:
        experiment_id: The experiment ID to fetch sessions from.
        online_scorers: List of OnlineScorer dicts specifying which scorers to run.
    """
    scorer_objects = [
        OnlineScorer(
            name=scorer_dict["name"],
            serialized_scorer=scorer_dict["serialized_scorer"],
            online_config=OnlineScoringConfig(**scorer_dict["online_config"]),
            scorer_version=scorer_dict.get("scorer_version"),
        )
        for scorer_dict in online_scorers
    ]

    # Lazy import: see run_online_trace_scorer_job.
    from mlflow.genai.scorers.online.container_scoring import OnlineContainerScorer

    scorer_objects = _online_scorers_this_job_can_run(scorer_objects)
    # Custom scorers run only in job containers, so their code is never loaded in this process.
    container_scorer = (
        OnlineContainerScorer(experiment_id, ONLINE_SESSION_SCORER_JOB_NAME)
        if container_scoring_enabled()
        else None
    )
    processor = OnlineSessionScoringProcessor.create(
        experiment_id, scorer_objects, _get_tracking_store(), container_scorer=container_scorer
    )
    processor.process_sessions()


@job(
    name=ONLINE_TRACE_SCORER_DRY_RUN_JOB_NAME,
    max_workers=MLFLOW_SERVER_ONLINE_SCORING_MAX_WORKERS.get(),
    exclusive=["experiment_id"],
)
def run_online_trace_scorer_dry_run_job(
    experiment_id: str,
    online_scorers: list[dict[str, Any]],
    trace_ids: list[str],
) -> dict[str, Any]:
    """
    Job that scores the given traces with one scorer as the online trace scoring job would, and
    returns the results instead of logging them.

    It makes the online trace scoring job's checks and runs its scoring
    (``OnlineTraceScoringProcessor.dry_run``), in job containers for a custom scorer, at a sample
    rate of 1 and without the scorer's filter. It writes no assessments, reads no time window and
    does not move the checkpoint. Its job containers get the resource limits of the online trace
    scoring job.

    This job is exclusive per experiment_id because its job containers have one label per
    experiment, and a job removes containers with its label when it starts.

    Args:
        experiment_id: The experiment the traces belong to.
        online_scorers: A list of one OnlineScorer dict, as the online trace scoring job takes
            them.
        trace_ids: The traces to score.

    Returns:
        Dict mapping each trace ID, in the order given, to its DryRunTraceResult.

    Raises:
        MlflowException: If the online trace scoring job would skip the scorer, or the scorer is
            session-level.
    """
    if len(online_scorers) != 1:
        raise MlflowException.invalid_parameter_value(
            f"A dry run runs one scorer, but {len(online_scorers)} were given."
        )
    [online_scorer] = [
        OnlineScorer(
            name=scorer_dict["name"],
            serialized_scorer=scorer_dict["serialized_scorer"],
            online_config=OnlineScoringConfig(**{
                **scorer_dict["online_config"],
                "sample_rate": 1.0,
                "filter_string": None,
            }),
            scorer_version=scorer_dict.get("scorer_version"),
        )
        for scorer_dict in online_scorers
    ]
    if reason := _online_scorer_skip_reason(online_scorer):
        raise MlflowException.invalid_parameter_value(
            f"Automatic evaluation skips scorer '{online_scorer.name}': {reason}"
        )

    # Lazy import: see run_online_trace_scorer_job.
    from mlflow.genai.scorers.online.container_scoring import OnlineContainerScorer

    container_scorer = (
        OnlineContainerScorer(
            experiment_id,
            ONLINE_TRACE_SCORER_JOB_NAME,
            container_label=f"{ONLINE_TRACE_SCORER_DRY_RUN_JOB_NAME}-{experiment_id}",
        )
        if container_scoring_enabled()
        else None
    )
    processor = OnlineTraceScoringProcessor.create(
        experiment_id, [online_scorer], _get_tracking_store(), container_scorer=container_scorer
    )
    return {
        trace_id: asdict(_dry_run_trace_result(trace))
        for trace_id, trace in processor.dry_run(trace_ids).items()
    }


def _dry_run_trace_result(trace: DryRunTrace) -> DryRunTraceResult:
    if trace.not_scored_reason is not None:
        return DryRunTraceResult(status="NOT_SCORED", reason=trace.not_scored_reason)
    failures = _extract_failures_from_feedbacks(trace.feedbacks)
    return DryRunTraceResult(
        assessments=[feedback.to_dictionary() for feedback in trace.feedbacks],
        failures=failures,
        status="ERROR" if failures else "OK",
    )


@job(name=INVOKE_SCORER_JOB_NAME, max_workers=MLFLOW_SERVER_JUDGE_INVOKE_MAX_WORKERS.get())
def invoke_scorer_job(
    experiment_id: str,
    serialized_scorer: str,
    trace_ids: list[str],
    log_assessments: bool = True,
    username: str | None = None,
    scorer_version: int | None = None,
) -> dict[str, Any]:
    """
    Huey job function for async scorer invocation.

    Reuses the core scoring logic from the evaluation harness
    for consistency and feature parity.

    Args:
        experiment_id: The experiment ID for the traces.
        serialized_scorer: JSON string of the serialized scorer.
        trace_ids: List of trace IDs to evaluate.
        log_assessments: Whether to log assessments to the traces.
        username: The authenticated user who triggered the job, propagated to
            gateway requests so they are authorised as this user.
        scorer_version: The registered scorer version, if invoking a registered scorer.

    Returns:
        Dict mapping trace_id to TraceResult (assessments and failures).
    """
    # Propagate the original user identity to gateway requests. These env vars
    # are read by get_gateway_litellm_config() and encoded into a Basic auth
    # header so the auth middleware can authenticate as the correct user.
    if username is not None:
        os.environ["MLFLOW_TRACKING_USERNAME"] = username
        if internal_token := _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.get():
            os.environ["MLFLOW_TRACKING_PASSWORD"] = internal_token

    # Deserialize scorer. Reconstructing a custom scorer executes its code, which is permitted
    # only in the executor (never in the tracking server process).
    with _job_executor_scorer_context():
        scorer = Scorer.model_validate_json(serialized_scorer)
    if scorer_version is not None:
        scorer._set_registration_metadata(
            backend=SCORER_BACKEND_TRACKING,
            experiment_id=experiment_id,
            sampling_config=None,
            scorer_version=scorer_version,
        )

    tracking_store = _get_tracking_store()

    if scorer.is_session_level_scorer:
        result = _run_session_scorer(
            scorer, trace_ids, tracking_store, log_assessments, experiment_id
        )
    else:
        result = _run_single_turn_scorer_batch(
            scorer, trace_ids, tracking_store, log_assessments, experiment_id
        )

    return {trace_id: asdict(trace_result) for trace_id, trace_result in result.items()}


_DOCKER_TRACES_FILE = "traces.json"


def _is_custom_code_only(scorer_data: dict[str, Any]) -> bool:
    """Whether a serialized scorer is a custom @scorer, or an ensemble made only of them."""
    ensemble = scorer_data.get("ensemble_scorer_data")
    if isinstance(ensemble, dict):
        subs = ensemble.get("scorers") or []
        return bool(subs) and all(
            isinstance(sub, dict) and _is_custom_code_only(sub) for sub in subs
        )
    return scorer_data.get("call_source") is not None


def _docker_supports_invoke_scorer_params(params: dict[str, Any]) -> bool:
    """Whether the docker job executor can run an on-demand scorer job with these parameters.

    Job containers have no network access, so only custom @scorer scorers (or ensembles made only
    of them) can run there.
    """
    try:
        scorer_data = _parse_serialized_scorer(params["serialized_scorer"])
    except (KeyError, TypeError, MlflowException):
        return False
    return isinstance(scorer_data, dict) and _is_custom_code_only(scorer_data)


def _is_optional_str(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _feedback_from_container(raw: Any) -> Feedback:
    """Rebuild a ``Feedback`` from a job container's untrusted output.

    Only the fields a scorer produces are kept. The source is always code, and fields that act on
    other assessments or on the stored row (``overrides``, ``valid``, ``assessment_id``,
    timestamps) are dropped, so a scorer cannot hide or replace existing feedback on its traces.
    Reserved ``mlflow.*`` metadata is dropped too; the host adds the trusted values itself (see
    ``_add_host_metadata``).
    """
    if not isinstance(raw, dict):
        raise MlflowException("The job container returned a malformed assessment.")
    name = raw.get("assessment_name")
    value = raw.get("feedback")
    metadata = raw.get("metadata") or {}
    if not (
        isinstance(name, str)
        and name
        and isinstance(value, dict)
        and isinstance(value.get("serialized_value"), (dict, type(None)))
        and _is_optional_str(raw.get("rationale"))
        and isinstance(metadata, dict)
        and all(isinstance(key, str) for key in metadata)
    ):
        raise MlflowException("The job container returned a malformed assessment.")

    error = value.get("error")
    if error is not None:
        if not (
            isinstance(error, dict)
            and isinstance(error.get("error_code"), str)
            and _is_optional_str(error.get("error_message"))
            and _is_optional_str(error.get("stack_trace"))
        ):
            raise MlflowException("The job container returned a malformed assessment error.")
        error = AssessmentError(
            error_code=error["error_code"],
            error_message=error.get("error_message"),
            stack_trace=error.get("stack_trace"),
        )

    source = raw.get("source")
    source_id = source.get("source_id") if isinstance(source, dict) else None
    return Feedback(
        name=name,
        # `serialized_value` holds an int that `value` holds as a float
        value=FeedbackValue.from_dictionary({
            "value": value.get("value"),
            "serialized_value": value.get("serialized_value"),
        }).value,
        error=error,
        rationale=raw.get("rationale"),
        source=AssessmentSource(
            source_type=AssessmentSourceType.CODE,
            source_id=source_id if isinstance(source_id, str) and source_id else name,
        ),
        metadata={key: val for key, val in metadata.items() if not key.startswith("mlflow.")}
        or None,
    )


def _add_host_metadata(
    feedbacks: list[Feedback],
    trace: Trace,
    scorer_data: dict[str, Any],
    scorer_version: int | None,
) -> None:
    """Add the reserved metadata that local scoring records, from values the host trusts.

    Mirrors the session ID that session-level scoring adds and the registered scorer provenance
    from ``add_scorer_metadata``, without trusting the job container's copy of either.
    """
    host_metadata = {}
    if scorer_data.get("is_session_level_scorer") and (
        session_id := trace.info.trace_metadata.get(TraceMetadataKey.TRACE_SESSION)
    ):
        host_metadata[TraceMetadataKey.TRACE_SESSION] = session_id
    if scorer_version is not None:
        host_metadata[AssessmentMetadataKey.SCORER_NAME] = scorer_data.get("name")
        host_metadata[AssessmentMetadataKey.SCORER_VERSION] = str(scorer_version)
    if host_metadata:
        for feedback in feedbacks:
            feedback.metadata = {**(feedback.metadata or {}), **host_metadata}


def _scorer_failure_from_container(raw: Any) -> ScorerFailure:
    if not (
        isinstance(raw, dict)
        and isinstance(raw.get("error_code"), str)
        and isinstance(raw.get("error_message"), str)
    ):
        raise MlflowException("The job container returned a malformed scorer failure.")
    return ScorerFailure(error_code=raw["error_code"], error_message=raw["error_message"])


def _trace_result_from_container(raw: Any) -> tuple[list[Feedback], list[ScorerFailure]]:
    if not isinstance(raw, dict):
        raise MlflowException("The job container returned a malformed trace result.")
    assessments = raw.get("assessments") or []
    failures = raw.get("failures") or []
    if not (isinstance(assessments, list) and isinstance(failures, list)):
        raise MlflowException("The job container returned a malformed trace result.")
    return (
        [_feedback_from_container(a) for a in assessments],
        [_scorer_failure_from_container(f) for f in failures],
    )


def _plan_invoke_scorer_job_for_docker(
    params: dict[str, Any], input_dir: Path, container_input_dir: str
) -> "DockerJobPlan":
    """Plan an on-demand scorer run for a job container that has no network access.

    Runs on the host. It fetches the job's traces into ``input_dir`` for the container, which only
    scores them (see ``_score_traces_from_file``). Afterwards ``finalize`` checks the container's
    untrusted output and logs the assessments, only on this job's own traces, using the traces
    fetched here rather than anything the container could have changed.
    """
    # Lazy import: the job container module imports the job utils, which load this module's job
    # functions when imported.
    from mlflow.server.jobs.job_container import DockerJobPlan

    serialized_scorer = params["serialized_scorer"]
    if not _docker_supports_invoke_scorer_params(params):
        raise MlflowException.invalid_parameter_value(
            "The docker job executor runs scorers without network access, so it supports only "
            "custom @scorer scorers and ensembles made only of them. This scorer includes a "
            "built-in or judge scorer, which needs network access."
        )

    trace_ids = list(params["trace_ids"])
    trace_map = _fetch_traces_batch(trace_ids, _get_tracking_store(), params["experiment_id"])
    (input_dir / _DOCKER_TRACES_FILE).write_text(
        json.dumps([trace_map[trace_id].to_dict() for trace_id in trace_ids])
    )
    log_assessments = params.get("log_assessments", True)
    scorer_data = _parse_serialized_scorer(serialized_scorer)
    scorer_version = params.get("scorer_version")

    def finalize(value: Any) -> dict[str, Any]:
        from mlflow.genai.evaluation.harness import _log_assessments

        if not isinstance(value, dict) or not set(value) <= set(trace_map):
            raise MlflowException("The job container returned results for traces outside this job.")
        # Check every entry before logging any, so a malformed entry cannot leave the job partly
        # logged.
        parsed = {trace_id: _trace_result_from_container(raw) for trace_id, raw in value.items()}
        for trace_id, (feedbacks, _) in parsed.items():
            _add_host_metadata(feedbacks, trace_map[trace_id], scorer_data, scorer_version)
        if log_assessments:
            # Log to the backend store the traces were fetched from, whatever the job runner
            # process's own tracking URI is.
            client = TracingClient(tracking_uri=os.environ.get(BACKEND_STORE_URI_ENV_VAR))
            for trace_id, (feedbacks, _) in parsed.items():
                if feedbacks:
                    _log_assessments(
                        run_id=None,
                        trace=trace_map[trace_id],
                        assessments=feedbacks,
                        client=client,
                    )
        return {
            trace_id: asdict(
                TraceResult(assessments=[f.to_dictionary() for f in feedbacks], failures=failures)
            )
            for trace_id, (feedbacks, failures) in parsed.items()
        }

    return DockerJobPlan(
        fn_fullname=f"{__name__}._score_traces_from_file",
        params={
            "serialized_scorer": serialized_scorer,
            "traces_path": f"{container_input_dir}/{_DOCKER_TRACES_FILE}",
            "experiment_id": params["experiment_id"],
            "scorer_version": params.get("scorer_version"),
        },
        finalize=finalize,
    )


def _score_traces_from_file(
    serialized_scorer: str,
    traces_path: str,
    experiment_id: str,
    scorer_version: int | None = None,
) -> dict[str, Any]:
    """Score traces read from a file, without touching the tracking store.

    Runs inside a job container that has no network access (see
    ``_plan_invoke_scorer_job_for_docker``), so it returns the results instead of logging them.
    """
    with _job_executor_scorer_context():
        scorer = Scorer.model_validate_json(serialized_scorer)
    if scorer_version is not None:
        scorer._set_registration_metadata(
            backend=SCORER_BACKEND_TRACKING,
            experiment_id=experiment_id,
            sampling_config=None,
            scorer_version=scorer_version,
        )
    traces = [Trace.from_dict(d) for d in json.loads(Path(traces_path).read_text())]
    if scorer.is_session_level_scorer:
        result = _score_session_traces(scorer, traces, log_assessments=False)
    else:
        trace_map = {trace.info.trace_id: trace for trace in traces}
        result = _score_single_turn_traces(scorer, trace_map, log_assessments=False)
    return {trace_id: asdict(trace_result) for trace_id, trace_result in result.items()}


def _fetch_traces_batch(
    trace_ids: list[str],
    tracking_store: AbstractStore,
    experiment_id: str,
) -> dict[str, Trace]:
    """
    Fetch traces in batch and return a mapping.

    Attempts to load traces from the tracking store first. For any traces
    whose span data is stored in an artifact repository (e.g. S3) rather
    than in the tracking store, falls back to downloading from the artifact
    repository.

    Args:
        trace_ids: List of trace IDs to fetch.
        tracking_store: The tracking store instance.
        experiment_id: The experiment the job was submitted for. Traces in any other
            experiment are treated as not found.

    Returns:
        Dict mapping trace_id to Trace.

    Raises:
        MlflowException: If any trace IDs are not found in the experiment.
    """
    loader = OnlineTraceLoader(tracking_store)
    # The submitting handler only rejects traces that already exist in another experiment, so
    # a trace created with a requested ID after submission must be excluded here. Scoping the
    # lookup keeps its spans from being loaded; the check below guards stores that ignore it.
    traces = loader.fetch_traces(trace_ids, experiment_ids=[experiment_id])
    trace_map = {
        t.info.trace_id: t for t in traces if str(t.info.experiment_id) == str(experiment_id)
    }

    if missing_ids := [tid for tid in trace_ids if tid not in trace_map]:
        raise MlflowException(f"Traces not found: {missing_ids}")

    return trace_map


def _run_session_scorer(
    scorer: Any,
    trace_ids: list[str],
    tracking_store: AbstractStore,
    log_assessments: bool,
    experiment_id: str,
) -> dict[str, TraceResult]:
    """
    Run a session-level scorer on all traces as a conversation.

    Reuses evaluate_session_level_scorers from the evaluation harness.

    Args:
        scorer: The scorer instance.
        trace_ids: List of trace IDs (representing a session).
        tracking_store: The tracking store instance.
        log_assessments: Whether to log assessments to the traces.
        experiment_id: The experiment the job was submitted for.

    Returns:
        Dict mapping trace_id to TraceResult.
    """
    trace_map = _fetch_traces_batch(trace_ids, tracking_store, experiment_id)

    # Preserve order of traces as requested
    traces = [trace_map[tid] for tid in trace_ids]
    return _score_session_traces(scorer, traces, log_assessments)


def _score_session_traces(
    scorer: Scorer,
    traces: list[Trace],
    log_assessments: bool,
) -> dict[str, TraceResult]:
    """Run a session-level scorer on already-fetched traces, in conversation order."""
    from mlflow.genai.evaluation.harness import _log_assessments

    if scorer.session_level is not None:
        warn_session_level_unsupported_online(scorer.name)
    session_items = [EvalItem.from_trace(t) for t in traces]

    # Get session_id from the first trace's metadata
    first_session_item = get_first_trace_in_session(session_items)
    trace_metadata = first_session_item.trace.info.trace_metadata or {}
    session_id = trace_metadata.get(TraceMetadataKey.TRACE_SESSION)

    if not session_id:
        raise MlflowException(
            "Session-level scorer requires traces with session metadata. "
            f"Trace {first_session_item.trace.info.trace_id} is missing "
            f"'{TraceMetadataKey.TRACE_SESSION}' in its metadata."
        )

    first_trace = first_session_item.trace
    first_trace_id = first_trace.info.trace_id

    try:
        eval_result = evaluate_session_level_scorers(
            session_id=session_id,
            session_items=session_items,
            multi_turn_scorers=[scorer],
        )

        feedbacks = eval_result.assessments

        failures = _extract_failures_from_feedbacks(feedbacks)

        if log_assessments and feedbacks:
            _log_assessments(
                run_id=None,  # No MLflow run context in API path
                trace=first_trace,
                assessments=feedbacks,
            )

        return {
            first_trace_id: TraceResult(
                assessments=[f.to_dictionary() for f in feedbacks],
                failures=failures,
            )
        }
    except Exception as e:
        return {
            first_trace_id: TraceResult(
                failures=[ScorerFailure(error_code=type(e).__name__, error_message=str(e))]
            )
        }


def _run_single_turn_scorer_batch(
    scorer: Any,
    trace_ids: list[str],
    tracking_store: AbstractStore,
    log_assessments: bool,
    experiment_id: str,
) -> dict[str, TraceResult]:
    """
    Run a single-turn scorer on each trace in parallel.

    Args:
        scorer: The scorer instance.
        trace_ids: List of trace IDs to evaluate.
        tracking_store: The tracking store instance.
        log_assessments: Whether to log assessments to the traces.
        experiment_id: The experiment the job was submitted for.

    Returns:
        Dict mapping trace_id to TraceResult.
    """
    trace_map = _fetch_traces_batch(trace_ids, tracking_store, experiment_id)
    return _score_single_turn_traces(scorer, trace_map, log_assessments)


def _score_single_turn_traces(
    scorer: Scorer,
    trace_map: dict[str, Trace],
    log_assessments: bool,
) -> dict[str, TraceResult]:
    """Run a single-turn scorer on each already-fetched trace in parallel."""
    # Import here, in the calling thread before the pool starts, so the harness's optional
    # dependency imports (e.g. litellm) never run concurrently in worker threads.
    from mlflow.genai.evaluation.harness import _compute_eval_scores, _log_assessments

    def process_trace(trace_id: str, trace: Trace) -> tuple[str, TraceResult]:
        eval_item = EvalItem.from_trace(trace)

        try:
            # Use _compute_eval_scores from harness - supports scorer tracing,
            # captures stack traces on errors
            result = _compute_eval_scores(
                eval_item=eval_item,
                scorers=[scorer],
            )
            feedbacks = result.assessments

            failures = _extract_failures_from_feedbacks(feedbacks)

            if log_assessments and feedbacks:
                _log_assessments(
                    run_id=None,  # No MLflow run context in API path
                    trace=trace,
                    assessments=feedbacks,
                )

            return trace_id, TraceResult(
                assessments=[f.to_dictionary() for f in feedbacks],
                failures=failures,
            )
        except Exception as e:
            return trace_id, TraceResult(
                failures=[ScorerFailure(error_code=type(e).__name__, error_message=str(e))]
            )

    max_workers = min(len(trace_map), MLFLOW_GENAI_EVAL_MAX_WORKERS.get())
    results: dict[str, TraceResult] = {}

    with ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="MlflowScorerInvoke",
    ) as executor:
        futures = {
            executor.submit(process_trace, tid, trace): tid for tid, trace in trace_map.items()
        }
        for future in as_completed(futures):
            trace_id, result = future.result()
            results[trace_id] = result

    return results


def _group_traces_by_session_id(
    trace_ids: list[str],
    tracking_store: AbstractStore,
) -> dict[str, list[str]]:
    """
    Group trace_ids by their session_id metadata.

    Fetches trace info from the tracking store and groups them by session_id.
    Traces without a session_id are skipped.

    Args:
        trace_ids: List of trace IDs to group.
        tracking_store: The tracking store instance.

    Returns:
        Dictionary mapping session_id to list of trace_ids, sorted by timestamp.
    """
    session_groups: dict[str, list[str]] = {}
    # trace_id -> (session_id, timestamp_ms)
    trace_info_cache: dict[str, tuple[str, int | None]] = {}

    trace_infos = tracking_store.batch_get_trace_infos(trace_ids)

    for trace_info in trace_infos:
        trace_metadata = trace_info.trace_metadata or {}
        if session_id := trace_metadata.get(TraceMetadataKey.TRACE_SESSION):
            if session_id not in session_groups:
                session_groups[session_id] = []
            session_groups[session_id].append(trace_info.trace_id)
            trace_info_cache[trace_info.trace_id] = (session_id, trace_info.timestamp_ms)

    # Sort trace_ids within each session by trace timestamp (None timestamps sort last)
    for session_id in session_groups:
        session_groups[session_id] = sorted(
            session_groups[session_id],
            key=lambda tid: trace_info_cache.get(tid, ("", None))[1] or float("inf"),
        )

    return session_groups


def get_trace_batches_for_scorer(
    trace_ids: list[str],
    scorer: Scorer,
    tracking_store: AbstractStore,
) -> list[list[str]]:
    """
    Get trace ID batches for scorer invocation.

    Handles batching logic for both session-level and single-turn scorers:
    - Session-level scorers: Groups traces by session_id, returns one batch per session.
    - Single-turn scorers: Batches traces based on MLFLOW_SERVER_SCORER_INVOKE_BATCH_SIZE.

    Args:
        trace_ids: List of trace IDs to evaluate.
        scorer: The validated Scorer instance.
        tracking_store: The tracking store instance.

    Returns:
        List of trace ID batches, where each batch should be submitted as a separate job.
    """
    if scorer.is_session_level_scorer:
        # For conversation judges, group traces by session_id
        session_groups = _group_traces_by_session_id(trace_ids, tracking_store)
        return list(session_groups.values())
    else:
        # For single-turn judges, batch traces into fixed-size batches
        batch_size = MLFLOW_SERVER_SCORER_INVOKE_BATCH_SIZE.get()
        return [trace_ids[i : i + batch_size] for i in range(0, len(trace_ids), batch_size)]


def run_online_scoring_scheduler() -> None:
    """
    Periodic task that fetches active online scorers and submits scoring jobs.

    Groups scorers by experiment_id and submits two jobs per experiment:
    1. Trace-level scoring job for single-turn scorers
    2. Session-level scoring job for session scorers

    Groups are shuffled to prevent starvation when there are limited job runners available.
    """
    tracking_store = _get_tracking_store()
    # Iterate on each workspaces in the tracking store to run all registered scorers
    for workspace_ctx in _get_online_scoring_workspace_contexts():
        with workspace_ctx as workspace:
            online_scorers = tracking_store.get_active_online_scorers()
            workspace_label = f" in workspace '{workspace}'" if workspace else ""
            _logger.debug(
                f"Online scoring scheduler found {len(online_scorers)} active scorers"
                f"{workspace_label}"
            )

            scorers_by_experiment: dict[str, list[OnlineScorer]] = defaultdict(list)
            for scorer in online_scorers:
                scorers_by_experiment[scorer.online_config.experiment_id].append(scorer)

            # Shuffle configs randomly to prevent scorer starvation when there are
            # limited job runners available
            experiment_groups = list(scorers_by_experiment.items())
            random.shuffle(experiment_groups)
            _logger.debug(
                f"Grouped into {len(experiment_groups)} experiments, submitting jobs per experiment"
            )

            for experiment_id, scorers in experiment_groups:
                # Separate scorers by type
                session_level_scorers = []
                trace_level_scorers = []

                for scorer in scorers:
                    try:
                        serialized_data = json.loads(scorer.serialized_scorer)
                        # A custom @scorer whose execution is disabled (flag off) is rejected at
                        # submit time; submitting it would raise and abort the whole scheduling
                        # pass, so skip it here (the server deserializes it as non-executing
                        # metadata, so the rejection no longer surfaces during this classification).
                        if custom_scorer_execution_blocked(serialized_data):
                            _logger.warning(
                                f"Skipping custom scorer '{scorer.name}'; custom scorer execution "
                                "is disabled (set MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS to enable)."
                            )
                            continue
                        # Raising here logs and skips just this scorer, like a malformed one. The
                        # error is logged, so the stored values it rejects are left out of it.
                        _validate_scorer_destination_options(serialized_data, show_value=False)
                        scorer_obj = Scorer.model_validate(serialized_data)
                        if scorer_obj.is_session_level_scorer:
                            session_level_scorers.append(scorer)
                        else:
                            trace_level_scorers.append(scorer)
                    except Exception as e:
                        _logger.warning(
                            f"Failed to load scorer '{scorer.name}'; scorer will be skipped: {e}"
                        )

                # Only submit jobs for scorer types that exist
                if trace_level_scorers:
                    _logger.debug(
                        f"Submitting trace scoring job for experiment {experiment_id} "
                        f"with {len(trace_level_scorers)} scorers"
                    )
                    trace_scorer_dicts = [asdict(scorer) for scorer in trace_level_scorers]
                    submit_job(
                        run_online_trace_scorer_job,
                        {"experiment_id": experiment_id, "online_scorers": trace_scorer_dicts},
                    )

                if session_level_scorers:
                    _logger.debug(
                        f"Submitting session scoring job for experiment {experiment_id} "
                        f"with {len(session_level_scorers)} scorers"
                    )
                    session_scorer_dicts = [asdict(scorer) for scorer in session_level_scorers]
                    submit_job(
                        run_online_session_scorer_job,
                        {"experiment_id": experiment_id, "online_scorers": session_scorer_dicts},
                    )


def _get_online_scoring_workspace_contexts():
    if not MLFLOW_ENABLE_WORKSPACES.get():
        return [nullcontext()]

    from mlflow.server.workspace_helpers import _get_workspace_store  # avoid circular import

    store = _get_workspace_store()
    workspaces = list(store.list_workspaces())
    if not workspaces:
        _logger.info("Online scoring scheduler found no workspaces; skipping.")
        return []

    # The scheduler runs on a thread of the periodic tasks consumer, next to other periodic tasks,
    # so each workspace is set only for this thread rather than in MLFLOW_WORKSPACE.
    return [ServerWorkspaceContext(workspace.name) for workspace in workspaces]
