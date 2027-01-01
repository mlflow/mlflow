"""Huey job function for the UI-triggered `mlflow.genai.evaluate` flow.

This module backs the `POST /ajax-api/3.0/mlflow/genai/evaluate/invoke` endpoint
used by the "Run evaluation" modal's "Run judges" button.
"""

import logging
import os

import mlflow
from mlflow.client import MlflowClient
from mlflow.entities.run_status import RunStatus
from mlflow.environment_variables import (
    _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN,
    MLFLOW_SERVER_JUDGE_INVOKE_MAX_WORKERS,
)
from mlflow.exceptions import MlflowException
from mlflow.genai.scorers.base import (
    SCORER_BACKEND_TRACKING,
    Scorer,
    _job_executor_scorer_context,
)
from mlflow.genai.scorers.scorer_utils import _parse_serialized_scorer
from mlflow.server.jobs import job
from mlflow.store.tracking import MAX_TRACE_LINKS_PER_REQUEST
from mlflow.utils.validation import _validate_scorer_destination_options

_logger = logging.getLogger(__name__)

INVOKE_GENAI_EVALUATE_JOB_NAME = "invoke_genai_evaluate"


@job(name=INVOKE_GENAI_EVALUATE_JOB_NAME, max_workers=MLFLOW_SERVER_JUDGE_INVOKE_MAX_WORKERS.get())
def invoke_genai_evaluate_job(
    trace_ids: list[str],
    serialized_scorers: list[str],
    run_id: str,
    username: str | None = None,
    scorer_versions: list[int | None] | None = None,
    experiment_id: str | None = None,
):
    """
    Run `mlflow.genai.evaluate` against a fixed set of traces and scorers,
    writing all outputs (dataset input, assessments, aggregate metrics) into
    the pre-existing run identified by `run_id`.
    """
    # Identifies the caller to the gateway for judge calls; tracking itself goes to the store.
    if username is not None:
        os.environ["MLFLOW_TRACKING_USERNAME"] = username
        if internal_token := _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.get():
            os.environ["MLFLOW_TRACKING_PASSWORD"] = internal_token

    client = MlflowClient()

    try:
        # The submitting handler checks this too, but the job can have been queued by an earlier
        # version or run with different LiteLLM settings.
        for serialized_scorer in serialized_scorers:
            _validate_scorer_destination_options(
                _parse_serialized_scorer(serialized_scorer), show_value=False
            )
        if experiment_id is None:
            experiment_id = client.get_run(run_id).info.experiment_id
        # The submitting handler only rejects traces that already exist in another experiment, so
        # a trace created with a requested ID after submission is dropped here like a missing one.
        # Decide from metadata alone so out-of-experiment span data is never loaded, and so
        # in-experiment traces whose spans are not ready yet are still linked to the run.
        tracing_client = client._tracing_client
        experiment_trace_ids = {
            info.trace_id
            for info in tracing_client.store.batch_get_trace_infos(
                trace_ids, experiment_ids=[experiment_id]
            )
            if str(info.experiment_id) == str(experiment_id)
        }
        linked_trace_ids = [trace_id for trace_id in trace_ids if trace_id in experiment_trace_ids]
        for i in range(0, len(linked_trace_ids), MAX_TRACE_LINKS_PER_REQUEST):
            client.link_traces_to_run(linked_trace_ids[i : i + MAX_TRACE_LINKS_PER_REQUEST], run_id)
        traces = (
            tracing_client.batch_get_traces(linked_trace_ids, experiment_ids=[experiment_id])
            if linked_trace_ids
            else []
        )
        # Reconstructing a custom scorer executes its code, which is permitted only in the
        # executor (never in the tracking server process).
        with _job_executor_scorer_context():
            scorers = [Scorer.model_validate_json(s) for s in serialized_scorers]
        if scorer_versions is not None:
            if len(scorer_versions) != len(scorers):
                raise MlflowException.invalid_parameter_value(
                    "scorer_versions must have the same length as serialized_scorers"
                )
            for scorer, scorer_version in zip(scorers, scorer_versions, strict=True):
                if scorer_version is not None:
                    scorer._set_registration_metadata(
                        backend=SCORER_BACKEND_TRACKING,
                        experiment_id=experiment_id,
                        sampling_config=None,
                        scorer_version=scorer_version,
                    )
    except Exception:
        _logger.exception("genai evaluate job failed during setup for run %s", run_id)
        client.set_terminated(run_id, RunStatus.to_string(RunStatus.FAILED))
        raise

    with mlflow.start_run(run_id=run_id):
        mlflow.genai.evaluate(data=traces, scorers=scorers)

    return {
        "run_id": run_id,
        "total_traces": len(trace_ids),
        "scorer_count": len(scorers),
    }
