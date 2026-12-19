"""
A `Harbor <https://harborframework.com>`_ job plugin that logs each Harbor job to MLflow as an
evaluation run.

Use it together with Harbor's ``atif2otel`` plugin, which uploads each trial's trajectory to
MLflow as a trace. List ``atif2otel`` first so that the traces exist when this plugin runs:

.. code-block:: bash

    export MLFLOW_TRACKING_URI=http://localhost:5000
    export MLFLOW_EXPERIMENT_NAME=my-harbor-evals
    harbor run -d <dataset> -a <agent> --plugin atif2otel --plugin mlflow

The plugin creates one run per job, logs each verifier reward as feedback on the trial's trace,
links the traces to the run and logs aggregate metrics. Running it again on a finished job with
``harbor job resume -p <job_dir> --plugin mlflow`` reuses the job's run and fills in anything
missing, so it also backfills jobs that ran without it.
"""

import asyncio
import hashlib
import logging
import re
import statistics
from collections import defaultdict
from typing import TYPE_CHECKING

from mlflow.entities import AssessmentSource, AssessmentSourceType, Metric, Param, RunStatus
from mlflow.environment_variables import MLFLOW_EXPERIMENT_NAME
from mlflow.exceptions import MlflowException
from mlflow.tracing.assessment import log_feedback
from mlflow.tracing.utils import generate_mlflow_trace_id_from_otel_trace_id
from mlflow.tracking import MlflowClient
from mlflow.tracking.fluent import set_experiment
from mlflow.utils.time import get_current_time_millis

if TYPE_CHECKING:
    from harbor.job import Job
    from harbor.models.job.result import JobResult
    from harbor.models.trial.result import TrialResult

_logger = logging.getLogger(__name__)

JOB_ID_TAG = "harbor.job_id"
VERIFIER_SOURCE = AssessmentSource(
    source_type=AssessmentSourceType.CODE, source_id="harbor-verifier"
)
# MlflowClient.link_traces_to_run accepts at most 100 trace IDs per call.
_LINK_BATCH_SIZE = 100
# Characters MLflow rejects in metric names, such as the "@" in Harbor dataset names like
# "terminal-bench@2.0".
_INVALID_METRIC_CHARS = re.compile(r"[^\w./\- :]")


def trace_id_for_trial(trial_name: str) -> str:
    # harbor-atif2otel seeds each trace's OTel trace ID with the trial directory name.
    digest = hashlib.sha256(trial_name.encode()).digest()[:16]
    return generate_mlflow_trace_id_from_otel_trace_id(int.from_bytes(digest, "big"))


class MlflowHarborPlugin:
    """
    Harbor job plugin, registered as ``mlflow`` in Harbor's ``harbor.plugins`` entry point group.

    Args:
        experiment_name: The MLflow experiment to log to. Defaults to the
            ``MLFLOW_EXPERIMENT_NAME`` environment variable and then to the job name, the same
            fallbacks as ``atif2otel``.
    """

    def __init__(self, *, experiment_name: str | None = None) -> None:
        self._experiment_name = experiment_name or MLFLOW_EXPERIMENT_NAME.get()
        self._client = MlflowClient()
        self._run_id: str | None = None

    async def on_job_start(self, job: "Job") -> None:
        # Harbor doesn't catch errors raised here, and MLflow must never fail the job.
        try:
            self._run_id = await asyncio.to_thread(self._start_run, job)
        except Exception:
            _logger.warning(
                "Failed to start an MLflow run for Harbor job %r. The job continues without "
                "MLflow logging.",
                job.config.job_name,
                exc_info=True,
            )

    async def on_job_end(self, job_result: "JobResult") -> None:
        if self._run_id is None:
            return
        try:
            await asyncio.to_thread(self._log_job_result, job_result)
        except Exception:
            _logger.warning(
                "Failed to log Harbor job %s to MLflow run %s.",
                job_result.id,
                self._run_id,
                exc_info=True,
            )
            await asyncio.to_thread(
                self._client.set_terminated, self._run_id, RunStatus.to_string(RunStatus.FAILED)
            )

    def _start_run(self, job: "Job") -> str:
        # atif2otel falls back to the job name, so use the same experiment for the run.
        experiment_id = set_experiment(self._experiment_name or job.config.job_name).experiment_id
        job_id = str(job.id)
        runs = self._client.search_runs(
            [experiment_id], filter_string=f"tags.`{JOB_ID_TAG}` = '{job_id}'", max_results=1
        )
        if runs:
            run_id = runs[0].info.run_id
            self._client.update_run(run_id, status=RunStatus.to_string(RunStatus.RUNNING))
            return run_id
        run = self._client.create_run(
            experiment_id, run_name=job.config.job_name, tags={JOB_ID_TAG: job_id}
        )
        return run.info.run_id

    def _log_job_result(self, job_result: "JobResult") -> None:
        trials = job_result.trial_results
        trace_ids = [tid for trial in trials if (tid := self._log_trial(trial, job_result))]
        for i in range(0, len(trace_ids), _LINK_BATCH_SIZE):
            self._client.link_traces_to_run(trace_ids[i : i + _LINK_BATCH_SIZE], self._run_id)
        if n_missing := len(trials) - len(trace_ids):
            _logger.warning(
                "%d of %d Harbor trials have no trace in MLflow, so their rewards are logged "
                "only as run metrics. Traces come from the atif2otel plugin: list it before "
                "`--plugin mlflow`, then run `harbor job resume -p <job_dir> --plugin mlflow` "
                "to link them.",
                n_missing,
                len(trials),
            )
        self._client.log_batch(
            self._run_id, metrics=_job_metrics(job_result), params=_job_params(trials)
        )
        self._client.set_terminated(self._run_id)

    def _log_trial(self, trial: "TrialResult", job_result: "JobResult") -> str | None:
        trace_id = trace_id_for_trial(trial.trial_name)
        try:
            trace = self._client.get_trace(trace_id, display=False)
        except MlflowException:
            return None

        tags = {
            JOB_ID_TAG: str(job_result.id),
            "harbor.trial_name": trial.trial_name,
            "harbor.task_name": trial.task_name,
        }
        if trial.exception_info:
            tags["harbor.exception_type"] = trial.exception_info.exception_type
        for key, value in tags.items():
            self._client.set_trace_tag(trace_id, key, value)

        logged = {a.name for a in trace.info.assessments if a.source == VERIFIER_SOURCE}
        # Harbor excludes rewards of trials that failed for reasons such as API errors.
        rewards = trial.verifier_result.rewards if trial.reward_valid else {}
        for name, value in rewards.items():
            if name not in logged:
                log_feedback(trace_id=trace_id, name=name, value=value, source=VERIFIER_SOURCE)
        return trace_id


def _job_params(trials: list["TrialResult"]) -> list[Param]:
    values = {
        "agent": {trial.agent_info.name for trial in trials},
        "model": {
            trial.agent_info.model_info.name for trial in trials if trial.agent_info.model_info
        },
        "dataset": {trial.source for trial in trials if trial.source},
    }
    return [Param(key, ",".join(sorted(v))) for key, v in values.items() if v]


def _job_metrics(job_result: "JobResult") -> list[Metric]:
    stats = job_result.stats
    rewards: dict[str, list[float]] = defaultdict(list)
    for trial in job_result.trial_results:
        if trial.reward_valid:
            for name, value in trial.verifier_result.rewards.items():
                rewards[name].append(value)

    values = {f"{name}/mean": statistics.fmean(v) for name, v in rewards.items()}
    values |= {
        "n_trials": len(job_result.trial_results),
        "n_errors": stats.n_errored_trials,
        "n_input_tokens": stats.n_input_tokens,
        "n_output_tokens": stats.n_output_tokens,
        "cost_usd": stats.cost_usd,
    }
    for eval_name, eval_stats in stats.evals.items():
        # Prefix with the agent/model/dataset key only when the job has several of them.
        prefix = f"{eval_name}/" if len(stats.evals) > 1 else ""
        values |= {f"{prefix}pass_at_{k}": v for k, v in eval_stats.pass_at_k.items()}
        if prefix:
            # Harbor's per-eval metrics (e.g. mean), since `<reward>/mean` covers the whole job.
            for metric in eval_stats.metrics:
                values |= {f"{prefix}{name}": v for name, v in metric.items()}

    timestamp = get_current_time_millis()
    return [
        Metric(_INVALID_METRIC_CHARS.sub("_", k), v, timestamp, 0)
        for k, v in values.items()
        if v is not None
    ]
