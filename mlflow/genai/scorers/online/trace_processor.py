"""Online scoring processor for executing scorers on traces."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mlflow.entities import Feedback, Trace
from mlflow.environment_variables import (
    MLFLOW_GENAI_EVAL_MAX_RETRIES,
    MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT,
    MLFLOW_ONLINE_SCORING_MAX_WORKER_THREADS,
)
from mlflow.exceptions import MlflowException
from mlflow.genai.scorers.base import Scorer, _UnexecutedDecoratorScorer
from mlflow.genai.scorers.online.constants import EXCLUDE_EVAL_RUN_TRACES_FILTER, MAX_TRACES_PER_JOB
from mlflow.genai.scorers.online.entities import OnlineScorer
from mlflow.genai.scorers.online.sampler import OnlineScorerSampler
from mlflow.genai.scorers.online.trace_checkpointer import (
    OnlineTraceCheckpointManager,
    OnlineTraceScoringCheckpoint,
)
from mlflow.genai.scorers.online.trace_loader import OnlineTraceLoader
from mlflow.store.tracking.abstract_store import AbstractStore
from mlflow.tracing.constant import TraceMetadataKey

if TYPE_CHECKING:
    # Type-only: importing the job container code here would import the server's job package,
    # which imports this module back through the tracking store.
    from mlflow.genai.scorers.online.container_scoring import OnlineContainerScorer

_logger = logging.getLogger(__name__)


@dataclass
class TraceScoringTask:
    """A task to score a single trace with multiple scorers."""

    trace: Trace
    scorers: list[Scorer]
    timestamp_ms: int


@dataclass
class DryRunTrace:
    """One trace of a dry run: the feedbacks online scoring would log on it, or why it would not
    score it.
    """

    feedbacks: list[Feedback] = field(default_factory=list)
    not_scored_reason: str | None = None


class OnlineTraceScoringProcessor:
    """Orchestrates online scoring of individual traces."""

    def __init__(
        self,
        trace_loader: OnlineTraceLoader,
        checkpoint_manager: OnlineTraceCheckpointManager,
        sampler: OnlineScorerSampler,
        experiment_id: str,
        container_scorer: "OnlineContainerScorer | None" = None,
    ):
        self._trace_loader = trace_loader
        self._checkpoint_manager = checkpoint_manager
        self._sampler = sampler
        self._experiment_id = experiment_id
        self._container_scorer = container_scorer

    @classmethod
    def create(
        cls,
        experiment_id: str,
        online_scorers: list[OnlineScorer],
        tracking_store: AbstractStore,
        container_scorer: "OnlineContainerScorer | None" = None,
    ) -> "OnlineTraceScoringProcessor":
        """
        Factory method to create an OnlineTraceScoringProcessor with dependencies.

        Args:
            experiment_id: The experiment ID to process traces from.
            online_scorers: List of OnlineScorer instances.
            tracking_store: The tracking store instance.
            container_scorer: If given, custom ``@scorer`` scorers run in job containers through
                it, and their code never runs in this process.

        Returns:
            Configured OnlineTraceScoringProcessor instance.
        """
        return cls(
            trace_loader=OnlineTraceLoader(tracking_store),
            checkpoint_manager=OnlineTraceCheckpointManager(tracking_store, experiment_id),
            sampler=OnlineScorerSampler(
                online_scorers, run_custom_scorers_on_host=container_scorer is None
            ),
            experiment_id=experiment_id,
            container_scorer=container_scorer,
        )

    def process_traces(self) -> None:
        """
        Execute online scoring for the experiment.

        Fetches traces since the last checkpoint, applies sampling to select
        scorers, runs scoring in parallel, and updates the checkpoint.
        """
        time_window = self._checkpoint_manager.calculate_time_window()
        checkpoint = self._checkpoint_manager.get_checkpoint()

        _logger.debug(
            f"Online scoring for experiment {self._experiment_id}: "
            f"time window [{time_window.min_trace_timestamp_ms}, "
            f"{time_window.max_trace_timestamp_ms}]"
        )

        current_time_ms = int(time.time() * 1000)
        if checkpoint is not None and checkpoint.timestamp_ms > current_time_ms:
            _logger.warning(
                f"Trace scoring checkpoint for experiment {self._experiment_id} is in the "
                "future; resetting it to the current server time"
            )
            self._checkpoint_manager.persist_checkpoint(
                OnlineTraceScoringCheckpoint(timestamp_ms=current_time_ms, trace_id=None)
            )
            return

        # A checkpoint created before the completion buffer was enabled can be ahead
        # of the buffered upper bound. Wait instead of querying an inverted window or
        # overwriting its trace ID tie-breaker.
        if checkpoint is not None and time_window.max_trace_timestamp_ms <= checkpoint.timestamp_ms:
            _logger.debug("Buffered trace scoring window has not advanced, skipping")
            return

        tasks = self._build_scoring_tasks(time_window, checkpoint)

        if not tasks:
            _logger.debug("No traces selected after sampling, skipping")
            # Still need to advance checkpoint to avoid reprocessing the same time window
            checkpoint = OnlineTraceScoringCheckpoint(
                timestamp_ms=time_window.max_trace_timestamp_ms,
                trace_id=None,
            )
            self._checkpoint_manager.persist_checkpoint(checkpoint)
            return

        _logger.debug(f"Running scoring: {len(tasks)} trace tasks")

        sampled_trace_ids = list(tasks.keys())
        full_traces = self._trace_loader.fetch_traces(sampled_trace_ids)
        trace_map = {t.info.trace_id: t for t in full_traces}

        for trace_id, task in tasks.items():
            task.trace = trace_map.get(trace_id)

        self._execute_scoring(tasks)

        # Find the trace with the latest timestamp to use for checkpoint
        if full_traces:
            latest_trace = max(
                full_traces,
                key=lambda t: (tasks[t.info.trace_id].timestamp_ms, t.info.trace_id),
            )
            checkpoint = OnlineTraceScoringCheckpoint(
                timestamp_ms=tasks[latest_trace.info.trace_id].timestamp_ms,
                trace_id=latest_trace.info.trace_id,
            )
        else:
            # If no traces were fetched, use the end of the time window as checkpoint
            checkpoint = OnlineTraceScoringCheckpoint(
                timestamp_ms=time_window.max_trace_timestamp_ms,
                trace_id=None,
            )
        self._checkpoint_manager.persist_checkpoint(checkpoint)

        _logger.debug(f"Online trace scoring completed for experiment {self._experiment_id}")

    def dry_run(self, trace_ids: list[str]) -> dict[str, DryRunTrace]:
        """
        Score the given traces as process_traces would, without writing anything.

        Every trace-level scorer the sampler loaded scores every given trace that process_traces
        would score, whatever the scorer's sample rate and filter. The feedbacks it would log,
        including the error feedbacks it logs for a failure, are returned instead. No time window
        or checkpoint is read, and the checkpoint does not move.

        Args:
            trace_ids: The traces to score. A trace given twice is scored once.

        Returns:
            Dict mapping each trace ID, in the given order, to its DryRunTrace.

        Raises:
            MlflowException: If the sampler loaded no trace-level scorer, because it skipped them
                or they are session-level.
        """
        scorers = [
            scorer
            for group in self._sampler.group_scorers_by_filter(session_level=False).values()
            for scorer in group
        ]
        if not scorers:
            raise MlflowException.invalid_parameter_value(self._no_dry_run_scorer_message())

        trace_ids = list(dict.fromkeys(trace_ids))
        fetched = {
            trace.info.trace_id: trace for trace in self._trace_loader.fetch_traces(trace_ids)
        }
        results: dict[str, DryRunTrace] = {}
        tasks: dict[str, TraceScoringTask] = {}
        for trace_id in trace_ids:
            trace = fetched.get(trace_id)
            if trace is None:
                reason = "The trace could not be fetched."
            elif trace.info.experiment_id != self._experiment_id:
                reason = f"The trace is not in experiment {self._experiment_id}."
            elif TraceMetadataKey.SOURCE_RUN in trace.info.trace_metadata:
                # process_traces leaves these out with EXCLUDE_EVAL_RUN_TRACES_FILTER.
                reason = (
                    "This trace would be skipped by a scheduled scorer because it was logged "
                    "during an MLflow run, for example by mlflow.genai.evaluate()."
                )
            else:
                reason = None
                tasks[trace_id] = TraceScoringTask(
                    trace=trace, scorers=scorers, timestamp_ms=trace.info.timestamp_ms
                )
            results[trace_id] = DryRunTrace(not_scored_reason=reason)

        collected: dict[str, list[Feedback]] = {}
        self._execute_scoring(tasks, collected)
        for trace_id in tasks:
            results[trace_id].feedbacks = collected.get(trace_id, [])
        return results

    def _no_dry_run_scorer_message(self) -> str:
        if session_level := [
            scorer.name
            for group in self._sampler.group_scorers_by_filter(session_level=True).values()
            for scorer in group
        ]:
            return f"Dry runs do not support session-level scorers yet: {', '.join(session_level)}."
        if reasons := self._sampler.skip_reasons:
            return "; ".join(
                f"Automatic evaluation skips scorer '{name}': {reason}"
                for name, reason in reasons.items()
            )
        return "There is no scorer to run."

    def _build_scoring_tasks(
        self,
        time_window,
        checkpoint,
    ) -> dict[str, TraceScoringTask]:
        """
        Build scoring tasks by fetching trace infos and applying sampling.

        Args:
            time_window: OnlineTraceScoringTimeWindow with timestamp bounds.
            checkpoint: OnlineTraceScoringCheckpoint with last processed trace info.

        Returns:
            Dictionary mapping trace_id to TraceScoringTask.
        """
        tasks: dict[str, TraceScoringTask] = {}

        # Group scorers by filter string to fetch matching traces in a single query per filter
        for filter_string, scorers in self._sampler.group_scorers_by_filter(
            session_level=False
        ).items():
            combined_filter = (
                f"{EXCLUDE_EVAL_RUN_TRACES_FILTER} AND {filter_string}"
                if filter_string
                else EXCLUDE_EVAL_RUN_TRACES_FILTER
            )
            trace_infos = self._trace_loader.fetch_trace_infos_in_range(
                self._experiment_id,
                time_window.min_trace_timestamp_ms,
                time_window.max_trace_timestamp_ms,
                combined_filter,
                MAX_TRACES_PER_JOB,
            )

            if not trace_infos:
                _logger.debug(f"No trace infos found for filter: {filter_string}")
                continue

            # Filter out traces at checkpoint boundary that have already been processed.
            # Traces are ordered by (timestamp_ms ASC, trace_id ASC), so we filter out
            # any traces with the checkpoint timestamp and trace_id <= checkpoint.trace_id.
            if checkpoint is not None and checkpoint.trace_id is not None:
                trace_infos = [
                    t
                    for t in trace_infos
                    if not (
                        t.timestamp_ms == checkpoint.timestamp_ms
                        and t.trace_id <= checkpoint.trace_id
                    )
                ]

            _logger.debug(f"Found {len(trace_infos)} trace infos for filter: {filter_string}")

            for trace_info in trace_infos:
                trace_id = trace_info.trace_id
                if selected := self._sampler.sample(trace_id, scorers):
                    # Store just the trace_id and scorers - we'll fetch full traces later
                    if trace_id not in tasks:
                        tasks[trace_id] = TraceScoringTask(
                            trace=None, scorers=[], timestamp_ms=trace_info.timestamp_ms
                        )
                    # Add scorers, avoiding duplicates (same scorer from different filters)
                    existing_scorer_names = {s.name for s in tasks[trace_id].scorers}
                    tasks[trace_id].scorers.extend(
                        s for s in selected if s.name not in existing_scorer_names
                    )

        # Sort tasks by timestamp (ascending) to ensure chronological processing
        # and truncate to MAX_TRACES_PER_JOB (list slicing handles len < MAX).
        sorted_trace_ids = sorted(tasks.keys(), key=lambda tid: (tasks[tid].timestamp_ms, tid))
        return {tid: tasks[tid] for tid in sorted_trace_ids[:MAX_TRACES_PER_JOB]}

    def _log_error_assessments(
        self,
        error: Exception,
        scorers: list[Scorer],
        trace: Trace,
    ) -> None:
        """
        Log error assessments for failed scoring operations.

        Creates and logs error Feedback objects for each scorer when scoring fails,
        making failures visible in the trace's assessment history.

        Args:
            error: The exception that occurred during scoring.
            scorers: List of scorers that were being executed.
            trace: The trace being scored.
        """
        from mlflow.genai.evaluation.harness import _log_assessments

        error_feedbacks = self._error_feedbacks(error, scorers, trace)
        try:
            _log_assessments(trace=trace, assessments=error_feedbacks, run_id=None)
        except Exception as log_error:
            _logger.warning(
                f"Failed to log error assessments for trace {trace.info.trace_id}: {log_error}",
                exc_info=_logger.isEnabledFor(logging.DEBUG),
            )

    @staticmethod
    def _error_feedbacks(error: Exception, scorers: list[Scorer], trace: Trace) -> list[Feedback]:
        """The error Feedback, one for each scorer, that a scoring failure gives the trace."""
        from mlflow.entities import AssessmentSource, AssessmentSourceType
        from mlflow.genai.evaluation.utils import add_scorer_metadata

        error_feedbacks = [
            Feedback(
                name=scorer.name,
                error=error,
                # Custom scorers' errors have the same source as their results.
                source=AssessmentSource(
                    source_type=AssessmentSourceType.CODE, source_id=scorer.name
                )
                if isinstance(scorer, _UnexecutedDecoratorScorer)
                else AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE),
                trace_id=trace.info.trace_id,
            )
            for scorer in scorers
        ]
        for scorer, feedback in zip(scorers, error_feedbacks, strict=True):
            add_scorer_metadata(scorer, [feedback])
        return error_feedbacks

    def _execute_scoring(
        self,
        tasks: dict[str, TraceScoringTask],
        collected: dict[str, list[Feedback]] | None = None,
    ) -> None:
        """
        Execute trace scoring tasks: custom scorers in job containers when a container scorer is
        set, and all other scorers in parallel in this process.

        Args:
            tasks: Trace-level scoring tasks.
            collected: If given, the feedbacks of each trace, including the error feedbacks of
                failures, are added to it under the trace's ID instead of being logged.
        """
        if self._container_scorer is None:
            self._execute_scoring_on_host(tasks, collected)
            return

        host_tasks: dict[str, TraceScoringTask] = {}
        container_work: dict[str, tuple[OnlineScorer, list[Trace]]] = {}
        for trace_id, task in tasks.items():
            if task.trace is None:
                _logger.warning(f"Skipping task with no trace for trace_id: {trace_id}")
                continue
            host_scorers = []
            for scorer in task.scorers:
                # The sampler loads custom scorers without their code in this mode.
                if isinstance(scorer, _UnexecutedDecoratorScorer):
                    online_scorer = self._sampler.online_scorer(scorer.name)
                    container_work.setdefault(scorer.name, (online_scorer, []))[1].append(
                        task.trace
                    )
                else:
                    host_scorers.append(scorer)
            if host_scorers:
                host_tasks[trace_id] = TraceScoringTask(
                    trace=task.trace, scorers=host_scorers, timestamp_ms=task.timestamp_ms
                )

        self._execute_scoring_on_host(host_tasks, collected)

        def on_failure(online_scorer: OnlineScorer, traces: list[Trace], error: str) -> None:
            scorer = self._sampler.scorer(online_scorer.name)
            for trace in traces:
                if collected is None:
                    self._log_error_assessments(MlflowException(error), [scorer], trace)
                else:
                    collected.setdefault(trace.info.trace_id, []).extend(
                        self._error_feedbacks(MlflowException(error), [scorer], trace)
                    )

        if collected is None:
            self._container_scorer.score(list(container_work.values()), on_failure)
        else:

            def on_result(_: OnlineScorer, trace: Trace, feedbacks: list[Feedback]) -> None:
                collected.setdefault(trace.info.trace_id, []).extend(feedbacks)

            self._container_scorer.score(
                list(container_work.values()), on_failure, on_result=on_result
            )

    def _execute_scoring_on_host(
        self,
        tasks: dict[str, TraceScoringTask],
        collected: dict[str, list[Feedback]] | None = None,
    ) -> None:
        """
        Execute trace scoring tasks in parallel in this process.

        Args:
            tasks: Trace-level scoring tasks.
            collected: See _execute_scoring.
        """
        # Import evaluation modules lazily to avoid pulling in pandas at module load
        # time, which would break the skinny client.
        from mlflow.genai.evaluation.entities import EvalItem
        from mlflow.genai.evaluation.harness import (
            _compute_eval_scores,
            _get_scorer_rate_config,
            _log_assessments,
            _make_rate_limiter,
            _parse_rate_limit,
        )
        from mlflow.genai.evaluation.rate_limiter import eval_retry_context

        # No predict step here, so gate scorer calls via _get_scorer_rate_config (same as the
        # programmatic path): it honors MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT, else scales by the
        # count of distinct scorers running this tick.
        predict_rps, predict_adaptive = _parse_rate_limit(
            MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT.get()
        )
        num_scorers = len({scorer.name for task in tasks.values() for scorer in task.scorers}) or 1
        scorer_rps, adaptive = _get_scorer_rate_config(predict_rps, predict_adaptive, num_scorers)
        rate_limiter = _make_rate_limiter(scorer_rps, adaptive=adaptive)
        max_retries = MLFLOW_GENAI_EVAL_MAX_RETRIES.get()

        def _score_with_rate_limiting(eval_item, scorers):
            with eval_retry_context():
                return _compute_eval_scores(
                    eval_item=eval_item,
                    scorers=scorers,
                    rate_limiter=rate_limiter,
                    max_retries=max_retries,
                )

        with ThreadPoolExecutor(
            max_workers=MLFLOW_ONLINE_SCORING_MAX_WORKER_THREADS.get(),
            thread_name_prefix="OnlineScoring",
        ) as executor:
            futures = {}
            for trace_id, task in tasks.items():
                if task.trace is None:
                    _logger.warning(f"Skipping task with no trace for trace_id: {trace_id}")
                    continue
                eval_item = EvalItem.from_trace(task.trace)
                future = executor.submit(
                    _score_with_rate_limiting,
                    eval_item=eval_item,
                    scorers=task.scorers,
                )
                futures[future] = task

            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    if collected is not None:
                        collected.setdefault(task.trace.info.trace_id, []).extend(
                            result.assessments
                        )
                    elif feedbacks := result.assessments:
                        _log_assessments(trace=task.trace, assessments=feedbacks, run_id=None)
                except Exception as e:
                    if collected is None:
                        self._log_error_assessments(e, task.scorers, task.trace)
                    else:
                        collected.setdefault(task.trace.info.trace_id, []).extend(
                            self._error_feedbacks(e, task.scorers, task.trace)
                        )
