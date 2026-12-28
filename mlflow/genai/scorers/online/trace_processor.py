"""Online scoring processor for executing scorers on traces."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mlflow.entities import Trace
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
from mlflow.genai.scorers.online.scoring_batch import (
    ScoringBatch,
    merge_kept_scorers,
    next_positions,
    share_job_limit,
    split_by_start,
)
from mlflow.genai.scorers.online.trace_checkpointer import (
    OnlineTraceCheckpointManager,
    OnlineTraceScoringCheckpoint,
    OnlineTraceScoringTimeWindow,
)
from mlflow.genai.scorers.online.trace_loader import OnlineTraceLoader
from mlflow.store.tracking.abstract_store import AbstractStore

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
                online_scorers,
                run_custom_scorers_on_host=container_scorer is None,
                dialect=getattr(tracking_store, "db_type", None),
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
                replace(checkpoint, timestamp_ms=current_time_ms, trace_id=None)
            )
            return

        # A checkpoint created before the completion buffer was enabled can be ahead
        # of the buffered upper bound. Wait instead of querying an inverted window or
        # overwriting its trace ID tie-breaker.
        if checkpoint is not None and time_window.max_trace_timestamp_ms <= checkpoint.timestamp_ms:
            _logger.debug("Buffered trace scoring window has not advanced, skipping")
            return

        tasks, batches = self._build_scoring_tasks(time_window, checkpoint)

        if not tasks:
            _logger.debug("No traces selected after sampling, skipping")
            # Still need to advance checkpoint to avoid reprocessing the same traces
            self._persist_next_checkpoint(batches, checkpoint, time_window, scored_ids=set())
            return

        _logger.debug(f"Running scoring: {len(tasks)} trace tasks")

        sampled_trace_ids = list(tasks.keys())
        full_traces = self._trace_loader.fetch_traces(sampled_trace_ids)
        trace_map = {t.info.trace_id: t for t in full_traces}

        for trace_id, task in tasks.items():
            task.trace = trace_map.get(trace_id)

        self._execute_scoring(tasks)

        self._persist_next_checkpoint(batches, checkpoint, time_window, scored_ids=set(trace_map))

        _logger.debug(f"Online trace scoring completed for experiment {self._experiment_id}")

    def _persist_next_checkpoint(
        self,
        batches: list[ScoringBatch],
        checkpoint: OnlineTraceScoringCheckpoint | None,
        time_window: OnlineTraceScoringTimeWindow,
        scored_ids: set[str],
    ) -> None:
        (timestamp_ms, trace_id), scorer_positions = next_positions(
            batches,
            checkpoint.position if checkpoint else None,
            time_window.max_trace_timestamp_ms,
            scored_ids,
        )
        self._checkpoint_manager.persist_checkpoint(
            OnlineTraceScoringCheckpoint(
                timestamp_ms=timestamp_ms,
                trace_id=trace_id or None,
                scorer_positions=scorer_positions,
            )
        )

    def _build_scoring_tasks(
        self,
        time_window: OnlineTraceScoringTimeWindow,
        checkpoint: OnlineTraceScoringCheckpoint | None,
    ) -> tuple[dict[str, TraceScoringTask], list[ScoringBatch]]:
        """
        Build scoring tasks by fetching trace infos and applying sampling.

        Args:
            time_window: OnlineTraceScoringTimeWindow with timestamp bounds.
            checkpoint: OnlineTraceScoringCheckpoint with last processed trace info.

        Returns:
            Dictionary mapping trace_id to TraceScoringTask in chronological order, and the
            batches the tasks come from, which determine the next checkpoint.
        """
        batches: list[ScoringBatch] = []
        scorer_positions = checkpoint.scorer_positions if checkpoint else {}
        default_start = (
            checkpoint.position if checkpoint else (time_window.min_trace_timestamp_ms, "")
        )

        # Group scorers by filter string to fetch matching traces in a single query per filter,
        # plus one for each different position that scorers with that filter resume from
        for filter_string, scorers in self._sampler.group_scorers_by_filter(
            session_level=False
        ).items():
            combined_filter = (
                f"{EXCLUDE_EVAL_RUN_TRACES_FILTER} AND {filter_string}"
                if filter_string
                else EXCLUDE_EVAL_RUN_TRACES_FILTER
            )
            for batch in split_by_start(scorers, scorer_positions, default_start):
                batches.append(batch)
                max_traces = MAX_TRACES_PER_JOB
                while True:
                    fetched = self._trace_loader.fetch_trace_infos_in_range(
                        self._experiment_id,
                        max(batch.start[0], time_window.min_lookback_timestamp_ms),
                        time_window.max_trace_timestamp_ms,
                        combined_filter,
                        max_traces,
                    )
                    # Traces are ordered by (timestamp_ms ASC, trace_id ASC). Filter out those at
                    # the start position's timestamp that have already been processed.
                    positions = [
                        position
                        for t in fetched
                        if (position := (t.timestamp_ms, t.trace_id)) > batch.start
                    ]
                    capped = len(fetched) >= max_traces
                    if positions or not capped:
                        break
                    # Processed traces that share the start position's timestamp filled the page.
                    # Fetch further, or the next job would start from the same position and stall.
                    # Each fetch starts over, so double the limit to keep the total reads linear.
                    max_traces *= 2

                _logger.debug(f"Found {len(positions)} trace infos for filter: {filter_string}")

                if capped:
                    batch.capped_at = positions[-1]

                for position in positions:
                    # Sample from all scorers with this filter, so that a scorer's selection does
                    # not depend on which of them are behind
                    batch.add_sampled(position, self._sampler.sample(position[1], scorers))

        share_job_limit(batches, MAX_TRACES_PER_JOB)
        # Store just the trace_id and scorers - we'll fetch full traces later
        tasks = {
            trace_id: TraceScoringTask(trace=None, scorers=scorers, timestamp_ms=timestamp_ms)
            for (timestamp_ms, trace_id), scorers in merge_kept_scorers(batches).items()
        }
        return tasks, batches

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
        from mlflow.entities import AssessmentSource, AssessmentSourceType, Feedback
        from mlflow.genai.evaluation.harness import _log_assessments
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
        try:
            _log_assessments(trace=trace, assessments=error_feedbacks, run_id=None)
        except Exception as log_error:
            _logger.warning(
                f"Failed to log error assessments for trace {trace.info.trace_id}: {log_error}",
                exc_info=_logger.isEnabledFor(logging.DEBUG),
            )

    def _execute_scoring(self, tasks: dict[str, TraceScoringTask]) -> None:
        """
        Execute trace scoring tasks: custom scorers in job containers when a container scorer is
        set, and all other scorers in parallel in this process.

        Args:
            tasks: Trace-level scoring tasks.
        """
        if self._container_scorer is None:
            self._execute_scoring_on_host(tasks)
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

        self._execute_scoring_on_host(host_tasks)

        def on_failure(online_scorer: OnlineScorer, traces: list[Trace], error: str) -> None:
            scorer = self._sampler.scorer(online_scorer.name)
            for trace in traces:
                self._log_error_assessments(MlflowException(error), [scorer], trace)

        self._container_scorer.score(list(container_work.values()), on_failure)

    def _execute_scoring_on_host(self, tasks: dict[str, TraceScoringTask]) -> None:
        """
        Execute trace scoring tasks in parallel in this process.

        Args:
            tasks: Trace-level scoring tasks.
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
                    if feedbacks := result.assessments:
                        _log_assessments(trace=task.trace, assessments=feedbacks, run_id=None)
                except Exception as e:
                    self._log_error_assessments(e, task.scorers, task.trace)
