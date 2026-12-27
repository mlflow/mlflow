"""Session-level online scoring processor for executing scorers on completed sessions."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mlflow.entities import AssessmentError, AssessmentSourceType, Trace
from mlflow.entities.assessment import Assessment, Feedback
from mlflow.environment_variables import MLFLOW_ONLINE_SCORING_MAX_WORKER_THREADS
from mlflow.genai.scorers.base import (
    Scorer,
    _UnexecutedDecoratorScorer,
    warn_session_level_unsupported_online,
)
from mlflow.genai.scorers.online.constants import (
    EXCLUDE_EVAL_RUN_TRACES_FILTER,
    MAX_SESSIONS_PER_JOB,
)
from mlflow.genai.scorers.online.entities import CompletedSession, OnlineScorer
from mlflow.genai.scorers.online.sampler import OnlineScorerSampler
from mlflow.genai.scorers.online.session_checkpointer import (
    OnlineSessionCheckpointManager,
    OnlineSessionScoringCheckpoint,
    OnlineSessionScoringTimeWindow,
)
from mlflow.genai.scorers.online.trace_loader import OnlineTraceLoader
from mlflow.store.tracking.abstract_store import AbstractStore
from mlflow.tracing.constant import (
    AssessmentMetadataKey,
    SpansLocation,
    TraceMetadataKey,
    TraceTagKey,
)

if TYPE_CHECKING:
    # Type-only: importing the job container code here would import the server's job package,
    # which imports this module back through the tracking store.
    from mlflow.genai.scorers.online.container_scoring import OnlineContainerScorer

_logger = logging.getLogger(__name__)


@dataclass
class SessionScoringTask:
    session: CompletedSession
    scorers: list[Scorer] = field(default_factory=list)


class OnlineSessionScoringProcessor:
    """
    Orchestrates online scoring of completed sessions.

    This processor identifies sessions that have been inactive for a completion buffer
    period (no new traces added), applies session-level scorers to them, and maintains
    a checkpoint to avoid reprocessing. Sessions are processed in parallel with one
    thread per session.

    The processor:
    - Fetches completed sessions within a time window based on checkpoint state
    - Applies sampling to determine which scorers should run on each session
    - Loads all traces for each session and evaluates session-level scorers
    - Logs assessments with session metadata for cleanup tracking
    - Removes old assessments when a session is re-scored (e.g., if new traces are
      added since the last time it was scored)
    - Updates the checkpoint to the last processed session

    Sessions are processed in chronological order (sorted by last_trace_timestamp_ms
    and session_id) to ensure deterministic, resumable processing.
    """

    def __init__(
        self,
        trace_loader: "OnlineTraceLoader",
        checkpoint_manager: OnlineSessionCheckpointManager,
        sampler: OnlineScorerSampler,
        experiment_id: str,
        tracking_store: AbstractStore,
        container_scorer: "OnlineContainerScorer | None" = None,
    ):
        self._trace_loader = trace_loader
        self._checkpoint_manager = checkpoint_manager
        self._sampler = sampler
        self._experiment_id = experiment_id
        self._tracking_store = tracking_store
        self._container_scorer = container_scorer

    @classmethod
    def create(
        cls,
        experiment_id: str,
        online_scorers: list[OnlineScorer],
        tracking_store: AbstractStore,
        container_scorer: "OnlineContainerScorer | None" = None,
    ) -> "OnlineSessionScoringProcessor":
        """
        Factory method to create an OnlineSessionScoringProcessor with dependencies.

        Args:
            experiment_id: The experiment ID to process sessions from.
            online_scorers: List of OnlineScorer instances.
            tracking_store: The tracking store instance.
            container_scorer: If given, custom ``@scorer`` scorers run in job containers through
                it, and their code never runs in this process.

        Returns:
            Configured OnlineSessionScoringProcessor instance.
        """
        return cls(
            trace_loader=OnlineTraceLoader(tracking_store),
            checkpoint_manager=OnlineSessionCheckpointManager(tracking_store, experiment_id),
            sampler=OnlineScorerSampler(
                online_scorers, run_custom_scorers_on_host=container_scorer is None
            ),
            experiment_id=experiment_id,
            tracking_store=tracking_store,
            container_scorer=container_scorer,
        )

    def process_sessions(self) -> None:
        """
        Execute online scoring for completed sessions in the experiment.

        Finds sessions that have been inactive for the completion buffer duration,
        applies sampling to select scorers, runs scoring in parallel (one thread per
        session), and updates the checkpoint.
        """
        if not self._sampler._online_scorers:
            _logger.debug("No scorer configs provided, skipping")
            return

        for scorer in self._sampler._scorers.values():
            if scorer.session_level is not None:
                warn_session_level_unsupported_online(scorer.name)

        time_window = self._checkpoint_manager.calculate_time_window()
        checkpoint = self._checkpoint_manager.get_checkpoint()

        _logger.debug(
            f"Session scoring for experiment {self._experiment_id}: "
            f"looking for sessions in "
            f"[{time_window.min_last_trace_timestamp_ms}, "
            f"{time_window.max_last_trace_timestamp_ms}]"
        )

        current_time_ms = int(time.time() * 1000)
        if checkpoint is not None and checkpoint.timestamp_ms > current_time_ms:
            _logger.warning(
                f"Session scoring checkpoint for experiment {self._experiment_id} is in the "
                "future; resetting it to the end of the session completion window"
            )
            self._checkpoint_manager.persist_checkpoint(
                OnlineSessionScoringCheckpoint(
                    timestamp_ms=time_window.max_last_trace_timestamp_ms, session_id=None
                )
            )
            return

        # A larger completion buffer can move the upper bound behind the checkpoint.
        # Wait instead of rewinding the checkpoint or overwriting its session ID tie-breaker.
        if (
            checkpoint is not None
            and time_window.max_last_trace_timestamp_ms <= checkpoint.timestamp_ms
        ):
            _logger.debug("Session completion window has not advanced, skipping")
            return

        session_tasks, bound = self._fetch_and_filter_completed_sessions(time_window, checkpoint)

        if not session_tasks:
            _logger.debug("No completed sessions found, skipping")
            # Still need to advance checkpoint to avoid reprocessing the same sessions: to the end
            # of the time window, unless there are sessions after the bound that this job did not
            # consider.
            checkpoint = bound or OnlineSessionScoringCheckpoint(
                timestamp_ms=time_window.max_last_trace_timestamp_ms,
                session_id=None,
            )
            self._checkpoint_manager.persist_checkpoint(checkpoint)
            return

        _logger.debug(f"Found {len(session_tasks)} completed sessions for scoring")

        self._execute_session_scoring(session_tasks)

        # Update checkpoint to last processed session
        latest_task = session_tasks[-1]
        checkpoint = OnlineSessionScoringCheckpoint(
            timestamp_ms=latest_task.session.last_trace_timestamp_ms,
            session_id=latest_task.session.session_id,
        )
        self._checkpoint_manager.persist_checkpoint(checkpoint)

        _logger.debug(f"Online session scoring completed for experiment {self._experiment_id}")

    def _fetch_and_filter_completed_sessions(
        self,
        time_window: OnlineSessionScoringTimeWindow,
        checkpoint: OnlineSessionScoringCheckpoint | None,
    ) -> tuple[list[SessionScoringTask], OnlineSessionScoringCheckpoint | None]:
        """
        Fetch completed sessions and create scoring tasks with applicable scorers.

        Fetches sessions separately for each unique filter_string used by session-level scorers,
        creating tasks that track which scorers should run on each session based on filter match.

        Sessions at the checkpoint boundary are filtered based on session_id to avoid
        reprocessing sessions that were already scored in a previous run.

        Args:
            time_window: Time window with min/max last trace timestamps
            checkpoint: Current checkpoint with timestamp and session_id

        Returns:
            List of SessionScoringTask objects, each containing a session and applicable scorers,
            sorted by (session.last_trace_timestamp_ms ASC, session.session_id ASC), and the
            position the next checkpoint must not pass because a filter that hit the limit may
            match later sessions (None if no filter did).
        """
        # Group session-level scorers by their filter_string
        session_scorers_by_filter = self._sampler.group_scorers_by_filter(session_level=True)

        # Fetch completed sessions for each filter group and build tasks
        tasks = {}
        # (last_trace_timestamp_ms, session_id) of the last session fetched for each filter that
        # hit the limit
        capped_keys: list[tuple[int, str]] = []
        for filter_string, scorers in session_scorers_by_filter.items():
            max_results = MAX_SESSIONS_PER_JOB
            while True:
                fetched = self._tracking_store.find_completed_sessions(
                    experiment_id=self._experiment_id,
                    min_last_trace_timestamp_ms=time_window.min_last_trace_timestamp_ms,
                    max_last_trace_timestamp_ms=time_window.max_last_trace_timestamp_ms,
                    max_results=max_results,
                    filter_string=filter_string,
                )
                # Filter out sessions at checkpoint boundary that have already been processed
                sessions = [
                    s
                    for s in fetched
                    if checkpoint is None
                    or checkpoint.session_id is None
                    or s.last_trace_timestamp_ms != checkpoint.timestamp_ms
                    or s.session_id > checkpoint.session_id
                ]
                capped = len(fetched) >= max_results
                if sessions or not capped:
                    break
                # Processed sessions that share the checkpoint's timestamp filled the page. Fetch
                # further, or the bound would equal the checkpoint and scoring would stall.
                max_results += MAX_SESSIONS_PER_JOB

            if sessions and capped:
                capped_keys.append((sessions[-1].last_trace_timestamp_ms, sessions[-1].session_id))

            # For each session that matches this filter, add applicable scorers
            for session in sessions:
                # Apply sampling to select which scorers from this filter group should run
                if selected := self._sampler.sample(session.session_id, scorers):
                    if session.session_id not in tasks:
                        tasks[session.session_id] = SessionScoringTask(session=session, scorers=[])
                    # Add scorers, avoiding duplicates (same scorer from different filters)
                    existing_scorer_names = {s.name for s in tasks[session.session_id].scorers}
                    tasks[session.session_id].scorers.extend(
                        s for s in selected if s.name not in existing_scorer_names
                    )

        # Sort tasks by (last_trace_timestamp_ms ASC, session_id ASC) for deterministic ordering
        sorted_tasks = sorted(
            tasks.values(),
            key=lambda t: (t.session.last_trace_timestamp_ms, t.session.session_id),
        )

        # A capped filter may match more sessions after its last fetched one, so leave tasks past
        # the earliest such position for the next job, which fetches them again.
        bound = min(capped_keys, default=None)
        if bound is not None:
            sorted_tasks = [
                task
                for task in sorted_tasks
                if (task.session.last_trace_timestamp_ms, task.session.session_id) <= bound
            ]

        # Respect max_results limit
        return (
            sorted_tasks[:MAX_SESSIONS_PER_JOB],
            OnlineSessionScoringCheckpoint(*bound) if bound is not None else None,
        )

    def _clean_up_old_assessments(
        self,
        trace,
        session_id: str,
        new_assessments: list[Assessment],
        only_replace_code_assessments: bool = False,
    ) -> None:
        """
        Remove old online scoring assessments after successfully logging new ones.

        Finds and deletes previous assessments from the same session/scorers to avoid
        duplicates when a session is re-scored (e.g., when new traces are added).
        Human assessments are kept.

        Args:
            trace: The Trace object containing all assessments.
            session_id: The session ID to match in assessment metadata.
            new_assessments: List of new assessments that were just logged.
            only_replace_code_assessments: Only remove old assessments that code scorers logged.
        """
        if not trace or not trace.info.assessments:
            return

        new_assessment_names = {a.name for a in new_assessments}
        new_assessment_ids = {a.assessment_id for a in new_assessments}

        deleted_count = 0
        for assessment in trace.info.assessments:
            metadata = assessment.metadata or {}
            online_session_id = metadata.get(AssessmentMetadataKey.ONLINE_SCORING_SESSION_ID)
            source_type = assessment.source.source_type if assessment.source else None

            if (
                online_session_id == session_id
                and assessment.name in new_assessment_names
                and assessment.assessment_id not in new_assessment_ids
                # Overriding a judge's assessment in the UI copies its metadata, including the
                # session ID, so the metadata alone doesn't identify automatic results.
                and source_type != AssessmentSourceType.HUMAN
                and (not only_replace_code_assessments or source_type == AssessmentSourceType.CODE)
            ):
                self._tracking_store.delete_assessment(
                    trace_id=trace.info.trace_id, assessment_id=assessment.assessment_id
                )
                deleted_count += 1

        if deleted_count > 0:
            _logger.debug(f"Deleted {deleted_count} old assessments for session {session_id}")

    def _execute_session_scoring(self, tasks: list[SessionScoringTask]) -> None:
        """
        Execute session-level scoring tasks: custom scorers in job containers when a container
        scorer is set, and all other scorers in parallel in this process.

        Args:
            tasks: List of SessionScoringTask objects containing sessions and their scorers.
        """
        if self._container_scorer is None:
            self._execute_session_scoring_on_host(tasks)
            return

        host_tasks = []
        container_tasks = []
        for task in tasks:
            # The sampler loads custom scorers without their code in this mode.
            if others := [s for s in task.scorers if not isinstance(s, _UnexecutedDecoratorScorer)]:
                host_tasks.append(SessionScoringTask(session=task.session, scorers=others))
            if custom := [s for s in task.scorers if isinstance(s, _UnexecutedDecoratorScorer)]:
                container_tasks.append(SessionScoringTask(session=task.session, scorers=custom))

        self._execute_session_scoring_on_host(host_tasks)

        work = []
        session_ids = {}
        for task in container_tasks:
            try:
                traces = self._fetch_session_traces(task.session)
            except Exception as e:
                _logger.warning(
                    f"Failed to fetch traces for session {task.session.session_id}: {e}",
                    exc_info=True,
                )
                continue
            if not traces:
                continue
            session_ids[traces[0].info.trace_id] = task.session.session_id
            work.extend((self._sampler.online_scorer(s.name), traces) for s in task.scorers)

        def on_result(online_scorer: OnlineScorer, traces: list[Trace], feedbacks: list[Feedback]):
            self._log_session_assessments(
                traces[0],
                session_ids[traces[0].info.trace_id],
                feedbacks,
                # The container chose these names, so they must not replace assessments a built-in
                # or judge scorer logged.
                only_replace_code_assessments=True,
            )

        def on_failure(online_scorer: OnlineScorer, traces: list[Trace], error: str):
            # Imported lazily to avoid pulling in pandas at module load time (skinny client).
            from mlflow.genai.evaluation.utils import (
                add_scorer_metadata,
                make_code_type_assessment_source,
            )

            # Logged like an error from a session scorer that runs on the host, on the first trace.
            session_id = session_ids[traces[0].info.trace_id]
            feedback = Feedback(
                name=online_scorer.name,
                error=AssessmentError(error_code="SCORER_ERROR", error_message=error),
                source=make_code_type_assessment_source(online_scorer.name),
                trace_id=traces[0].info.trace_id,
                metadata={TraceMetadataKey.TRACE_SESSION: session_id},
            )
            add_scorer_metadata(self._sampler.scorer(online_scorer.name), [feedback])
            self._log_session_assessments(
                traces[0], session_id, [feedback], only_replace_code_assessments=True
            )

        self._container_scorer.score_sessions(work, on_result, on_failure)

    def _execute_session_scoring_on_host(self, tasks: list[SessionScoringTask]) -> None:
        """
        Execute session-level scoring tasks in parallel in this process.

        Each thread loads traces for its session independently and runs all applicable
        scorers on that session.

        Args:
            tasks: List of SessionScoringTask objects containing sessions and their scorers.
        """
        # Import here, in the calling thread before the pool starts, so the harness's optional
        # dependency imports (e.g. litellm) never run concurrently in worker threads.
        import mlflow.genai.evaluation.harness  # noqa: F401

        with ThreadPoolExecutor(
            max_workers=MLFLOW_ONLINE_SCORING_MAX_WORKER_THREADS.get(),
            thread_name_prefix="SessionScoring",
        ) as executor:
            futures = {}
            for task in tasks:
                future = executor.submit(self._score_session, task)
                futures[future] = task

            for future in as_completed(futures):
                task = futures[future]
                try:
                    future.result()
                except Exception as e:
                    _logger.warning(
                        f"Failed to score session {task.session.session_id}: {e}",
                        exc_info=True,
                    )

    def _score_session(self, task: SessionScoringTask) -> None:
        """
        Score a single session by loading its traces and applying pre-selected scorers.

        This method runs in a worker thread. It fetches all traces for the session
        and runs the scorers that were already selected during task creation.

        Args:
            task: The SessionScoringTask containing the session and applicable scorers.
        """
        # Import evaluation modules lazily to avoid pulling in pandas at module load
        # time, which would break the skinny client.
        from mlflow.genai.evaluation.entities import EvalItem
        from mlflow.genai.evaluation.session_utils import evaluate_session_level_scorers

        if not task.scorers:
            return

        session = task.session
        full_traces = self._fetch_session_traces(session)
        if not full_traces:
            return
        session_items = [EvalItem.from_trace(t) for t in full_traces]

        result = evaluate_session_level_scorers(
            session_id=session.session_id,
            session_items=session_items,
            multi_turn_scorers=task.scorers,
        )

        if result.assessments and (trace := result.eval_item.trace):
            self._log_session_assessments(trace, session.session_id, result.assessments)

    def _fetch_session_traces(self, session: CompletedSession) -> list[Trace] | None:
        """The session's traces, oldest first, or None (with a warning) if incomplete."""
        session_filter = f"metadata.`mlflow.trace.session` = '{session.session_id}'"
        combined_filter = f"{EXCLUDE_EVAL_RUN_TRACES_FILTER} AND {session_filter}"
        trace_infos = self._trace_loader.fetch_trace_infos_in_range(
            experiment_id=self._experiment_id,
            start_time_ms=session.first_trace_timestamp_ms,
            end_time_ms=session.last_trace_timestamp_ms,
            filter_string=combined_filter,
            max_traces=None,
        )

        if not trace_infos:
            _logger.warning(f"No traces found for session {session.session_id}")
            return None

        trace_ids = [t.trace_id for t in trace_infos]
        full_traces = self._trace_loader.fetch_traces(trace_ids)
        # Archive reads retain a trace's metadata with empty spans when its payload is gone.
        full_traces = [
            t
            for t in full_traces
            if not (
                t.info.tags.get(TraceTagKey.SPANS_LOCATION) == SpansLocation.ARCHIVE_REPO.value
                and not t.data.spans
            )
        ]
        if len(full_traces) != len(trace_ids):
            _logger.warning(
                f"Skipping scoring for session {session.session_id}: "
                f"loaded {len(full_traces)} of {len(trace_ids)} traces"
            )
            return None
        full_traces.sort(key=lambda t: t.info.timestamp_ms)
        return full_traces

    def _log_session_assessments(
        self,
        trace: Trace,
        session_id: str,
        assessments: list[Assessment],
        only_replace_code_assessments: bool = False,
    ) -> None:
        """Log a session's new assessments on ``trace`` and remove the ones they replace."""
        # Imported lazily to avoid pulling in pandas at module load time (skinny client).
        from mlflow.genai.evaluation.harness import _log_assessments

        try:
            # Add session ID metadata to identify these as online scoring assessments
            for feedback in assessments:
                feedback.metadata = {
                    **(feedback.metadata or {}),
                    AssessmentMetadataKey.ONLINE_SCORING_SESSION_ID: session_id,
                }
            _log_assessments(run_id=None, trace=trace, assessments=assessments)

            # Clean up old assessments after successfully logging new ones
            self._clean_up_old_assessments(
                trace, session_id, assessments, only_replace_code_assessments
            )
        except Exception as e:
            _logger.warning(
                f"Failed to log assessments for trace {trace.info.trace_id} "
                f"in session {session_id}: {e}",
                exc_info=_logger.isEnabledFor(logging.DEBUG),
            )
