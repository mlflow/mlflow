"""Entry point to the evaluation harness"""

from __future__ import annotations

import contextvars
import logging
import queue
import threading
import time
import traceback
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from typing import Any, Callable, Collection

import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    # If tqdm is not installed, we don't show a progress bar
    tqdm = None

# Optional dependencies — imported eagerly in the main thread so that worker
# threads never trigger first-time imports (which can deadlock under Python's
# per-module import lock when many threads import simultaneously).
try:
    import litellm  # noqa: F401
except ImportError:
    pass


def _warmup_databricks_sdk() -> None:
    """Import databricks.sdk in the main thread to avoid import-lock deadlocks in workers."""
    try:
        import databricks.sdk  # noqa: F401
    except ImportError:
        pass


import mlflow
from mlflow.entities import SpanType
from mlflow.entities.assessment import Assessment, Expectation, Feedback
from mlflow.entities.assessment_error import AssessmentError
from mlflow.entities.trace import Trace
from mlflow.environment_variables import (
    MLFLOW_GENAI_EVAL_ENABLE_SCORER_TRACING,
    MLFLOW_GENAI_EVAL_MAX_RETRIES,
    MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS,
    MLFLOW_GENAI_EVAL_MAX_WORKERS,
    MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT,
    MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT,
)
from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation import context
from mlflow.genai.evaluation.constant import (
    ASSESSMENT_LOGGING_ERROR_COUNT_METRIC,
    PREDICT_ERROR_COUNT_METRIC,
)
from mlflow.genai.evaluation.entities import (
    EvalItem,
    EvalResult,
    EvaluationResult,
    ScorerStat,
)
from mlflow.genai.evaluation.quality_criteria import QualityCriteriaRule
from mlflow.genai.evaluation.rate_limiter import (
    NoOpRateLimiter,
    RateLimiter,
    RPSRateLimiter,
    call_with_retry,
    eval_retry_context,
    scorer_rate_limit_context,
)
from mlflow.genai.evaluation.session_utils import (
    classify_scorers,
    evaluate_session_level_scorers,
    group_sessions_by_scorer_level,
)
from mlflow.genai.evaluation.telemetry import emit_metric_usage_event
from mlflow.genai.evaluation.utils import (
    PGBAR_FORMAT,
    add_scorer_metadata,
    is_none_or_nan,
    make_code_type_assessment_source,
    standardize_scorer_value,
    validate_tags,
)
from mlflow.genai.scorers.aggregation import (
    compute_aggregated_metrics,
    is_named_after_other_scorer,
)
from mlflow.genai.scorers.base import Scorer
from mlflow.genai.scorers.builtin_scorers import RetrievalRelevance
from mlflow.genai.utils.trace_utils import (
    _does_store_support_trace_linking,
    batch_link_traces_to_run,
    clean_up_extra_traces,
    construct_eval_result_df,
    create_minimal_trace,
)
from mlflow.pyfunc.context import Context, set_prediction_context
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import AssessmentMetadataKey, TraceTagKey
from mlflow.tracing.fluent import _EVAL_REQUEST_ID_TO_TRACE_ID
from mlflow.tracing.utils.copy import copy_trace_to_experiment
from mlflow.tracking.client import MlflowClient
from mlflow.utils.mlflow_tags import IMMUTABLE_TAGS

_logger = logging.getLogger(__name__)


AUTO_INITIAL_RPS = 10.0


def _merge_scorer_stats_dicts(target: dict[str, ScorerStat], source: dict[str, ScorerStat]) -> None:
    for scorer_name, stat in source.items():
        if scorer_name not in target:
            target[scorer_name] = ScorerStat()
        target[scorer_name].merge(stat)


def _parse_rate_limit(raw: str | None) -> tuple[float | None, bool]:
    """Parse a rate-limit env var into (rps_or_none, adaptive).

    Returns:
        (None, False)          when rate limiting is disabled ("0" or None)
        (rps, True)            when "auto"
        (rps, False)           when a fixed numeric value
    """
    if raw is None:
        return None, False
    if raw.strip().lower() == "auto":
        return AUTO_INITIAL_RPS, True
    rate = float(raw)
    if rate <= 0:
        return None, False
    return rate, False


_AIMD_UPPER_MULTIPLIER = 2.0


def _make_rate_limiter(
    rps: float | None, adaptive: bool = False, max_rps_multiplier: float = _AIMD_UPPER_MULTIPLIER
) -> RateLimiter:
    if rps is None or rps <= 0:
        return NoOpRateLimiter()
    return RPSRateLimiter(rps, adaptive=adaptive, max_rps_multiplier=max_rps_multiplier)


def _pool_size(rps: float | None, max_rps_multiplier: float = 1.0) -> int:
    """Derive thread count from rate limit, capped at [10, 500].

    Assumes each LLM call takes about ``avg_llm_latency_secs`` seconds on
    average, so we need ``peak_rps * latency`` threads to keep the pipeline
    busy at the AIMD ceiling. The rate limiter handles queueing — threads
    that can't get a token just block in acquire().
    """
    avg_llm_latency_secs = 2
    if not rps:
        return 10
    peak_rps = rps * max_rps_multiplier
    return min(500, max(10, int(peak_rps * avg_llm_latency_secs)))


def backpressure_buffer(score_workers: int) -> int:
    """Max items that may be predicted but not yet scored, bounding memory usage."""
    backpressure_multiplier = 2
    return backpressure_multiplier * score_workers


def _get_scorer_rate_config(
    predict_rps: float | None,
    predict_adaptive: bool,
    num_scorers: int,
) -> tuple[float | None, bool]:
    """Derive scorer rate limit from env var or predict rate.

    When MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT is explicitly set, parse it.
    Otherwise auto-derive as predict_rps * num_scorers.
    """
    if MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT.is_set():
        return _parse_rate_limit(MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT.get())
    scorer_rps = (predict_rps * num_scorers) if predict_rps and num_scorers else predict_rps
    return scorer_rps, predict_adaptive


def _get_pool_sizes(
    predict_rps: float | None,
    scorer_rps: float | None,
    max_rps_multiplier: float = 1.0,
) -> tuple[int, int]:
    """Determine predict and score thread pool sizes.

    Uses MLFLOW_GENAI_EVAL_MAX_WORKERS as an override when set, otherwise
    derives independently from each rate limit.
    """
    if MLFLOW_GENAI_EVAL_MAX_WORKERS.is_set():
        size = MLFLOW_GENAI_EVAL_MAX_WORKERS.get()
        return size, size
    return (
        _pool_size(predict_rps, max_rps_multiplier),
        _pool_size(scorer_rps, max_rps_multiplier),
    )


class _Heartbeat:
    """Periodic debug-level heartbeat for the pipeline loop."""

    def __init__(
        self,
        predictor: "_PredictSubmitter",
        scorer: "_ScoreSubmitter",
        total_items: int,
        interval_secs: float = 15,
    ):
        self._predictor = predictor
        self._scorer = scorer
        self._total = total_items
        self._interval = interval_secs
        self._last_time = time.monotonic()

    @property
    def interval(self) -> float:
        return self._interval

    @staticmethod
    def _format_rps(limiter: RateLimiter) -> str:
        rps = limiter.current_rps
        return f"{rps:.1f}" if rps is not None else "off"

    def tick(self, items_predicted: int, items_scored: int) -> None:
        now = time.monotonic()
        if now - self._last_time < self._interval:
            return
        self._last_time = now
        _logger.debug(
            "[heartbeat] predicted=%d/%d, scored=%d/%d, "
            "pending: %d predict, %d score, rate: predict=%s rps, score=%s rps",
            items_predicted,
            self._total,
            items_scored,
            self._total,
            self._predictor.pending_count,
            self._scorer.pending_count,
            self._format_rps(self._predictor.limiter),
            self._format_rps(self._scorer.limiter),
        )


class _PredictSubmitter:
    def __init__(
        self,
        eval_items: list[EvalItem],
        predict_fn: Callable[..., Any] | None,
        run_id: str | None,
        max_retries: int,
        rps: float | None,
        adaptive: bool,
        max_rps_multiplier: float,
        pool_workers: int,
        score_workers: int,
        experiment_id: str | None,
    ):
        """
        Args:
            eval_items: Items to evaluate — each will be submitted for prediction.
            predict_fn: User-provided function that produces outputs from inputs.
                When None, predictions are skipped and existing traces are used.
            run_id: MLflow run ID for trace/assessment logging.
            max_retries: Max 429-retry attempts per predict call.
            rps: Requests-per-second for the predict rate limiter, or None to disable.
            adaptive: Whether the rate limiter uses AIMD to adapt to 429 signals.
            max_rps_multiplier: AIMD ceiling as a multiple of the initial rps.
            pool_workers: Number of threads in the predict pool.
            score_workers: Number of score-pool threads, used to size the
                backpressure buffer that bounds predicted-but-not-yet-scored items.
            experiment_id: MLflow experiment ID for trace/assessment logging.
        """
        self._eval_items = eval_items
        self._predict_fn = predict_fn
        self._run_id = run_id
        self._experiment_id = experiment_id
        self._max_retries = max_retries

        self._limiter = _make_rate_limiter(
            rps, adaptive=adaptive, max_rps_multiplier=max_rps_multiplier
        )
        self._pool = ThreadPoolExecutor(
            max_workers=pool_workers, thread_name_prefix="MlflowGenAIEvalPredict"
        )
        self._in_flight = threading.Semaphore(backpressure_buffer(score_workers))
        self._queue: queue.Queue[tuple[Future, int] | None] = queue.Queue()
        self._predict_futures_to_eval_id: dict[Future, int] = {}
        self._times: list[float] = []
        self._time_lock = threading.Lock()
        self._submit_error: Exception | None = None
        self._thread: threading.Thread | None = None

    @property
    def limiter(self) -> RateLimiter:
        return self._limiter

    @property
    def predict_times(self) -> list[float]:
        return self._times

    @property
    def pending_count(self) -> int:
        return len(self._predict_futures_to_eval_id)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def start(self) -> None:
        """Submit all eval items to the predict pool from a background thread.

        Each submission blocks on the backpressure semaphore to bound the number
        of predicted-but-not-yet-scored items. Completed futures are placed on
        ``self._queue`` for the main loop to drain. A None sentinel signals
        that all items have been submitted (or an error occurred).
        """

        self._thread = threading.Thread(
            target=self._submit_all, daemon=True, name="MlflowGenAIEvalSubmit"
        )
        self._thread.start()

    def join(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def _submit_all(self) -> None:
        try:
            for i, eval_item in enumerate(self._eval_items):
                _logger.debug(f"Submit thread: waiting for backpressure slot (item {i})")
                self._in_flight.acquire()
                _logger.debug(f"Submit thread: submitting predict for item {i}")
                future = self._pool.submit(
                    self._timed_predict,
                    eval_item,
                    self._predict_fn,
                    self._run_id,
                    self._limiter,
                    self._max_retries,
                    self._experiment_id,
                )
                self._queue.put((future, i))
        except Exception as e:
            self._submit_error = e
        finally:
            self._queue.put(None)  # sentinel

    def _timed_predict(self, *args) -> None:
        start = time.monotonic() if self._predict_fn else None
        _run_predict(*args)
        if start is not None:
            with self._time_lock:
                self._times.append(time.monotonic() - start)

    def drain(self, *, block: bool = False) -> list[Future]:
        """Return newly submitted predict futures from the submit thread.

        When *block* is True, waits briefly (10 ms) for new items so the main
        loop doesn't busy-wait when there is no other pending work.
        """
        drained: list[Future] = []
        while True:
            try:
                item = self._queue.get_nowait() if not block else self._queue.get(timeout=0.01)
            except queue.Empty:
                break
            if item is None:
                break
            block = False  # only block on the first get
            future, idx = item
            self._predict_futures_to_eval_id[future] = idx
            drained.append(future)
        return drained

    def check_error(self) -> None:
        if self._submit_error:
            raise self._submit_error

    def owns(self, future: Future) -> bool:
        return future in self._predict_futures_to_eval_id

    def on_complete(self, future: Future) -> int:
        """Finalize a completed predict future: propagate exceptions and return its item index."""
        idx = self._predict_futures_to_eval_id.pop(future)
        future.result()  # propagate exceptions
        return idx

    def release_slot(self) -> None:
        """Release one backpressure slot, allowing the submit thread to enqueue another predict."""
        self._in_flight.release()


class _ScoreSubmitter:
    def __init__(
        self,
        eval_items: list[EvalItem],
        single_turn_scorers: list[Scorer],
        session_buckets: list[tuple[dict[str, list[EvalItem]], list[Scorer]]],
        run_id: str | None,
        max_retries: int,
        rps: float | None,
        adaptive: bool,
        max_rps_multiplier: float,
        pool_workers: int,
    ):
        """
        Args:
            eval_items: Items to evaluate — indexed by position for score dispatch.
            single_turn_scorers: Scorers applied to each item individually.
            session_buckets: One (session_groups, scorers) pair per session_level,
                where session_groups maps session key to ordered list of eval items
                for multi-turn scoring with that bucket's scorers.
            run_id: MLflow run ID for trace/assessment logging.
            max_retries: Max 429-retry attempts per scorer call.
            rps: Requests-per-second for the scorer rate limiter, or None to disable.
            adaptive: Whether the rate limiter uses AIMD to adapt to 429 signals.
            max_rps_multiplier: AIMD ceiling as a multiple of the initial rps.
            pool_workers: Number of threads in the score pool.
        """
        self._eval_items = eval_items
        self._single_turn_scorers = single_turn_scorers
        self._session_buckets = session_buckets
        self._scorer_names = {
            scorer.name
            for scorers in (single_turn_scorers, *(bucket for _, bucket in session_buckets))
            for scorer in scorers
        }
        self._run_id = run_id
        self._max_retries = max_retries
        self._limiter = _make_rate_limiter(
            rps, adaptive=adaptive, max_rps_multiplier=max_rps_multiplier
        )
        self._pool = ThreadPoolExecutor(
            max_workers=pool_workers, thread_name_prefix="MlflowGenAIEvalScore"
        )
        self._score_futures_to_eval_id: dict[Future, int] = {}
        self._times: list[float] = []
        self._time_lock = threading.Lock()

    @property
    def limiter(self) -> RateLimiter:
        return self._limiter

    @property
    def score_times(self) -> list[float]:
        return self._times

    @property
    def pending_count(self) -> int:
        return len(self._score_futures_to_eval_id)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def submit(self, idx: int) -> Future:
        """Submit a score task for eval item *idx* and return the future."""
        _logger.debug(f"Predict completed for item {idx}, submitting score")
        future = self._pool.submit(
            self._timed_score,
            self._eval_items[idx],
            self._single_turn_scorers,
            self._run_id,
            self._limiter,
            self._max_retries,
            self._scorer_names,
        )
        self._score_futures_to_eval_id[future] = idx
        return future

    def _timed_score(self, *args) -> EvalResult:
        start = time.monotonic()
        result = _run_score(*args)
        with self._time_lock:
            self._times.append(time.monotonic() - start)
        return result

    def on_complete(self, future: Future) -> tuple[int, EvalResult]:
        idx = self._score_futures_to_eval_id.pop(future)
        return idx, future.result()

    def _timed_multi_turn_score(self, **kwargs) -> EvalResult:
        start = time.monotonic()
        eval_result = evaluate_session_level_scorers(**kwargs)
        _mark_feedback_excluded_from_metrics(eval_result, self._scorer_names)
        # Log assessments to traces from the worker thread (like single-turn _run_score).
        try:
            _log_assessments(
                run_id=self._run_id,
                trace=eval_result.eval_item.trace,
                assessments=eval_result.assessments,
            )
        except Exception as e:
            _record_assessment_logging_failure(eval_result)
            trace = eval_result.eval_item.trace
            trace_id = trace.info.trace_id if trace else "<unknown>"
            _logger.warning(f"Failed to log multi-turn assessments for trace {trace_id}: {e}")
        with self._time_lock:
            self._times.append(time.monotonic() - start)
        return eval_result

    def run_multi_turn(
        self, multi_turn_eval_results: dict[str, list[EvalResult]], progress_bar
    ) -> None:
        futures = []
        for session_groups, scorers in self._session_buckets:
            if not scorers:
                continue
            for session_id, session_items in session_groups.items():
                # Session groups are built before prediction; a clone read-back miss can null an
                # item's trace afterwards. Drop those items here since session scoring
                # dereferences trace (e.g. get_first_trace_in_session reads
                # trace.info.request_time), and skip sessions left with no scorable trace.
                scorable_items = [item for item in session_items if item.trace is not None]
                if not scorable_items:
                    _logger.warning(f"Skipping multi-turn session {session_id} with no traces.")
                    continue
                futures.append(
                    self._pool.submit(
                        self._timed_multi_turn_score,
                        session_id=session_id,
                        session_items=scorable_items,
                        multi_turn_scorers=scorers,
                        scorer_rate_limiter=self._limiter,
                        max_retries=self._max_retries,
                    )
                )
        for future in as_completed(futures):
            eval_result = future.result()
            if eval_result.eval_item.trace is None:
                _logger.warning("Skipping multi-turn result with no trace.")
                continue
            trace_id = eval_result.eval_item.trace.info.trace_id
            # Level groups sharing an anchor trace must not overwrite each other.
            multi_turn_eval_results.setdefault(trace_id, []).append(eval_result)
            if progress_bar:
                progress_bar.update(1)


def _run_pipeline(
    eval_items: list[EvalItem],
    eval_results: list[EvalResult | None],
    predict_fn: Callable[..., Any] | None,
    single_turn_scorers: list[Scorer],
    session_buckets: list[tuple[dict[str, list[EvalItem]], list[Scorer]]],
    run_id: str | None,
    progress_bar,
    multi_turn_eval_results: dict[str, list[EvalResult]],
    experiment_id: str | None,
) -> tuple[list[float], list[float]]:
    """Run the predict→score pipeline and multi-turn scoring.

    Creates rate limiters and thread pools from environment variables,
    runs the pipelined predict→score loop, then multi-turn scoring.
    Returns (predict_times, score_times) for reporting.
    """
    _warmup_databricks_sdk()

    predict_rps, predict_adaptive = _parse_rate_limit(MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT.get())
    num_multi_turn_scorers = sum(len(scorers) for _, scorers in session_buckets)
    num_scorers = len(single_turn_scorers) + num_multi_turn_scorers
    scorer_rps, scorer_adaptive = _get_scorer_rate_config(
        predict_rps, predict_adaptive, num_scorers
    )
    max_retries = MLFLOW_GENAI_EVAL_MAX_RETRIES.get()
    pool_multiplier = _AIMD_UPPER_MULTIPLIER if predict_adaptive else 1.0
    predict_workers, score_workers = _get_pool_sizes(predict_rps, scorer_rps, pool_multiplier)

    predictor = _PredictSubmitter(
        eval_items,
        predict_fn,
        run_id,
        max_retries,
        rps=predict_rps,
        adaptive=predict_adaptive,
        max_rps_multiplier=_AIMD_UPPER_MULTIPLIER,
        pool_workers=predict_workers,
        score_workers=score_workers,
        experiment_id=experiment_id,
    )
    scorer_submitter = _ScoreSubmitter(
        eval_items,
        single_turn_scorers,
        session_buckets,
        run_id,
        max_retries,
        rps=scorer_rps,
        adaptive=scorer_adaptive,
        max_rps_multiplier=_AIMD_UPPER_MULTIPLIER,
        pool_workers=score_workers,
    )

    try:
        heartbeat = (
            _Heartbeat(predictor, scorer_submitter, len(eval_items))
            if single_turn_scorers
            else None
        )

        predictor.start()
        pending: set[Future] = set()
        items_predicted = 0
        items_done = 0

        while items_done < len(eval_items):
            pending.update(predictor.drain(block=not pending))
            predictor.check_error()
            if not pending:
                continue

            if heartbeat:
                heartbeat.tick(items_predicted, items_done)

            done, pending = wait(
                pending,
                timeout=heartbeat.interval if heartbeat else None,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                if predictor.owns(future):
                    idx = predictor.on_complete(future)
                    items_predicted += 1
                    # Submit even when there are no single-turn scorers: scoring is a
                    # no-op then, but _run_score also persists dataset expectations
                    # and tags on the trace, which a short-circuit here would skip
                    # (#23746).
                    pending.add(scorer_submitter.submit(idx))
                else:
                    idx, result = scorer_submitter.on_complete(future)
                    _logger.debug(f"Score completed for item {idx}")
                    eval_results[idx] = result
                    predictor.release_slot()
                    items_done += 1
                    if progress_bar:
                        progress_bar.update(1)

        predictor.join()

        # Multi-turn scorers run after single-turn scoring completes. When predict_fn
        # is provided (simulation mode), single-turn scoring creates the traces that
        # multi-turn scorers consume. The traces must exist before they can be grouped
        # into sessions, so the two phases cannot overlap.
        scorer_submitter.run_multi_turn(multi_turn_eval_results, progress_bar)

        return predictor.predict_times, scorer_submitter.score_times
    finally:
        predictor.shutdown()
        scorer_submitter.shutdown()


def _tag_mlflow_test_traces(eval_results: list[EvalResult]) -> None:
    """Tag each produced trace with the current ``@mlflow.test`` identity.

    Lets the regression-test UI group and label the traces by test case. No-op
    when not running inside an ``@mlflow.test``-marked test.
    """
    from mlflow.pytest import session as test_session

    test_name, case_id = test_session.current_test()
    if test_name is None:
        return

    tags = {test_session.TAG_TEST_NAME: test_name}
    if case_id:
        tags[test_session.TAG_CASE_ID] = case_id

    client = MlflowClient()
    for result in eval_results:
        if (trace := result.eval_item.trace) is None:
            continue
        for key, value in tags.items():
            try:
                client.set_trace_tag(trace.info.trace_id, key, value)
            except Exception as e:
                _logger.debug("Failed to tag trace %s with %s: %s", trace.info.trace_id, key, e)


@context.eval_context
def run(
    *,
    eval_df: pd.DataFrame,
    predict_fn=None,
    scorers=None,
    run_id: str | None = None,
    dataset: Any | None = None,
    extra_aggregations: dict[str, list[str]] | None = None,
    quality_criteria: list[QualityCriteriaRule] | None = None,
) -> EvaluationResult:
    """
    Runs GenAI evaluation harness to the given dataset.

    Rate limiting is controlled via environment variables:
    - MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT: max predict_fn calls/second
    - MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT: max scorer calls/second
    - ENABLE_RETRIEVAL_JUDGE_PER_REQUEST_RATE_LIMITING: Databricks
      only; whether RetrievalRelevance with databricks-agents SDK is rate limited
      based on scorer invocation or per-chunk requests.
    """
    eval_items = [EvalItem.from_dataset_row(row) for row in eval_df.to_dict(orient="records")]
    eval_start_time = int(time.time() * 1000)

    run_id = context.get_context().get_mlflow_run_id() if run_id is None else run_id
    experiment_id = mlflow.get_run(run_id).info.experiment_id

    single_turn_scorers, multi_turn_scorers = classify_scorers(scorers)
    session_buckets = (
        group_sessions_by_scorer_level(eval_items, multi_turn_scorers, experiment_id)
        if multi_turn_scorers
        else []
    )
    # Every eval item goes through the score pool (even with no single-turn
    # scorers, _run_score still logs expectations and tags), so each item
    # contributes one progress update.
    total_tasks = len(eval_items) + sum(len(groups) for groups, _ in session_buckets)

    progress_bar = (
        tqdm(
            total=total_tasks,
            desc="Evaluating",
            smoothing=0,
            bar_format=PGBAR_FORMAT,
        )
        if tqdm is not None
        else None
    )

    eval_results = [None] * len(eval_items)
    multi_turn_eval_results: dict[str, list[EvalResult]] = {}
    scorer_stats: dict[str, ScorerStat] = {}
    predict_times: list[float] = []
    score_times: list[float] = []

    try:
        predict_times, score_times = _run_pipeline(
            eval_items=eval_items,
            eval_results=eval_results,
            predict_fn=predict_fn,
            single_turn_scorers=single_turn_scorers,
            session_buckets=session_buckets,
            run_id=run_id,
            progress_bar=progress_bar,
            multi_turn_eval_results=multi_turn_eval_results,
            experiment_id=experiment_id,
        )
    finally:
        predict_total = sum(predict_times)
        score_total = sum(score_times)
        total_thread_time = predict_total + score_total
        if progress_bar:
            if total_thread_time > 0:
                predict_pct = predict_total / total_thread_time * 100
                score_pct = score_total / total_thread_time * 100
                split = f" [predict_fn: {predict_pct:.0f}%, scorers: {score_pct:.0f}%]"
                progress_bar.bar_format = PGBAR_FORMAT + split
                progress_bar.refresh()
            progress_bar.close()

    # Assessments were already logged to traces from worker threads in _timed_multi_turn_score.
    # Attach them to eval_results for the result DataFrame.
    for result in eval_results:
        if result.eval_item.trace is None:
            continue
        trace_id = result.eval_item.trace.info.trace_id
        for mt_result in multi_turn_eval_results.get(trace_id, []):
            result.assessments.extend(mt_result.assessments)
            result.scorer_names_by_feedback.update(mt_result.scorer_names_by_feedback)
            result.feedback_scorer_names.extend(mt_result.feedback_scorer_names)

    # Link traces to the run if the backend support it
    batch_link_traces_to_run(run_id=run_id, eval_results=eval_results)

    # When running inside an @mlflow.test, stamp each produced trace with the test
    # identity so the regression-test UI can group/label them. No-op otherwise.
    _tag_mlflow_test_traces(eval_results)

    # Refresh traces on eval_results to include all logged assessments.
    # This is done once after all assessments (single-turn and multi-turn) are logged to the traces.
    _refresh_eval_result_traces(eval_results)

    # Aggregate scorer stats from single-turn results
    for result in eval_results:
        if result is not None:
            _merge_scorer_stats_dicts(scorer_stats, result.scorer_stats)
    # Aggregate scorer stats from multi-turn results.
    # Use EvalResult.scorer_stats so that we count one invocation per scorer call/session
    # rather than one per emitted feedback assessment.
    for mt_results in multi_turn_eval_results.values():
        for mt_result in mt_results:
            _merge_scorer_stats_dicts(scorer_stats, mt_result.scorer_stats)

    # Check for scorer failures and log a summary warning
    _log_scorer_failure_summary(scorer_stats)

    # Aggregate metrics and log to MLflow run
    aggregated_metrics = compute_aggregated_metrics(
        eval_results,
        scorers=scorers,
        extra_aggregations=extra_aggregations,
        scorer_stats=scorer_stats,
    )
    if predict_error_count := sum(
        result is not None and result.eval_item.predict_failed for result in eval_results
    ):
        aggregated_metrics[PREDICT_ERROR_COUNT_METRIC] = predict_error_count
    if assessment_logging_error_count := sum(
        result is not None and result.eval_item.assessment_logging_failed for result in eval_results
    ):
        aggregated_metrics[ASSESSMENT_LOGGING_ERROR_COUNT_METRIC] = assessment_logging_error_count
        _logger.warning(
            f"Assessments were not logged to MLflow for {assessment_logging_error_count} of "
            f"{len(eval_items)} rows. The run metrics still include their scores, but "
            "result.passed does not check them. See the warnings above for each row's error."
        )
    mlflow.log_metrics(aggregated_metrics, dataset=dataset)

    try:
        num_session_groups = sum(len(groups) for groups, _ in session_buckets)
        session_count_by_scorer = {
            id(scorer): len(groups) for groups, bucket in session_buckets for scorer in bucket
        }
        emit_metric_usage_event(
            scorers,
            len(eval_items),
            num_session_groups,
            aggregated_metrics,
            session_count_by_scorer=session_count_by_scorer,
            scored_trace_count=len(eval_items) - predict_error_count,
        )
    except Exception as e:
        _logger.debug(f"Failed to emit metric usage event: {e}", exc_info=True)

    # Traces generated by scorers may still be queued when async trace logging is enabled. Flush
    # them so that the search below finds them; otherwise they reach the run after the cleanup.
    mlflow.flush_trace_async_logging()

    # Search for all traces in the run. We need to fetch the traces from backend here to include
    # all traces in the result.
    # Fetch the experiment ID from the run to ensure we search in the correct experiment.
    traces = mlflow.search_traces(
        locations=[experiment_id], run_id=run_id, include_spans=False, return_type="list"
    )

    # Collect trace IDs from eval results to preserve them during cleanup.
    input_trace_ids = {
        result.eval_item.trace.info.trace_id
        for result in eval_results
        if result.eval_item.trace is not None
    }

    # If any predict_fn row produced no tagged eval trace, skip deleting untagged
    # run traces so the failure is missing assessments rather than deleted traces.
    missed_eval_trace = any(
        result is not None
        and result.eval_item.trace is None
        and result.eval_item.error_message is None
        for result in eval_results
    )

    # Clean up noisy traces generated during evaluation
    clean_up_extra_traces(
        traces,
        eval_start_time,
        experiment_id,
        input_trace_ids,
        keep_untagged_run_traces=missed_eval_trace,
    )

    # Carry each scorer's pass_if predicate so EvaluationResult.passed can decide
    # pass/fail for non-yes/no values. In-process only; not persisted.
    pass_criteria = {
        scorer.name: scorer.pass_if
        for scorer in (scorers or [])
        if getattr(scorer, "pass_if", None) is not None
    }

    # RetrievalRelevance passes on its per-document verdicts; its per-span precision is a metric.
    metric_only_feedback_names = {
        f"{scorer.name}/precision": scorer.name
        for scorer in (scorers or [])
        if isinstance(scorer, RetrievalRelevance)
    }

    # result_df also carries dataset expectations and feedback logged on the traces outside
    # this run, so tell EvaluationResult.passed which columns of each row are this run's scorer
    # verdicts. eval_results already includes the session-level feedback attached above.
    # A scorer can name its feedback differently from itself (e.g. Feedback(name=...)), and
    # result_df columns use the feedback name, so also record which scorer produced each
    # feedback on each row to look up the right pass_if.
    # Record the assessment IDs this call logged, so that passed checks each of them against its
    # own scorer's pass_if and skips earlier calls' feedback in the same run.
    scorer_feedback_names_by_trace: dict[str, set[str]] = {}
    scorer_names_by_feedback_by_trace: dict[str, dict[str, str]] = {}
    checked_feedback_by_trace: dict[str, dict[str, str]] = {}
    for result in eval_results:
        if result is None or result.eval_item.trace is None:
            continue
        trace_id = result.eval_item.trace.info.trace_id
        checked_feedback = checked_feedback_by_trace.setdefault(trace_id, {})
        for feedback, scorer_name in result.feedback_scorer_names:
            if feedback.assessment_id is None:
                continue
            if metric_only_feedback_names.get(feedback.name) == scorer_name:
                continue
            checked_feedback[feedback.assessment_id] = scorer_name
        scorer_feedback_names_by_trace.setdefault(trace_id, set()).update(
            assessment.name for assessment in result.assessments if isinstance(assessment, Feedback)
        )
        scorer_names_by_feedback_by_trace.setdefault(trace_id, {}).update(
            result.scorer_names_by_feedback
        )

    return EvaluationResult(
        run_id=run_id,
        result_df=construct_eval_result_df(run_id, traces, eval_results),
        metrics=aggregated_metrics,
        pass_criteria=pass_criteria,
        quality_criteria=quality_criteria or [],
        scorer_feedback_names_by_trace=scorer_feedback_names_by_trace,
        scorer_names_by_feedback_by_trace=scorer_names_by_feedback_by_trace,
        metric_only_feedback_names=metric_only_feedback_names,
        checked_feedback_by_trace=checked_feedback_by_trace,
    )


def _run_predict(
    eval_item: EvalItem,
    predict_fn: Callable[..., Any] | None,
    run_id: str | None,
    rate_limiter: RateLimiter,
    max_retries: int = 0,
    experiment_id: str | None = None,
) -> None:
    if run_id:
        ctx = context.get_context()
        ctx.set_mlflow_run_id(run_id)

    if predict_fn:
        # NB: Setting prediction context let us retrieve the trace by a custom ID. Setting
        # is_evaluate=True disables async trace logging to make sure the trace is available.
        eval_request_id = str(uuid.uuid4())
        with (
            set_prediction_context(Context(request_id=eval_request_id, is_evaluate=True)),
            eval_retry_context(),
        ):
            try:
                eval_item.outputs = call_with_retry(
                    lambda: predict_fn(eval_item.inputs),
                    rate_limiter,
                    max_retries,
                )
            except Exception as e:
                eval_item.predict_failed = True
                eval_item.error_message = (
                    f"Failed to invoke the predict_fn with {eval_item.inputs}: {e}"
                )

        # A trace from the dataset row must not stand in for predict_fn's missing trace.
        eval_item.trace = None
        # The exporter records this mapping only for traces tagged with the eval request ID, so
        # a mapped trace that cannot be read back is a store failure, not a missing tag.
        if trace_id := _EVAL_REQUEST_ID_TO_TRACE_ID.get(eval_request_id):
            try:
                eval_item.trace = TracingClient().get_trace(trace_id)
            except MlflowException as e:
                read_error = (
                    f"Failed to read the trace from the tracking store (trace_id={trace_id}): {e}"
                )
                if eval_item.error_message is None:
                    eval_item.error_message = read_error
                else:
                    # predict_fn's error takes precedence for the row, so log the read error
                    # separately to keep the store failure visible.
                    _logger.warning(read_error)
        elif eval_item.error_message is None:
            _logger.warning(
                "Failed to log trace and assessments to MLflow: no trace tagged with "
                "%s was found for this item (inputs=%s). A common cause is predict_fn "
                "starting the agent on another thread; submit that work with "
                "contextvars.copy_context().run.",
                TraceTagKey.EVAL_REQUEST_ID,
                eval_item.inputs,
            )
    elif eval_item.trace is not None:
        if _should_clone_trace(eval_item.trace, run_id, experiment_id):
            try:
                trace_id = copy_trace_to_experiment(eval_item.trace.to_dict())
                # copy_trace_to_experiment exports asynchronously and returns before the write
                # is durable; flush=True drains pending async writes on a store miss so this
                # read-after-write resolves deterministically (no-op on a hit).
                cloned_trace = mlflow.get_trace(trace_id, flush=True)
                if cloned_trace is None:
                    # get_trace returns None (does not raise) on a residual miss, so the except
                    # below never fires. Record it and null the trace; scoring degrades via the
                    # guard in _get_new_expectations rather than crashing.
                    eval_item.error_message = (
                        f"Cloned trace could not be read back from the tracking store "
                        f"(trace_id={trace_id}); dataset expectations/tags for this row "
                        f"were not persisted."
                    )
                eval_item.trace = cloned_trace
            except Exception as e:
                eval_item.error_message = f"Failed to clone trace to the current experiment: {e}"
        else:
            MlflowClient().link_traces_to_run([eval_item.trace.info.trace_id], run_id=run_id)
    else:
        # When static dataset (a pair of inputs and outputs) is given, we create a minimal
        # trace with root span only, to log the assessments on it.
        eval_item.trace = create_minimal_trace(eval_item)


def _run_score(
    eval_item: EvalItem,
    scorers: list[Scorer],
    run_id: str | None,
    scorer_rate_limiter: RateLimiter,
    max_retries: int = 0,
    scorer_names: Collection[str] = (),
) -> EvalResult:
    if run_id:
        ctx = context.get_context()
        ctx.set_mlflow_run_id(run_id)

    # A row whose predict_fn raised has no output to judge, so its scorers are skipped. The row
    # still logs its expectations and tags, and is counted in the predict_error_count metric.
    scorers_to_run = [] if eval_item.predict_failed else scorers
    with eval_retry_context():
        eval_result = _compute_eval_scores(
            eval_item=eval_item,
            scorers=scorers_to_run,
            rate_limiter=scorer_rate_limiter,
            max_retries=max_retries,
        )
    _mark_feedback_excluded_from_metrics(eval_result, scorer_names)
    eval_result.assessments.extend(_get_new_expectations(eval_item))

    tags = eval_item.tags if not is_none_or_nan(eval_item.tags) else {}
    validate_tags(tags)

    if eval_item.trace is None:
        # No trace to attach tags/assessments to (e.g. predict_fn raised before producing one).
        # Surface the underlying error instead of failing on the missing trace.
        _record_assessment_logging_failure(eval_result)
        _logger.warning(
            "Skipping logging tags and assessments to MLflow because no trace is available"
            + (f": {eval_item.error_message}" if eval_item.error_message else ".")
        )
        return eval_result

    for key in tags.keys() - IMMUTABLE_TAGS:
        try:
            mlflow.set_trace_tag(trace_id=eval_item.trace.info.trace_id, key=key, value=tags[key])
        except Exception as e:
            _logger.warning(f"Failed to log tag {key} to MLflow: {e}")

    try:
        _log_assessments(
            run_id=run_id,
            trace=eval_item.trace,
            assessments=eval_result.assessments,
        )
    except Exception as e:
        _record_assessment_logging_failure(eval_result)
        _logger.warning(f"Failed to log trace and assessments to MLflow: {e}")

    return eval_result


def _mark_feedback_excluded_from_metrics(
    eval_result: EvalResult, scorer_names: Collection[str]
) -> None:
    """
    Record on the feedback itself that ``compute_aggregated_metrics`` leaves it out, since
    ``compare_evaluations`` reads it back from the traces, which don't tell what scorers ran.
    ``scorer_names`` are the names of all scorers of the evaluation, row-level and session-level.
    """
    for feedback, producer in eval_result.feedback_scorer_names:
        if is_named_after_other_scorer(feedback, producer, scorer_names):
            feedback.metadata = {
                **(feedback.metadata or {}),
                AssessmentMetadataKey.EXCLUDED_FROM_METRICS: "true",
            }


def _record_assessment_logging_failure(eval_result: EvalResult) -> None:
    # Only scores count. Expectations alone don't affect the run metrics, and rows where
    # predict_fn raised log only expectations and are already counted in predict_error_count.
    if any(isinstance(assessment, Feedback) for assessment in eval_result.assessments):
        eval_result.eval_item.assessment_logging_failed = True


def _invoke_scorer(scorer_func: Callable[..., Any], eval_item: EvalItem):
    return scorer_func(
        inputs=eval_item.inputs,
        outputs=eval_item.outputs,
        expectations=eval_item.expectations,
        trace=eval_item.trace,
    )


def _compute_eval_scores(
    *,
    eval_item: EvalItem,
    scorers: list[Scorer],
    rate_limiter: RateLimiter = NoOpRateLimiter(),
    max_retries: int = 0,
) -> EvalResult:
    if not scorers:
        return EvalResult(eval_item=eval_item, assessments=[], scorer_stats={})

    should_trace = MLFLOW_GENAI_EVAL_ENABLE_SCORER_TRACING.get()

    def run_scorer(scorer):
        try:
            scorer_func = scorer.run

            if should_trace:
                scorer_func = mlflow.trace(name=scorer.name, span_type=SpanType.EVALUATOR)(
                    scorer_func
                )

            with scorer_rate_limit_context(scorer, rate_limiter) as invocation_limiter:
                value = call_with_retry(
                    lambda: _invoke_scorer(scorer_func, eval_item), invocation_limiter, max_retries
                )
            feedbacks = standardize_scorer_value(scorer.name, value)

        except Exception as e:
            feedbacks = [
                Feedback(
                    name=scorer.name,
                    source=make_code_type_assessment_source(scorer.name),
                    error=AssessmentError(
                        error_code="SCORER_ERROR",
                        error_message=str(e),
                        stack_trace=traceback.format_exc(),
                    ),
                )
            ]

        add_scorer_metadata(scorer, feedbacks)

        # Record the trace ID for the scorer function call.
        if should_trace and (trace_id := mlflow.get_last_active_trace_id(thread_local=True)):
            for feedback in feedbacks:
                feedback.metadata = {
                    **(feedback.metadata or {}),
                    AssessmentMetadataKey.SCORER_TRACE_ID: trace_id,
                }
            # Set the scorer name tag to the trace to identify the trace is generated by a scorer.
            mlflow.set_trace_tag(
                trace_id=trace_id,
                key=TraceTagKey.SOURCE_SCORER_NAME,
                value=scorer.name,
            )
        return feedbacks

    # Use a thread pool to run scorers in parallel
    # Limit concurrent scorers to prevent rate limiting errors with external LLM APIs
    max_scorer_workers = min(len(scorers), MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS.get())
    with ThreadPoolExecutor(
        max_workers=max_scorer_workers,
        thread_name_prefix="MlflowGenAIEvalScorer",
    ) as executor:
        # Carry the caller's context (e.g. eval_retry_context() flags) into each
        # worker; a fresh copy per submit is required since a Context can't be
        # entered by two threads at once.
        futures = {
            executor.submit(contextvars.copy_context().run, run_scorer, scorer): scorer
            for scorer in scorers
        }

        try:
            results = []
            for future in as_completed(futures):
                scorer = futures[future]
                results.append((scorer, future.result()))
        except KeyboardInterrupt:
            # Cancel pending futures
            executor.shutdown(cancel_futures=True)
            raise

    # Track scorer stats and collect assessments
    scorer_names_by_feedback: dict[str, str] = {}
    feedback_scorer_names: list[tuple[Feedback, str]] = []
    scorer_stats: dict[str, ScorerStat] = {}
    assessments = []
    for scorer, feedbacks in results:
        scorer_name = scorer.name
        if scorer_name not in scorer_stats:
            scorer_stats[scorer_name] = ScorerStat()
        failed = any(feedback.error is not None for feedback in feedbacks)
        scorer_stats[scorer_name].record_invocation(failed=failed)
        for feedback in feedbacks:
            scorer_names_by_feedback[feedback.name] = scorer_name
            feedback_scorer_names.append((feedback, scorer_name))
        assessments.extend(feedbacks)
    return EvalResult(
        eval_item=eval_item,
        assessments=assessments,
        scorer_stats=scorer_stats,
        scorer_names_by_feedback=scorer_names_by_feedback,
        feedback_scorer_names=feedback_scorer_names,
    )


def _get_new_expectations(eval_item: EvalItem) -> list[Expectation]:
    if eval_item.trace is None:
        return []
    existing_expectations = {
        a.name for a in eval_item.trace.info.assessments if a.expectation is not None
    }
    return [
        exp
        for exp in eval_item.get_expectation_assessments()
        if exp.name not in existing_expectations
    ]


def _log_assessments(
    run_id: str | None,
    trace: Trace,
    assessments: list[Assessment],
    client: TracingClient | None = None,
) -> None:
    """
    Log assessments to a trace.

    Uses ``client`` when given (for example one bound to a specific tracking store), otherwise the
    active tracking URI.
    """
    for assessment in assessments:
        # Ensure that if we created a new trace, that the updated trace_id is reflected in
        # the assessments.
        assessment.trace_id = trace.info.trace_id
        if run_id is not None:
            assessment.metadata = {
                **(assessment.metadata or {}),
                AssessmentMetadataKey.SOURCE_RUN_ID: run_id,
            }

        # NB: Root span ID is necessarily to show assessment results in DBX eval UI.
        if root_span := trace.data._get_root_span():
            assessment.span_id = root_span.span_id
        else:
            _logger.debug(f"No root span found for trace {trace.info.trace_id}")

        if client is None:
            logged = mlflow.log_assessment(trace_id=assessment.trace_id, assessment=assessment)
        else:
            logged = client.log_assessment(assessment.trace_id, assessment)
        # Stores return a new object, so carry the assigned ID back for EvaluationResult.passed.
        if assessment.assessment_id is None and logged is not None:
            assessment.assessment_id = logged.assessment_id


def _refresh_eval_result_traces(eval_results: list[EvalResult]) -> None:
    """
    Refresh traces on eval_results to include logged assessments.

    This function fetches the updated traces from the backend after all assessments
    (both single-turn and multi-turn) have been logged.
    """

    def _fetch_trace(eval_result: EvalResult):
        if eval_result.eval_item.trace is None:
            return None
        trace_id = eval_result.eval_item.trace.info.trace_id
        try:
            return eval_result, mlflow.get_trace(trace_id)
        except Exception as e:
            _logger.warning(f"Failed to refresh trace {trace_id}: {e}")
            return None

    with ThreadPoolExecutor(
        max_workers=MLFLOW_GENAI_EVAL_MAX_WORKERS.get(),
        thread_name_prefix="GenAIEvaluationTraceRefresh",
    ) as executor:
        futures = [executor.submit(_fetch_trace, er) for er in eval_results]
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                eval_result, refreshed_trace = result
                eval_result.eval_item.trace = refreshed_trace


def _should_clone_trace(
    trace: Trace | None, run_id: str | None, experiment_id: str | None = None
) -> bool:
    from mlflow.tracking.fluent import _get_experiment_id

    if trace is None:
        return False

    # If the trace is stored in UC table, we don't clone the trace
    if trace.info.trace_location.uc_schema is not None:
        return False

    # Check if the trace is from the same experiment. If it isn't, we need to clone the trace
    trace_experiment = trace.info.trace_location.mlflow_experiment
    current_experiment = experiment_id or _get_experiment_id()
    if trace_experiment is not None and trace_experiment.experiment_id != current_experiment:
        return True

    # If the backend doesn't support trace<->run linking, need to clone the trace to the new run.
    return not _does_store_support_trace_linking(
        tracking_uri=mlflow.get_tracking_uri(),
        trace=trace,
        run_id=run_id,
    )


def _log_scorer_failure_summary(scorer_stats: dict[str, ScorerStat]) -> None:
    """
    Log a summary of scorer failures after evaluation completes.

    Args:
        scorer_stats: Aggregated stats from all scorers (single-turn and multi-turn).
    """
    # Format failure details for scorers that had failures
    failure_details = [
        f"'{scorer_name}': {stat.failure_count}/{stat.total_count} failed"
        for scorer_name, stat in sorted(scorer_stats.items())
        if stat.has_failures
    ]

    # Log warning if any failures occurred
    if failure_details:
        warning_msg = (
            f"Some scorer invocations failed during evaluation. "
            f"Failure summary: {', '.join(failure_details)}. "
            f"Check individual trace assessments for detailed error messages."
        )
        _logger.warning(warning_msg)
