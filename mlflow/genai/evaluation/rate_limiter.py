"""Thread-safe rate limiters for evaluation harness."""

from __future__ import annotations

import abc
import contextlib
import logging
import re
import threading
import time
from concurrent.futures import CancelledError
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterator

from mlflow.exceptions import MlflowException

if TYPE_CHECKING:
    from mlflow.genai.scorers.base import Scorer

_logger = logging.getLogger(__name__)

# Match "429" only as a standalone number so IDs like "14291" are not treated as throttles.
_HTTP_429_PATTERN = re.compile(r"(?<!\d)429(?!\d)")


@contextlib.contextmanager
def eval_retry_context():
    """Disable downstream 429 retries so errors bubble up to call_with_retry().

    Iterates the RateLimitRetryAdapter registry and disables internal retry loops
    for every active provider, so that rate-limit errors propagate to the evaluate
    pipeline's own retry/AIMD logic.
    """
    # Lazy import to avoid circular dependency: genai.evaluation → genai.judges.
    # Importing rate_limit_retry_adapters triggers all register_retry_adapter() calls.
    from mlflow.genai.judges.adapters.rate_limit_retry_adapters import get_retry_adapters

    active_adapters = []
    for adapter in get_retry_adapters():
        try:
            if adapter.is_adapter_active():
                active_adapters.append(adapter)
        except Exception:
            _logger.warning(
                f"eval_retry_context: is_adapter_active() raised for adapter "
                f"'{adapter.name}', skipping",
                exc_info=True,
            )

    _logger.debug(f"eval_retry_context: disabling retries for {[a.name for a in active_adapters]}")
    # Retry contexts restore their own tokens, so adapters sharing a retry flag
    # can safely nest and unwind in reverse order.
    with contextlib.ExitStack() as stack:
        for adapter in active_adapters:
            stack.enter_context(adapter.disable_internal_retries())
        yield


def is_rate_limit_error(exc: BaseException) -> bool:
    seen = set()
    cause = exc
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        # 1. Known exception types from popular LLM libraries
        type_name = type(cause).__name__
        if type_name == "RateLimitError":
            return True

        # 2. Check .response.status_code or .status_code (httpx / requests style)
        status = getattr(cause, "status_code", None)
        if status is None:
            resp = getattr(cause, "response", None)
            if resp is not None:
                status = getattr(resp, "status_code", None)
        if status == 429:
            return True

        # Adapters wrap HTTP errors with explicit causes; unrelated handled errors
        # in __context__ must not turn a non-retryable failure into a retry.
        cause = cause.__cause__

    # Preserve the legacy fallback without matching unrelated text in nested causes.
    exc_str = str(exc).lower()
    return bool(_HTTP_429_PATTERN.search(exc_str)) or "rate limit" in exc_str


class RateLimiter(abc.ABC):
    @abc.abstractmethod
    def acquire(self, *, cancel_event: threading.Event | None = None) -> None: ...

    def report_throttle(self) -> None:
        """Called when a 429 / rate-limit error is observed. No-op by default."""

    def report_success(self) -> None:
        """Called on a successful request. No-op by default."""

    @property
    def current_rps(self) -> float | None:
        """Current requests-per-second, or None if not rate-limited."""
        return None


class RPSRateLimiter(RateLimiter):
    """Thread-safe token-bucket rate limiter with optional AIMD adaptation.

    Each acquire() consumes one token and blocks until a token is available.
    Tokens refill at the configured rate, with a burst capacity of one second.

    When ``adaptive=True``, report_throttle() multiplicatively decreases the
    rate and report_success() additively increases it (AIMD).
    """

    def __init__(
        self,
        requests_per_second: float,
        adaptive: bool = False,
        max_rps_multiplier: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        self._rps = requests_per_second
        self._initial_rps = requests_per_second
        # Burst capacity is always at least 1 token so the bucket can fill even for rps < 1.0.
        self._max_tokens = max(1.0, requests_per_second)
        self._tokens = requests_per_second
        self._clock = clock
        self._sleep = sleep
        self._last_refill = clock()
        self._lock = threading.Lock()

        # AIMD parameters
        self._adaptive = adaptive
        self._beta = 0.5  # multiplicative decrease factor
        self._alpha = 1.0  # additive increase per success
        self._min_rps = 1.0  # floor for rate reduction
        self._max_rps = max_rps_multiplier * requests_per_second  # ceiling for additive increase
        self._throttle_cooldown = 5.0  # seconds between consecutive decreases
        self._last_throttle_time = -float("inf")

    def acquire(self, *, cancel_event: threading.Event | None = None) -> None:
        thread = threading.current_thread().name
        _logger.debug(
            f"[{thread}] acquire() called — rps={self._rps:.1f} tokens={self._tokens:.2f}"
        )
        while True:
            with self._lock:
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("Rate-limit admission was cancelled")
                now = self._clock()
                elapsed = now - self._last_refill
                self._tokens = min(self._max_tokens, self._tokens + elapsed * self._rps)
                self._last_refill = now

                # Epsilon avoids floating-point drift (e.g. 0.1*10 = 0.9999...98)
                if self._tokens >= 1.0 - 1e-9:
                    self._tokens -= 1.0
                    return

                wait_time = (1.0 - self._tokens) / self._rps

            _logger.debug(f"[{thread}] acquire() sleeping {wait_time:.3f}s")
            if cancel_event is not None and self._sleep is time.sleep:
                cancel_event.wait(wait_time)
            else:
                self._sleep(wait_time)

    def report_throttle(self) -> None:
        if not self._adaptive:
            return
        with self._lock:
            now = self._clock()
            if now - self._last_throttle_time < self._throttle_cooldown:
                return
            self._last_throttle_time = now
            old_rps = self._rps
            self._rps = max(self._min_rps, self._rps * self._beta)
            self._max_tokens = self._rps
            # Clamp current tokens to new burst size
            self._tokens = min(self._tokens, self._max_tokens)
            _logger.info(
                f"Rate limit hit — reducing rate from {old_rps:.1f} to {self._rps:.1f} rps"
            )

    def report_success(self) -> None:
        if not self._adaptive:
            return
        with self._lock:
            old_rps = self._rps
            self._rps = min(self._max_rps, self._rps + self._alpha / self._rps)
            self._max_tokens = self._rps
            if self._rps > old_rps + 0.5:
                _logger.debug(f"Rate increased to {self._rps:.1f} rps")

    @property
    def current_rps(self) -> float | None:
        return self._rps


class NoOpRateLimiter(RateLimiter):
    def acquire(self, *, cancel_event: threading.Event | None = None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Rate-limit admission was cancelled")


@contextlib.contextmanager
def scorer_rate_limit_context(scorer: Scorer, rate_limiter: RateLimiter) -> Iterator[RateLimiter]:
    """Move admission to Databricks retrieval requests when the SDK activates it."""
    if isinstance(rate_limiter, NoOpRateLimiter):
        yield rate_limiter
        return

    # Lazy imports avoid the evaluation -> scorers -> judges import cycle.
    from mlflow.genai.judges.utils import get_default_model
    from mlflow.genai.scorers._scorer_execution import (
        RequestLimitedScorerExecution,
        scorer_execution_context,
    )
    from mlflow.genai.scorers.builtin_scorers import RetrievalRelevance

    if (
        not isinstance(scorer, RetrievalRelevance)
        or (scorer.model or get_default_model()) != "databricks"
    ):
        yield rate_limiter
        return

    try:
        from databricks.rag_eval.clients.managedrag.request_limiter import (
            use_judge_request_execution,
        )
    except ImportError:
        # Older SDKs still require admission at the scorer invocation.
        yield rate_limiter
        return

    execution = RequestLimitedScorerExecution(rate_limiter)
    with use_judge_request_execution(rate_limiter, execution) as request_limiting_enabled:
        # Only skip invocation admission when the SDK confirms that it is charging
        # each HTTP attempt. A disabled SDK setting retains the existing scorer limiter.
        if request_limiting_enabled is True:
            with scorer_execution_context(execution):
                yield NoOpRateLimiter()
        else:
            yield rate_limiter


class _NonRetryableEvaluationError(MlflowException):
    """An aggregate failure must not replay members that already used their retry budgets."""


@dataclass
class _RetryState:
    rate_limiter: RateLimiter
    max_retries: int
    sleep: Callable[[float], None]
    admission_delegated: bool = False


_RETRY_STATE: ContextVar[_RetryState | None] = ContextVar("evaluation_retry_state", default=None)


def _call_with_retry_in_current_context(fn: Callable[[], object]) -> object:
    state = _RETRY_STATE.get()
    if state is None:
        return fn()

    # The enclosing invocation already acquired admission. Transfer it to the first
    # member, and let each member own its retries so a reducer cannot restart them all.
    initially_admitted = not state.admission_delegated
    state.admission_delegated = True
    return _call_with_retry(
        fn, state.rate_limiter, state.max_retries, state.sleep, initially_admitted
    )


def call_with_retry(
    fn: Callable[[], object],
    rate_limiter: RateLimiter,
    max_retries: int,
    sleep: Callable[[float], None] = time.sleep,
) -> object:
    return _call_with_retry(fn, rate_limiter, max_retries, sleep, initially_admitted=False)


def _call_with_retry(
    fn: Callable[[], object],
    rate_limiter: RateLimiter,
    max_retries: int,
    sleep: Callable[[float], None],
    initially_admitted: bool,
) -> object:
    # Lazy import avoids the evaluation -> judges import cycle.
    from mlflow.genai.judges.adapters.utils import _get_gateway_rate_limit_error

    state = _RetryState(rate_limiter, max_retries, sleep)
    token = _RETRY_STATE.set(state)
    try:
        last_exc = None
        for attempt in range(max_retries + 1):
            if attempt > 0 or not initially_admitted:
                rate_limiter.acquire()
            state.admission_delegated = False
            try:
                result = fn()
            except Exception as e:
                if isinstance(e, _NonRetryableEvaluationError) or not is_rate_limit_error(e):
                    raise
                last_exc = e
                rate_limiter.report_throttle()
                gateway_error = _get_gateway_rate_limit_error(e)
                if gateway_error is not None and gateway_error.rate_limit_retries_exhausted:
                    raise
                if attempt < max_retries:
                    delay = min(2**attempt, 60)
                    _logger.info(
                        f"Rate-limited (attempt {attempt + 1}/{max_retries + 1}), "
                        f"retrying in {delay}s"
                    )
                    sleep(delay)
            else:
                if not state.admission_delegated:
                    rate_limiter.report_success()
                return result
        raise last_exc
    finally:
        _RETRY_STATE.reset(token)
