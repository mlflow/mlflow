import itertools
import logging
import threading
from collections.abc import Callable

from mlflow.exceptions import MlflowException

_logger = logging.getLogger(__name__)

# Processors that MLflow features register for themselves (e.g. AI Gateway content
# redaction). They are kept out of the user-facing TracingConfig so that
# `mlflow.tracing.configure()` / `reset()` can neither drop them nor see them, and they
# run before the user's processors so those only ever see redacted spans.
_internal_span_processors: list[Callable[..., None]] = []
_internal_span_processors_lock = threading.Lock()


def register_internal_span_processor(processor: Callable[..., None]) -> None:
    """Register a span processor that applies regardless of the user's tracing config.

    Idempotent and cheap once registered, so features can call it on every use.
    """
    if processor in _internal_span_processors:
        return
    with _internal_span_processors_lock:
        if processor not in _internal_span_processors:
            _internal_span_processors.append(processor)


def apply_span_processors(span):
    """Apply configured span processors sequentially to the span."""
    from mlflow.tracing.config import get_config

    user_processors = get_config().span_processors
    if not _internal_span_processors and not user_processors:
        return
    processors = itertools.chain(_internal_span_processors, user_processors)

    non_null_return_processors = []
    for processor in processors:
        try:
            result = processor(span)
            if result is not None:
                non_null_return_processors.append(processor.__name__)
        except Exception as e:
            _logger.warning(
                f"Span processor {processor.__name__} failed: {e}",
                exc_info=_logger.isEnabledFor(logging.DEBUG),
            )

    if non_null_return_processors:
        _logger.warning(
            f"Span processors {non_null_return_processors} returned a non-null value, "
            "but it will be ignored. Span processors should not return a value."
        )


def validate_span_processors(span_processors):
    """Validate that the span processor is a valid function."""
    span_processors = span_processors or []

    for span_processor in span_processors:
        if not callable(span_processor):
            raise MlflowException.invalid_parameter_value(
                "Span processor must be a callable function."
            )

        # Skip validation for builtin functions and partial functions that don't have __code__
        if not hasattr(span_processor, "__code__"):
            continue

        if span_processor.__code__.co_argcount != 1:
            raise MlflowException.invalid_parameter_value(
                "Span processor must take exactly one argument that accepts a LiveSpan object."
            )

    return span_processors
