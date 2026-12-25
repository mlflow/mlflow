import contextlib
from collections.abc import Callable, Iterable
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any

# A thread local variable to store the context of the current prediction request.
# This is particularly used to associate logs/traces with a specific prediction request in the
# caller side. The context variable is intended to be set by the called before invoking the
# predict method, using the set_prediction_context context manager.
_PREDICTION_REQUEST_CTX = ContextVar("mlflow_prediction_request_context", default=None)
_PREDICTION_CONTEXT_OPERATION = ContextVar("mlflow_prediction_context_operation", default=None)


@dataclass
class Context:
    # A unique identifier for the current prediction request.
    request_id: str | None = None
    # Whether the current prediction request is as a part of MLflow model evaluation.
    is_evaluate: bool = False
    # The schema of the dependencies to be added into the tag of trace info.
    dependencies_schemas: dict[str, Any] | None = None
    # The logged model ID associated with the current prediction request
    model_id: str | None = None
    # The model serving endpoint name where the prediction request is made
    endpoint_name: str | None = None

    def __init__(
        self,
        request_id: str | None = None,
        is_evaluate: bool = False,
        dependencies_schemas: dict[str, Any] | None = None,
        model_id: str | None = None,
        endpoint_name: str | None = None,
        # Accept extra kwargs so we don't need to worry backward compatibility
        # when adding new attributes to the Context class
        **kwargs,
    ):
        self.request_id = request_id
        self.is_evaluate = is_evaluate
        self.dependencies_schemas = dependencies_schemas
        self.model_id = model_id
        self.endpoint_name = endpoint_name

    def update(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise AttributeError(f"Context has no attribute named '{key}'")


@contextlib.contextmanager
def set_prediction_context(context: Context | None):
    """
    Set the context for the current prediction request. The context will be set as a thread-local
    variable and will be accessible globally within the same thread.

    Args:
        context: The context for the current prediction request.
    """
    if context and not isinstance(context, Context):
        raise TypeError(f"Expected context to be an instance of Context, but got: {context}")

    scope_operation = _PREDICTION_CONTEXT_OPERATION.get()
    scope_owner = scope_operation.owner if scope_operation is not None else None
    previous_context = _PREDICTION_REQUEST_CTX.get()
    token = _PREDICTION_REQUEST_CTX.set(context)
    try:
        yield
    finally:
        try:
            _PREDICTION_REQUEST_CTX.reset(token)
        except ValueError:
            operation = _PREDICTION_CONTEXT_OPERATION.get()
            if (
                operation is None
                or operation.owner is not scope_owner
                or not operation.owns_current_context()
            ):
                raise
            # A nested streaming scope can finish in a different execution context.
            _PREDICTION_REQUEST_CTX.set(previous_context)


def get_prediction_context() -> Context | None:
    """
    Get the context for the current prediction request. The context is thread-local and is set
    using the set_prediction_context context manager.

    Returns:
        The context for the current prediction request, or None if no context is set.
    """
    return _PREDICTION_REQUEST_CTX.get()


@dataclass
class _PredictionContextOperation:
    owner: object
    token: Token | None = None

    def owns_current_context(self):
        if self.token is None:
            return False
        try:
            _PREDICTION_CONTEXT_OPERATION.reset(self.token)
        except (ValueError, RuntimeError):
            return False
        # A copied context cannot reset this token. Replace it for the operation's final reset.
        self.token = _PREDICTION_CONTEXT_OPERATION.set(self)
        return True


class _PredictionContextIterator:
    def __init__(self, iterator_factory: Callable[[], Iterable[Any]], context: Context):
        self._owner = object()
        self._context = context
        self._iterator = self._run(lambda: iter(iterator_factory()))

    def _run(self, method, *args, **kwargs):
        operation = _PredictionContextOperation(self._owner)
        operation.token = _PREDICTION_CONTEXT_OPERATION.set(operation)
        try:
            with set_prediction_context(self._context):
                try:
                    return method(*args, **kwargs)
                finally:
                    # Exception tracebacks must not keep the retained iterator alive.
                    del method, args, kwargs
                    # A model may leave a nested prediction scope active across a yield.
                    self._context = get_prediction_context()
        finally:
            _PREDICTION_CONTEXT_OPERATION.reset(operation.token)
            operation.token = None

    def _release(self):
        self._run(delattr, self, "_iterator")

    def __iter__(self):
        return self

    def __next__(self):
        return self._run(next, self._iterator)

    def __getattr__(self, name):
        if name not in {"send", "throw", "close"}:
            raise AttributeError(name)
        missing = object()
        method = self._run(getattr, self._iterator, name, missing)
        if method is missing:
            raise AttributeError(name)

        def call_with_context(*args, **kwargs):
            return self._run(method, *args, **kwargs)

        return call_with_context
