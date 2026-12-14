import inspect
import logging
from typing import Any

from mlflow.entities import SpanType
from mlflow.entities.document import Document
from mlflow.entities.span import LiveSpan
from mlflow.tracing.fluent import start_span
from mlflow.tracing.utils import construct_full_inputs
from mlflow.utils.autologging_utils.config import AutoLoggingConfig

_logger = logging.getLogger(__name__)

FLAVOR_NAME = "mem0"

# Reads return stored memories, so they are traced as retriever spans whose outputs are
# documents. Writes change the memory store, so they are traced as memory spans.
RETRIEVER_METHODS = ("search", "get", "get_all")
MEMORY_METHODS = ("add", "update", "delete")

_SCOPE_KEYS = ("user_id", "agent_id", "run_id")


def make_patch(cls: type, method_name: str):
    span_type = SpanType.RETRIEVER if method_name in RETRIEVER_METHODS else SpanType.MEMORY

    if inspect.iscoroutinefunction(getattr(cls, method_name)):

        async def async_patched_call(original, self, *args, **kwargs):
            config = AutoLoggingConfig.init(flavor_name=FLAVOR_NAME)
            if not config.log_traces:
                return await original(self, *args, **kwargs)

            with start_span(
                name=f"{type(self).__name__}.{method_name}", span_type=span_type
            ) as span:
                _set_inputs(span, original, self, args, kwargs)
                outputs = await original(self, *args, **kwargs)
                _set_outputs(span, method_name, outputs)
                return outputs

        return async_patched_call

    def patched_call(original, self, *args, **kwargs):
        config = AutoLoggingConfig.init(flavor_name=FLAVOR_NAME)
        if not config.log_traces:
            return original(self, *args, **kwargs)

        with start_span(name=f"{type(self).__name__}.{method_name}", span_type=span_type) as span:
            _set_inputs(span, original, self, args, kwargs)
            outputs = original(self, *args, **kwargs)
            _set_outputs(span, method_name, outputs)
            return outputs

    return patched_call


def _set_inputs(span: LiveSpan, original, instance, args, kwargs):
    try:
        inputs = construct_full_inputs(original, instance, *args, **kwargs)
    except Exception:
        _logger.debug("Failed to bind the inputs of a Mem0 call", exc_info=True)
        inputs = {"args": list(args), **kwargs}
    span.set_inputs(inputs)

    # Mem0 scopes a call either with top-level ids (``add``) or through ``filters``
    # (``search`` and ``get_all``).
    filters = inputs.get("filters")
    if not isinstance(filters, dict):
        filters = {}
    for key in _SCOPE_KEYS:
        value = inputs.get(key) or filters.get(key)
        if isinstance(value, str):
            span.set_attribute(f"mem0.{key}", value)


def _set_outputs(span: LiveSpan, method_name: str, outputs: Any):
    if method_name not in RETRIEVER_METHODS:
        span.set_outputs(outputs)
        return

    try:
        documents = _to_documents(outputs)
    except Exception:
        _logger.debug("Failed to convert Mem0 memories to documents", exc_info=True)
        span.set_outputs(outputs)
        return

    span.set_outputs(documents)
    # Graph memory returns entity relations next to the memories. They are not documents,
    # so they are kept as an attribute rather than dropped.
    if isinstance(outputs, dict) and (relations := outputs.get("relations")):
        span.set_attribute("mem0.relations", relations)


def _to_documents(outputs: Any) -> list[Document]:
    if outputs is None:
        return []
    if isinstance(outputs, dict):
        # ``get`` returns a single memory, while ``search`` and ``get_all`` wrap their
        # memories in ``results``.
        memories = outputs["results"] if "results" in outputs else [outputs]
    elif isinstance(outputs, list):
        memories = outputs
    else:
        raise TypeError(f"Unexpected Mem0 output type: {type(outputs).__name__}")
    return [_memory_to_document(memory) for memory in memories]


def _memory_to_document(memory: dict[str, Any]) -> Document:
    metadata = {
        key: value
        for key, value in memory.items()
        if key not in ("id", "memory") and value is not None
    }
    return Document(page_content=memory.get("memory") or "", metadata=metadata, id=memory.get("id"))
