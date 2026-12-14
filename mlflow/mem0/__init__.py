"""
The ``mlflow.mem0`` module provides an API for tracing Mem0 memory operations.
"""

from mlflow.mem0.autolog import FLAVOR_NAME, MEMORY_METHODS, RETRIEVER_METHODS, make_patch
from mlflow.telemetry.events import AutologgingEvent
from mlflow.telemetry.track import _record_event
from mlflow.utils.autologging_utils import autologging_integration, safe_patch


@autologging_integration(FLAVOR_NAME)
def autolog(
    log_traces: bool = True,
    disable: bool = False,
    silent: bool = False,
):
    """
    Enables (or disables) and configures autologging from Mem0 to MLflow.

    Traces the memory operations of ``Memory``, ``AsyncMemory``, ``MemoryClient`` and
    ``AsyncMemoryClient``. ``search``, ``get`` and ``get_all`` are logged as retriever spans
    whose outputs are the retrieved memories as documents. ``add``, ``update`` and
    ``delete`` are logged as memory spans.

    Memory text is logged in span inputs and outputs, as with other integrations. To redact
    it, configure a span processor with :py:func:`mlflow.tracing.configure`.

    Args:
        log_traces: If ``True``, traces are logged for Mem0 memory operations. If ``False``,
            no traces are collected. Default to ``True``.
        disable: If ``True``, disables the Mem0 autologging. Default to ``False``.
        silent: If ``True``, suppress all event logs and warnings from MLflow during Mem0
            autologging. If ``False``, show all events and warnings.
    """
    from mem0 import AsyncMemory, AsyncMemoryClient, Memory, MemoryClient

    for cls in (Memory, AsyncMemory, MemoryClient, AsyncMemoryClient):
        for method_name in (*RETRIEVER_METHODS, *MEMORY_METHODS):
            if hasattr(cls, method_name):
                safe_patch(FLAVOR_NAME, cls, method_name, make_patch(cls, method_name))

    _record_event(
        AutologgingEvent, {"flavor": FLAVOR_NAME, "log_traces": log_traces, "disable": disable}
    )
