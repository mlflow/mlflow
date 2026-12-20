"""
The ``mlflow.mem0`` module provides an API for tracing Mem0 memory operations.
"""

import logging

from mlflow.mem0.autolog import async_patched_class_call, patched_class_call
from mlflow.telemetry.events import AutologgingEvent
from mlflow.telemetry.track import _record_event
from mlflow.utils.autologging_utils import autologging_integration, safe_patch

_logger = logging.getLogger(__name__)

FLAVOR_NAME = "mem0"

_MEMORY_METHODS = (
    "add",
    "search",
    "get",
    "get_all",
    "update",
    "delete",
    "delete_all",
    "history",
)
_SYNC_CLASSES = ("Memory", "MemoryClient")
_ASYNC_CLASSES = ("AsyncMemory", "AsyncMemoryClient")


@autologging_integration(FLAVOR_NAME)
def autolog(
    log_traces: bool = True,
    disable: bool = False,
    silent: bool = False,
):
    """
    Enables (or disables) and configures autologging from Mem0 to MLflow.

    Phase 1 tracing records privacy-preserving metadata only: operation names,
    SHA-256-hashed scope identifiers and queries, result IDs/counts, and a
    ``redacted: True`` marker. Raw memory bodies and instance attributes (such
    as API keys) are never exported.

    Args:
        log_traces: If ``True``, traces are logged for Mem0 memory operations.
            If ``False``, no traces are collected during calls. Defaults to ``True``.
        disable: If ``True``, disables Mem0 autologging. Defaults to ``False``.
        silent: If ``True``, suppress all event logs and warnings from MLflow during
            Mem0 autologging. If ``False``, show all events and warnings.
    """
    import mem0

    try:
        for class_name in _SYNC_CLASSES:
            cls = getattr(mem0, class_name)
            for method in _MEMORY_METHODS:
                safe_patch(
                    FLAVOR_NAME,
                    cls,
                    method,
                    patched_class_call,
                )

        for class_name in _ASYNC_CLASSES:
            cls = getattr(mem0, class_name)
            for method in _MEMORY_METHODS:
                safe_patch(
                    FLAVOR_NAME,
                    cls,
                    method,
                    async_patched_class_call,
                )
    except (AttributeError, ModuleNotFoundError) as e:
        _logger.error("An exception happens when applying auto-tracing to mem0. Exception: %s", e)

    _record_event(
        AutologgingEvent, {"flavor": FLAVOR_NAME, "log_traces": log_traces, "disable": disable}
    )
