import hashlib
import inspect
import logging
from typing import Any

import mlflow
from mlflow.entities import SpanType
from mlflow.utils.autologging_utils.config import AutoLoggingConfig

_logger = logging.getLogger(__name__)

_SCOPE_KEYS = ("user_id", "agent_id", "session_id", "run_id")
_SAFE_SCALAR_KEYS = ("limit", "top_k", "threshold", "infer", "rerank")
_LOGICAL_FILTER_KEYS = ("AND", "OR", "NOT")


def _hash_value(value: Any) -> str:
    """Return a truncated SHA-256 hex digest for privacy-safe identifier logging."""
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"


def _sanitize_filters(filters: dict[str, Any]) -> dict[str, Any]:
    """Hash scope identifiers inside Mem0 filter dicts and redact other values."""
    sanitized: dict[str, Any] = {}
    for key, value in filters.items():
        if value is None:
            continue
        if key in _SCOPE_KEYS:
            if isinstance(value, dict):
                sanitized[f"{key}_hash"] = "<redacted>"
            else:
                sanitized[f"{key}_hash"] = _hash_value(value)
        elif key in _LOGICAL_FILTER_KEYS and isinstance(value, list):
            sanitized[key] = [
                _sanitize_filters(item) if isinstance(item, dict) else "<redacted>"
                for item in value
            ]
        else:
            sanitized[key] = "<redacted>"
    return sanitized


def _construct_sanitized_inputs(func, self, *args, **kwargs) -> dict[str, Any]:
    """Build privacy-preserving span inputs from call arguments only.

    Never reads ``self.__dict__`` (``MemoryClient`` holds the platform API key).
    """
    sanitized: dict[str, Any] = {
        "operation": func.__name__,
        "redacted": True,
    }
    try:
        arguments = inspect.signature(func).bind_partial(self, *args, **kwargs).arguments
    except (TypeError, ValueError):
        return sanitized

    arguments.pop("self", None)
    for key, value in arguments.items():
        if value is None:
            continue
        if key in _SCOPE_KEYS:
            sanitized[f"{key}_hash"] = _hash_value(value)
        elif key == "query":
            sanitized["query_hash"] = _hash_value(value)
        elif key == "memory_id":
            sanitized["memory_id"] = str(value)
        elif key == "filters" and isinstance(value, dict):
            sanitized["filters"] = _sanitize_filters(value)
        elif key in ("messages", "data", "text"):
            sanitized["has_payload"] = True
            if isinstance(value, list):
                sanitized["message_count"] = len(value)
        elif key in _SAFE_SCALAR_KEYS and isinstance(value, (bool, int, float)):
            sanitized[key] = value

    return sanitized


def _sanitize_outputs(result: Any) -> dict[str, Any]:
    """Extract only result IDs and count from Mem0 outputs, omitting raw memory text."""
    items: list[Any]
    if result is None:
        items = []
    elif isinstance(result, dict):
        raw_results = result.get("results")
        if isinstance(raw_results, list):
            items = raw_results
        elif "id" in result:
            items = [result]
        else:
            items = []
    elif isinstance(result, list):
        items = result
    else:
        items = []

    result_ids = [
        str(item["id"]) for item in items if isinstance(item, dict) and item.get("id") is not None
    ]
    return {
        "result_ids": result_ids,
        "result_count": len(items),
        "redacted": True,
    }


def patched_class_call(original, self, *args, **kwargs):
    config = AutoLoggingConfig.init(flavor_name=mlflow.mem0.FLAVOR_NAME)
    if not config.log_traces:
        return original(self, *args, **kwargs)

    fullname = f"{self.__class__.__name__}.{original.__name__}"
    with mlflow.start_span(name=fullname, span_type=SpanType.MEMORY) as span:
        span.set_inputs(_construct_sanitized_inputs(original, self, *args, **kwargs))
        result = original(self, *args, **kwargs)
        span.set_outputs(_sanitize_outputs(result))
        return result


async def async_patched_class_call(original, self, *args, **kwargs):
    config = AutoLoggingConfig.init(flavor_name=mlflow.mem0.FLAVOR_NAME)
    if not config.log_traces:
        return await original(self, *args, **kwargs)

    fullname = f"{self.__class__.__name__}.{original.__name__}"
    with mlflow.start_span(name=fullname, span_type=SpanType.MEMORY) as span:
        span.set_inputs(_construct_sanitized_inputs(original, self, *args, **kwargs))
        result = await original(self, *args, **kwargs)
        span.set_outputs(_sanitize_outputs(result))
        return result
