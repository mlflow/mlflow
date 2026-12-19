"""
Convert MLflow traces to ATIF v2.0 `trajectories` documents.

Spec: https://atif.harborframework.com/spec/v2.0.md
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from mlflow.entities import Span, SpanStatusCode, SpanType, Trace, TraceState
from mlflow.tracing.constant import (
    CostKey,
    SpanAttributeKey,
    TokenUsageKey,
    TraceMetadataKey,
    TraceTagKey,
)
from mlflow.tracing.export.genai_semconv.translator import _get_converter

ATIF_SCHEMA_VERSION = "ATIF-v2.0"
MLFLOW_TRACE_EXTENSION = "org.mlflow.trace"
MLFLOW_SPAN_EXTENSION = "org.mlflow.span"
# Standard ATIF namespace for v1.x fields such as `llm_call_count`.
ATIF_V1_EXTENSION = "com.harborframework.v1"

_LLM_SPAN_TYPES = {SpanType.CHAT_MODEL, SpanType.LLM}
_TRACE_STATE_TO_STATUS = {
    TraceState.OK: "completed",
    TraceState.ERROR: "failed",
    TraceState.IN_PROGRESS: "running",
}
_DEFAULT_AGENT_NAME = "mlflow-app"


@dataclass
class _TrajectoryBuilder:
    trace: Trace
    steps: list[dict[str, Any]] = field(default_factory=list)
    model: dict[str, Any] | None = None
    system_instructions: str | None = None
    seen_messages: list[str] = field(default_factory=list)

    def add_step(self, step: dict[str, Any]) -> None:
        step["step_id"] = len(self.steps) + 1
        self.steps.append(step)


def trace_to_atif_records(trace: Trace) -> list[dict[str, Any]]:
    """
    Convert a trace into the records of an ATIF v2.0 `trajectories` document, starting with
    the `meta` header line.
    """
    builder = _TrajectoryBuilder(trace=trace)
    spans = sorted(trace.data.spans, key=lambda s: s.start_time_ns)
    for span in spans:
        if span.span_type in _LLM_SPAN_TYPES:
            _add_llm_span(builder, span)

    trajectory_id = trace.info.trace_id
    trajectory_record = {
        "type": "trajectory",
        "trajectory_id": trajectory_id,
        "trajectory": _build_trajectory(builder, spans),
    }
    if session_id := trace.info.trace_metadata.get(TraceMetadataKey.TRACE_SESSION):
        trajectory_record["session_id"] = session_id

    step_records = []
    for step in builder.steps:
        record = {"type": "step", "trajectory_id": trajectory_id, "step": step}
        if session_id:
            record["session_id"] = session_id
        step_records.append(record)

    meta = {
        "type": "meta",
        "meta": {
            "schema_version": ATIF_SCHEMA_VERSION,
            "document_type": "trajectories",
            "create_time": _format_time_ns(datetime.now(timezone.utc).timestamp() * 1e9),
        },
    }
    return [meta, trajectory_record, *step_records]


def dumps_atif_records(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records)


def _build_trajectory(builder: _TrajectoryBuilder, spans: list[Span]) -> dict[str, Any]:
    info = builder.trace.info
    root = next((s for s in spans if s.parent_id is None), None)

    agent: dict[str, Any] = {"name": _agent_name(builder.trace, root)}
    if builder.model:
        agent["model"] = builder.model
    if builder.system_instructions:
        agent["system_instructions"] = builder.system_instructions

    trajectory: dict[str, Any] = {
        "agent": agent,
        "ancestor_trajectory_ids": [],
        "trajectory_depth": 0,
        "step_count": len(builder.steps),
    }
    if builder.steps:
        trajectory["first_step_id"] = 1
    if title := info.tags.get(TraceTagKey.TRACE_NAME) or (root and root.name):
        trajectory["title"] = title
    if user := info.trace_metadata.get(TraceMetadataKey.TRACE_USER):
        trajectory["principal"] = {"identifier": user}
    if status := _TRACE_STATE_TO_STATUS.get(info.state):
        trajectory["status"] = status
    if info.state == TraceState.ERROR and root and (error := _span_error(root)):
        trajectory["error"] = error

    start_ns = info.request_time * 1_000_000
    trajectory["start_time"] = _format_time_ns(start_ns)
    if info.execution_duration is not None:
        trajectory["end_time"] = _format_time_ns(start_ns + info.execution_duration * 1_000_000)
        final_metrics = _build_final_metrics(builder.steps, info.execution_duration)
    else:
        final_metrics = _build_final_metrics(builder.steps, None)
    trajectory["final_metrics"] = final_metrics

    trajectory["extensions"] = {
        MLFLOW_TRACE_EXTENSION: {
            "trace_id": info.trace_id,
            "experiment_id": info.experiment_id,
            "client_request_id": info.client_request_id,
            "tags": info.tags,
            "metadata": info.trace_metadata,
        }
    }
    return trajectory


def _agent_name(trace: Trace, root: Span | None) -> str:
    if agent_span := next((s for s in trace.data.spans if s.span_type == SpanType.AGENT), None):
        return agent_span.name
    return root.name if root else _DEFAULT_AGENT_NAME


def _add_llm_span(builder: _TrajectoryBuilder, span: Span) -> None:
    inputs = span.inputs if isinstance(span.inputs, dict) else {"input": span.inputs}
    outputs = span.outputs
    converter = _get_converter(span.get_attribute(SpanAttributeKey.MESSAGE_FORMAT), inputs)

    input_messages = _safe_convert(converter.convert_inputs, inputs)
    if system_parts := _safe_convert(converter.convert_system_instructions, inputs):
        input_messages = [{"role": "system", "parts": system_parts}, *input_messages]

    # LLM calls usually resend the conversation so far, so only messages after the part shared
    # with the previous call and its output become steps. Assistant turns in that new part were
    # generated outside this trajectory, so they and the messages before them are marked as
    # copied context.
    history = [
        (message["role"], _converted_parts(message))
        for message in input_messages
        if message.get("role") in ("user", "system", "assistant")
    ]
    fingerprints = [_fingerprint(m) for m in history]
    shared = 0
    for current, seen in zip(fingerprints, builder.seen_messages):
        if current != seen:
            break
        shared += 1
    new_messages = history[shared:]
    last_copied = max(
        (i for i, (role, _) in enumerate(new_messages) if role == "assistant"), default=-1
    )
    for i, (role, content) in enumerate(new_messages):
        if role == "system" and not builder.steps and builder.system_instructions is None:
            builder.system_instructions = "\n".join(
                p["text"] for p in content if p["type"] == "text"
            )
        elif content:
            step = {"source": "agent" if role == "assistant" else role, "content": content}
            if i <= last_copied:
                step["original_trajectory_id"] = "(unknown)"
                step["original_trajectory_reason"] = "continuation"
                if role == "assistant":
                    step["extensions"] = {ATIF_V1_EXTENSION: {"llm_call_count": 0}}
            builder.add_step(step)

    model = _span_model(span)
    if builder.model is None:
        builder.model = model

    content: list[dict[str, Any]] = []
    output_messages = (
        _safe_convert(converter.convert_outputs, outputs)
        if isinstance(outputs, dict)
        else [{"role": "assistant", "parts": [{"type": "text", "content": str(outputs)}]}]
        if outputs is not None
        else []
    )
    builder.seen_messages = fingerprints + [
        _fingerprint(("assistant", _converted_parts(m))) for m in output_messages
    ]
    for message in output_messages:
        content.extend(_converted_parts(message))

    step: dict[str, Any] = {
        "source": "agent",
        "start_time": _format_time_ns(span.start_time_ns),
    }
    if span.end_time_ns:
        step["end_time"] = _format_time_ns(span.end_time_ns)
    if model and model != builder.model:
        step["model"] = model
    if content:
        step["content"] = content
    if error := _span_error(span):
        step["error"] = error
        step["stop_reason"] = "errored"
    else:
        step["stop_reason"] = "completed"
    if metrics := _build_step_metrics(span, outputs):
        step["metrics"] = metrics
    step["extensions"] = {MLFLOW_SPAN_EXTENSION: _span_extension(span)}
    builder.add_step(step)


def _converted_parts(message: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for part in message.get("parts", []) if (p := _convert_part(part))]


def _fingerprint(message: tuple[str, list[dict[str, Any]]]) -> str:
    return json.dumps(message, sort_keys=True, default=str)


def _safe_convert(fn, value: Any) -> list[dict[str, Any]]:
    try:
        return fn(value) or []
    except Exception:
        return []


def _convert_part(part: dict[str, Any]) -> dict[str, Any] | None:
    match part:
        case {"type": "text", "content": str(text)}:
            return {"type": "text", "text": text}
        case {"type": "reasoning", "content": str(text)}:
            return {"type": "reasoning", "reasoning": {"text": text}}
    return None


def _span_model(span: Span) -> dict[str, Any] | None:
    if not (name := span.get_attribute(SpanAttributeKey.MODEL)):
        return None
    model = {"name": name}
    if provider := span.get_attribute(SpanAttributeKey.MODEL_PROVIDER):
        model["provider"] = provider
    return model


def _build_step_metrics(span: Span, outputs: Any) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    usage = span.get_attribute(SpanAttributeKey.CHAT_USAGE) or {}
    # MLflow already counts cache reads/writes inside input_tokens, matching ATIF's
    # inclusive token accounting.
    for mlflow_key, atif_key in (
        (TokenUsageKey.INPUT_TOKENS, "input_tokens"),
        (TokenUsageKey.OUTPUT_TOKENS, "output_tokens"),
        (TokenUsageKey.CACHE_READ_INPUT_TOKENS, "cache_read_tokens"),
        (TokenUsageKey.CACHE_CREATION_INPUT_TOKENS, "cache_write_tokens"),
    ):
        if isinstance(value := usage.get(mlflow_key), int):
            metrics[atif_key] = value
    cost = span.get_attribute(SpanAttributeKey.LLM_COST) or {}
    if isinstance(total_cost := cost.get(CostKey.TOTAL_COST), (int, float)):
        metrics["cost_usd"] = total_cost
        metrics["cost_source"] = "estimated"
    if span.end_time_ns:
        metrics["duration_ms"] = (span.end_time_ns - span.start_time_ns) // 1_000_000
    if isinstance(outputs, dict):
        if response_id := outputs.get("id"):
            metrics["response_id"] = str(response_id)
    return metrics


def _build_final_metrics(steps: list[dict[str, Any]], duration_ms: int | None) -> dict[str, Any]:
    llm_steps = [s for s in steps if _is_llm_step(s)]
    final: dict[str, Any] = {"total_steps": len(steps), "total_llm_calls": len(llm_steps)}
    for step_key, total_key in (
        ("input_tokens", "total_input_tokens"),
        ("output_tokens", "total_output_tokens"),
        ("cache_read_tokens", "total_cache_read_tokens"),
        ("cache_write_tokens", "total_cache_write_tokens"),
    ):
        if values := [m[step_key] for s in llm_steps if step_key in (m := s.get("metrics", {}))]:
            final[total_key] = sum(values)
    # ATIF only allows a total cost when every LLM call reports one.
    costs = [s.get("metrics", {}).get("cost_usd") for s in llm_steps]
    if costs and all(c is not None for c in costs):
        final["total_cost_usd"] = sum(costs)
        final["cost_source"] = "estimated"
    if duration_ms is not None:
        final["total_duration_ms"] = duration_ms
    return final


def _is_llm_step(step: dict[str, Any]) -> bool:
    # Mirrors how ATIF derives `total_llm_calls` for a step.
    match step.get("extensions", {}).get(ATIF_V1_EXTENSION):
        case {"llm_call_count": int(count)}:
            return count > 0
    return step["source"] == "agent"


def _span_error(span: Span) -> dict[str, Any] | None:
    if span.status.status_code != SpanStatusCode.ERROR:
        return None
    error: dict[str, Any] = {}
    exception = next((e for e in span.events if e.name == "exception"), None)
    if exception and (exc_type := exception.attributes.get("exception.type")):
        error["code"] = str(exc_type)
    message = (exception and exception.attributes.get("exception.message")) or (
        span.status.description
    )
    if message:
        error["message"] = str(message)
    return error


def _span_extension(span: Span) -> dict[str, Any]:
    return {"span_id": span.span_id, "span_type": span.span_type, "name": span.name}


def _format_time_ns(time_ns: int | float) -> str:
    time_ns = int(time_ns)
    seconds, remainder_ns = divmod(time_ns, 1_000_000_000)
    dt = datetime.fromtimestamp(seconds, tz=timezone.utc) + timedelta(
        microseconds=remainder_ns // 1_000
    )
    return dt.isoformat(timespec="microseconds").replace("+00:00", "Z")
