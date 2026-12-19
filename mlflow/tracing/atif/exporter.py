"""
Convert MLflow traces to ATIF v2.0 `trajectories` documents.

Spec: https://atif.harborframework.com/spec/v2.0.md
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from mlflow.entities import Span, SpanType, Trace, TraceState
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey, TraceTagKey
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
    # Message fingerprints of the conversation so far, where each one occurs in it, the
    # hashes of each LLM call's full messages-plus-output sequence, and the last call's prompt.
    conversation: list[str] = field(default_factory=list)
    positions: dict[str, list[int]] = field(default_factory=dict)
    sequence_hashes: set[str] = field(default_factory=set)
    last_prompt: list[str] | None = None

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

    start_ns = info.request_time * 1_000_000
    trajectory["start_time"] = _format_time_ns(start_ns)
    if info.execution_duration is not None:
        trajectory["end_time"] = _format_time_ns(start_ns + info.execution_duration * 1_000_000)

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

    messages = [m for m in input_messages if m.get("role") in ("user", "system", "assistant")]
    history = [(message["role"], _converted_parts(message)) for message in messages]
    # Leading system messages are the system prompt, which often changes per call (dates,
    # memory), so they are kept out of the history comparison. Later versions are only recorded
    # on the step's span extension.
    num_system = next((i for i, (role, _) in enumerate(history) if role != "system"), len(history))
    system_prompt = "\n".join(
        p["text"] for _, parts in history[:num_system] for p in parts if p["type"] == "text"
    )
    if system_prompt and builder.system_instructions is None:
        builder.system_instructions = system_prompt
    history = history[num_system:]
    messages = messages[num_system:]

    # LLM calls usually resend the conversation, so only messages the trajectory doesn't hold
    # yet become steps. Assistant turns among them were generated outside this trajectory, so
    # they and the messages before them are marked as copied context. Editing an earlier message
    # therefore re-exports the history after it as copied context.
    fingerprints = [_fingerprint(m) for m in messages]
    shared = _num_known_messages(builder, fingerprints)
    new_messages = history[shared:]
    last_copied = max(
        (i for i, (role, _) in enumerate(new_messages) if role == "assistant"), default=-1
    )
    for i, (role, content) in enumerate(new_messages):
        if not content:
            continue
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
    output_fingerprints = [_fingerprint({**m, "role": "assistant"}) for m in output_messages]
    if output_fingerprints:  # A call without a parsed answer can't prove a later prompt is old.
        builder.sequence_hashes.add(_prefix_hashes(fingerprints + output_fingerprints)[-1])
    builder.last_prompt = fingerprints
    for fingerprint in fingerprints[shared:] + output_fingerprints:
        builder.positions.setdefault(fingerprint, []).append(len(builder.conversation))
        builder.conversation.append(fingerprint)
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
    step["stop_reason"] = "completed"
    step["extensions"] = {MLFLOW_SPAN_EXTENSION: _span_extension(span)}
    if system_prompt and system_prompt != builder.system_instructions:
        step["extensions"][MLFLOW_SPAN_EXTENSION]["system_instructions"] = system_prompt
    builder.add_step(step)


def _num_known_messages(builder: _TrajectoryBuilder, fingerprints: list[str]) -> int:
    """
    Count the leading prompt messages the trajectory already holds. A message is only skipped
    when that is certain, since a duplicated step is better than a lost one:

    - an identical repeat of the previous call's prompt is a retry;
    - the prompt extends an earlier call's complete messages and output (growing history,
      side calls);
    - the prompt starts with the end of the conversation so far (sliding windows).
    """
    if fingerprints == builder.last_prompt:
        return len(fingerprints)
    prefix_hashes = _prefix_hashes(fingerprints)
    known = max(
        (i + 1 for i, h in enumerate(prefix_hashes) if h in builder.sequence_hashes), default=0
    )
    conversation = builder.conversation
    for start in builder.positions.get(fingerprints[0], []) if fingerprints else []:
        n = len(conversation) - start
        if known < n <= len(fingerprints) and conversation[start:] == fingerprints[:n]:
            known = n
    return known


def _prefix_hashes(fingerprints: list[str]) -> list[str]:
    # Hash of every prefix of the sequence, so earlier sequences are matched in linear time.
    digest = hashlib.sha256()
    hashes = []
    for fingerprint in fingerprints:
        digest.update(fingerprint.encode())
        hashes.append(digest.hexdigest())
    return hashes


def _converted_parts(message: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for part in message.get("parts", []) if (p := _convert_part(part))]


def _fingerprint(message: dict[str, Any]) -> str:
    # Parts that are not exported still count, so different messages never look identical.
    parts = [_convert_part(p) or {"unconverted": p} for p in message.get("parts", [])]
    payload = json.dumps((message["role"], parts), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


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


def _span_extension(span: Span) -> dict[str, Any]:
    return {"span_id": span.span_id, "span_type": span.span_type, "name": span.name}


def _format_time_ns(time_ns: int | float) -> str:
    time_ns = int(time_ns)
    seconds, remainder_ns = divmod(time_ns, 1_000_000_000)
    dt = datetime.fromtimestamp(seconds, tz=timezone.utc) + timedelta(
        microseconds=remainder_ns // 1_000
    )
    return dt.isoformat(timespec="microseconds").replace("+00:00", "Z")
