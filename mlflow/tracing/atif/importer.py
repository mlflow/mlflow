"""Import ATIF v2.0 `trajectories` documents (https://atif.harborframework.com) as traces."""

import json
import time
from datetime import datetime, timedelta, timezone
from os import PathLike
from pathlib import Path
from typing import Any

from mlflow.entities import LiveSpan, NoOpSpan, SpanStatusCode, SpanType
from mlflow.exceptions import MlflowException
from mlflow.tracing.constant import CostKey, SpanAttributeKey, TokenUsageKey, TraceMetadataKey
from mlflow.tracing.fluent import _set_sampling_ratio_override, start_span_no_context
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.tracking.fluent import flush_trace_async_logging

TRAJECTORY_ID_METADATA = "mlflow.atif.trajectoryId"
PARENT_TRAJECTORY_ID_METADATA = "mlflow.atif.parentTrajectoryId"
_FAILED_STATUSES = {"failed", "cancelled"}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_METRIC_TO_USAGE = {
    "input_tokens": TokenUsageKey.INPUT_TOKENS,
    "output_tokens": TokenUsageKey.OUTPUT_TOKENS,
    "cache_read_tokens": TokenUsageKey.CACHE_READ_INPUT_TOKENS,
    "cache_write_tokens": TokenUsageKey.CACHE_CREATION_INPUT_TOKENS,
    # MLflow has no reasoning-token key yet; this follows `gen_ai.usage.reasoning.output_tokens`.
    "reasoning_tokens": "reasoning_output_tokens",
}
# The StepMetrics fields that mean a step reports a metric family.
_FAMILY_FIELDS = {
    SpanAttributeKey.CHAT_USAGE: ("input_tokens", "output_tokens"),
    SpanAttributeKey.LLM_COST: ("cost_usd",),
}
_MEDIA_TYPES = {"image", "audio", "video", "document"}
# The chat view plays only wav and mp3 `input_audio` parts.
_AUDIO_FORMATS = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3"}


def import_atif(
    source: str | PathLike[str] | list[dict[str, Any]],
    experiment_id: str | None = None,
    tags: dict[str, str] | None = None,
    run_id: str | None = None,
) -> list[str]:
    """
    Log each trajectory of an ATIF v2.0 `trajectories` document as an MLflow trace.

    Args:
        source: Path to an ``.atif.jsonl`` file, the NDJSON text itself, or the parsed records.
        experiment_id: Experiment to log the traces to. Defaults to the active experiment.
        tags: Tags to set on every imported trace.
        run_id: Run to link the imported traces to. Defaults the experiment to the run's.

    Returns:
        The IDs of the created traces, in the order their trajectories appear in the document.
    """
    records = _load_records(source)
    if run_id and not experiment_id:
        experiment_id = _get_store().get_run(run_id).info.experiment_id
    if experiment_id:
        # The async exporter only warns about a missing experiment, so the traces would be lost.
        _get_store().get_experiment(experiment_id)
    trajectories: dict[str, dict[str, Any]] = {}
    steps: dict[str, list[dict[str, Any]]] = {}
    for record in records[1:]:
        match record:
            case {"type": "trajectory", "trajectory_id": str(tid), "trajectory": dict()}:
                trajectories[tid] = record
            case {"type": "step", "trajectory_id": str(tid), "step": dict(step)}:
                steps.setdefault(tid, []).append(step)
            # Other row types (session, extension, unknown) carry nothing a trace holds yet.

    trace_ids = []
    # The trajectories already happened, so log them all rather than sampling them.
    with _set_sampling_ratio_override(1.0):
        try:
            for tid, record in trajectories.items():
                try:
                    _log_trajectory(
                        record, steps.get(tid, []), experiment_id, tags, run_id, trace_ids
                    )
                except (AttributeError, KeyError, TypeError, ValueError) as e:
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid ATIF trajectory {tid!r}: {e}. Traces logged so far, with any "
                        f"partial trace of this trajectory marked ERROR: {trace_ids}"
                    ) from e
        finally:
            flush_trace_async_logging()
    return trace_ids


def _load_records(source: str | PathLike[str] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(source, list):
        records = source
    else:
        text = str(source)
        if isinstance(source, PathLike) or not text.lstrip().startswith("{"):
            text = Path(source).read_text(encoding="utf-8")
        records = [json.loads(line) for line in text.splitlines() if line.strip()]

    match records:
        case [{"type": "meta", "meta": {"schema_version": str(version)} as meta}, *_]:
            if not version.startswith("ATIF-v2."):
                raise MlflowException.invalid_parameter_value(
                    f"Unsupported ATIF schema version {version!r}; only ATIF-v2.x is supported."
                )
            if meta.get("document_type") != "trajectories":
                raise MlflowException.invalid_parameter_value(
                    "Only ATIF `trajectories` documents can be imported, "
                    f"got {meta.get('document_type')!r}."
                )
        case _:
            raise MlflowException.invalid_parameter_value(
                "An ATIF document must start with a `meta` record."
            )
    return records


def _log_trajectory(
    record: dict[str, Any],
    steps: list[dict[str, Any]],
    experiment_id: str | None,
    tags: dict[str, str] | None,
    run_id: str | None,
    trace_ids: list[str],
) -> None:
    trajectory = record["trajectory"]
    agent = trajectory.get("agent") or {}
    # Readers must accept protojson decimal-string integers.
    steps = sorted(steps, key=lambda s: int(s.get("step_id") or 0))
    start_ns = (
        _first_time(trajectory.get("start_time"), *(s.get("start_time") for s in steps))
        or time.time_ns()
    )

    metadata = {TRAJECTORY_ID_METADATA: record["trajectory_id"]}
    if session_id := record.get("session_id"):
        metadata[TraceMetadataKey.TRACE_SESSION] = session_id
    if user := (trajectory.get("principal") or {}).get("identifier"):
        metadata[TraceMetadataKey.TRACE_USER] = user
    if parent_id := trajectory.get("parent_trajectory_id"):
        metadata[PARENT_TRAJECTORY_ID_METADATA] = parent_id
    if run_id:
        metadata[TraceMetadataKey.SOURCE_RUN] = run_id

    root = start_span_no_context(
        name=trajectory.get("title") or agent.get("name") or "atif-trajectory",
        span_type=SpanType.AGENT,
        inputs=_first_text(steps, "user"),
        attributes={f"atif.agent.{k}": agent[k] for k in ("name", "version") if agent.get(k)},
        tags=tags,
        metadata=metadata,
        experiment_id=experiment_id,
        start_time_ns=start_ns,
    )
    if isinstance(root, NoOpSpan):
        raise MlflowException(
            "Tracing is disabled; enable it with `mlflow.tracing.enable()` to import ATIF."
        )
    trace_ids.append(root.trace_id)

    end_ns = start_ns
    try:
        messages: list[dict[str, Any]] = []
        if instructions := agent.get("system_instructions"):
            messages.append({"role": "system", "content": instructions})
        for step in steps:
            step_start = _parse_time(step.get("start_time")) or end_ns
            step_end = _parse_time(step.get("end_time")) or step_start
            if step.get("source") == "agent":
                step_end = max(
                    step_end,
                    _log_agent_step(root, step, messages, agent.get("model"), step_start, step_end),
                )
            elif content := _content(step.get("content")):
                messages.append({"role": step.get("source"), "content": content})
            end_ns = max(end_ns, step_end)

        # final_metrics is a rollup of the step and action metrics. The spans supply a family only
        # when every agent step reports it; otherwise the rollup goes on the root, and trace
        # aggregation skips the descendants of a span that carries the family.
        agent_metrics = [s.get("metrics") or {} for s in steps if s.get("source") == "agent"]
        final_metrics = trajectory.get("final_metrics") or {}
        root.set_attributes({
            key: value
            for key, value in _metric_attributes(final_metrics, "total_").items()
            if _reports(final_metrics, key, "total_")
            and not (agent_metrics and all(_reports(m, key, "") for m in agent_metrics))
        })
        end_ns = max(end_ns, _parse_time(trajectory.get("end_time")) or end_ns)
    except Exception:
        root.end(status=SpanStatusCode.ERROR, end_time_ns=end_ns)
        raise

    status = SpanStatusCode.ERROR if trajectory.get("status") in _FAILED_STATUSES else None
    root.end(outputs=_first_text(steps[::-1], "agent"), status=status, end_time_ns=end_ns)


def _log_agent_step(
    root: LiveSpan,
    step: dict[str, Any],
    messages: list[dict[str, Any]],
    default_model: dict[str, Any] | None,
    start_ns: int,
    end_ns: int,
) -> int:
    model = step.get("model") or default_model or {}
    attributes: dict[str, Any] = {
        SpanAttributeKey.MESSAGE_FORMAT: "openai",
        "atif.step_id": step.get("step_id"),
    }
    if name := model.get("name"):
        attributes[SpanAttributeKey.MODEL] = name
    if provider := model.get("provider"):
        attributes[SpanAttributeKey.MODEL_PROVIDER] = provider
    attributes |= _metric_attributes(step.get("metrics"), "")

    actions = step.get("actions") or []
    message: dict[str, Any] = {"role": "assistant", "content": _content(step.get("content"))}
    if reasoning := "\n\n".join(
        p["reasoning"]["text"]
        for p in step.get("content") or []
        if p.get("type") == "reasoning" and (p.get("reasoning") or {}).get("text")
    ):
        message["reasoning"] = reasoning
    if actions:
        message["tool_calls"] = [
            {
                "id": a["action_id"],
                "type": "function",
                "function": {
                    "name": a.get("name"),
                    "arguments": json.dumps(a.get("arguments") or {}),
                },
            }
            for a in actions
        ]

    llm = start_span_no_context(
        name=model.get("name") or "llm",
        span_type=SpanType.CHAT_MODEL,
        parent_span=root,
        inputs={"messages": list(messages)},
        attributes=attributes,
        start_time_ns=start_ns,
    )
    status = SpanStatusCode.ERROR if step.get("stop_reason") == "errored" else None
    choice = {"index": 0, "message": message, "finish_reason": step.get("stop_reason")}
    llm.end(outputs={"choices": [choice]}, status=status, end_time_ns=end_ns)
    messages.append(message)

    last_ns = end_ns
    for action in actions:
        action_end = _parse_time(action.get("end_time"))
        action_start = _parse_time(action.get("start_time")) or min(end_ns, action_end or end_ns)
        action_end = action_end or action_start
        output = _content(action.get("output"))
        tool = start_span_no_context(
            name=action.get("name") or "tool",
            span_type=SpanType.TOOL,
            parent_span=root,
            inputs=action.get("arguments"),
            attributes={
                "atif.action_id": action["action_id"],
                **_metric_attributes(action.get("metrics"), ""),
            },
            start_time_ns=action_start,
        )
        status = SpanStatusCode.ERROR if action.get("errored") or action.get("error") else None
        tool.end(outputs=output, status=status, end_time_ns=action_end)
        messages.append({"role": "tool", "tool_call_id": action["action_id"], "content": output})
        last_ns = max(last_ns, action_end)
    return last_ns


def _text(parts: list[dict[str, Any]] | None) -> str:
    return "\n".join(p["text"] for p in parts or [] if p.get("type") == "text" and "text" in p)


def _reports(metrics: dict[str, Any], key: str, prefix: str) -> bool:
    # Cache or reasoning tokens alone don't report a token family.
    return any(metrics.get(prefix + f) is not None for f in _FAMILY_FIELDS[key])


def _metric_attributes(metrics: dict[str, Any] | None, prefix: str) -> dict[str, Any]:
    """
    Map ATIF `StepMetrics` (prefix ``""``) or `FinalMetrics` (prefix ``"total_"``) to the token
    usage and cost span attributes. Token counts are inclusive in ATIF, as in MLflow.
    """
    metrics = metrics or {}
    attributes: dict[str, Any] = {}
    # Readers must accept protojson decimal-string numbers.
    if usage := {
        key: int(metrics[prefix + metric])
        for metric, key in _METRIC_TO_USAGE.items()
        if metrics.get(prefix + metric) is not None
    }:
        if TokenUsageKey.INPUT_TOKENS in usage and TokenUsageKey.OUTPUT_TOKENS in usage:
            usage[TokenUsageKey.TOTAL_TOKENS] = (
                usage[TokenUsageKey.INPUT_TOKENS] + usage[TokenUsageKey.OUTPUT_TOKENS]
            )
        attributes[SpanAttributeKey.CHAT_USAGE] = usage
    # The reported cost is a total; it isn't split into input and output cost.
    if (cost := metrics.get(f"{prefix}cost_usd")) is not None:
        attributes[SpanAttributeKey.LLM_COST] = {CostKey.TOTAL_COST: float(cost)}
    return attributes


def _content(parts: list[dict[str, Any]] | None) -> str | list[dict[str, Any]]:
    """
    Convert ATIF content parts to OpenAI message content: a plain string for text-only content,
    or a list of content parts when there is media.
    """
    parts = parts or []
    if not any(p.get("type") in _MEDIA_TYPES for p in parts):
        return _text(parts)
    content = []
    for part in parts:
        match part:
            case {"type": "text", "text": str(text)}:
                content.append({"type": "text", "text": text})
            case {"type": "image", "source": {"uri": str(uri)}} if uri.startswith((
                "http://",
                "https://",
                "data:image/",
            )):
                content.append({"type": "image_url", "image_url": {"url": uri}})
            case {"type": "audio", "source": {"uri": str(uri)}} if audio := _inline_audio(uri):
                content.append({"type": "input_audio", "input_audio": audio})
            case {"type": str(kind), "source": dict(source)} if kind in _MEDIA_TYPES:
                # shortcut: blobs and relative paths aren't resolved; a placeholder keeps the part.
                # An inline `data:` URI would copy the whole payload; name it by its media type.
                uri = str(source.get("uri") or "")
                if uri.startswith("data:"):
                    uri = uri.removeprefix("data:").partition(",")[0].partition(";")[0]
                name = (
                    source.get("filename")
                    or uri
                    or source.get("digest")
                    or source.get("media_type")
                    or "unnamed"
                )
                content.append({"type": "text", "text": f"[{kind}: {name}]"})
    return content


def _inline_audio(uri: str) -> dict[str, str] | None:
    header, sep, data = uri.partition(",")
    media_type, _, encoding = header.removeprefix("data:").partition(";")
    if uri.startswith("data:") and sep and encoding == "base64":
        if audio_format := _AUDIO_FORMATS.get(media_type):
            return {"data": data, "format": audio_format}
    return None


def _first_text(steps: list[dict[str, Any]], source: str) -> str | None:
    return next(
        (t for s in steps if s.get("source") == source and (t := _text(s.get("content")))), None
    )


def _parse_time(value: str | None) -> int | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (dt - _EPOCH) // timedelta(microseconds=1) * 1_000


def _first_time(*values: str | None) -> int | None:
    return min((t for v in values if (t := _parse_time(v)) is not None), default=None)
