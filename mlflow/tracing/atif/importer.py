"""Import ATIF v2.0 `trajectories` documents (https://atif.harborframework.com) as traces."""

import json
import time
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from os import PathLike
from pathlib import Path
from typing import Any

from opentelemetry import trace as otel_trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from mlflow.entities import LiveSpan, NoOpSpan, SpanStatusCode, SpanType, Trace
from mlflow.exceptions import MlflowException
from mlflow.tracing.constant import CostKey, SpanAttributeKey, TokenUsageKey, TraceMetadataKey
from mlflow.tracing.fluent import _set_sampling_ratio_override, start_span_no_context
from mlflow.tracing.processor.mlflow_v3 import MlflowV3SpanProcessor
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.tracing.utils import encode_span_id, exclude_immutable_tags, get_otel_attribute
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.tracking.fluent import flush_trace_async_logging
from mlflow.utils.mlflow_tags import MLFLOW_USER

TRAJECTORY_ID_METADATA = "mlflow.atif.trajectoryId"
PARENT_TRAJECTORY_ID_METADATA = "mlflow.atif.parentTrajectoryId"
_FAILED_STATUSES = {"failed", "cancelled"}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_METRIC_TO_USAGE = {
    "input_tokens": TokenUsageKey.INPUT_TOKENS,
    "output_tokens": TokenUsageKey.OUTPUT_TOKENS,
    "cache_read_tokens": TokenUsageKey.CACHE_READ_INPUT_TOKENS,
    "cache_write_tokens": TokenUsageKey.CACHE_CREATION_INPUT_TOKENS,
}
# Set by `build_atif_traces` to a private tracer, so spans are collected instead of exported.
_CAPTURE_TRACER: ContextVar[otel_trace.Tracer | None] = ContextVar("atif_tracer", default=None)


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
    trace_ids: list[str] = []
    try:
        _log_records(records, experiment_id, tags, run_id, trace_ids)
    except MlflowException as e:
        raise MlflowException.invalid_parameter_value(
            f"{e.message} Traces logged so far, with any partial trace of this trajectory marked "
            f"ERROR: {trace_ids}"
        ) from e
    finally:
        flush_trace_async_logging()
    return trace_ids


def build_atif_traces(
    source: str | list[dict[str, Any]],
    experiment_id: str,
    tags: dict[str, str] | None = None,
) -> list[Trace]:
    """
    Convert an ATIF v2.0 document to traces in memory, without logging them, so a caller such as
    the tracking server can write them to its own store.
    """
    # Text only: a server caller must never be able to make it read a local file.
    records = _load_records(source, read_files=False)
    traces: list[Trace] = []
    # An empty resource, or the server process's `service.*` attributes become trace tags.
    provider = TracerProvider(resource=Resource.get_empty())
    provider.add_span_processor(
        MlflowV3SpanProcessor(_CaptureExporter(traces), export_metrics=False)
    )
    token = _CAPTURE_TRACER.set(provider.get_tracer(__name__))
    try:
        _log_records(records, experiment_id, tags, None, [])
    finally:
        _CAPTURE_TRACER.reset(token)
    return traces


class _CaptureExporter(SpanExporter):
    def __init__(self, traces: list[Trace]) -> None:
        self._traces = traces

    def export(self, spans) -> SpanExportResult:
        manager = InMemoryTraceManager.get_instance()
        for span in spans:
            if span.parent is None and (trace := manager.pop_trace(span.context.trace_id)):
                # Drop the user and source the processor reads from this process's environment.
                metadata = trace.trace.info.trace_metadata
                for key in [
                    k for k in metadata if k == MLFLOW_USER or k.startswith("mlflow.source.")
                ]:
                    del metadata[key]
                self._traces.append(trace.trace)
        return SpanExportResult.SUCCESS


def _log_records(
    records: list[dict[str, Any]],
    experiment_id: str | None,
    tags: dict[str, str] | None,
    run_id: str | None,
    trace_ids: list[str],
) -> None:
    trajectories: dict[str, dict[str, Any]] = {}
    steps: dict[str, list[dict[str, Any]]] = {}
    for record in records[1:]:
        match record:
            case {"type": "trajectory", "trajectory_id": str(tid), "trajectory": dict()}:
                trajectories[tid] = record
            case {"type": "step", "trajectory_id": str(tid), "step": dict(step)}:
                steps.setdefault(tid, []).append(step)
            # Other row types (session, extension, unknown) carry nothing a trace holds yet.

    # The trajectories already happened, so log them all rather than sampling them.
    with _set_sampling_ratio_override(1.0):
        for tid, record in trajectories.items():
            try:
                _log_trajectory(record, steps.get(tid, []), experiment_id, tags, run_id, trace_ids)
            except (AttributeError, KeyError, TypeError, ValueError) as e:
                raise MlflowException.invalid_parameter_value(
                    f"Invalid ATIF trajectory {tid!r}: {e}."
                ) from e


def _start_span(**kwargs: Any) -> LiveSpan | NoOpSpan:
    if (tracer := _CAPTURE_TRACER.get()) is None:
        return start_span_no_context(**kwargs)
    # Mirrors `start_span_no_context`, with a private tracer in place of the global one.
    parent = kwargs.get("parent_span")
    start_ns = kwargs["start_time_ns"]
    attributes = {SpanAttributeKey.START_TIME_NS: json.dumps(start_ns)}
    if experiment_id := kwargs.get("experiment_id"):
        attributes[SpanAttributeKey.EXPERIMENT_ID] = json.dumps(experiment_id)
    otel_span = tracer.start_span(
        kwargs["name"],
        # An empty context, so a root never joins a span active in the caller.
        context=otel_trace.set_span_in_context(parent._span) if parent else Context(),
        attributes=attributes,
        start_time=start_ns,
    )
    trace_id = (
        parent.trace_id if parent else get_otel_attribute(otel_span, SpanAttributeKey.REQUEST_ID)
    )
    manager = InMemoryTraceManager.get_instance()
    span = manager.get_span_from_id(trace_id, encode_span_id(otel_span.context.span_id))
    span.set_span_type(kwargs["span_type"])
    if (inputs := kwargs.get("inputs")) is not None:
        span.set_inputs(inputs)
    span.set_attributes(kwargs.get("attributes") or {})
    with manager.get_trace(trace_id) as trace:
        trace.info.tags.update(exclude_immutable_tags(kwargs.get("tags") or {}))
        trace.info.trace_metadata.update(kwargs.get("metadata") or {})
    return span


def _load_records(
    source: str | PathLike[str] | list[dict[str, Any]], read_files: bool = True
) -> list[dict[str, Any]]:
    if isinstance(source, list):
        records = source
    else:
        text = str(source)
        if read_files and (isinstance(source, PathLike) or not text.lstrip().startswith("{")):
            text = Path(source).read_text(encoding="utf-8")
        try:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as e:
            try:
                # An ATIF v1 trajectory is one (often pretty-printed) JSON document.
                records = [json.loads(text)]
            except json.JSONDecodeError:
                raise MlflowException.invalid_parameter_value(f"Invalid ATIF JSON: {e}") from e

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
        case [{"schema_version": str(version)}]:
            raise MlflowException.invalid_parameter_value(
                f"Unsupported ATIF schema version {version!r}; only ATIF-v2.x is supported."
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

    root = _start_span(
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
            elif text := _text(step.get("content")):
                messages.append({"role": step.get("source"), "content": text})
            end_ns = max(end_ns, step_end)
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
    metrics = step.get("metrics") or {}
    if usage := {k: int(metrics[m]) for m, k in _METRIC_TO_USAGE.items() if m in metrics}:
        if TokenUsageKey.INPUT_TOKENS in usage and TokenUsageKey.OUTPUT_TOKENS in usage:
            usage[TokenUsageKey.TOTAL_TOKENS] = (
                usage[TokenUsageKey.INPUT_TOKENS] + usage[TokenUsageKey.OUTPUT_TOKENS]
            )
        attributes[SpanAttributeKey.CHAT_USAGE] = usage
    if (cost := metrics.get("cost_usd")) is not None:
        attributes[SpanAttributeKey.LLM_COST] = {CostKey.TOTAL_COST: cost}

    actions = step.get("actions") or []
    message: dict[str, Any] = {"role": "assistant", "content": _text(step.get("content"))}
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

    llm = _start_span(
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
        output = _text(action.get("output"))
        tool = _start_span(
            name=action.get("name") or "tool",
            span_type=SpanType.TOOL,
            parent_span=root,
            inputs=action.get("arguments"),
            attributes={"atif.action_id": action["action_id"]},
            start_time_ns=action_start,
        )
        status = SpanStatusCode.ERROR if action.get("errored") or action.get("error") else None
        tool.end(outputs=output, status=status, end_time_ns=action_end)
        messages.append({"role": "tool", "tool_call_id": action["action_id"], "content": output})
        last_ns = max(last_ns, action_end)
    return last_ns


def _text(parts: list[dict[str, Any]] | None) -> str:
    return "\n".join(p["text"] for p in parts or [] if p.get("type") == "text" and "text" in p)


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
