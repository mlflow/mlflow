"""Import ATIF v2.0 `trajectories` documents (https://atif.harborframework.com) as traces."""

import functools
import json
import time
from collections.abc import Callable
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
PARENT_REASON_METADATA = "mlflow.atif.parentReason"
PARENT_TRACE_ID_METADATA = "mlflow.atif.parentTraceId"
_FAILED_STATUSES = {"failed", "cancelled"}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_METRIC_TO_USAGE = {
    "input_tokens": TokenUsageKey.INPUT_TOKENS,
    "output_tokens": TokenUsageKey.OUTPUT_TOKENS,
    "cache_read_tokens": TokenUsageKey.CACHE_READ_INPUT_TOKENS,
    "cache_write_tokens": TokenUsageKey.CACHE_CREATION_INPUT_TOKENS,
}


def import_atif(
    source: str | PathLike[str] | list[dict[str, Any]],
    experiment_id: str | None = None,
    tags: dict[str, str] | None = None,
    run_id: str | None = None,
) -> list[str]:
    """
    Log each trajectory of an ATIF v2.0 `trajectories` document as an MLflow trace.

    Subagent trajectories (``parent_reason: "subagent"``) whose parent is in the same document
    are nested in the parent's trace, under the tool span that spawned them. Other child
    trajectories, such as retries and forks, are logged as separate traces that record their
    parent's trace ID in the ``mlflow.atif.parentTraceId`` metadata.

    Args:
        source: Path to an ``.atif.jsonl`` file, the NDJSON text itself, or the parsed records.
        experiment_id: Experiment to log the traces to. Defaults to the active experiment.
        tags: Tags to set on every imported trace.
        run_id: Run to link the imported traces to. Defaults the experiment to the run's.

    Returns:
        The IDs of the created traces, in the order their trajectories appear in the document.
        Nested subagent trajectories don't get a trace of their own.
    """
    records = _load_records(source)
    if run_id and not experiment_id:
        experiment_id = _get_store().get_run(run_id).info.experiment_id
    if experiment_id:
        # The async exporter only warns about a missing experiment, so the traces would be lost.
        _get_store().get_experiment(experiment_id)
    doc = _Document(records, experiment_id, tags, run_id)
    trace_ids = []
    # The trajectories already happened, so log them all rather than sampling them.
    with _set_sampling_ratio_override(1.0):
        try:
            for tid, record in doc.trajectories.items():
                if doc.is_nested(record["trajectory"]):
                    continue
                try:
                    trace_ids.append(doc.log_trace(tid))
                except (AttributeError, KeyError, TypeError, ValueError) as e:
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid ATIF trajectory {tid!r}: {e}. Traces logged so far, with any "
                        f"partial trace of this trajectory marked ERROR: {doc.logged}"
                    ) from e
        finally:
            flush_trace_async_logging()
    return trace_ids


class _Document:
    def __init__(
        self,
        records: list[dict[str, Any]],
        experiment_id: str | None,
        tags: dict[str, str] | None,
        run_id: str | None,
    ):
        self.experiment_id = experiment_id
        self.tags = tags
        self.run_id = run_id
        self.trajectories: dict[str, dict[str, Any]] = {}
        self.steps: dict[str, list[dict[str, Any]]] = {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.trace_ids: dict[str, str] = {}
        # Every trace started so far, including a partial one, for error messages.
        self.logged: list[str] = []
        self._logging: set[str] = set()
        for record in records[1:]:
            match record:
                case {"type": "trajectory", "trajectory_id": str(tid), "trajectory": dict()}:
                    self.trajectories[tid] = record
                case {"type": "step", "trajectory_id": str(tid), "step": dict(step)}:
                    self.steps.setdefault(tid, []).append(step)
                case {"type": "session", "session_id": str(sid), "session": dict(session)}:
                    self.sessions[sid] = session
                # Extension and unknown rows carry nothing a trace holds yet.
        action_ids = {
            (tid, action.get("action_id"))
            for tid, steps in self.steps.items()
            for step in steps
            # Only agent steps get tool spans that subagents can nest under.
            if step.get("source") == "agent"
            for action in step.get("actions") or []
        }
        # Subagents to nest, keyed by (parent trajectory ID, spawning action ID). The action ID
        # is None when the parent has no such action; those nest under the parent's root span.
        self.subagents: dict[tuple[str, str | None], list[str]] = {}
        for tid, record in self.trajectories.items():
            trajectory = record["trajectory"]
            if self.is_nested(trajectory):
                key = (trajectory["parent_trajectory_id"], trajectory.get("parent_action_id"))
                if key not in action_ids:
                    key = (key[0], None)
                self.subagents.setdefault(key, []).append(tid)
                # A subagent cycle has no top-level trajectory, so it would be dropped silently.
                ancestors = {tid}
                while self.is_nested(trajectory):
                    parent_tid = trajectory["parent_trajectory_id"]
                    if parent_tid in ancestors:
                        raise MlflowException.invalid_parameter_value(
                            f"ATIF trajectory {parent_tid!r} is its own ancestor."
                        )
                    ancestors.add(parent_tid)
                    trajectory = self.trajectories[parent_tid]["trajectory"]

    def is_nested(self, trajectory: dict[str, Any]) -> bool:
        return (
            trajectory.get("parent_reason") == "subagent"
            and trajectory.get("parent_trajectory_id") in self.trajectories
        )

    def principal(self, record: dict[str, Any]) -> str | None:
        # Per the spec, a missing principal falls back to the parent trajectory, then the session.
        seen = set()
        while record and record["trajectory_id"] not in seen:
            seen.add(record["trajectory_id"])
            trajectory = record["trajectory"]
            if user := (trajectory.get("principal") or {}).get("identifier"):
                return user
            parent = self.trajectories.get(trajectory.get("parent_trajectory_id"))
            if parent is None:
                session = self.sessions.get(record.get("session_id")) or {}
                return (session.get("principal") or {}).get("identifier")
            record = parent
        return None

    def log_trace(self, tid: str) -> str:
        if trace_id := self.trace_ids.get(tid):
            return trace_id
        record = self.trajectories[tid]
        if self.is_nested(record["trajectory"]):
            # A nested subagent lives in the trace of its parent.
            return self.log_trace(record["trajectory"]["parent_trajectory_id"])
        if tid in self._logging:
            raise MlflowException.invalid_parameter_value(
                f"ATIF trajectory {tid!r} is its own ancestor."
            )
        self._logging.add(tid)
        parent_tid = record["trajectory"].get("parent_trajectory_id")
        # Log the parent first so this trace can point at the parent's trace ID.
        parent_trace_id = self.log_trace(parent_tid) if parent_tid in self.trajectories else None
        root, _ = _log_trajectory(self, record, None, parent_trace_id)
        self.trace_ids[tid] = root.trace_id
        return root.trace_id

    def log_subagents(self, parent: LiveSpan, parent_tid: str, action_id: str | None) -> int:
        # Logs the subagents spawned by `action_id` under `parent` and returns their latest end.
        end_ns = 0
        for tid in self.subagents.get((parent_tid, action_id), []):
            if tid in self._logging:
                raise MlflowException.invalid_parameter_value(
                    f"ATIF trajectory {tid!r} is its own ancestor."
                )
            self._logging.add(tid)
            _, child_end = _log_trajectory(self, self.trajectories[tid], parent, None)
            end_ns = max(end_ns, child_end)
        return end_ns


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
    doc: _Document,
    record: dict[str, Any],
    parent_span: LiveSpan | None,
    parent_trace_id: str | None,
) -> tuple[LiveSpan, int]:
    tid = record["trajectory_id"]
    trajectory = record["trajectory"]
    agent = trajectory.get("agent") or {}
    # Readers must accept protojson decimal-string integers.
    steps = sorted(doc.steps.get(tid, []), key=lambda s: int(s.get("step_id") or 0))
    start_ns = (
        _first_time(trajectory.get("start_time"), *(s.get("start_time") for s in steps))
        or (parent_span and parent_span.start_time_ns)
        or time.time_ns()
    )

    attributes = {f"atif.agent.{k}": agent[k] for k in ("name", "version") if agent.get(k)}
    if parent_span:
        attributes["atif.trajectory_id"] = tid
        attributes["atif.parent_reason"] = trajectory["parent_reason"]
        trace_kwargs = {"parent_span": parent_span}
    else:
        metadata = {TRAJECTORY_ID_METADATA: tid}
        if session_id := record.get("session_id"):
            metadata[TraceMetadataKey.TRACE_SESSION] = session_id
        if user := doc.principal(record):
            metadata[TraceMetadataKey.TRACE_USER] = user
        if parent_id := trajectory.get("parent_trajectory_id"):
            metadata[PARENT_TRAJECTORY_ID_METADATA] = parent_id
        if reason := trajectory.get("parent_reason"):
            metadata[PARENT_REASON_METADATA] = reason
        if parent_trace_id:
            metadata[PARENT_TRACE_ID_METADATA] = parent_trace_id
        if doc.run_id:
            metadata[TraceMetadataKey.SOURCE_RUN] = doc.run_id
        trace_kwargs = {"tags": doc.tags, "metadata": metadata, "experiment_id": doc.experiment_id}

    root = start_span_no_context(
        name=trajectory.get("title") or agent.get("name") or "atif-trajectory",
        span_type=SpanType.AGENT,
        inputs=_first_text(steps, "user"),
        attributes=attributes,
        start_time_ns=start_ns,
        **trace_kwargs,
    )
    if isinstance(root, NoOpSpan):
        raise MlflowException(
            "Tracing is disabled; enable it with `mlflow.tracing.enable()` to import ATIF."
        )
    if parent_span is None:
        doc.logged.append(root.trace_id)
    log_subagents = functools.partial(doc.log_subagents, parent_tid=tid)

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
                    _log_agent_step(
                        root,
                        step,
                        messages,
                        agent.get("model"),
                        step_start,
                        step_end,
                        log_subagents,
                    ),
                )
            elif text := _text(step.get("content")):
                messages.append({"role": step.get("source"), "content": text})
            end_ns = max(end_ns, step_end)
        # Subagents whose spawning action is unknown hang off the trajectory's root span.
        end_ns = max(end_ns, log_subagents(root, action_id=None))
        end_ns = max(end_ns, _parse_time(trajectory.get("end_time")) or end_ns)
    except Exception:
        root.end(status=SpanStatusCode.ERROR, end_time_ns=end_ns)
        raise

    status = SpanStatusCode.ERROR if trajectory.get("status") in _FAILED_STATUSES else None
    root.end(outputs=_first_text(steps[::-1], "agent"), status=status, end_time_ns=end_ns)
    return root, end_ns


def _log_agent_step(
    root: LiveSpan,
    step: dict[str, Any],
    messages: list[dict[str, Any]],
    default_model: dict[str, Any] | None,
    start_ns: int,
    end_ns: int,
    log_subagents: Callable[..., int],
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
        output = _text(action.get("output"))
        tool = start_span_no_context(
            name=action.get("name") or "tool",
            span_type=SpanType.TOOL,
            parent_span=root,
            inputs=action.get("arguments"),
            attributes={"atif.action_id": action["action_id"]},
            start_time_ns=action_start,
        )
        try:
            action_end = max(action_end, log_subagents(tool, action_id=action["action_id"]))
        except Exception:
            tool.end(status=SpanStatusCode.ERROR, end_time_ns=action_end)
            raise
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
