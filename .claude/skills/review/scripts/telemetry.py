"""Native reviewer usage and MLflow traces, using standard list cost estimates."""

import hashlib
import json
import logging
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
from mlflow.entities import Link, LiveSpan
from mlflow.tracing.constant import SpanAttributeKey
from mlflow.tracing.utils import parse_trace_id_v4

CODEX_MODEL = "system.ai.gpt-6-2-sol"
CODEX_COST_BASIS = "OpenAI standard list estimate; not Databricks billed USD"
MAX_TRACE_INPUT_BYTES = 96 * 1024
_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UsageTotals:
    """Input totals include cache reads and writes; cache fields are subsets of that total."""

    call_count: int
    total_input_tokens: int
    total_output_tokens: int
    total_cached_input_tokens: int
    total_cache_write_input_tokens: int
    estimated_cost_usd: float
    calls_by_model: dict[str, int]


def combine_usage(*values: UsageTotals) -> UsageTotals:
    calls: dict[str, int] = {}
    for value in values:
        for model, count in value.calls_by_model.items():
            calls[model] = calls.get(model, 0) + count
    return UsageTotals(
        sum(v.call_count for v in values),
        sum(v.total_input_tokens for v in values),
        sum(v.total_output_tokens for v in values),
        sum(v.total_cached_input_tokens for v in values),
        sum(v.total_cache_write_input_tokens for v in values),
        sum(v.estimated_cost_usd for v in values),
        calls,
    )


def claude_usage(
    result: dict[str, Any], calls: int, calls_by_model: dict[str, int] | None = None
) -> tuple[UsageTotals, bool]:
    models = result.get("modelUsage", {})
    cost = result.get("total_cost_usd")
    complete = isinstance(cost, (int, float))
    return UsageTotals(
        calls,
        sum(
            v.get("inputTokens", 0)
            + v.get("cacheReadInputTokens", 0)
            + v.get("cacheCreationInputTokens", 0)
            for v in models.values()
        ),
        sum(v.get("outputTokens", 0) for v in models.values()),
        sum(v.get("cacheReadInputTokens", 0) for v in models.values()),
        sum(v.get("cacheCreationInputTokens", 0) for v in models.values()),
        float(cost) if complete else 0.0,
        calls_by_model or ({next(iter(models)): calls} if len(models) == 1 else {}),
    ), complete


def trace_claude(home: Path, session_id: str, parent: LiveSpan) -> None:
    transcripts = list((home / "projects").glob(f"*/{session_id}.jsonl"))
    if len(transcripts) != 1:
        raise ValueError("No unique native Claude transcript was saved")
    environment = os.environ.copy()
    environment.update(
        MLFLOW_CLAUDE_TRACING_ENABLED="true",
        MLFLOW_ENABLE_ASYNC_TRACE_LOGGING="false",
    )
    if location := parse_trace_id_v4(parent.trace_id)[0]:
        environment["MLFLOW_TRACE_LOCATION"] = location
    scripts = Path(__file__).resolve().parent
    result = subprocess.run(
        ["node", scripts / "trace_claude_review.ts", transcripts[0], parent.trace_id],
        env=environment,
        cwd=scripts.parent,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.stderr:
        _logger.warning("MLflow Claude tracing: %s", result.stderr.strip())
    linked = json.loads(result.stdout)
    # Linking preserves the official trace without duplicating its model costs on the parent.
    parent.add_link(Link(trace_id=linked["trace_id"], span_id=linked["span_id"]))
    parent.set_attribute("review.claude_trace_id", linked["trace_id"])


def _bounded_model_inputs(inputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    serialized = json.dumps(inputs).encode("utf-8")
    if len(serialized) <= MAX_TRACE_INPUT_BYTES:
        return inputs, {}

    metadata = {
        "original_bytes": len(serialized),
        "sha256": hashlib.sha256(serialized).hexdigest(),
    }
    bounded = {"_review_trace_truncation": metadata, "preview": ""}
    # Account for JSON escaping and UTF-8 in the exported representation, not just the preview.
    low, high = 0, MAX_TRACE_INPUT_BYTES
    while low <= high:
        size = (low + high) // 2
        candidate = {
            "_review_trace_truncation": metadata,
            "preview": serialized[:size].decode("utf-8", errors="ignore"),
        }
        if len(json.dumps(candidate).encode("utf-8")) <= MAX_TRACE_INPUT_BYTES:
            bounded = candidate
            low = size + 1
        else:
            high = size - 1
    return bounded, {
        "review.trace_input_truncated": True,
        "review.trace_input_original_bytes": metadata["original_bytes"],
        "review.trace_input_retained_bytes": len(json.dumps(bounded).encode("utf-8")),
        "review.trace_input_sha256": metadata["sha256"],
    }


def _timestamp(event: dict[str, Any]) -> int:
    return int(datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).timestamp() * 1e9)


def _message(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": payload["role"],
        "content": "\n".join(part["text"] for part in payload["content"] if "text" in part),
    }


def _codex_cost(usage: dict[str, Any]) -> dict[str, float]:
    total = usage["input_tokens"]
    cached = usage.get("cached_input_tokens", 0)
    writes = usage.get("cache_write_input_tokens", 0)
    output = usage["output_tokens"]
    if total < cached + writes or min(total, cached, writes, output) < 0:
        raise ValueError("Invalid native Codex token counts")
    long_context = total > 272_000
    input_cost = ((total - cached - writes) * 2 + cached * 0.1 + writes * 2.5) / 1e6
    output_cost = output * 10 / 1e6
    if long_context:
        input_cost *= 2
        output_cost *= 1.5
    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


def codex_usage_and_trace(home: Path, events: list[dict], parent: LiveSpan | None) -> UsageTotals:
    thread = next(e["thread_id"] for e in events if e.get("type") == "thread.started")
    transcripts = list((home / "sessions").rglob(f"*{thread}*.jsonl"))
    if len(transcripts) != 1:
        raise ValueError("No unique native Codex rollout was saved")
    rollout = [json.loads(line) for line in transcripts[0].read_text().splitlines() if line.strip()]
    calls, tools = {}, {}
    inputs, outputs = [], []
    start = _timestamp(rollout[0])
    previous = None
    for event in rollout:
        payload, timestamp = event.get("payload", {}), _timestamp(event)
        if event["type"] == "response_item":
            kind = payload.get("type")
            if kind == "message" and payload.get("role") in {"assistant", "user"}:
                (outputs if payload["role"] == "assistant" else inputs).append(_message(payload))
            elif kind == "function_call":
                ident = payload["call_id"]
                arguments = json.loads(payload["arguments"])
                tools[ident] = {
                    "name": payload["name"],
                    "inputs": arguments,
                    "start": timestamp,
                }
                outputs.append({
                    "tool_call_id": ident,
                    "name": payload["name"],
                    "arguments": arguments,
                })
            elif kind == "function_call_output":
                tool = tools[payload["call_id"]]
                tool.update(outputs=payload["output"], end=timestamp)
                inputs.append({
                    "role": "tool",
                    "tool_call_id": payload["call_id"],
                    "content": payload["output"],
                })
                start = max(start, timestamp)
        elif event["type"] == "token_usage_record":
            ident = payload["response_id"]
            if ident in calls:
                raise ValueError("Duplicate native Codex response usage")
            calls[ident] = {
                "inputs": {
                    "previous_response_id": previous,
                    "conversation_delta": inputs,
                },
                "outputs": outputs,
                "start": start,
                "end": timestamp,
                "usage": payload["usage"],
            }
            inputs, outputs, start, previous = [], [], timestamp, ident
    if not calls or outputs:
        raise ValueError("Native Codex response boundaries are incomplete")
    usage = UsageTotals(
        len(calls),
        sum(c["usage"]["input_tokens"] for c in calls.values()),
        sum(c["usage"]["output_tokens"] for c in calls.values()),
        sum(c["usage"].get("cached_input_tokens", 0) for c in calls.values()),
        sum(c["usage"].get("cache_write_input_tokens", 0) for c in calls.values()),
        sum(_codex_cost(c["usage"])["total_cost"] for c in calls.values()),
        {CODEX_MODEL: len(calls)},
    )
    if parent is not None:
        parent.set_attribute("review.codex_cost_basis", CODEX_COST_BASIS)
        for ident, call in calls.items():
            native = call["usage"]
            tokens = {
                "input_tokens": native["input_tokens"],
                "output_tokens": native["output_tokens"],
                "total_tokens": native.get(
                    "total_tokens", native["input_tokens"] + native["output_tokens"]
                ),
                "cache_read_input_tokens": native.get("cached_input_tokens", 0),
                "cache_creation_input_tokens": native.get("cache_write_input_tokens", 0),
            }
            model_inputs, bounded_attributes = _bounded_model_inputs({
                "previous_response_id": call["inputs"]["previous_response_id"],
                "messages": call["inputs"]["conversation_delta"],
            })
            span = mlflow.start_span_no_context(
                "codex.model_response",
                span_type="LLM",
                parent_span=parent,
                inputs=model_inputs,
                start_time_ns=call["start"],
                attributes={
                    SpanAttributeKey.MODEL: CODEX_MODEL,
                    SpanAttributeKey.MODEL_PROVIDER: "databricks",
                    SpanAttributeKey.CHAT_USAGE: tokens,
                    SpanAttributeKey.LLM_COST: _codex_cost(native),
                    "codex.response_id": ident,
                    "review.cost_basis": CODEX_COST_BASIS,
                    **bounded_attributes,
                },
            )
            span.end(outputs=call["outputs"], end_time_ns=call["end"])
        for ident, tool in tools.items():
            if "end" not in tool:
                raise ValueError("A native Codex tool result is missing")
            span = mlflow.start_span_no_context(
                tool["name"],
                span_type="TOOL",
                parent_span=parent,
                inputs=tool["inputs"],
                start_time_ns=tool["start"],
                attributes={"codex.call_id": ident},
            )
            span.end(outputs=tool["outputs"], end_time_ns=tool["end"])
    return usage
