"""
Upgrade ATIF v1.x single-document trajectories (e.g. Harbor's ``trajectory.json``) to the
ATIF v2.0 ``trajectories`` records that :func:`mlflow.tracing.atif.import_atif` consumes.

Follows the v1 -> v2 field mapping of Harbor RFC 0004
(https://github.com/harbor-framework/harbor/tree/main/rfcs). Fields MLflow traces don't hold,
such as ``extra`` and the ``com.harborframework.v1`` round-trip extension, are dropped.
"""

from typing import Any

from mlflow.exceptions import MlflowException

_V2_META = {
    "type": "meta",
    "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"},
}
_METRICS = {
    "prompt_tokens": "input_tokens",
    "completion_tokens": "output_tokens",
    "cached_tokens": "cache_read_tokens",
    "cost_usd": "cost_usd",
}
_FINAL_METRICS = {
    "total_prompt_tokens": "total_input_tokens",
    "total_completion_tokens": "total_output_tokens",
    "total_cached_tokens": "total_cache_read_tokens",
    "total_cost_usd": "total_cost_usd",
    "total_steps": "total_steps",
}


def is_v1_document(doc: Any) -> bool:
    return isinstance(doc, dict) and str(doc.get("schema_version", "")).startswith("ATIF-v1")


def upgrade_v1(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert an ATIF v1.x trajectory, with its embedded subagents, to ATIF v2.0 records."""
    tid = doc.get("trajectory_id") or doc.get("session_id")
    if not tid:
        raise MlflowException.invalid_parameter_value(
            "An ATIF v1.x trajectory needs a `trajectory_id` or `session_id`."
        )
    records = [_V2_META]
    _flatten(doc, tid, doc.get("session_id"), None, records)
    return records


def _flatten(
    doc: dict[str, Any],
    tid: str,
    session_id: str | None,
    parent: tuple[str, str | None] | None,
    records: list[dict[str, Any]],
) -> None:
    v1_agent = doc.get("agent") or {}
    agent = {k: v1_agent[k] for k in ("name", "version") if v1_agent.get(k)}
    if model_name := v1_agent.get("model_name"):
        agent["model"] = {"name": model_name}
    extra = v1_agent.get("extra") or {}
    if instructions := extra.get("system_instructions") or extra.get("instructions"):
        agent["system_instructions"] = instructions

    trajectory: dict[str, Any] = {"agent": agent}
    if notes := doc.get("notes"):
        trajectory["notes"] = notes
    if final := doc.get("final_metrics"):
        trajectory["final_metrics"] = {v: final[k] for k, v in _FINAL_METRICS.items() if k in final}
    if parent:
        trajectory["parent_trajectory_id"], parent_action_id = parent
        trajectory["parent_reason"] = "subagent"
        if parent_action_id:
            trajectory["parent_action_id"] = parent_action_id

    envelope = {"trajectory_id": tid, **({"session_id": session_id} if session_id else {})}
    records.append({"type": "trajectory", **envelope, "trajectory": trajectory})
    spawned_by: dict[str, str | None] = {}
    records.extend(
        {"type": "step", **envelope, "step": _upgrade_step(step, spawned_by)}
        for step in doc.get("steps") or []
    )

    for index, sub in enumerate(doc.get("subagent_trajectories") or []):
        v1_id = sub.get("trajectory_id")
        sub_id = v1_id or f"{tid}#sub-{index}"
        # v1 IDs are only unique among siblings, but v2.0 needs them unique per file.
        # Rescan each time so IDs from earlier siblings' subtrees count too.
        taken = {r["trajectory_id"] for r in records if r["type"] == "trajectory"}
        while sub_id in taken:
            sub_id = f"{tid}#{sub_id}"
        sub_session = sub.get("session_id") or session_id
        _flatten(sub, sub_id, sub_session, (tid, spawned_by.get(v1_id)), records)


def _upgrade_step(step: dict[str, Any], spawned_by: dict[str, str | None]) -> dict[str, Any]:
    step_id = step.get("step_id")
    results: dict[str | None, list[dict[str, Any]]] = {}
    for result in (step.get("observation") or {}).get("results") or []:
        results.setdefault(result.get("source_call_id"), []).append(result)

    actions = [
        {
            "action_id": call["tool_call_id"],
            "type": "tool",
            "name": call.get("function_name"),
            "arguments": call.get("arguments"),
            "output": _output(
                results.pop(call["tool_call_id"], []), call["tool_call_id"], spawned_by
            ),
        }
        for call in step.get("tool_calls") or []
    ]
    # Results that answer no tool call (e.g. environment feedback) become synthetic actions.
    for index, orphans in enumerate(results.values()):
        action_id = f"{step_id}-obs-{index}"
        actions.append({
            "action_id": action_id,
            "type": "internal",
            "name": "observation",
            "output": _output(orphans, action_id, spawned_by),
        })

    content: list[dict[str, Any]] = []
    if reasoning := step.get("reasoning_content"):
        content.append({"type": "reasoning", "reasoning": {"text": reasoning}})
    content += _parts(step.get("message"))
    content += [{"type": "action", "action_id": a["action_id"]} for a in actions]

    upgraded: dict[str, Any] = {
        "step_id": step_id,
        "source": step.get("source"),
        "content": content,
    }
    if timestamp := step.get("timestamp"):
        upgraded["start_time"] = upgraded["end_time"] = timestamp
    if model_name := step.get("model_name"):
        upgraded["model"] = {"name": model_name}
    if actions:
        upgraded["actions"] = actions
    if metrics := step.get("metrics"):
        upgraded["metrics"] = {v: metrics[k] for k, v in _METRICS.items() if k in metrics}
    return upgraded


def _output(
    results: list[dict[str, Any]], action_id: str, spawned_by: dict[str, str | None]
) -> list[dict[str, Any]]:
    output = []
    for result in results:
        output += _parts(result.get("content"))
        for ref in result.get("subagent_trajectory_ref") or []:
            if ref.get("trajectory_id"):
                spawned_by[ref["trajectory_id"]] = action_id
    return output


def _parts(message: str | list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not message:
        return []
    if isinstance(message, str):
        return [{"type": "text", "text": message}]
    return [_media(p) if isinstance(p.get("source"), dict) else p for p in message]


def _media(part: dict[str, Any]) -> dict[str, Any]:
    source = dict(part["source"])
    if "path" in source:
        source["uri"] = source.pop("path")
    return {**part, "source": source}
