import contextlib
import json
from typing import Any

from mlflow.tracing.constant import TokenUsageKey
from mlflow.types.chat import ChatTool, FunctionToolDefinition


def flatten_interaction_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """
    Lift the request fields to the top level of the span inputs. `Interactions.create` accepts them
    either as keyword arguments, which its signature collects under `body`, or as a `request`
    object that holds the same `body`.
    """
    inputs = dict(inputs)
    inputs |= _to_dict(inputs.pop("request", None)) or {}
    body = _to_dict(inputs.pop("body", None)) or {}
    return inputs | body


def convert_interaction_tools(tools: list[Any]) -> list[ChatTool]:
    """
    Convert the function tools of an interaction into MLflow's standard format (OpenAI compatible).
    Built-in tools (e.g. Google Search) are skipped because they have no function definition.
    Ref: https://ai.google.dev/gemini-api/docs/function-calling
    """
    return [
        ChatTool(
            type="function",
            function=FunctionToolDefinition(
                name=tool["name"],
                description=tool.get("description"),
                parameters=tool.get("parameters"),
            ),
        )
        for tool in map(_to_dict, tools)
        if tool.get("type") == "function"
    ]


def parse_interaction_usage(interaction: Any) -> dict[str, int] | None:
    interaction = _to_dict(interaction)
    usage = interaction.get("usage") if isinstance(interaction, dict) else None
    if not usage:
        return None

    usage_dict = {
        # Content fetched by built-in tools is part of the input, and thinking tokens are part of
        # the output, but the API reports them separately
        TokenUsageKey.INPUT_TOKENS: _sum_tokens(
            usage.get("total_input_tokens"), usage.get("total_tool_use_tokens")
        ),
        TokenUsageKey.OUTPUT_TOKENS: _sum_tokens(
            usage.get("total_output_tokens"), usage.get("total_thought_tokens")
        ),
        TokenUsageKey.TOTAL_TOKENS: usage.get("total_tokens"),
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: usage.get("total_cached_tokens"),
    }
    return {key: tokens for key, tokens in usage_dict.items() if tokens is not None} or None


def construct_streaming_interaction(events: list[Any]) -> dict[str, Any] | None:
    """
    Merge streamed events into a single interaction with the shape of a non-streaming response.

    The final `interaction.completed` event omits the steps, so they are assembled from the step
    events. A stream can contain several interactions, because the SDK automatically continues a
    response that reaches the per-request token limit. Each one starts with `interaction.created`,
    has its own step indices, and reports only its own usage.
    """
    if not events:
        return None

    interaction = {}
    steps = []
    steps_by_index = {}
    usages = []
    for event in events:
        match _to_dict(event):
            case {"event_type": "interaction.created", "interaction": created}:
                interaction = created
                steps_by_index = {}
            case {"event_type": "interaction.completed", "interaction": completed}:
                interaction |= completed
                if usage := completed.get("usage"):
                    usages.append(usage)
            case {"event_type": "step.start", "index": index, "step": step}:
                steps.append(step)
                steps_by_index[index] = step
            case {"event_type": "step.delta", "index": index, "delta": delta}:
                _apply_delta(steps_by_index[index], delta)
            case {"event_type": "error", "error": error}:
                interaction["error"] = error

    for step in steps:
        _parse_arguments(step)

    interaction["steps"] = steps
    if usages:
        interaction["usage"] = _merge_usages(usages)
    return interaction


def _apply_delta(step: dict[str, Any], delta: dict[str, Any]) -> None:
    match delta:
        case {"type": "text", "text": text}:
            content = step.setdefault("content", [])
            if content and content[-1]["type"] == "text":
                content[-1]["text"] += text
            else:
                content.append(delta)
        case {"type": "text_annotation_delta", "annotations": annotations} if step.get("content"):
            step["content"][-1].setdefault("annotations", []).extend(annotations)
        case {"type": "image" | "audio" | "video" | "document"}:
            step.setdefault("content", []).append(delta)
        case {"type": "thought_summary", "content": content}:
            step.setdefault("summary", []).append(content)
        case {"type": "arguments_delta", "arguments": arguments}:
            # The step starts with an empty dict, and the deltas are fragments of a JSON string
            step["arguments"] = (step.get("arguments") or "") + arguments
        case _:
            # The other deltas (e.g. thought signatures, built-in tool calls and results) carry
            # complete values for the fields of the step
            step.update({key: value for key, value in delta.items() if key != "type"})


def _parse_arguments(step: dict[str, Any]) -> None:
    if isinstance(arguments := step.get("arguments"), str):
        # Keep the raw string if the stream stopped before the JSON was complete
        with contextlib.suppress(json.JSONDecodeError):
            step["arguments"] = json.loads(arguments)


def _merge_usages(usages: list[dict[str, Any]]) -> dict[str, Any]:
    if len(usages) == 1:
        return usages[0]
    # Only the totals are used by MLflow, so the breakdowns (e.g. `input_tokens_by_modality`) are
    # dropped instead of being merged
    totals = {key for usage in usages for key in usage if key.startswith("total_")}
    return {key: _sum_tokens(*(usage.get(key) for usage in usages)) for key in sorted(totals)}


def _sum_tokens(*counts: int | None) -> int | None:
    reported = [count for count in counts if count is not None]
    return sum(reported) if reported else None


def _to_dict(value: Any) -> Any:
    return value.to_dict() if hasattr(value, "to_dict") else value
