"""
What MLflow does with each item in the GenAI semconv manifest (spec_manifest.json) on OTLP ingest.

Levels:
- "mapped": MLflow uses the item for a tracing feature, and `check` proves it.
- "gap": MLflow should use the item but doesn't yet. `check` describes the target behavior and runs
  as a strict xfail, so closing the gap fails the suite until the entry is flipped to "mapped".
- "raw": no MLflow feature consumes the item yet. The suite only checks that it is stored verbatim.

Every manifest item must resolve to an expectation, either explicitly or through a raw namespace
prefix, so a spec bump that adds an item outside known namespaces fails until it is classified.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from mlflow.entities.span import SpanType
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey

Level = Literal["mapped", "gap", "raw"]
Check = Callable[[dict[str, Any], Any], None]


@dataclass(frozen=True)
class Expectation:
    level: Level
    check: Check | None = None
    # Extra span attributes the item needs to be meaningful (e.g. prompt.version needs a name).
    context: dict[str, Any] = field(default_factory=dict)
    # Set when the item is consumed at the trace level (sessions), not on the span itself.
    trace_level: bool = False
    note: str = ""


def _load(attributes: dict[str, Any], key: str) -> Any:
    value = attributes.get(key)
    return json.loads(value) if isinstance(value, str) else value


def _equals(mlflow_key: str) -> Check:
    def check(attributes: dict[str, Any], sample: Any) -> None:
        assert _load(attributes, mlflow_key) == sample

    return check


def _usage(usage_key: str) -> Check:
    def check(attributes: dict[str, Any], sample: Any) -> None:
        assert _load(attributes, SpanAttributeKey.CHAT_USAGE)[usage_key] == sample

    return check


def _in_usage(attributes: dict[str, Any], sample: Any) -> None:
    # The MLflow usage key for these isn't chosen yet, so accept any key holding the value.
    assert sample in _load(attributes, SpanAttributeKey.CHAT_USAGE).values()


def _contains(mlflow_key: str, needle: str) -> Check:
    def check(attributes: dict[str, Any], sample: Any) -> None:
        assert needle in json.dumps(_load(attributes, mlflow_key))

    return check


def _span_type(expected: str) -> Check:
    def check(attributes: dict[str, Any], sample: Any) -> None:
        assert _load(attributes, SpanAttributeKey.SPAN_TYPE) == expected

    return check


# Usage breakdowns only count alongside the totals real emitters always send.
_USAGE_CONTEXT = {"gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5}
_REF = "Content reference; MLflow doesn't resolve external content."
_TRACKED = "Not consumed by MLflow ingest yet."

ATTRIBUTES: dict[str, Expectation] = {
    "gen_ai.operation.name": Expectation("mapped", note="Span type; see OPERATION_NAMES."),
    "gen_ai.request.model": Expectation("mapped", _equals(SpanAttributeKey.MODEL)),
    "gen_ai.response.model": Expectation("mapped", _equals(SpanAttributeKey.MODEL)),
    "gen_ai.provider.name": Expectation("mapped", _equals(SpanAttributeKey.MODEL_PROVIDER)),
    "gen_ai.usage.input_tokens": Expectation("mapped", _usage(TokenUsageKey.INPUT_TOKENS)),
    "gen_ai.usage.output_tokens": Expectation("mapped", _usage(TokenUsageKey.OUTPUT_TOKENS)),
    "gen_ai.usage.cache_read.input_tokens": Expectation(
        "mapped", _usage(TokenUsageKey.CACHE_READ_INPUT_TOKENS), context=_USAGE_CONTEXT
    ),
    "gen_ai.usage.cache_write.input_tokens": Expectation(
        "mapped", _usage(TokenUsageKey.CACHE_CREATION_INPUT_TOKENS), context=_USAGE_CONTEXT
    ),
    "gen_ai.input.messages": Expectation("mapped", _contains(SpanAttributeKey.INPUTS, "Hello")),
    "gen_ai.output.messages": Expectation("mapped", _contains(SpanAttributeKey.OUTPUTS, "Hi!")),
    "gen_ai.tool.call.arguments": Expectation("mapped", _equals(SpanAttributeKey.INPUTS)),
    "gen_ai.tool.call.result": Expectation("mapped", _equals(SpanAttributeKey.OUTPUTS)),
    "gen_ai.tool.definitions": Expectation(
        "mapped",
        _contains(SpanAttributeKey.CHAT_TOOLS, "get_weather"),
        note="Stored, but the chat view drops the flat semconv tool shape.",
    ),
    "gen_ai.conversation.id": Expectation("mapped", trace_level=True, note="Trace session."),
    "gen_ai.system_instructions": Expectation(
        "gap", _contains(SpanAttributeKey.INPUTS, "helpful assistant"), note=_TRACKED
    ),
    "gen_ai.usage.reasoning.output_tokens": Expectation(
        "gap", _in_usage, context=_USAGE_CONTEXT, note=_TRACKED
    ),
    "gen_ai.retrieval.query.text": Expectation(
        "gap", _contains(SpanAttributeKey.INPUTS, "gen_ai.retrieval.query.text"), note=_TRACKED
    ),
    "gen_ai.retrieval.documents": Expectation(
        "gap", _contains(SpanAttributeKey.OUTPUTS, "doc-1"), note=_TRACKED
    ),
    "gen_ai.memory.query.text": Expectation(
        "gap", _contains(SpanAttributeKey.INPUTS, "gen_ai.memory.query.text"), note=_TRACKED
    ),
    "gen_ai.memory.records": Expectation(
        "gap", _contains(SpanAttributeKey.OUTPUTS, "mem-1"), note=_TRACKED
    ),
    "gen_ai.prompt.name": Expectation(
        "gap", _contains(SpanAttributeKey.LINKED_PROMPTS, "gen_ai.prompt.name"), note=_TRACKED
    ),
    "gen_ai.prompt.version": Expectation(
        "gap",
        _contains(SpanAttributeKey.LINKED_PROMPTS, "gen_ai.prompt.version"),
        context={"gen_ai.prompt.name": "greeting"},
        note=_TRACKED,
    ),
    **{
        f"gen_ai.usage.{modality}.{kind}": Expectation(
            "gap", _in_usage, context=_USAGE_CONTEXT, note=_TRACKED
        )
        for modality in ("text", "image", "audio")
        for kind in ("input_tokens", "output_tokens", "cache_read.input_tokens")
    },
    **{
        key: Expectation("raw", note=_REF)
        for key in (
            "gen_ai.input.messages_ref",
            "gen_ai.output.messages_ref",
            "gen_ai.system_instructions_ref",
            "gen_ai.tool.definitions_ref",
            "gen_ai.tool.call.arguments_ref",
            "gen_ai.tool.call.result_ref",
            "gen_ai.retrieval.documents_ref",
            "gen_ai.retrieval.query.text_ref",
            "gen_ai.memory.records_ref",
            "gen_ai.memory.query.text_ref",
            "gen_ai.prompt.variables_ref",
        )
    },
}

# Everything else in the manifest is kept as a raw span attribute only.
RAW_ATTRIBUTE_PREFIXES = (
    "gen_ai.agent.",
    "gen_ai.main_agent.",
    "gen_ai.conversation.compacted",
    "gen_ai.data_source.",
    "gen_ai.embeddings.",
    "gen_ai.evaluation.",
    "gen_ai.memory.",
    "gen_ai.output.type",
    "gen_ai.prompt.variables",
    "gen_ai.realtime_session.",
    "gen_ai.request.",
    "gen_ai.response.",
    "gen_ai.retrieval.top_k",
    "gen_ai.skill.",
    "gen_ai.token.modality",
    "gen_ai.tool.",
    "gen_ai.transfer.",
)

_MAPPED_OPERATIONS = {
    "chat": SpanType.CHAT_MODEL,
    "generate_content": SpanType.LLM,
    "text_completion": SpanType.LLM,
    "embeddings": SpanType.EMBEDDING,
    "execute_tool": SpanType.TOOL,
    "invoke_agent": SpanType.AGENT,
    "create_agent": SpanType.AGENT,
}
_GAP_OPERATIONS = {
    "retrieval": SpanType.RETRIEVER,
    "invoke_workflow": SpanType.WORKFLOW,
    "search_memory": SpanType.MEMORY,
    "create_memory": SpanType.MEMORY,
    "update_memory": SpanType.MEMORY,
    "upsert_memory": SpanType.MEMORY,
    "delete_memory": SpanType.MEMORY,
}

OPERATION_NAMES: dict[str, Expectation] = {
    **{op: Expectation("mapped", _span_type(t)) for op, t in _MAPPED_OPERATIONS.items()},
    **{op: Expectation("gap", _span_type(t), note=_TRACKED) for op, t in _GAP_OPERATIONS.items()},
    **{
        op: Expectation("raw", note="No MLflow span type chosen; stays UNKNOWN.")
        for op in (
            "create_memory_store",
            "delete_memory_store",
            "fetch_response",
            "invoke_runner",
            "plan",
            "realtime_inference",
            "user_speech",
        )
    },
}

EVENTS: dict[str, Expectation] = {
    "gen_ai.client.inference.operation.details": Expectation(
        "gap", _contains(SpanAttributeKey.INPUTS, "Hello"), note=_TRACKED
    ),
    "gen_ai.evaluation.result": Expectation(
        "raw", note="Assessment mapping is tracked separately."
    ),
    "gen_ai.client.realtime_session.started": Expectation("raw"),
    "gen_ai.client.realtime_session.ended": Expectation("raw"),
    **{
        name: Expectation("raw", note="Kept as a span event; not shown as an error.")
        for name in (
            "gen_ai.client.embeddings.exception",
            "gen_ai.client.fetch_response.exception",
            "gen_ai.client.inference.exception",
            "gen_ai.client.invoke_agent.exception",
            "gen_ai.client.operation.exception",
            "gen_ai.execute_tool.exception",
            "gen_ai.invoke_agent.exception",
        )
    },
}


def attribute_expectation(key: str) -> Expectation | None:
    if key in ATTRIBUTES:
        return ATTRIBUTES[key]
    if key.startswith(RAW_ATTRIBUTE_PREFIXES):
        return Expectation("raw")
    return None
