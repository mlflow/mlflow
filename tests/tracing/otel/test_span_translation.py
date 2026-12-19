import json
from typing import Any
from unittest import mock

import pytest

from mlflow.entities.span import Span, SpanType
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey
from mlflow.tracing.otel.translation import (
    translate_loaded_span,
    translate_span_type_from_otel,
    translate_span_when_storing,
    update_token_usage,
)
from mlflow.tracing.otel.translation.base import OtelSchemaTranslator
from mlflow.tracing.otel.translation.claude_code import ClaudeCodeTranslator
from mlflow.tracing.otel.translation.gemini_cli import GeminiCliTranslator
from mlflow.tracing.otel.translation.genai_semconv import GenAiTranslator
from mlflow.tracing.otel.translation.google_adk import GoogleADKTranslator
from mlflow.tracing.otel.translation.laminar import LaminarTranslator
from mlflow.tracing.otel.translation.langfuse import LangfuseTranslator
from mlflow.tracing.otel.translation.open_inference import OpenInferenceTranslator
from mlflow.tracing.otel.translation.traceloop import TraceloopTranslator
from mlflow.tracing.otel.translation.vercel_ai import VercelAITranslator

from tests.tracing.helper import create_otlp_ingested_span


@pytest.mark.parametrize(
    ("translator", "otel_kind", "expected_type"),
    [
        (OpenInferenceTranslator, "LLM", SpanType.LLM),
        (OpenInferenceTranslator, "CHAIN", SpanType.CHAIN),
        (OpenInferenceTranslator, "AGENT", SpanType.AGENT),
        (OpenInferenceTranslator, "TOOL", SpanType.TOOL),
        (OpenInferenceTranslator, "RETRIEVER", SpanType.RETRIEVER),
        (OpenInferenceTranslator, "EMBEDDING", SpanType.EMBEDDING),
        (OpenInferenceTranslator, "RERANKER", SpanType.RERANKER),
        (OpenInferenceTranslator, "GUARDRAIL", SpanType.GUARDRAIL),
        (OpenInferenceTranslator, "EVALUATOR", SpanType.EVALUATOR),
        (TraceloopTranslator, "workflow", SpanType.WORKFLOW),
        (TraceloopTranslator, "task", SpanType.TASK),
        (TraceloopTranslator, "agent", SpanType.AGENT),
        (TraceloopTranslator, "tool", SpanType.TOOL),
        (GenAiTranslator, "chat", SpanType.CHAT_MODEL),
        (GenAiTranslator, "create_agent", SpanType.AGENT),
        (GenAiTranslator, "create_memory", SpanType.MEMORY),
        (GenAiTranslator, "create_memory_store", SpanType.MEMORY),
        (GenAiTranslator, "delete_memory", SpanType.MEMORY),
        (GenAiTranslator, "delete_memory_store", SpanType.MEMORY),
        (GenAiTranslator, "embeddings", SpanType.EMBEDDING),
        (GenAiTranslator, "execute_tool", SpanType.TOOL),
        (GenAiTranslator, "generate_content", SpanType.LLM),
        (GenAiTranslator, "invoke_agent", SpanType.AGENT),
        (GenAiTranslator, "fetch_response", SpanType.TASK),
        (GenAiTranslator, "invoke_runner", SpanType.CHAIN),
        (GenAiTranslator, "invoke_workflow", SpanType.WORKFLOW),
        (GenAiTranslator, "plan", SpanType.TASK),
        (GenAiTranslator, "realtime_inference", SpanType.CHAT_MODEL),
        (GenAiTranslator, "retrieval", SpanType.RETRIEVER),
        (GenAiTranslator, "search_memory", SpanType.MEMORY),
        (GenAiTranslator, "text_completion", SpanType.LLM),
        (GenAiTranslator, "update_memory", SpanType.MEMORY),
        (GenAiTranslator, "upsert_memory", SpanType.MEMORY),
        (GenAiTranslator, "user_speech", SpanType.TASK),
        (LangfuseTranslator, "generation", SpanType.LLM),
        (LangfuseTranslator, "embedding", SpanType.EMBEDDING),
        (LangfuseTranslator, "tool", SpanType.TOOL),
        (LangfuseTranslator, "retriever", SpanType.RETRIEVER),
        (LangfuseTranslator, "agent", SpanType.AGENT),
        (LangfuseTranslator, "chain", SpanType.CHAIN),
        (LangfuseTranslator, "evaluator", SpanType.EVALUATOR),
        (LangfuseTranslator, "guardrail", SpanType.GUARDRAIL),
        (LangfuseTranslator, "span", SpanType.UNKNOWN),
        (LaminarTranslator, "LLM", SpanType.LLM),
        (LaminarTranslator, "TOOL", SpanType.TOOL),
        (LaminarTranslator, "DEFAULT", SpanType.CHAIN),
        (LaminarTranslator, "PIPELINE", SpanType.CHAIN),
        (LaminarTranslator, "EXECUTOR", SpanType.AGENT),
        (LaminarTranslator, "EVALUATOR", SpanType.EVALUATOR),
    ],
)
def test_translate_span_type_from_otel(
    translator: OtelSchemaTranslator, otel_kind: str, expected_type: SpanType
):
    attributes = {translator.SPAN_KIND_ATTRIBUTE_KEY: otel_kind}
    result = translate_span_type_from_otel(attributes)
    assert result == expected_type


@pytest.mark.parametrize("query", [' {"language":"python"} ', '["python"]'])
@pytest.mark.parametrize("encoded", [False, True], ids=["otlp", "mlflow"])
def test_translate_genai_retrieval_query_as_text(query, encoded):
    key = "gen_ai.retrieval.query.text"
    span = create_otlp_ingested_span({
        "gen_ai.operation.name": "retrieval",
        key: json.dumps(query) if encoded else query,
    })

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.inputs == query
    assert stored.get_attribute(key) == (query if encoded else json.loads(query))


def test_translate_genai_empty_retrieval_results():
    span = create_otlp_ingested_span({
        "gen_ai.operation.name": "retrieval",
        "gen_ai.retrieval.documents": [],
    })
    span = Span.from_dict(translate_span_when_storing(span))
    assert span.outputs == []


@pytest.mark.parametrize("has_query", [False, True])
@pytest.mark.parametrize("has_documents", [False, True])
def test_gemini_cli_retrieval_preserves_messages_without_retrieval_attributes(
    has_query, has_documents
):
    inputs = [{"role": "user", "parts": [{"text": "Find the docs"}]}]
    output = {"role": "model", "parts": [{"text": "Found them"}]}
    attributes = {
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.operation.name": "retrieval",
        "gen_ai.input.messages": inputs,
        "gen_ai.output.messages": [output],
    }
    if has_query:
        attributes["gen_ai.retrieval.query.text"] = "Find the docs"
    if has_documents:
        attributes["gen_ai.retrieval.documents"] = []
    span = create_otlp_ingested_span(attributes)

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.span_type == SpanType.RETRIEVER
    assert stored.inputs == ("Find the docs" if has_query else {"contents": inputs})
    assert stored.outputs == ([] if has_documents else {"candidates": [{"content": output}]})
    assert stored.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) == (
        None if has_query and has_documents else "gemini"
    )


@pytest.mark.parametrize(
    ("operation_name", "expected_type"),
    [
        ("llm_call", SpanType.LLM),
        ("tool_call", SpanType.TOOL),
        ("agent_call", SpanType.AGENT),
    ],
)
def test_gemini_cli_translator_maps_operation_names(operation_name, expected_type):
    attributes = {
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.operation.name": operation_name,
    }
    result = translate_span_type_from_otel(attributes)
    assert result == expected_type


@pytest.mark.parametrize(
    "attributes",
    [
        # Missing gen_ai.agent.name → should not match GeminiCliTranslator
        {"gen_ai.operation.name": "llm_call"},
        # Wrong agent name
        {"gen_ai.agent.name": "other-agent", "gen_ai.operation.name": "llm_call"},
        # Unmapped Gemini operation names
        {"gen_ai.agent.name": "gemini-cli", "gen_ai.operation.name": "user_prompt"},
        {"gen_ai.agent.name": "gemini-cli", "gen_ai.operation.name": "system_prompt"},
        {"gen_ai.agent.name": "gemini-cli", "gen_ai.operation.name": "schedule_tool_calls"},
    ],
)
def test_gemini_cli_translator_does_not_map(attributes):
    translator = GeminiCliTranslator()
    assert translator.translate_span_type(attributes) is None


@pytest.mark.parametrize(
    ("name_key", "type_attributes"),
    [
        ("gen_ai.workflow.name", {"gen_ai.operation.name": "invoke_workflow"}),
        ("gen_ai.agent.name", {"gen_ai.operation.name": "invoke_workflow"}),
        ("gen_ai.workflow.name", {SpanAttributeKey.SPAN_TYPE: SpanType.WORKFLOW}),
    ],
)
def test_workflow_named_gemini_cli_uses_genai_messages(name_key, type_attributes):
    messages = [{"role": "user", "parts": [{"type": "text", "content": "hello"}]}]
    span = create_otlp_ingested_span({
        **type_attributes,
        name_key: "gemini-cli",
        "gen_ai.input.messages": messages,
        "gen_ai.output.messages": messages,
    })

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.span_type == SpanType.WORKFLOW
    assert stored.get_attribute("gen_ai.agent.name") == "gemini-cli"
    assert stored.inputs == messages
    assert stored.outputs == messages
    assert stored.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) is None


@pytest.mark.parametrize(
    ("type_attributes", "expected_type"),
    [
        (
            {"gen_ai.operation.name": "generate_content", "gen_ai.agent.name": "gemini-cli"},
            SpanType.LLM,
        ),
        (
            {
                "gen_ai.operation.name": "invoke_workflow",
                "gen_ai.agent.name": "gemini-cli",
                "gen_ai.workflow.name": "another-workflow",
            },
            SpanType.WORKFLOW,
        ),
        (
            {"gen_ai.operation.name": "invoke_workflow", "gen_ai.workflow.name": "gemini-cli"},
            SpanType.WORKFLOW,
        ),
        (
            {SpanAttributeKey.SPAN_TYPE: SpanType.WORKFLOW, "gen_ai.workflow.name": "gemini-cli"},
            SpanType.WORKFLOW,
        ),
    ],
)
@pytest.mark.parametrize(
    ("gemini_input", "gemini_output"), [(True, True), (True, False), (False, True), (False, False)]
)
def test_gemini_cli_preserves_message_shapes_for_standard_operation(
    gemini_input, gemini_output, type_attributes, expected_type
):
    input_part = {"text": "hello"} if gemini_input else {"type": "text", "content": "hello"}
    output_part = (
        {"function_call": {"name": "lookup", "args": {}}}
        if gemini_output
        else {"type": "text", "content": "hi"}
    )
    inputs = [{"role": "user", "parts": [input_part]}]
    output = {"role": "model" if gemini_output else "assistant", "parts": [output_part]}
    span = create_otlp_ingested_span({
        **type_attributes,
        "gen_ai.input.messages": inputs,
        "gen_ai.output.messages": [output],
    })

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.span_type == expected_type
    assert stored.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) == (
        "gemini" if gemini_input or gemini_output else None
    )
    assert stored.inputs == ({"contents": inputs} if gemini_input else inputs)
    assert stored.outputs == ({"candidates": [{"content": output}]} if gemini_output else [output])


@pytest.mark.parametrize(
    ("operation", "input_key", "output_key"),
    [
        ("generate_content", "gen_ai.input.messages", "gen_ai.output.messages"),
        ("execute_tool", "gen_ai.tool.call.arguments", "gen_ai.tool.call.result"),
    ],
)
def test_gemini_cli_wraps_native_parts_with_type_metadata(operation, input_key, output_key):
    inputs = [{"role": "user", "parts": [{"type": "text", "text": "Find the docs"}]}]
    output = {"role": "model", "parts": [{"type": "text", "text": "Found them"}]}
    span = create_otlp_ingested_span({
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.operation.name": operation,
        input_key: inputs,
        output_key: [output],
    })

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.inputs == {"contents": inputs}
    assert stored.outputs == {"candidates": [{"content": output}]}
    assert stored.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) == "gemini"


def test_gemini_cli_wraps_streaming_output_with_chunks_without_parts():
    output = {"role": "model", "parts": [{"text": "Found them"}]}
    span = create_otlp_ingested_span({
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.operation.name": "generate_content",
        "gen_ai.output.messages": [{"role": "model"}, output, {"role": "model", "parts": None}],
    })

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.outputs == {"candidates": [{"content": output}]}
    assert stored.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) == "gemini"


@pytest.mark.parametrize(
    "inputs",
    [["Caption this"], [{"text": "Caption this"}], ["Caption this", {"text": "More context"}]],
)
def test_gemini_cli_preserves_flat_inputs_for_standard_operation(inputs):
    span = create_otlp_ingested_span({
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.operation.name": "generate_content",
        "gen_ai.input.messages": inputs,
    })

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.inputs == {"contents": inputs}
    assert stored.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) == "gemini"


def test_gemini_cli_detects_preformatted_messages_for_standard_operation():
    inputs = {"config": {}, "contents": [{"role": "user", "parts": [{"text": "hello"}]}]}
    span = create_otlp_ingested_span({
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.operation.name": "generate_content",
        "gen_ai.input.messages": json.dumps(inputs, indent=2),
    })

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) == "gemini"
    assert stored.inputs == inputs


@pytest.mark.parametrize("operation", [None, "custom_operation"])
def test_gemini_cli_preserves_message_format_without_mapped_operation(operation):
    messages = [{"role": "user", "parts": [{"text": "hello"}]}]
    output = {"role": "model", "parts": [{"text": "hi"}]}
    attributes = {
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.input.messages": messages,
        "gen_ai.output.messages": [output],
    }
    if operation is not None:
        attributes["gen_ai.operation.name"] = operation
    span = create_otlp_ingested_span(attributes)

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) == "gemini"
    assert stored.inputs == {"contents": messages}
    assert stored.outputs == {"candidates": [{"content": output}]}


def test_gemini_cli_translator_message_format():
    translator = GeminiCliTranslator()
    attrs = {"gen_ai.agent.name": "gemini-cli", "gen_ai.operation.name": "llm_call"}
    assert translator.get_message_format(attrs) == "gemini"
    assert (
        translator.get_message_format(attrs | {"gen_ai.agent.name": ' "gemini-cli" '}) == "gemini"
    )
    assert translator.get_message_format({"gen_ai.agent.name": "other"}) is None


def test_gemini_cli_translator_wraps_input():
    translator = GeminiCliTranslator()
    attrs = {
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.operation.name": "user_prompt",
        "gen_ai.input.messages": '[{"role": "user", "parts": [{"text": "hello"}]}]',
    }
    result = translator.get_input_value(attrs)
    assert '"contents"' in result


def test_gemini_cli_translator_rewrites_system_prompt_role():
    span = create_otlp_ingested_span({
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.operation.name": "system_prompt",
        "gen_ai.input.messages": [{"role": "user", "parts": [{"text": "You are helpful"}]}],
    })

    stored = Span.from_dict(translate_span_when_storing(span))
    assert stored.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) == "gemini"
    assert stored.inputs["contents"][0]["role"] == "system"


def test_gemini_cli_translator_wraps_output():
    translator = GeminiCliTranslator()
    attrs = {
        "gen_ai.agent.name": "gemini-cli",
        "gen_ai.operation.name": "llm_call",
        "gen_ai.output.messages": '[{"role": "model", "parts": [{"text": "hi"}]}]',
    }
    result = translator.get_output_value(attrs)
    assert '"candidates"' in result


@pytest.mark.parametrize(
    "attributes",
    [
        {"some.other.attribute": "value"},
        {OpenInferenceTranslator.SPAN_KIND_ATTRIBUTE_KEY: "UNKNOWN_TYPE"},
        {TraceloopTranslator.SPAN_KIND_ATTRIBUTE_KEY: "unknown_type"},
    ],
)
def test_translate_span_type_returns_none(attributes):
    result = translate_span_type_from_otel(attributes)
    assert result is None


@pytest.mark.parametrize(
    ("attr_key", "attr_value", "expected_type"),
    [
        (OpenInferenceTranslator.SPAN_KIND_ATTRIBUTE_KEY, json.dumps("LLM"), SpanType.LLM),
        (TraceloopTranslator.SPAN_KIND_ATTRIBUTE_KEY, json.dumps("agent"), SpanType.AGENT),
        (VercelAITranslator.SPAN_KIND_ATTRIBUTE_KEY, json.dumps("ai.generateText"), SpanType.LLM),
        (VercelAITranslator.SPAN_KIND_ATTRIBUTE_KEY, json.dumps("ai.toolCall"), SpanType.TOOL),
        (LaminarTranslator.SPAN_KIND_ATTRIBUTE_KEY, json.dumps("LLM"), SpanType.LLM),
    ],
)
def test_json_serialized_values(attr_key, attr_value, expected_type):
    attributes = {attr_key: attr_value}
    result = translate_span_type_from_otel(attributes)
    assert result == expected_type


@pytest.mark.parametrize(
    ("attr_key", "attr_value", "expected_type"),
    [
        (OpenInferenceTranslator.SPAN_KIND_ATTRIBUTE_KEY, "LLM", SpanType.LLM),
        (TraceloopTranslator.SPAN_KIND_ATTRIBUTE_KEY, "agent", SpanType.AGENT),
    ],
)
def test_translate_loaded_span_sets_span_type(attr_key, attr_value, expected_type):
    span_dict = {"attributes": {attr_key: attr_value}}
    result = translate_loaded_span(span_dict)

    assert SpanAttributeKey.SPAN_TYPE in result["attributes"]
    span_type = json.loads(result["attributes"][SpanAttributeKey.SPAN_TYPE])
    assert span_type == expected_type


@pytest.mark.parametrize(
    ("span_dict", "should_have_span_type", "expected_type"),
    [
        # Existing non-UNKNOWN span type should NOT be overridden
        (
            {
                "attributes": {
                    SpanAttributeKey.SPAN_TYPE: json.dumps(SpanType.TOOL),
                    "openinference.span.kind": "LLM",
                }
            },
            True,
            SpanType.TOOL,
        ),
        # UNKNOWN span type SHOULD be overridden by OTel attributes
        (
            {
                "attributes": {
                    SpanAttributeKey.SPAN_TYPE: json.dumps(SpanType.UNKNOWN),
                    "openinference.span.kind": "LLM",
                }
            },
            True,
            SpanType.LLM,
        ),
        # None/missing span type SHOULD be set from OTel attributes
        (
            {
                "attributes": {
                    "openinference.span.kind": "AGENT",
                }
            },
            True,
            SpanType.AGENT,
        ),
        ({"attributes": {"some.other.attribute": "value"}}, False, None),
        ({}, False, None),
    ],
)
def test_translate_loaded_span_edge_cases(span_dict, should_have_span_type, expected_type):
    result = translate_loaded_span(span_dict)
    if should_have_span_type:
        assert SpanAttributeKey.SPAN_TYPE in result["attributes"]
        span_type = json.loads(result["attributes"][SpanAttributeKey.SPAN_TYPE])
        assert span_type == expected_type
    else:
        assert SpanAttributeKey.SPAN_TYPE not in result.get("attributes", {})


@pytest.mark.parametrize(
    "translator", [OpenInferenceTranslator, GenAiTranslator, TraceloopTranslator]
)
@pytest.mark.parametrize("total_token_exists", [True, False])
def test_translate_token_usage_from_otel(translator: OtelSchemaTranslator, total_token_exists):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {
        "attributes": {
            translator.INPUT_TOKEN_KEY: 100,
            translator.OUTPUT_TOKEN_KEY: 50,
        }
    }
    if total_token_exists and translator.TOTAL_TOKEN_KEY:
        span_dict["attributes"][translator.TOTAL_TOKEN_KEY] = 150

    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    assert SpanAttributeKey.CHAT_USAGE in result["attributes"]
    usage = json.loads(result["attributes"][SpanAttributeKey.CHAT_USAGE])
    assert usage[TokenUsageKey.INPUT_TOKENS] == 100
    assert usage[TokenUsageKey.OUTPUT_TOKENS] == 50
    assert usage[TokenUsageKey.TOTAL_TOKENS] == 150


@pytest.mark.parametrize(
    ("attributes", "expected_input", "expected_output", "expected_total"),
    [
        (
            {"gen_ai.usage.input_tokens": 75, "gen_ai.usage.output_tokens": 25},
            75,
            25,
            100,
        ),
        (
            {
                SpanAttributeKey.CHAT_USAGE: json.dumps({
                    TokenUsageKey.INPUT_TOKENS: 200,
                    TokenUsageKey.OUTPUT_TOKENS: 100,
                    TokenUsageKey.TOTAL_TOKENS: 300,
                }),
                "gen_ai.usage.input_tokens": 50,
                "gen_ai.usage.output_tokens": 25,
            },
            200,
            100,
            300,
        ),
    ],
)
def test_translate_token_usage_edge_cases(
    attributes, expected_input, expected_output, expected_total
):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {"attributes": attributes}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    usage = json.loads(result["attributes"][SpanAttributeKey.CHAT_USAGE])
    assert usage[TokenUsageKey.INPUT_TOKENS] == expected_input
    assert usage[TokenUsageKey.OUTPUT_TOKENS] == expected_output
    assert usage[TokenUsageKey.TOTAL_TOKENS] == expected_total


@pytest.mark.parametrize(
    "cache_creation_key",
    ["gen_ai.usage.cache_write.input_tokens", "gen_ai.usage.cache_creation.input_tokens"],
)
def test_translate_token_usage_with_cache_fields(cache_creation_key):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {
        "attributes": {
            "gen_ai.usage.input_tokens": 100,
            "gen_ai.usage.output_tokens": 50,
            "gen_ai.usage.cache_read.input_tokens": 80,
            cache_creation_key: 20,
        }
    }
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    usage = json.loads(result["attributes"][SpanAttributeKey.CHAT_USAGE])
    assert usage[TokenUsageKey.INPUT_TOKENS] == 100
    assert usage[TokenUsageKey.OUTPUT_TOKENS] == 50
    assert usage[TokenUsageKey.TOTAL_TOKENS] == 150
    assert usage[TokenUsageKey.CACHE_READ_INPUT_TOKENS] == 80
    assert usage[TokenUsageKey.CACHE_CREATION_INPUT_TOKENS] == 20


def test_translate_token_usage_prefers_cache_write_over_cache_creation():
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span.to_dict.return_value = {
        "attributes": {
            "gen_ai.usage.input_tokens": 100,
            "gen_ai.usage.output_tokens": 50,
            "gen_ai.usage.cache_write.input_tokens": 20,
            "gen_ai.usage.cache_creation.input_tokens": 30,
        }
    }

    result = translate_span_when_storing(span)

    usage = json.loads(result["attributes"][SpanAttributeKey.CHAT_USAGE])
    assert usage[TokenUsageKey.CACHE_CREATION_INPUT_TOKENS] == 20


def test_translate_token_usage_with_partial_cache_fields():
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {
        "attributes": {
            "gen_ai.usage.input_tokens": 100,
            "gen_ai.usage.output_tokens": 50,
            "gen_ai.usage.cache_read.input_tokens": 80,
        }
    }
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    usage = json.loads(result["attributes"][SpanAttributeKey.CHAT_USAGE])
    assert usage[TokenUsageKey.INPUT_TOKENS] == 100
    assert usage[TokenUsageKey.OUTPUT_TOKENS] == 50
    assert usage[TokenUsageKey.TOTAL_TOKENS] == 150
    assert usage[TokenUsageKey.CACHE_READ_INPUT_TOKENS] == 80
    assert TokenUsageKey.CACHE_CREATION_INPUT_TOKENS not in usage


def test_translate_token_usage_with_openinference_cache_fields():
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {
        "attributes": {
            "openinference.span.kind": "LLM",
            "llm.token_count.prompt": 100,
            "llm.token_count.completion": 50,
            "llm.token_count.prompt_details.cache_read": 80,
            "llm.token_count.prompt_details.cache_write": 20,
        }
    }
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    usage = json.loads(result["attributes"][SpanAttributeKey.CHAT_USAGE])
    assert usage[TokenUsageKey.INPUT_TOKENS] == 100
    assert usage[TokenUsageKey.OUTPUT_TOKENS] == 50
    assert usage[TokenUsageKey.TOTAL_TOKENS] == 150
    assert usage[TokenUsageKey.CACHE_READ_INPUT_TOKENS] == 80
    assert usage[TokenUsageKey.CACHE_CREATION_INPUT_TOKENS] == 20


def test_translate_token_usage_with_partial_openinference_cache_fields():
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {
        "attributes": {
            "openinference.span.kind": "LLM",
            "llm.token_count.prompt": 100,
            "llm.token_count.completion": 50,
            "llm.token_count.prompt_details.cache_read": 80,
        }
    }
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    usage = json.loads(result["attributes"][SpanAttributeKey.CHAT_USAGE])
    assert usage[TokenUsageKey.INPUT_TOKENS] == 100
    assert usage[TokenUsageKey.OUTPUT_TOKENS] == 50
    assert usage[TokenUsageKey.TOTAL_TOKENS] == 150
    assert usage[TokenUsageKey.CACHE_READ_INPUT_TOKENS] == 80
    assert TokenUsageKey.CACHE_CREATION_INPUT_TOKENS not in usage


@pytest.mark.parametrize(
    ("attributes", "expected_input", "expected_output", "expected_total"),
    [
        (
            {"gen_ai.usage.input_tokens": 0, "gen_ai.usage.output_tokens": 20},
            0,
            20,
            20,
        ),
        (
            {"gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 0},
            10,
            0,
            10,
        ),
        (
            {
                "llm.token_count.prompt": 0,
                "llm.token_count.completion": 0,
                "llm.token_count.total": 0,
            },
            0,
            0,
            0,
        ),
    ],
)
def test_translate_token_usage_preserves_zero_values(
    attributes, expected_input, expected_output, expected_total
):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {"attributes": attributes}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    assert SpanAttributeKey.CHAT_USAGE in result["attributes"]
    usage = json.loads(result["attributes"][SpanAttributeKey.CHAT_USAGE])
    assert usage[TokenUsageKey.INPUT_TOKENS] == expected_input
    assert usage[TokenUsageKey.OUTPUT_TOKENS] == expected_output
    assert usage[TokenUsageKey.TOTAL_TOKENS] == expected_total


def test_translate_token_usage_omits_missing_fields():
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {"attributes": {"gen_ai.usage.input_tokens": 10}}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    usage = json.loads(result["attributes"][SpanAttributeKey.CHAT_USAGE])
    assert usage[TokenUsageKey.INPUT_TOKENS] == 10
    assert TokenUsageKey.OUTPUT_TOKENS not in usage
    # total_tokens not computed because output_tokens is missing
    assert TokenUsageKey.TOTAL_TOKENS not in usage


@pytest.mark.parametrize(
    "translator",
    [
        OpenInferenceTranslator,
        GenAiTranslator,
        GoogleADKTranslator,
        LangfuseTranslator,
        LaminarTranslator,
    ],
)
@pytest.mark.parametrize(
    "input_value",
    ["test input", {"query": "test"}, 123],
)
@pytest.mark.parametrize("parent_id", [None, "parent_123"])
def test_translate_inputs_for_spans(
    parent_id: str | None, translator: OtelSchemaTranslator, input_value: Any
):
    span = mock.Mock(spec=Span)
    span.parent_id = parent_id
    for input_key in translator.INPUT_VALUE_KEYS:
        span_dict = {"attributes": {input_key: json.dumps(input_value)}}
        span.to_dict.return_value = span_dict

        result = translate_span_when_storing(span)

        assert result["attributes"][SpanAttributeKey.INPUTS] == json.dumps(input_value)


@pytest.mark.parametrize(
    "input_key",
    [
        "traceloop.entity.input",
        "gen_ai.prompt.0.content",
        "gen_ai.prompt.1.content",
        "gen_ai.completion.0.tool_calls.0.arguments",
        "gen_ai.completion.1.tool_calls.1.arguments",
    ],
)
@pytest.mark.parametrize(
    "input_value",
    ["test input", {"query": "test"}, 123],
)
def test_translate_inputs_for_spans_traceloop(input_key: str, input_value: Any):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {"attributes": {input_key: json.dumps(input_value)}}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)
    assert result["attributes"][SpanAttributeKey.INPUTS] == json.dumps(input_value)


@pytest.mark.parametrize(
    "translator",
    [
        OpenInferenceTranslator,
        GenAiTranslator,
        GoogleADKTranslator,
        LangfuseTranslator,
        LaminarTranslator,
    ],
)
@pytest.mark.parametrize("parent_id", [None, "parent_123"])
def test_translate_outputs_for_spans(parent_id: str | None, translator: OtelSchemaTranslator):
    output_value = "test output"
    span = mock.Mock(spec=Span)
    span.parent_id = parent_id
    for output_key in translator.OUTPUT_VALUE_KEYS:
        span_dict = {"attributes": {output_key: json.dumps(output_value)}}
        span.to_dict.return_value = span_dict

        result = translate_span_when_storing(span)

        assert result["attributes"][SpanAttributeKey.OUTPUTS] == json.dumps(output_value)


@pytest.mark.parametrize(
    "output_key",
    [
        "traceloop.entity.output",
        "gen_ai.completion.0.content",
        "gen_ai.completion.1.content",
    ],
)
@pytest.mark.parametrize(
    "output_value",
    ["test input", {"query": "test"}, 123],
)
def test_translate_outputs_for_spans_traceloop(output_key: str, output_value: Any):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {"attributes": {output_key: json.dumps(output_value)}}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)
    assert result["attributes"][SpanAttributeKey.OUTPUTS] == json.dumps(output_value)


@pytest.mark.parametrize(
    (
        "parent_id",
        "attributes",
        "expected_inputs",
        "expected_outputs",
    ),
    [
        (
            "parent_123",
            {
                OpenInferenceTranslator.INPUT_VALUE_KEYS[0]: json.dumps("test input"),
                OpenInferenceTranslator.OUTPUT_VALUE_KEYS[0]: json.dumps("test output"),
            },
            "test input",
            "test output",
        ),
        (
            None,
            {
                SpanAttributeKey.INPUTS: json.dumps("existing input"),
                SpanAttributeKey.OUTPUTS: json.dumps("existing output"),
                OpenInferenceTranslator.INPUT_VALUE_KEYS[0]: json.dumps("new input"),
                OpenInferenceTranslator.OUTPUT_VALUE_KEYS[0]: json.dumps("new output"),
            },
            "existing input",
            "existing output",
        ),
    ],
)
def test_translate_inputs_outputs_edge_cases(
    parent_id,
    attributes,
    expected_inputs,
    expected_outputs,
):
    span = mock.Mock(spec=Span)
    span.parent_id = parent_id
    span_dict = {"attributes": attributes}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    assert SpanAttributeKey.INPUTS in result["attributes"]
    inputs = json.loads(result["attributes"][SpanAttributeKey.INPUTS])
    assert inputs == expected_inputs
    assert SpanAttributeKey.OUTPUTS in result["attributes"]
    outputs = json.loads(result["attributes"][SpanAttributeKey.OUTPUTS])
    assert outputs == expected_outputs


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("value", json.dumps("value")),
        # Already JSON-encoded by the client, so stored without a second layer of encoding
        (json.dumps("value"), json.dumps("value")),
        (json.dumps({"x": "y"}), json.dumps({"x": "y"})),
        ("string", json.dumps("string")),
        (True, "true"),
        (123, "123"),
        ([1, 2, 3], "[1, 2, 3]"),
        # JSON-encoded list (e.g., gen_ai.input.messages via OTLP)
        (
            json.dumps([{"role": "user", "content": "hello"}]),
            json.dumps([{"role": "user", "content": "hello"}]),
        ),
    ],
)
def test_otlp_ingested_attribute_is_not_double_encoded(value: Any, expected: str):
    span = create_otlp_ingested_span({"key": value})
    assert span.to_dict()["attributes"]["key"] == expected


@pytest.mark.parametrize(
    ("translator", "model_value"),
    [
        (GenAiTranslator, "gpt-4o-mini"),
        (OpenInferenceTranslator, "claude-3-5-sonnet-20241022"),
    ],
)
def test_translate_model_name_from_otel(translator: OtelSchemaTranslator, model_value: str):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    # Test with the first MODEL_NAME_KEY from the translator
    model_attr_key = translator.MODEL_NAME_KEYS[0]
    span_dict = {"attributes": {model_attr_key: model_value}}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    assert SpanAttributeKey.MODEL in result["attributes"]
    model = json.loads(result["attributes"][SpanAttributeKey.MODEL])
    assert model == model_value


@pytest.mark.parametrize("json_encoded", [False, True])
@pytest.mark.parametrize(
    ("attributes", "expected_model"),
    [
        ({"llm.response.model_name": "jev-1.13.0"}, "jev-1.13.0"),
        ({"llm.request.model_name": "jev-latest"}, "jev-latest"),
        ({"llm.model_name": "legacy-model"}, "legacy-model"),
        ({"embedding.model_name": "embedding-model"}, "embedding-model"),
        (
            {
                "llm.response.model_name": "jev-1.13.0",
                "llm.request.model_name": "jev-latest",
                "llm.model_name": "legacy-model",
            },
            "jev-1.13.0",
        ),
        (
            {"llm.request.model_name": "jev-latest", "llm.model_name": "jev-1.13.0"},
            "jev-1.13.0",
        ),
        (
            {"llm.response.model_name": "", "llm.request.model_name": "jev-latest"},
            "jev-latest",
        ),
        (
            {"llm.response.model_name": None, "llm.request.model_name": "jev-latest"},
            "jev-latest",
        ),
    ],
)
def test_translate_openinference_model_name(attributes, expected_model, json_encoded):
    span = mock.Mock(spec=Span)
    span.to_dict.return_value = {
        "attributes": {
            key: json.dumps(value) if json_encoded else value for key, value in attributes.items()
        }
    }

    result = translate_span_when_storing(span)

    assert json.loads(result["attributes"][SpanAttributeKey.MODEL]) == expected_model


@pytest.mark.parametrize("redacted", [False, True])
def test_translate_openinference_structured_inputs_outputs(redacted):
    inputs = {
        "state": {"ticket": "I was charged twice"},
        "model": "jev-latest",
        "questions": {"billing": {"type": "noul", "instructions": "Is this about billing?"}},
    }
    outputs = {
        "model": "jev-1.13.0",
        "answers": {"billing": {"type": "noul", "noul": 0.98}},
        "usage": {"input_tokens": 10, "output_tokens": 0},
    }
    span = mock.Mock(spec=Span)
    span.to_dict.return_value = {
        "attributes": {
            "openinference.span.kind": "LLM",
            "llm.provider": "typesafe",
            "llm.request.model_name": "jev-latest",
            "llm.response.model_name": "jev-1.13.0",
            "input.value": json.dumps("__REDACTED__" if redacted else inputs),
            "output.value": json.dumps("__REDACTED__" if redacted else outputs),
            "llm.token_count.prompt": 10,
            "llm.token_count.completion": 0,
            "llm.token_count.total": 10,
        }
    }

    attributes = translate_span_when_storing(span)["attributes"]

    assert json.loads(attributes[SpanAttributeKey.MODEL]) == "jev-1.13.0"
    assert json.loads(attributes[SpanAttributeKey.MODEL_PROVIDER]) == "typesafe"
    assert json.loads(attributes[SpanAttributeKey.SPAN_TYPE]) == SpanType.LLM
    assert json.loads(attributes[SpanAttributeKey.INPUTS]) == (
        "__REDACTED__" if redacted else inputs
    )
    assert json.loads(attributes[SpanAttributeKey.OUTPUTS]) == (
        "__REDACTED__" if redacted else outputs
    )
    assert json.loads(attributes[SpanAttributeKey.CHAT_USAGE]) == {
        TokenUsageKey.INPUT_TOKENS: 10,
        TokenUsageKey.OUTPUT_TOKENS: 0,
        TokenUsageKey.TOTAL_TOKENS: 10,
    }
    assert SpanAttributeKey.MESSAGE_FORMAT not in attributes


@pytest.mark.parametrize(
    ("translator", "provider_value"),
    [
        (GenAiTranslator, "openai"),
        (OpenInferenceTranslator, "anthropic"),
        (TraceloopTranslator, "azure"),
    ],
)
def test_translate_model_provider_from_otel(translator: OtelSchemaTranslator, provider_value: str):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {"attributes": {translator.LLM_PROVIDER_KEY: json.dumps(provider_value)}}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    assert SpanAttributeKey.MODEL_PROVIDER in result["attributes"]
    provider = json.loads(result["attributes"][SpanAttributeKey.MODEL_PROVIDER])
    assert provider == provider_value


@pytest.mark.parametrize(
    ("inputs_outputs_key", "model_value"),
    [
        (
            SpanAttributeKey.INPUTS,
            {"model": "mistral-large-latest", "temperature": 0.7, "messages": []},
        ),
        (SpanAttributeKey.OUTPUTS, {"model": "gpt-3.5-turbo", "choices": []}),
    ],
)
def test_translate_model_name_from_inputs_outputs(
    inputs_outputs_key: str, model_value: dict[str, Any]
):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {"attributes": {inputs_outputs_key: json.dumps(model_value)}}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    assert SpanAttributeKey.MODEL in result["attributes"]
    model = json.loads(result["attributes"][SpanAttributeKey.MODEL])
    assert model == model_value["model"]


@pytest.mark.parametrize(
    ("attributes", "expected_model"),
    [
        (
            {
                "gen_ai.response.model": '"gpt-4o-mini"',
                SpanAttributeKey.INPUTS: json.dumps({"model": "different-model"}),
            },
            "gpt-4o-mini",
        ),
        (
            {
                SpanAttributeKey.MODEL: json.dumps("existing-model"),
                "gen_ai.response.model": '"new-model"',
            },
            "existing-model",
        ),
        (
            {
                SpanAttributeKey.MODEL: json.dumps("existing-model"),
                "llm.response.model_name": '"jev-1.13.0"',
            },
            "existing-model",
        ),
        (
            {SpanAttributeKey.INPUTS: json.dumps({"temperature": 0.7, "messages": []})},
            None,
        ),
        ({}, None),
    ],
)
def test_translate_model_name_edge_cases(attributes: dict[str, Any], expected_model: str | None):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {"attributes": attributes}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    if expected_model:
        assert SpanAttributeKey.MODEL in result["attributes"]
        model = json.loads(result["attributes"][SpanAttributeKey.MODEL])
        assert model == expected_model
    else:
        assert SpanAttributeKey.MODEL not in result["attributes"]


@pytest.mark.parametrize(
    "translator",
    [OpenInferenceTranslator, GenAiTranslator],
)
def test_translate_cost_from_otel(translator: OtelSchemaTranslator, mock_litellm_cost):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    model_attr_key = translator.MODEL_NAME_KEYS[0]
    span_dict = {
        "attributes": {
            translator.INPUT_TOKEN_KEY: 10,
            translator.OUTPUT_TOKEN_KEY: 20,
            model_attr_key: '"gpt-4o-mini"',
        }
    }
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    assert SpanAttributeKey.LLM_COST in result["attributes"]
    cost = json.loads(result["attributes"][SpanAttributeKey.LLM_COST])
    assert cost == {
        "input_cost": 10.0,
        "output_cost": 40.0,
        "total_cost": 50.0,
    }


@pytest.mark.parametrize(
    "translator",
    [OpenInferenceTranslator, GenAiTranslator],
)
def test_translate_cost_with_model_provider(translator: OtelSchemaTranslator, mock_litellm_cost):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    model_attr_key = translator.MODEL_NAME_KEYS[0]
    span_dict = {
        "attributes": {
            translator.INPUT_TOKEN_KEY: 10,
            translator.OUTPUT_TOKEN_KEY: 20,
            model_attr_key: '"gpt-4o-mini"',
            translator.LLM_PROVIDER_KEY: '"openai"',
        }
    }
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    # Both model and provider should be stored separately
    assert SpanAttributeKey.MODEL in result["attributes"]
    assert SpanAttributeKey.MODEL_PROVIDER in result["attributes"]
    model = json.loads(result["attributes"][SpanAttributeKey.MODEL])
    provider = json.loads(result["attributes"][SpanAttributeKey.MODEL_PROVIDER])
    assert model == "gpt-4o-mini"
    assert provider == "openai"

    # Cost should still be calculated
    assert SpanAttributeKey.LLM_COST in result["attributes"]
    cost = json.loads(result["attributes"][SpanAttributeKey.LLM_COST])
    assert cost == {
        "input_cost": 10.0,
        "output_cost": 40.0,
        "total_cost": 50.0,
    }


@pytest.mark.parametrize(
    "type_attributes",
    [
        {"gen_ai.operation.name": "invoke_agent"},
        {SpanAttributeKey.SPAN_TYPE: json.dumps(SpanType.AGENT)},
    ],
)
def test_translate_skips_cost_for_agent_spans(type_attributes, mock_litellm_cost):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span.to_dict.return_value = {
        "attributes": {
            **type_attributes,
            "gen_ai.request.model": '"gpt-4o-mini"',
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 20,
        }
    }

    result = translate_span_when_storing(span)

    attributes = result["attributes"]
    assert json.loads(attributes[SpanAttributeKey.SPAN_TYPE]) == SpanType.AGENT
    assert json.loads(attributes[SpanAttributeKey.CHAT_USAGE]) == {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
    }
    assert SpanAttributeKey.LLM_COST not in attributes


def test_translate_prices_explicit_non_agent_span_with_invoke_agent_operation(mock_litellm_cost):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span.to_dict.return_value = {
        "attributes": {
            SpanAttributeKey.SPAN_TYPE: json.dumps(SpanType.CHAT_MODEL),
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.request.model": '"gpt-4o-mini"',
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 20,
        }
    }

    result = translate_span_when_storing(span)

    attributes = result["attributes"]
    assert json.loads(attributes[SpanAttributeKey.SPAN_TYPE]) == SpanType.CHAT_MODEL
    assert json.loads(attributes[SpanAttributeKey.LLM_COST]) == {
        "input_cost": 10.0,
        "output_cost": 40.0,
        "total_cost": 50.0,
    }


def test_translate_preserves_client_computed_cost():
    cost = {"input_cost": 1.0, "output_cost": 2.0, "total_cost": 3.0}
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span.to_dict.return_value = {
        "attributes": {
            SpanAttributeKey.MODEL: json.dumps("gpt-4o-mini"),
            SpanAttributeKey.CHAT_USAGE: json.dumps({"input_tokens": 10, "output_tokens": 20}),
            SpanAttributeKey.LLM_COST: json.dumps(cost),
        }
    }

    with mock.patch(
        "mlflow.tracing.otel.translation.calculate_cost_by_model_and_token_usage"
    ) as calculate_cost:
        result = translate_span_when_storing(span)

    assert json.loads(result["attributes"][SpanAttributeKey.LLM_COST]) == cost
    calculate_cost.assert_not_called()


@pytest.mark.parametrize(
    ("attributes", "should_have_cost"),
    [
        (
            {
                "gen_ai.usage.input_tokens": 5,
                "gen_ai.usage.output_tokens": 10,
                "gen_ai.response.model": '"claude-3-5-sonnet-20241022"',
            },
            True,
        ),
        (
            {
                "gen_ai.usage.input_tokens": 5,
                "gen_ai.usage.output_tokens": 10,
            },
            False,
        ),
        (
            {
                "gen_ai.response.model": '"gpt-4o-mini"',
            },
            False,
        ),
        ({}, False),
    ],
)
def test_translate_cost_edge_cases(
    attributes: dict[str, Any], should_have_cost: bool, mock_litellm_cost
):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {"attributes": attributes}
    span.to_dict.return_value = span_dict

    result = translate_span_when_storing(span)

    if should_have_cost:
        assert SpanAttributeKey.LLM_COST in result["attributes"]
        cost = json.loads(result["attributes"][SpanAttributeKey.LLM_COST])
        input_cost = attributes.get("gen_ai.usage.input_tokens", 0) * 1.0
        output_cost = attributes.get("gen_ai.usage.output_tokens", 0) * 2.0
        assert cost == {
            "input_cost": input_cost,
            "output_cost": output_cost,
            "total_cost": input_cost + output_cost,
        }
    else:
        assert SpanAttributeKey.LLM_COST not in result["attributes"]


def test_translate_cost_forwards_openinference_cache_tokens(mock_litellm_cost):
    span = mock.Mock(spec=Span)
    span.parent_id = "parent_123"
    span_dict = {
        "attributes": {
            "openinference.span.kind": "LLM",
            "llm.model_name": '"gpt-4o-mini"',
            "llm.token_count.prompt": 100,
            "llm.token_count.completion": 50,
            "llm.token_count.prompt_details.cache_read": 80,
            "llm.token_count.prompt_details.cache_write": 20,
        }
    }
    span.to_dict.return_value = span_dict

    translate_span_when_storing(span)

    assert mock_litellm_cost.call_args.kwargs["cache_read_input_tokens"] == 80
    assert mock_litellm_cost.call_args.kwargs["cache_creation_input_tokens"] == 20


def test_update_token_usage_with_cached_tokens():
    current = {
        TokenUsageKey.INPUT_TOKENS: 100,
        TokenUsageKey.OUTPUT_TOKENS: 50,
        TokenUsageKey.TOTAL_TOKENS: 150,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 80,
    }
    new = {
        TokenUsageKey.INPUT_TOKENS: 200,
        TokenUsageKey.OUTPUT_TOKENS: 100,
        TokenUsageKey.TOTAL_TOKENS: 300,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 120,
        TokenUsageKey.CACHE_CREATION_INPUT_TOKENS: 50,
    }
    result = update_token_usage(current, new)
    assert result == {
        TokenUsageKey.INPUT_TOKENS: 300,
        TokenUsageKey.OUTPUT_TOKENS: 150,
        TokenUsageKey.TOTAL_TOKENS: 450,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 200,
        TokenUsageKey.CACHE_CREATION_INPUT_TOKENS: 50,
    }


def test_update_token_usage_without_cached_tokens():
    current = {
        TokenUsageKey.INPUT_TOKENS: 100,
        TokenUsageKey.OUTPUT_TOKENS: 50,
        TokenUsageKey.TOTAL_TOKENS: 150,
    }
    new = {
        TokenUsageKey.INPUT_TOKENS: 200,
        TokenUsageKey.OUTPUT_TOKENS: 100,
        TokenUsageKey.TOTAL_TOKENS: 300,
    }
    result = update_token_usage(current, new)
    assert result == {
        TokenUsageKey.INPUT_TOKENS: 300,
        TokenUsageKey.OUTPUT_TOKENS: 150,
        TokenUsageKey.TOTAL_TOKENS: 450,
    }
    # Cached keys should not appear
    assert TokenUsageKey.CACHE_READ_INPUT_TOKENS not in result
    assert TokenUsageKey.CACHE_CREATION_INPUT_TOKENS not in result


def _translate_claude_code_span(attributes, events=None):
    span = create_otlp_ingested_span(attributes, events)
    return translate_span_when_storing(span)["attributes"]


@pytest.mark.parametrize(
    ("span_type", "expected_type"),
    [
        ("claude_code.interaction", SpanType.AGENT),
        ("claude_code.llm_request", SpanType.LLM),
        ("claude_code.tool", SpanType.TOOL),
        # Real Claude Code telemetry emits bare values; the prefix appears only on span names
        ("interaction", SpanType.AGENT),
        ("llm_request", SpanType.LLM),
        ("tool", SpanType.TOOL),
    ],
)
def test_claude_code_translator_maps_span_types(span_type, expected_type):
    assert translate_span_type_from_otel({"span.type": json.dumps(span_type)}) == expected_type


@pytest.mark.parametrize(
    "attributes",
    [
        {"span.type": "some_other.tool"},
        {"span.type": "hook"},
        {"span.type": "tool.blocked_on_user"},
        {"span.type": "claude_code.tool.blocked_on_user"},
        {"span.type": "tool.execution"},
        {"span.type": "claude_code.tool.execution"},
    ],
)
def test_claude_code_translator_does_not_map(attributes):
    assert ClaudeCodeTranslator().translate_span_type(attributes) is None


def test_claude_code_translator_token_usage_includes_cache_tokens():
    attributes = _translate_claude_code_span({
        "span.type": "claude_code.llm_request",
        "gen_ai.request.model": "claude-sonnet-4-5",
        "input_tokens": 12,
        "output_tokens": 64,
        "cache_read_tokens": 1000,
        "cache_creation_tokens": 400,
    })

    usage = json.loads(attributes[SpanAttributeKey.CHAT_USAGE])
    assert usage == {
        TokenUsageKey.INPUT_TOKENS: 1412,
        TokenUsageKey.OUTPUT_TOKENS: 64,
        TokenUsageKey.TOTAL_TOKENS: 1476,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 1000,
        TokenUsageKey.CACHE_CREATION_INPUT_TOKENS: 400,
    }


def test_claude_code_translator_ignores_bare_token_keys_on_other_spans():
    attributes = _translate_claude_code_span({"input_tokens": 12, "output_tokens": 64})
    assert SpanAttributeKey.CHAT_USAGE not in attributes


def test_claude_code_translator_interaction_input():
    attributes = _translate_claude_code_span({
        "span.type": "claude_code.interaction",
        "user_prompt": "List the files",
    })
    assert json.loads(attributes[SpanAttributeKey.INPUTS]) == "List the files"


def test_claude_code_translator_skips_redacted_content():
    attributes = _translate_claude_code_span({
        "span.type": "claude_code.interaction",
        "user_prompt": "<REDACTED>",
    })
    assert SpanAttributeKey.INPUTS not in attributes


def test_claude_code_translator_llm_request_content():
    attributes = _translate_claude_code_span({
        "span.type": "claude_code.llm_request",
        "new_context": "List the files",
        "response.model_output": "5",
    })
    assert json.loads(attributes[SpanAttributeKey.INPUTS]) == "List the files"
    assert json.loads(attributes[SpanAttributeKey.OUTPUTS]) == "5"


def test_claude_code_translator_tool_input_from_details_and_output_from_event():
    attributes = _translate_claude_code_span(
        {"span.type": "claude_code.tool", "tool_name": "Bash", "full_command": "ls"},
        events=[{"name": "tool.output", "attributes": {"output": "a.txt\nb.txt"}}],
    )
    assert json.loads(attributes[SpanAttributeKey.INPUTS]) == {"full_command": "ls"}
    assert json.loads(attributes[SpanAttributeKey.OUTPUTS]) == "a.txt\nb.txt"


def test_claude_code_translator_prefers_serialized_tool_input():
    attributes = _translate_claude_code_span({
        "span.type": "claude_code.tool",
        "tool_input": json.dumps({"command": "ls"}),
        "full_command": "ls",
    })
    assert json.loads(attributes[SpanAttributeKey.INPUTS]) == {"command": "ls"}


@pytest.mark.parametrize("attributes", [{}, {"span.type": "claude_code.llm_request"}])
def test_claude_code_translator_ignores_tool_output_event_on_other_spans(attributes):
    attributes = _translate_claude_code_span(
        attributes, events=[{"name": "tool.output", "attributes": {"output": "a.txt"}}]
    )
    assert SpanAttributeKey.OUTPUTS not in attributes


def test_claude_code_translator_skips_redacted_tool_output_event():
    attributes = _translate_claude_code_span(
        {"span.type": "tool"},
        events=[{"name": "tool.output", "attributes": {"output": "<REDACTED>"}}],
    )
    assert SpanAttributeKey.OUTPUTS not in attributes


@pytest.mark.parametrize("location", ["global", "eu", 123, True, 1.5, ["eu"], {"region": "eu"}])
@pytest.mark.parametrize("use_litellm", [False, True])
def test_translate_cost_with_regional_endpoint(location, monkeypatch, use_litellm):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    span = mock.Mock(spec=Span)
    span.to_dict.return_value = {
        "attributes": {
            SpanAttributeKey.SPAN_TYPE: json.dumps("LLM"),
            SpanAttributeKey.MODEL: json.dumps("gemini-3.5-flash"),
            SpanAttributeKey.MODEL_PROVIDER: json.dumps("vertex_ai"),
            SpanAttributeKey.MODEL_REGION: json.dumps(location),
            SpanAttributeKey.CHAT_USAGE: json.dumps({"input_tokens": 1000, "output_tokens": 500}),
        }
    }
    with mock.patch.dict("sys.modules", {} if use_litellm else {"litellm": None}):
        result = translate_span_when_storing(span)
        cost = json.loads(result["attributes"][SpanAttributeKey.LLM_COST])
        span.to_dict.return_value["attributes"].pop(SpanAttributeKey.LLM_COST)
        span.to_dict.return_value["attributes"].pop(SpanAttributeKey.MODEL_REGION)
        base = translate_span_when_storing(span)
    base_cost = json.loads(base["attributes"][SpanAttributeKey.LLM_COST])
    multiplier = 1.1 if location == "eu" else 1.0
    assert cost == pytest.approx({key: value * multiplier for key, value in base_cost.items()})


@pytest.mark.parametrize("model", ["gpt-4o", "no-such-model-xyz"])
def test_translate_cost_with_malformed_provider(model, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    span = mock.Mock(spec=Span)
    span.to_dict.return_value = {
        "attributes": {
            SpanAttributeKey.SPAN_TYPE: json.dumps("LLM"),
            SpanAttributeKey.MODEL: json.dumps(model),
            SpanAttributeKey.MODEL_PROVIDER: json.dumps(123),
            SpanAttributeKey.MODEL_REGION: json.dumps(123),
            SpanAttributeKey.CHAT_USAGE: json.dumps({"input_tokens": 1000, "output_tokens": 500}),
        }
    }
    result = translate_span_when_storing(span)
    if model == "no-such-model-xyz":
        assert SpanAttributeKey.LLM_COST not in result["attributes"]
    else:
        cost = json.loads(result["attributes"][SpanAttributeKey.LLM_COST])
        assert cost["total_cost"] == pytest.approx(0.0075)
