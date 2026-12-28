import asyncio
import json
from collections import OrderedDict
from contextlib import nullcontext
from datetime import date
from decimal import Decimal
from typing import Any
from unittest import mock

import numpy as np
import openai
import pandas as pd
import pytest
from opentelemetry.sdk.trace import ReadableSpan as OTelReadableSpan
from packaging.version import Version

import mlflow
from mlflow.entities.assessment import Expectation
from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
from mlflow.entities.dataset_record_source import DatasetRecordSource, DatasetRecordSourceType
from mlflow.entities.span import Span, SpanType
from mlflow.entities.trace import Trace
from mlflow.entities.trace_data import TraceData
from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation.entities import EvalItem
from mlflow.genai.evaluation.rate_limiter import (
    NoOpRateLimiter,
    call_with_retry,
    eval_retry_context,
)
from mlflow.genai.evaluation.utils import is_none_or_nan
from mlflow.genai.judges.adapters.utils import ChatCompletionError
from mlflow.genai.scorers.base import scorer
from mlflow.genai.utils.trace_utils import (
    _does_store_support_trace_linking,
    _extract_tool_name_from_span,
    _get_assessment_values,
    _parse_chunk,
    _should_keep_trace,
    _try_extract_available_tools_with_llm,
    clean_up_extra_traces,
    convert_predict_fn,
    create_minimal_trace,
    extract_available_tools_from_trace,
    extract_expectations_from_trace,
    extract_inputs_from_trace,
    extract_outputs_from_trace,
    extract_request_from_trace,
    extract_response_from_trace,
    extract_retrieval_context_from_trace,
    extract_tools_called_from_trace,
    is_empty_response_trace,
    parse_inputs_to_str,
    parse_outputs_to_str,
    parse_tool_call_messages_from_trace,
    resolve_conversation_from_session,
    resolve_expectations_from_session,
)
from mlflow.tracing import set_span_chat_tools
from mlflow.tracing.constant import TraceMetadataKey
from mlflow.tracing.utils import build_otel_context
from mlflow.types.chat import ChatTool, FunctionToolDefinition
from mlflow.types.responses import ResponsesAgentResponse

from tests.tracing.helper import create_test_trace_info, get_traces, purge_traces

# openai>=3 sends requests through `httpx2` instead of `httpx`.
if Version(openai.__version__).major >= 3:
    import httpx2 as httpx
else:
    import httpx


def httpx_send_patch(request, *args, **kwargs):
    return httpx.Response(
        status_code=200,
        request=request,
        json={
            "id": "chatcmpl-Ax4UAd5xf32KjgLkS1SEEY9oorI9m",
            "object": "chat.completion",
            "created": 1738641958,
            "model": "gpt-4o-2024-08-06",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "test",
                        "refusal": None,
                    },
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
        },
    )


def get_openai_predict_fn(with_tracing=False):
    if with_tracing:
        mlflow.openai.autolog()

    def predict_fn(request):
        with mock.patch.object(httpx.Client, "send", side_effect=httpx_send_patch) as mock_send:
            response = openai.OpenAI().chat.completions.create(
                messages=request["messages"],
                model="gpt-4o-mini",
            )
            mock_send.assert_called_once()
            return response.choices[0].message.content

    return predict_fn


def get_dummy_predict_fn(with_tracing=False):
    def predict_fn(request):
        return "test"

    if with_tracing:
        return mlflow.trace(predict_fn)

    return predict_fn


@pytest.fixture
def mock_openai_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake_api_key")


@pytest.mark.usefixtures("mock_openai_env")
@pytest.mark.parametrize(
    ("predict_fn_generator", "with_tracing", "should_be_wrapped"),
    [
        (get_dummy_predict_fn, False, True),
        # If the function is already traced, it should not be wrapped with @mlflow.trace.
        (get_dummy_predict_fn, True, False),
        # OpenAI autologging is automatically enabled during evaluation,
        # so we don't need to wrap the function with @mlflow.trace.
        (get_openai_predict_fn, False, False),
        (get_openai_predict_fn, True, False),
    ],
    ids=[
        "dummy predict_fn without tracing",
        "dummy predict_fn with tracing",
        "openai predict_fn without tracing",
        "openai predict_fn with tracing",
    ],
)
def test_convert_predict_fn(predict_fn_generator, with_tracing, should_be_wrapped):
    predict_fn = predict_fn_generator(with_tracing=with_tracing)
    sample_input = {"request": {"messages": [{"role": "user", "content": "test"}]}}

    # predict_fn is callable as is
    result = predict_fn(**sample_input)
    assert result == "test"
    assert len(get_traces()) == (1 if with_tracing else 0)
    purge_traces()

    converted_fn = convert_predict_fn(predict_fn, sample_input)

    # converted function takes a single 'request' argument
    result = converted_fn(request=sample_input)
    assert result == "test"

    # Trace should be generated if decorated or wrapped with @mlflow.trace
    assert len(get_traces()) == (1 if with_tracing or should_be_wrapped else 0)
    purge_traces()

    # All function should generate a trace when executed through mlflow.genai.evaluate
    @scorer
    def dummy_scorer(inputs, outputs):
        return 0

    mlflow.genai.evaluate(
        data=[{"inputs": sample_input}],
        predict_fn=predict_fn,
        scorers=[dummy_scorer],
    )
    assert len(get_traces()) == 1


def test_convert_predict_fn_skip_validation(monkeypatch):
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")

    call_count = 0

    def dummy_predict_fn(question: str, context: str):
        nonlocal call_count
        call_count += 1
        return question + context

    sample_input = {"question": "test", "context": "test"}
    converted_fn = convert_predict_fn(dummy_predict_fn, sample_input)
    # Predict function should not be validated when the env var is set to True
    assert call_count == 0

    # converted function takes a single 'request' argument
    result = converted_fn(request=sample_input)
    assert result == "testtest"


def create_span(
    span_id: int,
    parent_id: int,
    span_type: str,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
) -> Span:
    otel_span = OTelReadableSpan(
        name="test",
        context=build_otel_context(123, span_id),
        parent=build_otel_context(123, parent_id) if parent_id else None,
        start_time=100,
        end_time=200,
        attributes={
            "mlflow.spanInputs": json.dumps(inputs),
            "mlflow.spanOutputs": json.dumps(outputs),
            "mlflow.spanType": json.dumps(span_type),
        },
    )
    return Span(otel_span)


@pytest.mark.parametrize(
    ("spans", "expected_retrieval_context"),
    [
        # multiple retrieval steps - only take the last top-level one
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,  # root span
                    inputs="question",
                    outputs={"generations": [[{"text": "some text"}]]},
                    span_type=SpanType.LLM,
                ),
                create_span(
                    span_id=2,
                    parent_id=1,
                    inputs="What is the capital of France?",
                    outputs=[
                        {
                            "page_content": "document content 3",
                            "metadata": {
                                "doc_uri": "uri3",
                                "chunk_id": "3",
                            },
                            "type": "Document",
                        },
                    ],
                    span_type=SpanType.RETRIEVER,
                ),
                create_span(
                    span_id=3,
                    parent_id=1,
                    inputs="What is the capital of France?",
                    outputs=[
                        {
                            "page_content": "document content 1",
                            "metadata": {
                                "doc_uri": "uri1",
                                "chunk_id": "1",
                            },
                            "type": "Document",
                        },
                        {
                            "page_content": "document content 2",
                            "metadata": {
                                "doc_uri": "uri2",
                                "chunk_id": "2",
                            },
                            "type": "Document",
                        },
                    ],
                    span_type=SpanType.RETRIEVER,
                ),
                create_span(
                    span_id=4,
                    parent_id=3,
                    inputs="This should be ignored because it's not a top-level retrieval span",
                    outputs=[
                        {
                            "page_content": "document content 4",
                            "metadata": {
                                "doc_uri": "uri4",
                                "chunk_id": "4",
                            },
                            "type": "Document",
                        },
                    ],
                    span_type=SpanType.RETRIEVER,
                ),
            ],
            {
                "0000000000000002": [
                    {
                        "doc_uri": "uri3",
                        "content": "document content 3",
                    },
                ],
                "0000000000000003": [
                    {
                        "doc_uri": "uri1",
                        "content": "document content 1",
                    },
                    {
                        "doc_uri": "uri2",
                        "content": "document content 2",
                    },
                ],
            },
        ),
        # one retrieval step
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,
                    inputs="What is the capital of France?",
                    outputs=[
                        {
                            "page_content": "document content 1",
                            "metadata": {
                                "doc_uri": "uri1",
                                "chunk_id": "1",
                            },
                            "type": "Document",
                        },
                        # missing doc_uri
                        {
                            "page_content": "document content 2",
                            "metadata": {
                                "chunk_id": "2",
                            },
                            "type": "Document",
                        },
                        # missing content
                        {
                            "metadata": {
                                "doc_uri": "uri3",
                                "chunk_id": "3",
                            },
                            "type": "Document",
                        },
                        # missing metadata
                        {
                            "page_content": "document content 4",
                            "type": "Document",
                        },
                    ],
                    span_type=SpanType.RETRIEVER,
                ),
            ],
            {
                "0000000000000001": [
                    {
                        "doc_uri": "uri1",
                        "content": "document content 1",
                    },
                    {
                        "content": "document content 2",
                    },
                    {
                        "content": None,
                        "doc_uri": "uri3",
                    },
                    {
                        "content": "document content 4",
                    },
                ],
            },
        ),
        # one retrieval step - string outputs (UC schema casts attributes to MAP<STRING, STRING>)
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,
                    inputs="What is the capital of France?",
                    outputs=json.dumps([
                        {
                            "page_content": "document content 1",
                            "metadata": {"doc_uri": "uri1"},
                        },
                        {
                            "page_content": "document content 2",
                            "metadata": {"doc_uri": "uri2"},
                        },
                    ]),
                    span_type=SpanType.RETRIEVER,
                ),
            ],
            {
                "0000000000000001": [
                    {"doc_uri": "uri1", "content": "document content 1"},
                    {"doc_uri": "uri2", "content": "document content 2"},
                ],
            },
        ),
        # one retrieval step - empty retrieval span outputs
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,
                    inputs="What is the capital of France?",
                    outputs=[],
                    span_type=SpanType.RETRIEVER,
                ),
            ],
            {"0000000000000001": []},
        ),
        # one retrieval step - wrong format retrieval span outputs
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,
                    inputs="What is the capital of France?",
                    outputs=["wrong output", "should be ignored"],
                    span_type=SpanType.RETRIEVER,
                ),
            ],
            {"0000000000000001": []},
        ),
        # one retrieval step - Haystack outputs
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,
                    inputs="What is the capital of France?",
                    outputs={"documents": [{"id": "1", "content": "doc 1", "score": 1.8}]},
                    span_type=SpanType.RETRIEVER,
                ),
            ],
            {"0000000000000001": [{"content": "doc 1"}]},
        ),
        # one retrieval step - Haystack SentenceWindowRetriever outputs
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,
                    inputs="What is the capital of France?",
                    outputs={
                        "context_windows": ["doc 1 doc 2"],
                        "context_documents": [
                            {"id": "1", "content": "doc 1"},
                            {"id": "2", "content": "doc 2"},
                        ],
                    },
                    span_type=SpanType.RETRIEVER,
                ),
            ],
            {"0000000000000001": [{"content": "doc 1"}, {"content": "doc 2"}]},
        ),
        # one retrieval step - DSPy outputs
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,
                    inputs="What is the capital of France?",
                    outputs={"passages": ["doc 1", "doc 2"]},
                    span_type=SpanType.RETRIEVER,
                ),
            ],
            {"0000000000000001": [{"content": "doc 1"}, {"content": "doc 2"}]},
        ),
        # one retrieval step - wrapped empty outputs
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,
                    inputs="What is the capital of France?",
                    outputs={"documents": []},
                    span_type=SpanType.RETRIEVER,
                ),
            ],
            {"0000000000000001": []},
        ),
        # no retrieval steps
        (
            [
                create_span(
                    span_id=1,
                    parent_id=None,
                    inputs="What is the capital of France?",
                    outputs=[{"text": "some text"}],
                    span_type=SpanType.LLM,
                ),
            ],
            {},
        ),
        # None trace
        (
            None,
            {},
        ),
    ],
)
def test_get_retrieval_context_from_trace(spans, expected_retrieval_context):
    trace = Trace(info=create_test_trace_info(trace_id="tr-123"), data=TraceData(spans=spans))
    assert extract_retrieval_context_from_trace(trace) == expected_retrieval_context


@pytest.mark.parametrize(
    ("input_data", "expected"),
    [
        # String input
        ("Hello world", "Hello world"),
        # Chat completion/ChatModel/ChatAgent request
        (
            {"messages": [{"role": "user", "content": "User message"}]},
            "User message",
        ),
        # Multi-turn messages
        (
            {
                "messages": [
                    {"role": "assistant", "content": "First"},
                    {"role": "user", "content": "Second"},
                ]
            },
            '[{"role": "assistant", "content": "First"}, {"role": "user", "content": "Second"}]',
        ),
        # Empty dict input
        (
            {},
            "{}",
        ),
        # Dict input
        (
            {"unsupported_key": "value"},
            "{'unsupported_key': 'value'}",
        ),
        # Non-standard messages
        (
            {
                "messages": [
                    {"role": "assistant", "k": "First"},
                    {"role": "user", "k": "Second"},
                ]
            },
            "{'messages': [{'role': 'assistant', 'k': 'First'}, {'role': 'user', 'k': 'Second'}]}",
        ),
        # Strands format - list of messages with role and content
        (
            [{"role": "user", "content": [{"text": "hello"}]}],
            '[{"role": "user", "content": [{"text": "hello"}]}]',
        ),
        # Strands format - multiple messages with simple string content
        (
            [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
            ],
            '[{"role": "user", "content": "First"}, {"role": "assistant", "content": "Second"}]',
        ),
        # Strands format - single message with string content
        (
            [{"role": "user", "content": "Single message"}],
            '[{"role": "user", "content": "Single message"}]',
        ),
    ],
)
def test_parse_inputs_to_str(input_data, expected):
    assert parse_inputs_to_str(input_data) == expected


@pytest.mark.parametrize(
    ("output_data", "expected"),
    [
        # String output
        ("Output string", "Output string"),
        # Chat completion/ChatModel response
        (
            {
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Output content",
                        },
                    }
                ]
            },
            "Output content",
        ),
        # ChatAgent response with multiple messages
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Input content",
                    },
                    {
                        "role": "assistant",
                        "content": "Intermediate Output content",
                    },
                    {
                        "role": "user",
                        "content": "Intermediate Input content",
                    },
                    {
                        "role": "assistant",
                        "content": "Output content",
                    },
                ]
            },
            "Output content",
        ),
        # List of strings
        (["Response content"], "Response content"),
        (
            ["Sure, here are the details.", "Email john@example.com"],
            "Sure, here are the details.\nEmail john@example.com",
        ),
        (
            [
                {"choices": [{"message": {"role": "assistant", "content": "First answer"}}]},
                {"key": "value"},
            ],
            'First answer\n{"key": "value"}',
        ),
        # List of chat messages
        (
            [
                {"role": "user", "content": "What is MLflow?"},
                {"role": "assistant", "content": "MLflow is an ML platform."},
            ],
            "MLflow is an ML platform.",
        ),
        (
            [
                {"role": "user", "content": "What is MLflow?"},
                {"role": "assistant", "content": [{"type": "text", "text": "An ML platform."}]},
            ],
            "An ML platform.",
        ),
        (
            [
                {"role": "system", "content": "Be concise."},
                {"role": "developer", "content": "Use the tools."},
                {"role": "user", "content": "What is MLflow?"},
                {"role": "function", "content": "Function result"},
                {"role": "tool", "content": "Tool result"},
                {"role": "assistant", "content": "An ML platform."},
            ],
            "An ML platform.",
        ),
        # Assistant-only messages, such as n > 1 choices, are separate outputs
        (
            [
                {"role": "assistant", "content": "First reply"},
                {"role": "assistant", "content": "Second reply"},
            ],
            '{"role": "assistant", "content": "First reply"}\n'
            '{"role": "assistant", "content": "Second reply"}',
        ),
        # List of dicts that aren't chat messages
        (
            [{"content": "doc 1"}, {"content": "doc 2"}],
            '{"content": "doc 1"}\n{"content": "doc 2"}',
        ),
        (
            [{"role": "admin", "content": "note 1"}, {"role": "user", "content": "note 2"}],
            '{"role": "admin", "content": "note 1"}\n{"role": "user", "content": "note 2"}',
        ),
        # ChatAgent response with multiple messages
        (
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Output content",
                            },
                        }
                    ]
                }
            ],
            "Output content",
        ),
        # List of direct string response
        (
            {"unsupported_key": "value"},
            '{"unsupported_key": "value"}',
        ),
        # Handle custom messages array format
        (
            {"messages": ["a", "b", "c"]},
            '{"messages": ["a", "b", "c"]}',
        ),
        # OpenAI Responses API format with output_text content type
        (
            {
                "output": [
                    {
                        "id": "msg_123",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Response from Responses API"}],
                    }
                ]
            },
            "Response from Responses API",
        ),
        # OpenAI Responses API format with text content type
        (
            {
                "output": [
                    {
                        "id": "msg_456",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Text type response"}],
                    }
                ]
            },
            "Text type response",
        ),
        # OpenAI Responses API format with string content
        (
            {
                "output": [
                    {
                        "id": "msg_789",
                        "type": "message",
                        "role": "assistant",
                        "content": "Direct string content",
                    }
                ]
            },
            "Direct string content",
        ),
        # OpenAI Responses API format with multiple output items (gets last assistant message)
        (
            {
                "output": [
                    {
                        "id": "item_1",
                        "type": "function_call",
                        "name": "get_weather",
                    },
                    {
                        "id": "msg_final",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Final response"}],
                    },
                ]
            },
            "Final response",
        ),
    ],
)
def test_parse_outputs_to_str(output_data, expected):
    assert parse_outputs_to_str(output_data) == expected


@pytest.mark.parametrize(
    ("output_data", "expected"),
    [
        (4, "4"),
        (0, "0"),
        (3.5, "3.5"),
        (True, "true"),
        (False, "false"),
        ([], "[]"),
        ([3, 4], "3\n4"),
        # Values that TraceJSONEncoder stringifies must not gain literal quotes
        (Decimal("1.5"), "1.5"),
        (date(2026, 1, 2), "2026-01-02"),
        ([Decimal("1.5")], "1.5"),
    ],
)
def test_parse_outputs_to_str_non_dict_values(output_data, expected):
    assert parse_outputs_to_str(output_data) == expected


@pytest.mark.parametrize("response_format", ["dict", "model", "list"])
def test_parse_outputs_to_str_responses_api_multiple_text_parts(response_format):
    output = {
        "output": [
            {
                "id": "msg_previous",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Previous answer"}],
            },
            {
                "id": "msg_final",
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": ""},
                    {"type": "output_text", "text": "First sentence."},
                    {"type": "output_text", "text": " "},
                    {"type": "output_text", "text": "Second sentence.\n"},
                    {"type": "output_text", "text": "Final sentence."},
                ],
            },
        ]
    }
    if response_format == "model":
        output = ResponsesAgentResponse(**output)
    elif response_format == "list":
        output = [output]

    assert parse_outputs_to_str(output) == "First sentence. Second sentence.\nFinal sentence."


def test_parse_outputs_to_str_responses_api_mixed_content():
    output = {
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Before "},
                    {"type": "image", "image_url": "https://example.com/image.png"},
                    {"type": "output_text", "text": "and after."},
                ],
            }
        ]
    }

    assert parse_outputs_to_str(output) == "Before and after."


@pytest.mark.parametrize(
    "content",
    [
        [],
        [{"type": "image", "image_url": "https://example.com/image.png"}],
        [{"type": "output_text"}],
        [{"type": "output_text", "text": None}],
        [{"type": "output_text", "text": "Valid text"}, {"type": "output_text", "text": 42}],
    ],
)
def test_parse_outputs_to_str_responses_api_fallback(content):
    output = [{"type": "message", "role": "assistant", "content": content}]

    assert parse_outputs_to_str({"output": output}) == json.dumps(output)


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "First part."},
                    {"type": "text", "text": "Second part."},
                ],
            },
            id="anthropic",
        ),
        pytest.param(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "First part."}, {"text": "Second part."}],
                        }
                    }
                ]
            },
            id="gemini",
        ),
        pytest.param(
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [{"text": "First part."}, {"text": "Second part."}],
                    }
                }
            },
            id="bedrock-converse",
        ),
    ],
)
def test_parse_outputs_to_str_preserves_multipart_fallback(output):
    assert json.loads(parse_outputs_to_str(output)) == output


def _chat_output(output_format, content):
    message = {"role": "assistant", "content": content}
    if output_format == "choices":
        return {"choices": [{"message": message}]}
    return {"messages": [{"role": "user", "content": "User message"}, message]}


@pytest.mark.parametrize("output_format", ["choices", "messages"])
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ([{"type": "text", "text": "Answer"}], "Answer"),
        (
            [{"type": "text", "text": "First part. "}, {"type": "text", "text": "Second part."}],
            "First part. Second part.",
        ),
        (
            [
                {"type": "thinking", "thinking": "Let me think"},
                {"type": "text", "text": "Answer"},
                {"type": "tool_use", "id": "1", "name": "search", "input": {}},
            ],
            "Answer",
        ),
        # LangChain messages can mix plain strings with content blocks
        (["First part. ", {"type": "text", "text": "Second part."}], "First part. Second part."),
    ],
)
def test_parse_outputs_to_str_chat_content_blocks(output_format, content, expected):
    assert parse_outputs_to_str(_chat_output(output_format, content)) == expected


@pytest.mark.parametrize("output_format", ["choices", "messages"])
@pytest.mark.parametrize(
    "content",
    [
        None,
        [],
        [{"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}],
        [{"type": "text"}],
        [{"type": "text", "text": "Valid text"}, {"type": "text", "text": 42}],
    ],
)
def test_parse_outputs_to_str_chat_content_blocks_fallback(output_format, content):
    output = _chat_output(output_format, content)
    assert json.loads(parse_outputs_to_str(output)) == output


@pytest.mark.parametrize(
    ("input_value", "expected"),
    [
        (None, True),
        (np.nan, True),
        (float("nan"), True),
        ("Not NaN", False),
        (123, False),
        ([], False),
        ({}, False),
        (0.0, False),
        (1.5, False),
    ],
)
def test_is_none_or_nan(input_value, expected):
    assert is_none_or_nan(input_value) == expected


def test_parse_chunk_preserves_empty_page_content():
    assert _parse_chunk({"page_content": ""}) == {"content": ""}


def test_parse_chunk_non_dict_metadata_does_not_drop_valid_content():
    assert _parse_chunk({"page_content": "text", "metadata": "bad metadata"}) == {"content": "text"}


def test_parse_chunk_page_content_none_beats_populated_aliases():
    chunk = {
        "page_content": None,
        "content": "Fallback content",
        "text": "Fallback text",
    }

    assert _parse_chunk(chunk) == {"content": None}


def _reset_retriever_document_warning_cache(monkeypatch):
    monkeypatch.setattr(
        "mlflow.genai.utils.trace_utils._WARNED_RETRIEVER_DOCUMENT_KEY_SETS",
        OrderedDict(),
    )


def test_parse_chunk_warns_once_per_unrecognized_key_set(monkeypatch):
    _reset_retriever_document_warning_cache(monkeypatch)
    logged_messages = []

    monkeypatch.setattr(
        "mlflow.genai.utils.trace_utils._logger.warning",
        lambda message, *args: logged_messages.append(message % args),
    )

    _parse_chunk({"body": "Body text", "metadata": {"doc_uri": "doc-1"}})
    _parse_chunk({"body": "Another body text", "metadata": {"doc_uri": "doc-2"}})

    assert len(logged_messages) == 1
    assert "does not contain any recognized text field" in logged_messages[0]
    assert "body" in logged_messages[0]


def test_parse_chunk_uses_page_content_by_default():
    chunk = {
        "page_content": "Page content text",
        "metadata": {"doc_uri": "doc-1"},
    }

    assert _parse_chunk(chunk) == {
        "content": "Page content text",
        "doc_uri": "doc-1",
    }


def test_parse_chunk_falls_back_to_content_field():
    chunk = {
        "content": "Content text",
        "metadata": {"doc_uri": "doc-1"},
    }

    assert _parse_chunk(chunk) == {
        "content": "Content text",
        "doc_uri": "doc-1",
    }


def test_parse_chunk_falls_back_to_text_field():
    chunk = {
        "text": "Text field content",
        "metadata": {"doc_uri": "doc-1"},
    }

    assert _parse_chunk(chunk) == {
        "content": "Text field content",
        "doc_uri": "doc-1",
    }


def test_parse_chunk_prefers_page_content_over_aliases():
    chunk = {
        "page_content": "Preferred text",
        "content": "Fallback content",
        "text": "Fallback text",
    }

    assert _parse_chunk(chunk) == {"content": "Preferred text"}


def test_parse_chunk_warns_for_unrecognized_text_field(monkeypatch):
    _reset_retriever_document_warning_cache(monkeypatch)
    logged_messages = []

    monkeypatch.setattr(
        "mlflow.genai.utils.trace_utils._logger.warning",
        lambda message, *args: logged_messages.append(message % args),
    )

    chunk = {
        "body": "Body text",
        "metadata": {"doc_uri": "doc-1"},
    }

    parsed_chunk = _parse_chunk(chunk)

    assert parsed_chunk == {"content": None, "doc_uri": "doc-1"}
    assert len(logged_messages) == 1
    assert "does not contain any recognized text field" in logged_messages[0]
    assert "body" in logged_messages[0]


def test_parse_chunk_does_not_warn_for_metadata_only_chunk(monkeypatch):
    _reset_retriever_document_warning_cache(monkeypatch)
    logged_messages = []

    monkeypatch.setattr(
        "mlflow.genai.utils.trace_utils._logger.warning",
        lambda message, *args: logged_messages.append(message % args),
    )

    chunk = {
        "metadata": {"doc_uri": "doc-1"},
    }

    parsed_chunk = _parse_chunk(chunk)

    assert parsed_chunk == {"content": None, "doc_uri": "doc-1"}
    assert logged_messages == []


def test_parse_chunk_returns_none_for_non_dict_chunk():
    assert _parse_chunk("not a chunk") is None


def test_extract_expectations_from_trace_with_source_filter():
    with mlflow.start_span(name="test_span") as span:
        span.set_inputs({"question": "What is MLflow?"})
        span.set_outputs({"answer": "MLflow is an open source platform"})

    trace_id = span.trace_id

    human_expectation = Expectation(
        name="human_expectation",
        value={"expected": "Answer from human"},
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
    )
    mlflow.log_assessment(trace_id=trace_id, assessment=human_expectation)

    llm_expectation = Expectation(
        name="llm_expectation",
        value="LLM generated expectation",
        source=AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE),
    )
    mlflow.log_assessment(trace_id=trace_id, assessment=llm_expectation)

    code_expectation = Expectation(
        name="code_expectation",
        value=42,
        source=AssessmentSource(source_type=AssessmentSourceType.CODE),
    )
    mlflow.log_assessment(trace_id=trace_id, assessment=code_expectation)

    trace = mlflow.get_trace(trace_id)

    result = extract_expectations_from_trace(trace, source_type=None)
    assert result == {
        "human_expectation": {"expected": "Answer from human"},
        "llm_expectation": "LLM generated expectation",
        "code_expectation": 42,
    }

    result = extract_expectations_from_trace(trace, source_type="HUMAN")
    assert result == {"human_expectation": {"expected": "Answer from human"}}

    result = extract_expectations_from_trace(trace, source_type="LLM_JUDGE")
    assert result == {"llm_expectation": "LLM generated expectation"}

    result = extract_expectations_from_trace(trace, source_type="CODE")
    assert result == {"code_expectation": 42}

    result = extract_expectations_from_trace(trace, source_type="human")
    assert result == {"human_expectation": {"expected": "Answer from human"}}

    with pytest.raises(mlflow.exceptions.MlflowException, match="Invalid assessment source type"):
        extract_expectations_from_trace(trace, source_type="INVALID_SOURCE")


def test_extract_expectations_from_trace_returns_none_when_no_expectations():
    with mlflow.start_span(name="test_span") as span:
        span.set_inputs({"question": "What is MLflow?"})
        span.set_outputs({"answer": "MLflow is an open source platform"})

    trace = mlflow.get_trace(span.trace_id)

    result = extract_expectations_from_trace(trace)
    assert result is None

    result = extract_expectations_from_trace(trace, source_type="HUMAN")
    assert result is None


def test_extract_inputs_and_outputs_from_trace():
    test_inputs = {"question": "What is MLflow?", "context": "MLflow is a tool"}
    test_outputs = {"answer": "MLflow is an open source platform", "confidence": 0.95}

    with mlflow.start_span(name="test_span") as span:
        span.set_inputs(test_inputs)
        span.set_outputs(test_outputs)

    trace = mlflow.get_trace(span.trace_id)

    assert extract_inputs_from_trace(trace) == test_inputs
    assert extract_outputs_from_trace(trace) == test_outputs

    trace_without_data = Trace(
        info=create_test_trace_info(trace_id="tr-123"), data=TraceData(spans=[])
    )
    assert extract_inputs_from_trace(trace_without_data) is None
    assert extract_outputs_from_trace(trace_without_data) is None


def test_extract_request_and_response_from_trace():
    test_inputs = {"messages": [{"role": "user", "content": "What is MLflow?"}]}
    test_outputs = {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "MLflow is great"}}]
    }

    with mlflow.start_span(name="test_span") as span:
        span.set_inputs(test_inputs)
        span.set_outputs(test_outputs)

    trace = mlflow.get_trace(span.trace_id)

    assert extract_request_from_trace(trace) == "What is MLflow?"
    assert extract_response_from_trace(trace) == "MLflow is great"

    trace_without_data = Trace(
        info=create_test_trace_info(trace_id="tr-123"), data=TraceData(spans=[])
    )
    assert extract_request_from_trace(trace_without_data) is None
    assert extract_response_from_trace(trace_without_data) is None


def test_extract_request_and_response_with_string_inputs():
    test_inputs = "Simple string input"
    test_outputs = "Simple string output"

    with mlflow.start_span(name="test_span") as span:
        span.set_inputs(test_inputs)
        span.set_outputs(test_outputs)

    trace = mlflow.get_trace(span.trace_id)

    assert extract_request_from_trace(trace) == "Simple string input"
    assert extract_response_from_trace(trace) == "Simple string output"


def test_does_store_support_trace_linking():
    test_trace = Trace(info=create_test_trace_info(trace_id="tr-123"), data=TraceData(spans=[]))

    # Databricks backend support trace linking
    assert _does_store_support_trace_linking(
        tracking_uri="databricks",
        trace=test_trace,
        run_id="run-123",
    )

    assert _does_store_support_trace_linking(
        tracking_uri="databricks://test",
        trace=test_trace,
        run_id="run-123",
    )

    mock_client = mock.MagicMock()
    with mock.patch("mlflow.genai.utils.trace_utils.MlflowClient", return_value=mock_client):
        # SQLAlchemy backend support trace linking
        mock_client.link_traces_to_run.side_effect = None

        assert _does_store_support_trace_linking(
            tracking_uri="sqlalchemy://test",
            trace=test_trace,
            run_id="run-123",
        )

        # File store doesn't support trace linking
        mock_client.link_traces_to_run.side_effect = Exception("Test error")

        assert not _does_store_support_trace_linking(
            tracking_uri="file://test",
            trace=test_trace,
            run_id="run-123",
        )

        # Result should be cached per tracking URI
        mock_client.reset_mock()
        mock_client.link_traces_to_run.side_effect = None
        for _ in range(10):
            assert _does_store_support_trace_linking(
                tracking_uri="sqlalchemy://test2",
                trace=test_trace,
                run_id="run-123",
            )
        mock_client.link_traces_to_run.assert_called_once()


def test_create_minimal_trace_restores_session_metadata():
    source = DatasetRecordSource(
        source_type=DatasetRecordSourceType.TRACE,
        source_data={"trace_id": "tr-original", "session_id": "session_1"},
    )

    eval_item = EvalItem(
        request_id="req-123",
        inputs={"question": "test"},
        outputs="answer",
        expectations={},
        source=source,
    )

    trace = create_minimal_trace(eval_item)

    # Verify session metadata was restored
    assert trace.info.trace_metadata.get("mlflow.trace.session") == "session_1"
    assert trace.data._get_root_span().inputs == {"question": "test"}
    assert trace.data._get_root_span().outputs == "answer"


@pytest.mark.parametrize(("outputs", "expected"), [(None, True), ("", False), ("answer", False)])
def test_is_empty_response_trace_for_minimal_trace(outputs, expected):
    eval_item = EvalItem(
        request_id="req-123", inputs={"question": "test"}, outputs=outputs, expectations={}
    )

    assert is_empty_response_trace(create_minimal_trace(eval_item)) is expected


def test_is_empty_response_trace_false_when_response_may_be_elsewhere():
    with mlflow.start_span() as unrecorded:
        unrecorded.set_inputs({"question": "test"})
    with mlflow.start_span() as parent:
        parent.set_outputs(None)
        with mlflow.start_span() as child:
            child.set_outputs("answer")

    assert not is_empty_response_trace(mlflow.get_trace(unrecorded.trace_id))
    assert not is_empty_response_trace(mlflow.get_trace(parent.trace_id))


def test_create_minimal_trace_without_source():
    eval_item = EvalItem(
        request_id="req-123",
        inputs={"question": "test"},
        outputs="answer",
        expectations={},
        source=None,
    )

    trace = create_minimal_trace(eval_item)

    # Should create trace successfully without session metadata
    assert trace is not None
    assert "mlflow.trace.session" not in trace.info.trace_metadata
    assert trace.data._get_root_span().inputs == {"question": "test"}
    assert trace.data._get_root_span().outputs == "answer"


def test_create_minimal_trace_with_source_but_no_session():
    source = DatasetRecordSource(
        source_type=DatasetRecordSourceType.TRACE,
        source_data={"trace_id": "tr-original"},  # No session_id
    )

    eval_item = EvalItem(
        request_id="req-123",
        inputs={"question": "test"},
        outputs="answer",
        expectations={},
        source=source,
    )

    trace = create_minimal_trace(eval_item)

    # Should work without session metadata
    assert trace is not None
    assert "mlflow.trace.session" not in trace.info.trace_metadata
    assert trace.data._get_root_span().inputs == {"question": "test"}
    assert trace.data._get_root_span().outputs == "answer"


def test_parse_tool_call_messages_from_trace():
    with mlflow.start_span(name="root") as root_span:
        root_span.set_inputs({"question": "What is the stock price?"})

        with mlflow.start_span(name="get_stock_price", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"symbol": "AAPL"})
            tool_span.set_outputs({"price": 150.0})

        with mlflow.start_span(name="get_market_cap", span_type=SpanType.TOOL) as tool_span2:
            tool_span2.set_inputs({"symbol": "AAPL"})
            tool_span2.set_outputs({"market_cap": "2.5T"})

        root_span.set_outputs("AAPL price is $150.")

    trace = mlflow.get_trace(root_span.trace_id)
    tool_messages = parse_tool_call_messages_from_trace(trace)

    assert len(tool_messages) == 2
    assert tool_messages[0] == {
        "role": "tool",
        "content": "Tool: get_stock_price\nInputs: {'symbol': 'AAPL'}\nOutputs: {'price': 150.0}",
    }
    assert tool_messages[1] == {
        "role": "tool",
        "content": (
            "Tool: get_market_cap\nInputs: {'symbol': 'AAPL'}\nOutputs: {'market_cap': '2.5T'}"
        ),
    }


def test_parse_tool_call_messages_from_trace_no_tools():
    with mlflow.start_span(name="root") as span:
        span.set_inputs({"question": "Hello"})
        span.set_outputs("Hi there")

    trace = mlflow.get_trace(span.trace_id)
    tool_messages = parse_tool_call_messages_from_trace(trace)

    assert tool_messages == []


def test_parse_tool_call_messages_from_trace_tool_without_outputs():
    with mlflow.start_span(name="root") as root_span:
        root_span.set_inputs({"query": "test"})

        with mlflow.start_span(name="my_tool", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"param": "value"})

        root_span.set_outputs("result")

    trace = mlflow.get_trace(root_span.trace_id)
    tool_messages = parse_tool_call_messages_from_trace(trace)

    assert len(tool_messages) == 1
    assert tool_messages[0] == {
        "role": "tool",
        "content": "Tool: my_tool\nInputs: {'param': 'value'}",
    }


def test_extract_tools_called_from_trace_keeps_falsy_outputs():
    with mlflow.start_span(name="root") as root_span:
        with mlflow.start_span(name="is_in_stock", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"item": "apple"})
            tool_span.set_outputs(False)
        with mlflow.start_span(name="count_orders", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"user": "bob"})
            tool_span.set_outputs(0)

    trace = mlflow.get_trace(root_span.trace_id)

    assert [call.outputs for call in extract_tools_called_from_trace(trace)] == [False, 0]
    assert [m["content"] for m in parse_tool_call_messages_from_trace(trace)] == [
        "Tool: is_in_stock\nInputs: {'item': 'apple'}\nOutputs: False",
        "Tool: count_orders\nInputs: {'user': 'bob'}\nOutputs: 0",
    ]


def test_extract_tool_name_from_span_uses_span_name_by_default():
    with mlflow.start_span(name="root") as root_span:
        root_span.set_inputs({"query": "test"})

        with mlflow.start_span(name="my_tool", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"arg": "value"})

        root_span.set_outputs("result")

    trace = mlflow.get_trace(root_span.trace_id)
    tool_spans = trace.search_spans(span_type=SpanType.TOOL)

    assert _extract_tool_name_from_span(tool_spans[0]) == "my_tool"


def test_extract_tool_name_from_span_extracts_from_call_tool_name():
    with mlflow.start_span(name="root") as root_span:
        root_span.set_inputs({"query": "test"})

        with mlflow.start_span(
            name="ToolManager.handle_call", span_type=SpanType.TOOL
        ) as tool_span:
            tool_span.set_inputs({"call": {"tool_name": "list_client", "args": {"param": "value"}}})

        root_span.set_outputs("result")

    trace = mlflow.get_trace(root_span.trace_id)
    tool_spans = trace.search_spans(span_type=SpanType.TOOL)

    assert _extract_tool_name_from_span(tool_spans[0]) == "list_client"


def test_extract_tool_name_from_span_extracts_from_genai_semconv_tool_name():
    with mlflow.start_span(name="root") as root_span:
        with mlflow.start_span(name="execute_tool log_food", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_attribute("gen_ai.tool.name", "log_food")

    trace = mlflow.get_trace(root_span.trace_id)
    tool_spans = trace.search_spans(span_type=SpanType.TOOL)

    assert _extract_tool_name_from_span(tool_spans[0]) == "log_food"
    assert [call.name for call in extract_tools_called_from_trace(trace)] == ["log_food"]


def test_extract_tools_called_from_trace_skips_google_adk_merged_tool_span():
    with mlflow.start_span(name="root") as root_span:
        with mlflow.start_span(name="execute_tool log_food", span_type=SpanType.TOOL) as span:
            span.set_attribute("gen_ai.tool.name", "log_food")
            span.set_inputs({"food": "bread"})
        with mlflow.start_span(name="execute_tool (merged)", span_type=SpanType.TOOL) as span:
            span.set_attribute("gen_ai.tool.name", "(merged tools)")
            span.set_inputs("N/A")

    trace = mlflow.get_trace(root_span.trace_id)

    assert [call.name for call in extract_tools_called_from_trace(trace)] == ["log_food"]


@pytest.mark.parametrize(
    ("span_name", "attributes", "inputs", "expected_name", "expected_arguments"),
    [
        pytest.param(
            "Tool.get_weather",
            {"name": "get_weather", "description": "Get the weather."},
            {"location": "Paris"},
            "get_weather",
            {"location": "Paris"},
            id="dspy",
        ),
        pytest.param(
            "Tool.submit",
            {"name": "submit", "description": "Submit a ticket."},
            {"title": "Bug"},
            "submit",
            {"title": "Bug"},
            id="dspy-user-defined-submit",
        ),
        pytest.param(
            "FunctionTool.acall",
            {"name": "get_weather", "description": "Get the weather."},
            {"kwargs": {"location": "Paris"}},
            "get_weather",
            {"location": "Paris"},
            id="llama_index-async",
        ),
        pytest.param(
            "QueryEngineTool.call",
            {"name": "docs", "description": "Search the docs."},
            {"kwargs": {"input": "tracing"}},
            "docs",
            {"input": "tracing"},
            id="llama_index-sync",
        ),
        pytest.param(
            "FunctionTool.call",
            {"name": "get_weather", "description": "Get the weather."},
            {"args": ["Paris"], "kwargs": {"unit": "C"}},
            "get_weather",
            {"args": ["Paris"], "kwargs": {"unit": "C"}},
            id="llama_index-positional-args",
        ),
        pytest.param(
            "get_weather",
            {},
            {"tool_name": "get_weather", "tool_args": {"location": "Paris"}},
            "get_weather",
            {"location": "Paris"},
            id="crewai",
        ),
        pytest.param(
            "get_weather",
            {},
            {"tool_name": "get_weather", "tool_args": ["Paris"]},
            "get_weather",
            {"tool_name": "get_weather", "tool_args": ["Paris"]},
            id="crewai-non-dict-args",
        ),
        pytest.param(
            "run_tool",
            {"name": "custom"},
            {"tool_name": "get_weather", "tool_args": {"location": "Paris"}},
            "run_tool",
            {"tool_name": "get_weather", "tool_args": {"location": "Paris"}},
            id="custom-span-with-tool-args",
        ),
        pytest.param(
            "my_tool",
            {"name": "custom"},
            {"kwargs": {"a": 1}},
            "my_tool",
            {"kwargs": {"a": 1}},
            id="custom-span-with-kwargs",
        ),
    ],
)
def test_extract_tools_called_from_trace_normalizes_autolog_tool_spans(
    span_name, attributes, inputs, expected_name, expected_arguments
):
    with mlflow.start_span(name="root") as root_span:
        with mlflow.start_span(
            name=span_name, span_type=SpanType.TOOL, attributes=attributes
        ) as tool_span:
            tool_span.set_inputs(inputs)

    trace = mlflow.get_trace(root_span.trace_id)

    [call] = extract_tools_called_from_trace(trace)
    assert call.name == expected_name
    assert call.arguments == expected_arguments


def test_extract_tools_called_from_trace_skips_dspy_react_submit_tool_span():
    with mlflow.start_span(name="ReAct.forward") as root_span:
        with mlflow.start_span(
            name="Tool.get_weather", span_type=SpanType.TOOL, attributes={"name": "get_weather"}
        ) as span:
            span.set_inputs({"location": "Paris"})
        with mlflow.start_span(
            name="Tool.submit",
            span_type=SpanType.TOOL,
            attributes={
                "name": "submit",
                "description": "Submit the final outputs for the task.",
            },
        ) as span:
            span.set_inputs({"answer": "Sunny"})

    trace = mlflow.get_trace(root_span.trace_id)

    assert [call.name for call in extract_tools_called_from_trace(trace)] == ["get_weather"]


@pytest.mark.parametrize(
    "span_names",
    [
        ["FunctionTool.__call__", "FunctionTool.call"],
        ["BaseToolAsyncAdapter.acall", "BaseToolAsyncAdapter.call", "MyTool.__call__"],
    ],
)
def test_extract_tools_called_from_trace_counts_delegated_llama_index_call_once(span_names):
    def call_tool(names, inputs):
        with mlflow.start_span(
            name=names[0], span_type=SpanType.TOOL, attributes={"name": "get_weather"}
        ) as span:
            span.set_inputs(inputs)
            if names[1:]:
                call_tool(names[1:], inputs)

    with mlflow.start_span(name="root") as root_span:
        call_tool(span_names, {"kwargs": {"location": "Paris"}})
        call_tool(span_names, {"kwargs": {"location": "Tokyo"}})

    trace = mlflow.get_trace(root_span.trace_id)

    assert [(call.name, call.arguments) for call in extract_tools_called_from_trace(trace)] == [
        ("get_weather", {"location": "Paris"}),
        ("get_weather", {"location": "Tokyo"}),
    ]


def test_extract_tools_called_from_trace_keeps_nested_llama_index_call_to_other_tool():
    with mlflow.start_span(name="root") as root_span:
        with mlflow.start_span(
            name="FunctionTool.call", span_type=SpanType.TOOL, attributes={"name": "plan_trip"}
        ):
            with mlflow.start_span(
                name="FunctionTool.call",
                span_type=SpanType.TOOL,
                attributes={"name": "get_weather"},
            ):
                pass

    trace = mlflow.get_trace(root_span.trace_id)

    assert [call.name for call in extract_tools_called_from_trace(trace)] == [
        "plan_trip",
        "get_weather",
    ]


def test_resolve_conversation_from_session():
    session_id = "test_session_resolve"
    traces = []

    with mlflow.start_span(name="turn_0") as span:
        span.set_inputs({"messages": [{"role": "user", "content": "What is AAPL price?"}]})
        span.set_outputs("AAPL is $150.")
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    traces.append(mlflow.get_trace(span.trace_id))

    with mlflow.start_span(name="turn_1") as span:
        span.set_inputs({"messages": [{"role": "user", "content": "How about MSFT?"}]})
        span.set_outputs("MSFT is $300.")
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    traces.append(mlflow.get_trace(span.trace_id))

    conversation = resolve_conversation_from_session(traces)

    assert len(conversation) == 4
    assert conversation[0] == {"role": "user", "content": "What is AAPL price?"}
    assert conversation[1] == {"role": "assistant", "content": "AAPL is $150."}
    assert conversation[2] == {"role": "user", "content": "How about MSFT?"}
    assert conversation[3] == {"role": "assistant", "content": "MSFT is $300."}


def test_resolve_conversation_from_session_with_tool_calls():
    session_id = "test_session_with_tools"
    traces = []

    with mlflow.start_span(name="turn_0") as root_span:
        root_span.set_inputs({"messages": [{"role": "user", "content": "Get AAPL price"}]})

        with mlflow.start_span(name="get_stock_price", span_type=SpanType.TOOL) as tool_span:
            tool_span.set_inputs({"symbol": "AAPL"})
            tool_span.set_outputs({"price": 150})

        root_span.set_outputs("AAPL is $150.")
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    traces.append(mlflow.get_trace(root_span.trace_id))

    conversation = resolve_conversation_from_session(traces, include_tool_calls=False)
    assert len(conversation) == 2
    assert conversation[0]["role"] == "user"
    assert conversation[1]["role"] == "assistant"

    conversation_with_tools = resolve_conversation_from_session(traces, include_tool_calls=True)
    assert len(conversation_with_tools) == 3
    assert conversation_with_tools[0] == {"role": "user", "content": "Get AAPL price"}
    assert conversation_with_tools[1] == {
        "role": "tool",
        "content": "Tool: get_stock_price\nInputs: {'symbol': 'AAPL'}\nOutputs: {'price': 150}",
    }
    assert conversation_with_tools[2] == {"role": "assistant", "content": "AAPL is $150."}


def test_resolve_conversation_from_session_empty():
    assert resolve_conversation_from_session([]) == []


@pytest.mark.parametrize("include_timing", [True, False])
def test_resolve_conversation_from_session_with_timing_parameter(include_timing):
    session_id = "test_session"
    traces = []

    with mlflow.start_span(name="turn_0") as span:
        span.set_inputs({"messages": [{"role": "user", "content": "What is MLflow?"}]})
        span.set_outputs("MLflow is an ML platform.")
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    traces.append(mlflow.get_trace(span.trace_id))

    conversation = resolve_conversation_from_session(traces, include_timing=include_timing)

    assert len(conversation) == 2
    assert conversation[0] == {"role": "user", "content": "What is MLflow?"}
    assert conversation[1]["role"] == "assistant"
    assert "MLflow is an ML platform." in conversation[1]["content"]
    assert ("[Response duration:" in conversation[1]["content"]) is include_timing
    assert ("slowest spans:" in conversation[1]["content"]) is include_timing


def test_session_level_expectations_filtering():
    session_id = "test-session"

    with mlflow.start_span(name="test_span") as span:
        span.set_inputs({"question": "Test"})
        span.set_outputs({"answer": "Test answer"})

    trace_id = span.trace_id

    session_exp = Expectation(
        name="session_exp",
        value="session_value",
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
        metadata={TraceMetadataKey.TRACE_SESSION: session_id},
    )
    mlflow.log_assessment(trace_id=trace_id, assessment=session_exp)

    trace_exp = Expectation(
        name="trace_exp",
        value="trace_value",
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
        metadata={},
    )
    mlflow.log_assessment(trace_id=trace_id, assessment=trace_exp)

    trace = mlflow.get_trace(trace_id)

    session_result = resolve_expectations_from_session(None, [trace])
    assert session_result == {"session_exp": "session_value"}
    assert "trace_exp" not in session_result


def test_resolve_expectations_from_session_with_provided_expectations():
    with mlflow.start_span(name="test_span") as span:
        span.set_inputs({"question": "Test"})
        span.set_outputs({"answer": "Test answer"})

    trace = mlflow.get_trace(span.trace_id)
    provided_expectations = {"provided": "value"}

    result = resolve_expectations_from_session(provided_expectations, [trace])
    assert result == provided_expectations


@pytest.mark.parametrize(
    ("expectations", "has_session_exp", "expected"),
    [
        (None, False, None),
        (None, True, {"session_exp": "session_value"}),
        ({"provided": "value"}, True, {"provided": "value"}),
    ],
)
def test_resolve_expectations_from_session_edge_cases(expectations, has_session_exp, expected):
    session_id = "test-session"

    with mlflow.start_span(name="test_span") as span:
        span.set_inputs({"question": "Test"})
        span.set_outputs({"answer": "Test answer"})
        mlflow.update_current_trace(metadata={TraceMetadataKey.TRACE_SESSION: session_id})

    if has_session_exp:
        exp = Expectation(
            name="session_exp",
            value="session_value",
            source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
            metadata={TraceMetadataKey.TRACE_SESSION: session_id},
        )
        mlflow.log_assessment(trace_id=span.trace_id, assessment=exp)

    trace = mlflow.get_trace(span.trace_id)
    result = resolve_expectations_from_session(expectations, [trace])
    assert result == expected


def test_convert_predict_fn_async_function():
    async def async_predict_fn(request):
        await asyncio.sleep(0.01)
        return "async test response"

    sample_input = {"request": {"messages": [{"role": "user", "content": "test"}]}}

    converted_fn = convert_predict_fn(async_predict_fn, sample_input)

    result = converted_fn(request=sample_input)
    assert result == "async test response"

    traces = get_traces()
    assert len(traces) == 1
    purge_traces()


def test_evaluate_with_async_predict_fn():
    async def async_predict_fn(request):
        await asyncio.sleep(0.01)
        return "async test response"

    sample_input = {"request": {"messages": [{"role": "user", "content": "test"}]}}

    @scorer
    def dummy_scorer(inputs, outputs):
        return 0

    mlflow.genai.evaluate(
        data=[{"inputs": sample_input}],
        predict_fn=async_predict_fn,
        scorers=[dummy_scorer],
    )
    assert len(get_traces()) == 1
    purge_traces()


def test_convert_predict_fn_async_function_with_timeout(monkeypatch):
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_ASYNC_TIMEOUT", "1")
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")

    async def slow_async_predict_fn(request):
        await asyncio.sleep(2)
        return "should timeout"

    sample_input = {"request": {"messages": [{"role": "user", "content": "test"}]}}

    converted_fn = convert_predict_fn(slow_async_predict_fn, sample_input)

    with pytest.raises(asyncio.TimeoutError):  # noqa: PT011
        converted_fn(request=sample_input)

    assert len(get_traces()) == 0


@pytest.mark.parametrize(
    ("span_type", "use_attribute", "tool_name", "tool_description"),
    [
        ("LLM", True, "get_weather", "Get current weather"),
        ("CHAT_MODEL", False, "search", "Search the web"),
    ],
)
def test_extract_available_tools_from_trace_basic(
    span_type, use_attribute, tool_name, tool_description
):
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": tool_description,
                "parameters": {"type": "object", "properties": {"param": {"type": "string"}}},
            },
        }
    ]

    with mlflow.start_span(name="test_span", span_type=span_type) as span:
        if use_attribute:
            set_span_chat_tools(span, tools)
            span.set_inputs({"prompt": "test"})
        else:
            span.set_inputs({"messages": [{"role": "user", "content": "test"}], "tools": tools})
        span.set_outputs({"response": "result"})

    trace = mlflow.get_trace(span.trace_id)
    extracted_tools = extract_available_tools_from_trace(trace)

    assert len(extracted_tools) == 1
    assert extracted_tools[0].model_dump(exclude_none=True) == {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": tool_description,
            "parameters": {"type": "object", "properties": {"param": {"type": "string"}}},
        },
    }


def test_extract_available_tools_from_trace_with_multiple_spans():
    tool1 = [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "Add two numbers",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "number"},
                        "b": {"type": "number"},
                    },
                },
            },
        }
    ]

    tool2 = [
        {
            "type": "function",
            "function": {
                "name": "multiply",
                "description": "Multiply two numbers",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                    },
                },
            },
        }
    ]

    with mlflow.start_span(name="parent") as parent:
        with mlflow.start_span(name="llm1", span_type="LLM") as span1:
            set_span_chat_tools(span1, tool1)

        with mlflow.start_span(name="llm2", span_type="CHAT_MODEL") as span2:
            set_span_chat_tools(span2, tool2)

    trace = mlflow.get_trace(parent.trace_id)
    extracted_tools = extract_available_tools_from_trace(trace)

    assert len(extracted_tools) == 2

    extracted_tools_sorted = sorted(extracted_tools, key=lambda t: t.function.name)

    assert extracted_tools_sorted[0].model_dump(exclude_none=True) == {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
            },
        },
    }

    assert extracted_tools_sorted[1].model_dump(exclude_none=True) == {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two numbers",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                },
            },
        },
    }


def test_extract_available_tools_from_trace_deduplication():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather info",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    with mlflow.start_span(name="parent") as parent:
        with mlflow.start_span(name="llm1", span_type="LLM") as span1:
            set_span_chat_tools(span1, tools)

        with mlflow.start_span(name="llm2", span_type="LLM") as span2:
            set_span_chat_tools(span2, tools)

    trace = mlflow.get_trace(parent.trace_id)
    extracted_tools = extract_available_tools_from_trace(trace)

    assert len(extracted_tools) == 1
    assert extracted_tools[0].model_dump(exclude_none=True) == {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather info",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def test_extract_available_tools_from_trace_different_descriptions():
    tool1 = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search the web",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    tool2 = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search the database",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    with mlflow.start_span(name="parent") as parent:
        with mlflow.start_span(name="llm1", span_type="LLM") as span1:
            set_span_chat_tools(span1, tool1)

        with mlflow.start_span(name="llm2", span_type="LLM") as span2:
            set_span_chat_tools(span2, tool2)

    trace = mlflow.get_trace(parent.trace_id)
    extracted_tools = extract_available_tools_from_trace(trace)

    assert len(extracted_tools) == 2

    extracted_tools_sorted = sorted(extracted_tools, key=lambda t: t.function.description)

    assert extracted_tools_sorted[0].model_dump(exclude_none=True) == {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the database",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    assert extracted_tools_sorted[1].model_dump(exclude_none=True) == {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the web",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def test_extract_available_tools_from_trace_returns_empty():
    trace_fixture = Trace(info=create_test_trace_info(trace_id="tr-456"), data=TraceData(spans=[]))
    result = extract_available_tools_from_trace(trace_fixture)
    assert result == []


@pytest.mark.parametrize(
    ("has_valid_tool", "expected_count"),
    [
        (False, 0),  # Only invalid tools
        (True, 1),  # Mix of valid and invalid tools
    ],
)
def test_extract_available_tools_from_trace_with_invalid_tools(has_valid_tool, expected_count):
    with mlflow.start_span(name="parent") as parent:
        if has_valid_tool:
            valid_tool = [
                {
                    "type": "function",
                    "function": {
                        "name": "valid_tool",
                        "description": "A valid tool",
                    },
                }
            ]
            with mlflow.start_span(name="llm1", span_type="LLM") as span1:
                set_span_chat_tools(span1, valid_tool)

        with mlflow.start_span(name="llm2", span_type="LLM") as span2:
            span2.set_inputs({
                "messages": [{"role": "user", "content": "test"}],
                "tools": [
                    {"invalid": "tool"},  # Missing required fields
                    {"type": "function"},  # Missing function field
                ],
            })

    trace = mlflow.get_trace(parent.trace_id)
    extracted_tools = extract_available_tools_from_trace(trace)

    assert len(extracted_tools) == expected_count
    if has_valid_tool:
        assert extracted_tools[0].model_dump(exclude_none=True) == {
            "type": "function",
            "function": {
                "name": "valid_tool",
                "description": "A valid tool",
            },
        }


def test_extract_available_tools_llm_fallback_triggered_when_no_tools_found(monkeypatch):
    with mlflow.start_span(name="llm_span", span_type=SpanType.LLM) as span:
        span.set_inputs({
            "messages": [{"role": "user", "content": "test"}],
            "tools": [
                {
                    "tool_name": "hard_to_extract_tool",
                    "description": "A tool that is hard to extract",
                }
            ],
        })
        span.set_outputs({"response": "result"})

    trace = mlflow.get_trace(span.trace_id)

    mock_tools = [
        ChatTool(
            type="function",
            function=FunctionToolDefinition(
                name="hard_to_extract_tool",
                description="A tool that is hard to extract",
                parameters={"type": "object", "properties": {"x": {"type": "string"}}},
            ),
        )
    ]

    mock_llm_fallback = mock.Mock(return_value=mock_tools)
    monkeypatch.setattr(
        "mlflow.genai.utils.trace_utils._try_extract_available_tools_with_llm",
        mock_llm_fallback,
    )

    extracted_tools = extract_available_tools_from_trace(trace, model="openai:/gpt-4")

    mock_llm_fallback.assert_called_once_with(trace, "openai:/gpt-4", inference_params=None)
    assert len(extracted_tools) == 1
    assert extracted_tools[0].model_dump(exclude_none=True) == {
        "type": "function",
        "function": {
            "name": "hard_to_extract_tool",
            "description": "A tool that is hard to extract",
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
        },
    }


def test_try_extract_available_tools_with_llm_returns_empty_on_error(monkeypatch):
    with mlflow.start_span(name="llm_span", span_type=SpanType.LLM) as span:
        span.set_inputs({"messages": [{"role": "user", "content": "test"}]})
        span.set_outputs({"response": "result"})

    trace = mlflow.get_trace(span.trace_id)

    def mock_raise_error(*args, **kwargs):
        raise RuntimeError("LLM API error")

    monkeypatch.setattr(
        "mlflow.genai.utils.trace_utils.get_chat_completions_with_structured_output",
        mock_raise_error,
    )

    result = _try_extract_available_tools_with_llm(trace, model="openai:/gpt-4")
    assert result == []


def test_should_keep_trace_preserves_input_trace_ids():
    trace_info = create_test_trace_info(
        trace_id="tr-input-123",
        request_time=2000,
    )
    trace = Trace(info=trace_info, data=TraceData(spans=[]))

    eval_start_time = 1000
    input_trace_ids = {"tr-input-123"}

    result = _should_keep_trace(trace, eval_start_time, input_trace_ids)
    assert result is True


def test_should_keep_trace_deletes_non_input_traces_after_eval_start():
    trace_info = create_test_trace_info(
        trace_id="tr-extra-456",
        request_time=2000,
    )
    trace = Trace(info=trace_info, data=TraceData(spans=[]))

    eval_start_time = 1000
    input_trace_ids = {"tr-input-123"}

    result = _should_keep_trace(trace, eval_start_time, input_trace_ids)
    assert result is False


def test_should_keep_trace_keeps_untagged_run_traces_when_requested():
    trace_info = create_test_trace_info(
        trace_id="tr-extra-456",
        request_time=2000,
    )
    trace = Trace(info=trace_info, data=TraceData(spans=[]))

    result = _should_keep_trace(
        trace,
        eval_start_time=1000,
        input_trace_ids={"tr-input-123"},
        keep_untagged_run_traces=True,
    )
    assert result is True


def test_clean_up_extra_traces_preserves_input_traces():
    experiment_id = mlflow.set_experiment("test_experiment").experiment_id

    with mlflow.start_span(name="input_trace_1") as span1:
        span1.set_inputs({"question": "test1"})
        span1.set_outputs({"answer": "answer1"})
    trace1 = mlflow.get_trace(span1.trace_id)

    with mlflow.start_span(name="input_trace_2") as span2:
        span2.set_inputs({"question": "test2"})
        span2.set_outputs({"answer": "answer2"})
    trace2 = mlflow.get_trace(span2.trace_id)

    eval_start_time = int(trace1.info.timestamp_ms - 1000)

    input_trace_ids = {trace1.info.trace_id, trace2.info.trace_id}
    all_traces = [trace1, trace2]

    clean_up_extra_traces(all_traces, eval_start_time, experiment_id, input_trace_ids)

    remaining_traces = get_traces()
    remaining_trace_ids = {t.info.trace_id for t in remaining_traces}
    assert trace1.info.trace_id in remaining_trace_ids
    assert trace2.info.trace_id in remaining_trace_ids


def test_clean_up_extra_traces_keeps_untagged_run_traces_when_requested():
    experiment_id = mlflow.set_experiment("cleanup_keep_untagged").experiment_id
    with mlflow.start_span(name="untagged_run_trace") as span:
        span.set_inputs({"question": "test"})
        span.set_outputs({"answer": "answer"})
    trace = mlflow.get_trace(span.trace_id)

    clean_up_extra_traces(
        [trace],
        eval_start_time=0,
        experiment_id=experiment_id,
        keep_untagged_run_traces=True,
    )

    remaining_traces = get_traces()
    assert {t.info.trace_id for t in remaining_traces} == {trace.info.trace_id}


def test_clean_up_extra_traces_uses_correct_experiment_id():
    exp_1 = mlflow.set_experiment("cleanup_test_experiment").experiment_id
    with mlflow.start_span(name="input_trace") as span1:
        span1.set_inputs({"question": "test"})
        span1.set_outputs({"answer": "answer"})
    input_trace = mlflow.get_trace(span1.trace_id)

    with mlflow.start_span(name="extra_trace") as span2:
        span2.set_inputs({"question": "extra"})
        span2.set_outputs({"answer": "extra_answer"})
    extra_trace = mlflow.get_trace(span2.trace_id)

    mlflow.set_experiment("cleanup_test_experiment_2")
    clean_up_extra_traces([input_trace, extra_trace], 0, exp_1, {input_trace.info.trace_id})

    remaining_traces = mlflow.search_traces(locations=[exp_1], return_type="list")
    assert len(remaining_traces) == 1
    assert remaining_traces[0].info.trace_id == input_trace.info.trace_id


def test_evaluate_with_trace_column_preserves_traces():
    @scorer
    def dummy_scorer(inputs, outputs):
        return 1.0

    with mlflow.start_span(name="original_trace") as span:
        span.set_inputs({"question": "What is MLflow?"})
        span.set_outputs({"answer": "MLflow is an ML platform"})

    original_trace = mlflow.get_trace(span.trace_id)
    original_trace_id = original_trace.info.trace_id

    eval_df = pd.DataFrame([
        {
            "trace": original_trace,
            "inputs": {"question": "What is MLflow?"},
            "outputs": {"answer": "MLflow is an ML platform"},
        }
    ])

    mlflow.genai.evaluate(data=eval_df, scorers=[dummy_scorer])

    remaining_traces = get_traces()
    remaining_trace_ids = {t.info.trace_id for t in remaining_traces}
    assert original_trace_id in remaining_trace_ids


@pytest.mark.parametrize(
    ("assessments", "expected"),
    [
        (
            [
                {"assessment_name": "a", "feedback": {"value": False}},
                {"assessment_name": "a", "expectation": {"value": True}},
            ],
            {"a/value": False},
        ),
        (
            [
                {"assessment_name": "a", "expectation": {"value": True}},
                {"assessment_name": "a", "feedback": {"value": False}},
            ],
            {"a/value": False},
        ),
        (
            [
                {"assessment_name": "a", "expectation": {"value": "first"}},
                {"assessment_name": "a", "expectation": {"value": "last"}},
            ],
            {"a/value": "last"},
        ),
    ],
)
def test_get_assessment_values_same_name_precedence(assessments, expected):
    assert _get_assessment_values(assessments, run_id="run") == expected


@pytest.mark.parametrize("gateway_error", [False, True])
@pytest.mark.parametrize("status", [429, 500])
@pytest.mark.parametrize("evaluation", [False, True])
def test_tool_extraction_preserves_retryable_judge_failures(status, evaluation, gateway_error):
    with mlflow.start_span(name="tool-extraction", span_type=SpanType.LLM) as span:
        span.set_inputs({"messages": [{"role": "user", "content": "test"}]})
        span.set_outputs({"response": "result"})
    trace = mlflow.get_trace(span.trace_id)
    error = MlflowException("Judge invocation failed")
    if gateway_error:
        error.__cause__ = ChatCompletionError(status, "Temporarily unavailable")
    else:
        error = MlflowException(f"TypeSafe evaluation failed with HTTP {status}.")
    tool = ChatTool(type="function", function=FunctionToolDefinition(name="search"))
    extracted = mock.Mock(tools=[tool])
    sleeps = []
    with (
        mock.patch(
            "mlflow.genai.utils.trace_utils.get_chat_completions_with_structured_output",
            side_effect=[error, extracted],
        ) as extract,
        eval_retry_context() if evaluation else nullcontext(),
    ):
        tools = call_with_retry(
            lambda: _try_extract_available_tools_with_llm(trace, model="openai:/gpt-4"),
            NoOpRateLimiter(),
            2,
            sleep=sleeps.append,
        )
    retries = evaluation and gateway_error and status == 429
    assert tools == ([tool] if retries else [])
    assert extract.call_count == (2 if retries else 1)
    assert sleeps == ([1] if retries else [])


@pytest.mark.parametrize(
    "value",
    [
        # Lists, dicts and ints are carried as a JSON string in `serialized_value`
        ["fact 1", "fact 2"],
        [],
        {"city": "Paris", "ids": [1, 2]},
        42,
        "text",
        0.5,
        True,
    ],
)
def test_get_assessment_values_reads_expectation_value(value):
    expectation = Expectation(name="expected", value=value)
    assert _get_assessment_values([expectation.to_dictionary()], run_id="run") == {
        "expected/value": value
    }
