import asyncio
import json

import openai
import pytest

import mlflow
from mlflow.entities.span import SpanType
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey

from tests.openai.conftest import mock_openai_response
from tests.tracing.helper import get_traces


@pytest.fixture(params=[True, False], ids=["sync", "async"])
def client(request, monkeypatch, mock_openai):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_BASE", mock_openai)
    if request.param:
        client = openai.OpenAI(api_key="test", base_url=mock_openai)
        client._is_async = False
        return client
    else:
        client = openai.AsyncOpenAI(api_key="test", base_url=mock_openai)
        client._is_async = True
        return client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "_input",
    [
        "Hello",
        [{"role": "user", "content": "Hello"}],
    ],
)
async def test_responses_autolog(client, _input):
    mlflow.openai.autolog()

    response = client.responses.create(
        input=_input,
        model="gpt-4o",
        temperature=0,
    )

    if client._is_async:
        await response

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    assert len(traces[0].data.spans) == 1
    span = traces[0].data.spans[0]
    assert span.span_type == SpanType.CHAT_MODEL
    assert span.inputs == {"input": _input, "model": "gpt-4o", "temperature": 0}
    assert span.outputs["id"] == "responses-123"
    assert span.attributes["model"] == "gpt-4o"
    assert span.attributes["temperature"] == 0

    # Token usage should be aggregated correctly
    assert traces[0].info.token_usage == {
        TokenUsageKey.INPUT_TOKENS: 36,
        TokenUsageKey.OUTPUT_TOKENS: 87,
        TokenUsageKey.TOTAL_TOKENS: 123,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 0,
    }


@pytest.mark.asyncio
async def test_responses_image_input_autolog(client):
    mlflow.openai.autolog()

    response = client.responses.create(
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "what is in this image?"},
                    {
                        "type": "input_image",
                        "image_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg",
                    },
                ],
            }
        ],
        model="gpt-4o",
        temperature=0,
    )

    if client._is_async:
        await response

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    assert traces[0].info.request_preview == "what is in this image?"
    assert len(traces[0].data.spans) == 1
    span = traces[0].data.spans[0]
    assert span.span_type == SpanType.CHAT_MODEL


@pytest.mark.asyncio
async def test_responses_web_search_autolog(client):
    mlflow.openai.autolog()

    response = client.responses.create(
        model="gpt-4o",
        tools=[{"type": "web_search_preview"}],
        input="What was a positive news story from today?",
    )

    if client._is_async:
        await response

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    assert len(traces[0].data.spans) == 1
    span = traces[0].data.spans[0]
    assert span.attributes[SpanAttributeKey.CHAT_TOOLS] == [
        {"type": "function", "function": {"name": "web_search_preview"}}
    ]


@pytest.mark.asyncio
async def test_responses_file_search_autolog(client):
    mlflow.openai.autolog()

    response = client.responses.create(
        model="gpt-4o",
        tools=[
            {
                "type": "file_search",
                "vector_store_ids": ["vs_1234567890"],
                "max_num_results": 20,
            }
        ],
        input="What are the attributes of an ancient brown dragon?",
    )

    if client._is_async:
        await response

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    assert len(traces[0].data.spans) == 1
    span = traces[0].data.spans[0]
    assert span.attributes[SpanAttributeKey.CHAT_TOOLS] == [
        {"type": "function", "function": {"name": "file_search"}}
    ]


@pytest.mark.asyncio
async def test_responses_computer_use_autolog(client):
    mlflow.openai.autolog()

    computer_tool_def = {
        "type": "computer_use_preview",
        "display_width": 1024,
        "display_height": 768,
        "environment": "browser",
    }

    with mlflow.start_span(name="openai_computer_use"):
        response = client.responses.create(
            model="computer-use-preview",
            input=[{"role": "user", "content": "Check the latest OpenAI news on bing.com."}],
            tools=[computer_tool_def],
        )

        if client._is_async:
            await response

        # Send the response back to the computer tool
        response = client.responses.create(
            model="computer-use-preview",
            input=[
                {
                    "call_id": "computer_call_1",
                    "type": "computer_call_output",
                    "output": {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,screenshot_base64",
                    },
                }
            ],
            tools=[computer_tool_def],
        )

        if client._is_async:
            await response

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    assert len(traces[0].data.spans) == 3
    llm_span_1 = traces[0].data.spans[1]
    assert llm_span_1.span_type == SpanType.CHAT_MODEL
    assert llm_span_1.inputs["model"] == "computer-use-preview"
    assert llm_span_1.outputs["id"] == "responses-123"
    assert llm_span_1.attributes[SpanAttributeKey.CHAT_TOOLS] == [
        {"type": "function", "function": {"name": "computer_use_preview"}}
    ]


@pytest.mark.asyncio
async def test_responses_function_calling_autolog(client):
    mlflow.openai.autolog()

    tools = [
        {
            "type": "function",
            "name": "get_current_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    },
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location", "unit"],
            },
        }
    ]

    response = client.responses.create(
        model="gpt-4o",
        tools=tools,
        input="What is the weather like in Boston today?",
        tool_choice="auto",
    )

    if client._is_async:
        await response

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    assert len(traces[0].data.spans) == 1
    span = traces[0].data.spans[0]
    assert span.span_type == SpanType.CHAT_MODEL
    assert span.inputs["model"] == "gpt-4o"
    assert span.outputs["id"] == "responses-123"
    assert span.attributes[SpanAttributeKey.CHAT_TOOLS] == [
        {"type": "function", "function": {k: v for k, v in tools[0].items() if k != "type"}}
    ]
    assert span.attributes[SpanAttributeKey.MESSAGE_FORMAT] == "openai"


@pytest.mark.asyncio
async def test_responses_autolog_with_cached_tokens(client):
    mlflow.openai.autolog()

    mock_response = {
        "id": "responses-cached",
        "object": "response",
        "created": 1589478378,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "max_output_tokens": None,
        "model": "gpt-4o",
        "output": [
            {
                "type": "message",
                "id": "test",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello"}],
            }
        ],
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": {"effort": None, "generate_summary": None},
        "store": True,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 40},
            "output_tokens": 50,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 150,
        },
        "user": None,
        "metadata": {},
    }
    with mock_openai_response(client, json=mock_response):
        response = client.responses.create(
            input="Hello",
            model="gpt-4o",
            temperature=0,
        )
        if client._is_async:
            response = await response

    traces = get_traces()
    assert len(traces) == 1
    span = traces[0].data.spans[0]

    assert span.get_attribute(SpanAttributeKey.CHAT_USAGE) == {
        TokenUsageKey.INPUT_TOKENS: 100,
        TokenUsageKey.OUTPUT_TOKENS: 50,
        TokenUsageKey.TOTAL_TOKENS: 150,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 40,
    }

    assert traces[0].info.token_usage == {
        TokenUsageKey.INPUT_TOKENS: 100,
        TokenUsageKey.OUTPUT_TOKENS: 50,
        TokenUsageKey.TOTAL_TOKENS: 150,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 40,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("use_context_manager", [False, True])
@pytest.mark.parametrize("num_chunks", [0, 1, 3, 4])
async def test_responses_stream_close(client, use_context_manager, num_chunks):
    mlflow.openai.autolog()
    stream = client.responses.create(input="Hello", model="gpt-4o", stream=True)

    if client._is_async:
        stream = await stream
        if use_context_manager:
            async with stream:
                for _ in range(num_chunks):
                    await anext(stream)
        else:
            for _ in range(num_chunks):
                await anext(stream)
            await stream.close()
        await stream.close()
    else:
        if use_context_manager:
            with stream:
                for _ in range(num_chunks):
                    next(stream)
        else:
            for _ in range(num_chunks):
                next(stream)
            stream.close()
        stream.close()

    assert stream.response.is_closed
    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    span = traces[0].data.spans[0]
    assert len(span.events) == num_chunks
    if num_chunks == 0:
        assert span.outputs is None
    elif num_chunks == 4:
        assert span.outputs["id"] == "responses-123"
    else:
        assert span.outputs["output"] == []


@pytest.mark.asyncio
async def test_responses_stream_close_with_image_generation(client):
    mlflow.openai.autolog()
    stream = client.responses.create(
        input="Draw a cat", model="gpt-4o", tools=[{"type": "image_generation"}], stream=True
    )

    # Close the stream after the output items, before `response.completed`
    if client._is_async:
        stream = await stream
        for _ in range(2):
            await anext(stream)
        await stream.close()
    else:
        for _ in range(2):
            next(stream)
        stream.close()

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    image, message = traces[0].data.spans[0].outputs["output"]
    assert image["type"] == "image_generation_call"
    assert image["id"] == "ig_1"
    # The image is stored as a trace attachment
    assert image["result"].startswith("mlflow-attachment://")
    assert message["content"][0]["text"] == "Here is your cat."


@pytest.mark.asyncio
async def test_responses_stream_autolog(client):
    mlflow.openai.autolog()

    response = client.responses.create(
        input="Hello",
        model="gpt-4o",
        stream=True,
    )

    if client._is_async:
        async for _ in await response:
            pass
    else:
        for _ in response:
            pass

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    assert len(traces[0].data.spans) == 1
    span = traces[0].data.spans[0]
    assert span.span_type == SpanType.CHAT_MODEL
    assert span.outputs["id"] == "responses-123"
    # "logprobs" is only returned from certain version of OpenAI SDK
    span.outputs["output"][0]["content"][0].pop("logprobs", None)
    assert span.outputs["output"][0]["content"] == [
        {
            "text": "Dummy output",
            "annotations": None,
            "type": "output_text",
        }
    ]
    assert span.attributes["model"] == "gpt-4o"
    assert span.attributes["stream"] is True

    # Token usage should be aggregated correctly
    assert traces[0].info.token_usage == {
        TokenUsageKey.INPUT_TOKENS: 36,
        TokenUsageKey.OUTPUT_TOKENS: 87,
        TokenUsageKey.TOTAL_TOKENS: 123,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 0,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_responses_with_streaming_response_autolog(client, stream):
    # The OpenAI Agents SDK streams through `with_streaming_response`, which returns an
    # `APIResponse` whose body is only read once the caller parses it.
    mlflow.openai.autolog()

    cm = client.responses.with_streaming_response.create(
        input="Hello", model="gpt-4o", stream=stream
    )
    if client._is_async:
        async with cm as response:
            parsed = await response.parse()
            if stream:
                async for _ in parsed:
                    pass
    else:
        with cm as response:
            parsed = response.parse()
            if stream:
                for _ in parsed:
                    pass

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    span = traces[0].data.spans[0]
    assert span.span_type == SpanType.CHAT_MODEL
    assert span.outputs["id"] == "responses-123"
    assert len(span.events) == (4 if stream else 0)
    assert traces[0].info.token_usage is not None


@pytest.mark.asyncio
async def test_responses_with_streaming_response_closed_without_parse(client):
    mlflow.openai.autolog()

    cm = client.responses.with_streaming_response.create(input="Hello", model="gpt-4o", stream=True)
    if client._is_async:
        async with cm:
            pass
    else:
        with cm:
            pass

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"
    assert traces[0].data.spans[0].outputs is None


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["parse", "close"])
async def test_responses_with_streaming_response_records_cancellation(client, monkeypatch, method):
    mlflow.openai.autolog()

    if client._is_async:

        async def _raise(*args, **kwargs):
            raise asyncio.CancelledError("cancelled")

        monkeypatch.setattr(openai.AsyncAPIResponse, method, _raise)
        with pytest.raises(asyncio.CancelledError, match="cancelled"):  # noqa: PT012
            async with client.responses.with_streaming_response.create(
                input="Hello", model="gpt-4o", stream=True
            ) as response:
                if method == "parse":
                    await response.parse()
    else:

        def _raise(*args, **kwargs):
            raise asyncio.CancelledError("cancelled")

        monkeypatch.setattr(openai.APIResponse, method, _raise)
        with pytest.raises(asyncio.CancelledError, match="cancelled"):  # noqa: PT012
            with client.responses.with_streaming_response.create(
                input="Hello", model="gpt-4o", stream=True
            ) as response:
                if method == "parse":
                    response.parse()

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "ERROR"
    span = traces[0].data.spans[0]
    assert span.outputs is None
    assert span.events[0].name == "exception"
    assert span.events[0].attributes["exception.type"] == "CancelledError"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_type", "status"),
    [
        ("response.incomplete", "incomplete"),
        ("response.failed", "failed"),
    ],
)
async def test_responses_stream_autolog_non_completed_final_event(client, event_type, status):
    mlflow.openai.autolog()

    response_payload = {
        "id": "responses-123",
        "object": "response",
        "created_at": 1589478378,
        "status": status,
        "error": {"code": "server_error", "message": "boom"} if status == "failed" else None,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "model": "gpt-4o",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 15,
        },
    }
    events = [{"type": event_type, "sequence_number": 0, "response": response_payload}]
    content = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()

    with mock_openai_response(
        client, headers={"content-type": "text/event-stream"}, content=content
    ):
        stream = client.responses.create(input="Hello", model="gpt-4o", stream=True)
        if client._is_async:
            async for _ in await stream:
                pass
        else:
            for _ in stream:
                pass

    traces = get_traces()
    assert len(traces) == 1
    span = traces[0].data.spans[0]
    assert span.outputs["id"] == "responses-123"
    assert span.outputs["status"] == status
    assert traces[0].info.token_usage == {
        TokenUsageKey.INPUT_TOKENS: 10,
        TokenUsageKey.OUTPUT_TOKENS: 5,
        TokenUsageKey.TOTAL_TOKENS: 15,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 0,
    }
