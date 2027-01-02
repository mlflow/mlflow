# Tests for the Interactions API of the new Gemini Python SDK:
# https://ai.google.dev/gemini-api/docs/interactions-overview

import asyncio
import json
from typing import Any

import pytest
from google import genai
from google.oauth2.credentials import Credentials
from packaging.version import Version

import mlflow
from mlflow.entities.span import SpanType
from mlflow.gemini.interactions import construct_streaming_interaction
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey

from tests.tracing.helper import get_traces

# google-genai >= 3 sends requests through `httpx2` instead of `httpx`
if Version(genai.__version__).major >= 3:
    import httpx2 as httpx
else:
    import httpx

if Version(genai.__version__) < Version("2.9.0"):
    pytest.skip(
        "Tracing the Interactions API requires google-genai >= 2.9.0", allow_module_level=True
    )

_MODEL = "gemini-helium"

_USAGE = {
    "total_input_tokens": 7,
    "total_tool_use_tokens": 3,
    "total_output_tokens": 23,
    "total_thought_tokens": 49,
    "total_cached_tokens": 2,
    "total_tokens": 82,
}

_EXPECTED_USAGE = {
    TokenUsageKey.INPUT_TOKENS: 10,
    TokenUsageKey.OUTPUT_TOKENS: 72,
    TokenUsageKey.TOTAL_TOKENS: 82,
    TokenUsageKey.CACHE_READ_INPUT_TOKENS: 2,
}

_STEPS = [
    {"type": "thought", "signature": "c2ln"},
    {"type": "model_output", "content": [{"type": "text", "text": "test answer"}]},
]

_INTERACTION = {
    "id": "v1_test",
    "object": "interaction",
    "model": _MODEL,
    "status": "completed",
    "created": "2026-12-01T00:00:00Z",
    "updated": "2026-12-01T00:00:01Z",
    "steps": _STEPS,
    "usage": _USAGE,
}

_CREATED_EVENT = {
    "event_type": "interaction.created",
    "interaction": {"id": "v1_test", "model": _MODEL, "status": "in_progress"},
}

# The API omits the steps from the final event
_COMPLETED_EVENT = {
    "event_type": "interaction.completed",
    "interaction": {"id": "v1_test", "model": _MODEL, "status": "completed", "usage": _USAGE},
}


def _step_events(index: int, step: dict[str, Any], *deltas: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"event_type": "step.start", "index": index, "step": step},
        *({"event_type": "step.delta", "index": index, "delta": delta} for delta in deltas),
        {"event_type": "step.stop", "index": index},
    ]


_EVENTS = [
    _CREATED_EVENT,
    *_step_events(0, {"type": "thought"}, {"type": "thought_signature", "signature": "c2ln"}),
    *_step_events(
        1,
        {"type": "model_output"},
        {"type": "text", "text": "test "},
        {"type": "text", "text": "answer"},
    ),
    _COMPLETED_EVENT,
]


@pytest.fixture(autouse=True)
def cleanup():
    yield
    mlflow.gemini.autolog(disable=True)


@pytest.fixture(params=[True, False], ids=["async", "sync"])
def is_async(request):
    return request.param


def _create_client(
    response: httpx.Response, requests: list[httpx.Request] | None = None, **kwargs
) -> genai.Client:
    def _handle(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        return response

    transport = httpx.MockTransport(_handle)
    return genai.Client(
        **(kwargs or {"api_key": "dummy"}),
        http_options=genai.types.HttpOptions(
            client_args={"transport": transport}, async_client_args={"transport": transport}
        ),
    )


class _EventStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, events: list[dict[str, Any]]):
        self.events = events
        self.closed = False

    def __iter__(self):
        for event in self.events:
            yield f"event: {event['event_type']}\ndata: {json.dumps(event)}\n\n".encode()

    async def __aiter__(self):
        for data in self:
            yield data

    def close(self):
        self.closed = True

    async def aclose(self):
        self.closed = True


def _sse_response(stream: _EventStream) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)


def _create_interaction(is_async: bool, response: httpx.Response, **kwargs):
    client = _create_client(response)
    if is_async:
        return asyncio.run(client.aio.interactions.create(**kwargs))
    return client.interactions.create(**kwargs)


def _stream_interaction(is_async: bool, response: httpx.Response, **kwargs):
    client = _create_client(response)
    if is_async:

        async def _consume():
            stream = await client.aio.interactions.create(stream=True, **kwargs)
            return [event async for event in stream]

        return asyncio.run(_consume())
    return list(client.interactions.create(stream=True, **kwargs))


def _get_single_span():
    traces = get_traces()
    assert len(traces) == 1
    assert len(traces[0].data.spans) == 1
    return traces[0].data.spans[0]


def test_interactions_create_enable_disable_autolog(is_async):
    mlflow.gemini.autolog()
    interaction = _create_interaction(
        is_async, httpx.Response(200, json=_INTERACTION), model=_MODEL, input="test content"
    )
    assert interaction.id == "v1_test"

    span = _get_single_span()
    assert span.name == ("AsyncInteractions.create" if is_async else "Interactions.create")
    assert span.span_type == SpanType.CHAT_MODEL
    assert span.status.status_code == "OK"
    assert span.inputs == {"model": _MODEL, "input": "test content"}
    assert span.outputs["id"] == "v1_test"
    assert span.outputs["status"] == "completed"
    assert span.outputs["steps"] == _STEPS
    assert span.model_name == _MODEL
    assert span.get_attribute(SpanAttributeKey.MODEL_PROVIDER) == "gemini"
    assert span.get_attribute(SpanAttributeKey.MESSAGE_FORMAT) == "gemini"
    assert span.get_attribute(SpanAttributeKey.CHAT_USAGE) == _EXPECTED_USAGE
    assert get_traces()[0].info.token_usage == {
        "input_tokens": 10,
        "output_tokens": 72,
        "total_tokens": 82,
        "cache_read_input_tokens": 2,
    }

    mlflow.gemini.autolog(disable=True)
    _create_interaction(
        is_async, httpx.Response(200, json=_INTERACTION), model=_MODEL, input="test content"
    )
    assert len(get_traces()) == 1


def test_interactions_create_with_request_object(is_async):
    from google.genai._gaos.models import CreateInteractionRequest
    from google.genai._gaos.types.interactions import CreateModelInteraction

    mlflow.gemini.autolog()
    _create_interaction(
        is_async,
        httpx.Response(200, json=_INTERACTION),
        request=CreateInteractionRequest(
            body=CreateModelInteraction(model=_MODEL, input="test content")
        ),
    )

    span = _get_single_span()
    assert span.inputs == {"model": _MODEL, "input": "test content"}
    assert span.model_name == _MODEL


def test_interactions_create_vertex_ai(is_async):
    mlflow.gemini.autolog()
    client = _create_client(
        httpx.Response(200, json=_INTERACTION),
        vertexai=True,
        project="test-project",
        location="us-central1",
        credentials=Credentials(token="dummy"),
    )
    if is_async:
        asyncio.run(client.aio.interactions.create(model=_MODEL, input="test content"))
    else:
        client.interactions.create(model=_MODEL, input="test content")

    span = _get_single_span()
    assert span.get_attribute(SpanAttributeKey.MODEL_PROVIDER) == "vertex_ai"
    assert span.get_attribute(SpanAttributeKey.MODEL_REGION) == "us-central1"


@pytest.mark.parametrize("extra_headers", [None, {"X-Custom": "my-value"}])
def test_interactions_create_injects_tracing_headers(is_async, extra_headers):
    mlflow.gemini.autolog()
    requests = []
    client = _create_client(httpx.Response(200, json=_INTERACTION), requests)
    kwargs = {"model": _MODEL, "input": "test content", "extra_headers": extra_headers}
    if is_async:
        asyncio.run(client.aio.interactions.create(**kwargs))
    else:
        client.interactions.create(**kwargs)

    span = _get_single_span()
    [request] = requests
    _, trace_id, span_id, _ = request.headers["traceparent"].split("-")
    assert (trace_id, span_id) == (span.trace_id.removeprefix("tr-"), span.span_id)
    # The injected header must not leak into the caller's headers or the span inputs
    assert span.inputs["extra_headers"] == extra_headers
    if extra_headers:
        assert request.headers["X-Custom"] == "my-value"
        assert extra_headers == {"X-Custom": "my-value"}


def test_interactions_create_with_error(is_async):
    mlflow.gemini.autolog()
    with pytest.raises(Exception, match="invalid model"):
        _create_interaction(
            is_async,
            httpx.Response(400, json={"error": {"message": "invalid model", "code": "invalid"}}),
            model=_MODEL,
            input="test content",
        )

    span = _get_single_span()
    assert span.status.status_code == "ERROR"
    assert "invalid model" in span.status.description


def test_interactions_create_records_function_tools(is_async):
    parameters = {
        "type": "object",
        "properties": {"location": {"type": "string", "description": "The city"}},
        "required": ["location"],
    }
    mlflow.gemini.autolog()
    _create_interaction(
        is_async,
        httpx.Response(200, json=_INTERACTION),
        model=_MODEL,
        input="What is the weather in Paris?",
        tools=[
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": parameters,
            },
            {"type": "google_search"},
        ],
    )

    assert _get_single_span().get_attribute(SpanAttributeKey.CHAT_TOOLS) == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": parameters,
            },
        }
    ]


def test_interactions_create_raw_response(is_async):
    mlflow.gemini.autolog()
    client = _create_client(httpx.Response(200, json=_INTERACTION))
    kwargs = {"model": _MODEL, "input": "test content"}
    if is_async:

        async def _call():
            response = await client.aio.interactions.with_raw_response.create(**kwargs)
            return await response.parse()

        interaction = asyncio.run(_call())
    else:
        interaction = client.interactions.with_raw_response.create(**kwargs).parse()

    assert interaction.id == "v1_test"
    span = _get_single_span()
    assert span.status.status_code == "OK"
    assert span.model_name == _MODEL


def test_interactions_create_stream_autolog(is_async):
    mlflow.gemini.autolog()
    events = _stream_interaction(
        is_async, _sse_response(_EventStream(_EVENTS)), model=_MODEL, input="test content"
    )
    assert [event.event_type for event in events] == [event["event_type"] for event in _EVENTS]

    span = _get_single_span()
    assert span.name == ("AsyncInteractions.create" if is_async else "Interactions.create")
    assert span.span_type == SpanType.CHAT_MODEL
    assert span.status.status_code == "OK"
    assert span.inputs == {"model": _MODEL, "input": "test content", "stream": True}
    assert span.outputs == {**_COMPLETED_EVENT["interaction"], "steps": _STEPS}
    assert span.model_name == _MODEL
    assert span.get_attribute(SpanAttributeKey.CHAT_USAGE) == _EXPECTED_USAGE
    assert len(span.events) == len(_EVENTS)


def test_interactions_create_stream_context_manager(is_async):
    mlflow.gemini.autolog()
    event_stream = _EventStream(_EVENTS)
    client = _create_client(_sse_response(event_stream))
    kwargs = {"model": _MODEL, "input": "test content", "stream": True}
    if is_async:

        async def _read_first_event():
            async with await client.aio.interactions.create(**kwargs) as stream:
                event = await anext(stream)
            # Check inside the event loop, which closes abandoned streams when it shuts down
            assert event_stream.closed
            return event

        event = asyncio.run(_read_first_event())
    else:
        with client.interactions.create(**kwargs) as stream:
            event = next(stream)
        assert event_stream.closed

    assert event.event_type == "interaction.created"
    span = _get_single_span()
    assert span.status.status_code == "OK"
    assert span.outputs == {**_CREATED_EVENT["interaction"], "steps": []}


def test_interactions_create_stream_close(is_async):
    mlflow.gemini.autolog()
    event_stream = _EventStream(_EVENTS)
    client = _create_client(_sse_response(event_stream))
    kwargs = {"model": _MODEL, "input": "test content", "stream": True}
    if is_async:

        async def _close():
            stream = await client.aio.interactions.create(**kwargs)
            await anext(stream)
            await stream.close()
            assert event_stream.closed

        asyncio.run(_close())
    else:
        stream = client.interactions.create(**kwargs)
        next(stream)
        stream.close()
        assert event_stream.closed

    assert _get_single_span().status.status_code == "OK"


def test_construct_streaming_interaction_empty():
    assert construct_streaming_interaction([]) is None


@pytest.mark.parametrize(
    ("fragments", "expected"),
    [
        (['{"location": ', '"Paris"}'], {"location": "Paris"}),
        ([], {}),
        # The stream stopped before the arguments were complete
        (['{"location": '], '{"location": '),
    ],
)
def test_construct_streaming_interaction_function_call(fragments, expected):
    step = {"type": "function_call", "id": "call_1", "name": "get_weather", "arguments": {}}
    deltas = [{"type": "arguments_delta", "arguments": fragment} for fragment in fragments]

    interaction = construct_streaming_interaction([
        _CREATED_EVENT,
        *_step_events(0, dict(step), *deltas),
    ])

    assert interaction["steps"] == [{**step, "arguments": expected}]


@pytest.mark.parametrize(
    ("step_type", "deltas", "expected"),
    [
        pytest.param(
            "model_output",
            [
                {"type": "text", "text": "See "},
                {"type": "text", "text": "docs"},
                {"type": "text_annotation_delta", "annotations": [{"type": "url_citation"}]},
                {"type": "image", "mime_type": "image/png", "data": "aW1n"},
                {"type": "text", "text": "Done"},
            ],
            {
                "content": [
                    {"type": "text", "text": "See docs", "annotations": [{"type": "url_citation"}]},
                    {"type": "image", "mime_type": "image/png", "data": "aW1n"},
                    {"type": "text", "text": "Done"},
                ]
            },
            id="text-annotations-and-image",
        ),
        pytest.param(
            "thought",
            [
                {"type": "thought_summary", "content": {"type": "text", "text": "First"}},
                {"type": "thought_summary", "content": {"type": "text", "text": "Second"}},
                {"type": "thought_signature", "signature": "c2ln"},
            ],
            {
                "summary": [{"type": "text", "text": "First"}, {"type": "text", "text": "Second"}],
                "signature": "c2ln",
            },
            id="thought",
        ),
        pytest.param(
            "google_search_call",
            [{"type": "google_search_call", "arguments": {"queries": ["mlflow"]}}],
            {"arguments": {"queries": ["mlflow"]}},
            id="built-in-tool",
        ),
    ],
)
def test_construct_streaming_interaction_deltas(step_type, deltas, expected):
    interaction = construct_streaming_interaction([
        _CREATED_EVENT,
        *_step_events(0, {"type": step_type}, *deltas),
    ])

    assert interaction["steps"] == [{"type": step_type, **expected}]


def test_construct_streaming_interaction_merges_continuations():
    def _hop(interaction_id: str, status: str, text: str, tokens: int) -> list[dict[str, Any]]:
        interaction = {"id": interaction_id, "status": status}
        usage = {
            "total_input_tokens": tokens,
            "total_tokens": tokens * 2,
            "input_tokens_by_modality": [{"modality": "text", "tokens": tokens}],
        }
        return [
            {"event_type": "interaction.created", "interaction": {"id": interaction_id}},
            *_step_events(0, {"type": "model_output"}, {"type": "text", "text": text}),
            {"event_type": "interaction.completed", "interaction": interaction | {"usage": usage}},
        ]

    interaction = construct_streaming_interaction([
        *_hop("v1_first", "requires_continuation", "Hello ", 10),
        *_hop("v1_second", "completed", "world", 20),
    ])

    assert interaction == {
        "id": "v1_second",
        "status": "completed",
        "steps": [
            {"type": "model_output", "content": [{"type": "text", "text": "Hello "}]},
            {"type": "model_output", "content": [{"type": "text", "text": "world"}]},
        ],
        "usage": {"total_input_tokens": 30, "total_tokens": 60},
    }


def test_construct_streaming_interaction_keeps_error():
    error = {"code": "gateway_timeout", "message": "Deadline expired"}

    interaction = construct_streaming_interaction([
        _CREATED_EVENT,
        {"event_type": "error", "error": error},
    ])

    assert interaction == {**_CREATED_EVENT["interaction"], "steps": [], "error": error}
