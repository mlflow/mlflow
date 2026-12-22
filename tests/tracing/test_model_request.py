import asyncio
import gc
import json
import threading
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
from opentelemetry.proto.trace.v1.trace_pb2 import Span as OTelProtoSpan
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import mlflow
from mlflow.entities import Span, SpanType
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey
from mlflow.tracing.model_request import _pending_requests
from mlflow.tracing.provider import trace_disabled
from mlflow.tracing.utils.otlp import _set_otel_proto_anyvalue

HISTORY = [
    {"role": "system", "content": "Preserve {{literal}} braces."},
    {"role": "user", "content": "What is the weather in Paris?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "weather",
                "type": "function",
                "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "weather", "content": "Sunny, 21 C"},
    {"role": "user", "content": "Summarize the result."},
]
NATIVE_REQUESTS = [
    (
        "openai_chat",
        "/v1/chat/completions",
        {
            "model": "gpt-4o-mini",
            "messages": HISTORY,
            "seed": 9223372036854775807,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "parameters": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                        },
                    },
                }
            ],
        },
    ),
    (
        "openai_responses",
        "/v1/responses",
        {
            "model": "gpt-4o-mini",
            "input": "Hello",
            "parallel_tool_calls": True,
            "text": {"format": {"type": "text"}},
            "truncation": "disabled",
        },
    ),
    (
        "anthropic_messages",
        "/v1/messages",
        {
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 20,
        },
    ),
    (
        "gemini_generate_content",
        "/v1beta/models/gemini-2.5-flash:generateContent",
        {
            "contents": [
                {
                    "role": "model",
                    "parts": [
                        {"text": "Reasoning", "thought": True, "thoughtSignature": "signature"},
                        {"text": "Answer"},
                    ],
                }
            ]
        },
    ),
    (
        "bedrock_converse",
        "/model/example/converse",
        {"messages": [{"role": "user", "content": [{"text": "Hello"}]}]},
    ),
]


class MockModelProvider(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _ModelHandler)
        self.captured = []
        self.scenario = ""
        self.chunked = False


class _ModelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body_json = self.rfile.read(int(self.headers["Content-Length"])).decode()
        body = json.loads(body_json)
        self.server.captured.append({"path": self.path, "body": body, "body_json": body_json})
        status = 503 if "retry" in self.server.scenario and len(self.server.captured) == 1 else 200
        response = {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "created": 1700000000,
            "model": body.get("model", "gpt-4o-mini"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Final Answer: Paris is sunny at 21 C.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
        }
        content_type = "application/json"
        if status != 200:
            response = {"error": {"message": "Retry this request", "type": "server_error"}}
        elif self.path.endswith("/converse"):
            response = {
                "output": {"message": {"role": "assistant", "content": [{"text": "Hello"}]}},
                "usage": {"inputTokens": 40, "outputTokens": 12, "totalTokens": 52},
            }
        if body.get("stream") and status == 200:
            content_type = "text/event-stream"
            events = [
                {
                    **response,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {"index": 0, "delta": {"content": "Hello"}, "finish_reason": "stop"}
                    ],
                },
                {"choices": [], "usage": response["usage"]},
            ]
            data = (
                "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
            ).encode()
        else:
            data = json.dumps(response).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        self.send_header(
            "Transfer-Encoding" if self.server.chunked else "Content-Length",
            "chunked" if self.server.chunked else str(len(data)),
        )
        self.end_headers()
        if self.server.chunked:
            for offset in range(0, len(data), 37):
                chunk = data[offset : offset + 37]
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.wfile.write(data)
        self.wfile.flush()


@pytest.fixture
def local_provider(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_SPAN_REPLAY", "true")
    server = MockModelProvider()
    worker = threading.Thread(
        target=server.serve_forever, daemon=True, name="model-request-provider"
    )
    worker.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def _captured_requests(trace_id):
    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(trace_id)
    return trace, [
        span for span in trace.data.spans if span.get_attribute(SpanAttributeKey.MODEL_REQUEST)
    ]


@pytest.mark.parametrize(("protocol", "path", "payload"), NATIVE_REQUESTS)
def test_capture_preserves_native_request(local_provider, protocol, path, payload):
    server, base = local_provider
    body = json.dumps(payload)
    with mlflow.start_span(name="agent", span_type=SpanType.AGENT) as root:
        response = requests.post(base + path, data=body, timeout=10)
    assert response.status_code == 200
    _, captured = _captured_requests(root.trace_id)
    assert len(captured) == 1
    assert captured[0].inputs == server.captured[0]["body_json"] == body
    assert captured[0].parent_id == root.span_id
    envelope = captured[0].get_attribute(SpanAttributeKey.MODEL_REQUEST)
    assert envelope["protocol"] == protocol
    assert envelope["payload_attribute"] == SpanAttributeKey.INPUTS


def test_capture_is_disabled_by_default(local_provider, monkeypatch):
    server, base = local_provider
    monkeypatch.delenv("MLFLOW_ENABLE_SPAN_REPLAY")
    with mlflow.start_span(name="agent") as root:
        requests.post(
            base + "/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": HISTORY}
        )
    trace, captured = _captured_requests(root.trace_id)
    assert len(server.captured) == 1
    assert captured == []
    assert len(trace.data.spans) == 1


def test_capture_ignores_unrelated_http_requests(local_provider):
    server, base = local_provider
    with mlflow.start_span(name="agent") as root:
        response = requests.post(base + "/v1/messages", json={"notification": "tool completed"})
    assert response.status_code == 200
    assert server.captured[0]["body"] == {"notification": "tool completed"}
    _, captured = _captured_requests(root.trace_id)
    assert captured == []


def test_disabled_tracing_does_not_buffer_model_content(local_provider):
    server, base = local_provider

    @trace_disabled
    def call_without_tracing():
        return requests.post(
            base + "/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": HISTORY}
        )

    with mlflow.start_span(name="agent") as root:
        assert call_without_tracing().status_code == 200
        assert _pending_requests.get() == ()
    assert len(server.captured) == 1
    _, captured = _captured_requests(root.trace_id)
    assert captured == []


def test_capture_does_not_consume_streaming_content(local_provider):
    _, base = local_provider
    with mlflow.start_span(name="agent") as root:
        with requests.post(
            base + "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": HISTORY, "stream": True},
            stream=True,
        ) as response:
            assert not response.raw.closed
            assert b"data:" in response.content
    _, captured = _captured_requests(root.trace_id)
    assert len(captured) == 1
    assert json.loads(captured[0].inputs)["stream"] is True
    assert captured[0].get_attribute("mlflow.model.response_buffered") is True
    assert captured[0].outputs[-1]["usage"]["total_tokens"] == 52


def test_closing_a_partial_stream_does_not_claim_a_complete_response(local_provider):
    _, base = local_provider
    with mlflow.start_span(name="agent") as root:
        with requests.post(
            base + "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": HISTORY, "stream": True},
            stream=True,
        ) as response:
            iterator = response.iter_content(chunk_size=16)
            assert next(iterator).startswith(b"data:")
            iterator.close()
    _, captured = _captured_requests(root.trace_id)
    assert len(captured) == 1
    assert captured[0].get_attribute("mlflow.model.response_buffered") is False


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("reader", ["content", "read1"])
def test_chunked_responses_finish_before_the_response_is_released(local_provider, stream, reader):
    server, base = local_provider
    server.chunked = True
    with mlflow.start_span(name="agent") as root:
        response = requests.post(
            base + "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": HISTORY, "stream": stream},
            stream=True,
        )
        assert response.headers["Transfer-Encoding"] == "chunked"
        if reader == "content":
            data = response.content
        else:
            data = b"".join(iter(lambda: response.raw.read1(11), b""))
        assert b"choices" in data
    try:
        # Keeping the response referenced makes GC-based completion insufficient.
        _, captured = _captured_requests(root.trace_id)
        assert len(captured) == 1
        assert captured[0].get_attribute("mlflow.model.response_buffered") is True
        usage = captured[0].outputs[-1]["usage"] if stream else captured[0].outputs["usage"]
        assert usage["total_tokens"] == 52
    finally:
        response.close()


@pytest.mark.parametrize("limit", [0, 32])
def test_capture_limit_preserves_application_behavior_and_marks_unavailable(
    local_provider, monkeypatch, limit
):
    server, base = local_provider
    monkeypatch.setenv("MLFLOW_SPAN_REPLAY_MAX_TRACE_BYTES", str(limit))
    with mlflow.start_span(name="agent") as root:
        response = requests.post(
            base + "/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": HISTORY}
        )
    assert response.status_code == 200
    assert len(server.captured) == 1
    _, captured = _captured_requests(root.trace_id)
    assert len(captured) == 1
    assert captured[0].inputs is None
    assert (
        "byte limit" in captured[0].get_attribute(SpanAttributeKey.MODEL_REQUEST)["capture_error"]
    )


def test_capture_budget_is_shared_by_requests_in_a_trace(local_provider, monkeypatch):
    server, base = local_provider
    payload = json.dumps({"model": "gpt-4o-mini", "messages": HISTORY})
    monkeypatch.setenv("MLFLOW_SPAN_REPLAY_MAX_TRACE_BYTES", str(len(payload.encode())))
    with mlflow.start_span(name="agent") as root:
        for _ in range(2):
            response = requests.post(base + "/v1/chat/completions", data=payload)
            assert response.status_code == 200
    _, captured = _captured_requests(root.trace_id)
    assert len(server.captured) == len(captured) == 2
    assert captured[0].inputs == payload
    assert captured[1].inputs is None
    assert "capture_error" in captured[1].get_attribute(SpanAttributeKey.MODEL_REQUEST)


def test_real_sdk_retries_keep_request_parent_and_do_not_change_usage(local_provider):
    openai = pytest.importorskip("openai")
    server, base = local_provider
    server.scenario = "openai-retry"
    mlflow.openai.autolog()
    try:
        with mlflow.start_span(name="agent") as root:
            with openai.OpenAI(
                base_url=base + "/v1", api_key="local-replay-test", max_retries=1
            ) as client:
                response = client.chat.completions.create(model="gpt-4o-mini", messages=HISTORY)
        trace, captured = _captured_requests(root.trace_id)
        assert response.choices[0].message.content == "Final Answer: Paris is sunny at 21 C."
        assert len(server.captured) == len(captured) == 2
        model_span = next(span for span in trace.data.spans if span.name == "Completions")
        assert {span.parent_id for span in captured} == {model_span.span_id}
        assert {span.status.status_code for span in captured} == {"OK", "ERROR"}
        assert json.loads(trace.info.trace_metadata[TraceMetadataKey.TOKEN_USAGE]) == {
            "input_tokens": 40,
            "output_tokens": 12,
            "total_tokens": 52,
        }
        assert "local-replay-test" not in json.dumps(trace.to_dict())
    finally:
        mlflow.openai.autolog(disable=True)


def test_real_async_sdk_requests_do_not_share_context(local_provider):
    openai = pytest.importorskip("openai")
    server, base = local_provider
    mlflow.openai.autolog()

    async def run():
        async with openai.AsyncOpenAI(base_url=base + "/v1", api_key="local-replay-test") as client:
            await asyncio.gather(*[
                client.chat.completions.create(
                    model="gpt-4o-mini", messages=[{"role": "user", "content": city}]
                )
                for city in ["Paris", "London", "Tokyo"]
            ])

    try:
        with mlflow.start_span(name="agent") as root:
            asyncio.run(run())
        trace, captured = _captured_requests(root.trace_id)
        models = {
            span.span_id: span
            for span in trace.data.spans
            if span.name.startswith("AsyncCompletions")
        }
        assert len(server.captured) == len(captured) == 3
        assert {json.loads(span.inputs)["messages"][0]["content"] for span in captured} == {
            "Paris",
            "London",
            "Tokyo",
        }
        for span in captured:
            assert json.loads(span.inputs)["messages"] == models[span.parent_id].inputs["messages"]
    finally:
        mlflow.openai.autolog(disable=True)


def test_requests_transport_records_each_retry(local_provider):
    server, base = local_provider
    server.scenario = "openai-retry"
    with requests.Session() as client, mlflow.start_span(name="agent") as root:
        client.mount(
            "http://",
            HTTPAdapter(
                max_retries=Retry(
                    total=1,
                    allowed_methods={"POST"},
                    status_forcelist=[503],
                )
            ),
        )
        response = client.post(
            base + "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": HISTORY},
        )
        assert response.status_code == 200
    _, captured = _captured_requests(root.trace_id)
    assert len(captured) == len(server.captured) == 2
    assert [span.status.status_code for span in captured] == ["ERROR", "OK"]
    assert [span.inputs for span in captured] == [item["body_json"] for item in server.captured]


def test_closed_stream_observers_release_response_references(local_provider):
    httpx = pytest.importorskip("httpx")
    _, base = local_provider
    with httpx.Client() as client, mlflow.start_span(name="agent") as root:
        with client.stream(
            "POST",
            base + "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": HISTORY, "stream": True},
        ) as response:
            iterator = response.iter_bytes(chunk_size=8)
            assert next(iterator).startswith(b"data:")
            iterator.close()
        reference = weakref.ref(response)
        del iterator, response
    gc.collect()
    assert reference() is None
    _, captured = _captured_requests(root.trace_id)
    assert len(captured) == 1
    assert captured[0].get_attribute("mlflow.model.response_buffered") is False


@pytest.mark.parametrize("encoded", [False, True], ids=["ordinary-otel", "mlflow-otel-exporter"])
def test_opaque_request_json_survives_otel_serialization(encoded):
    body = (
        '{"messages":[{"role":"user","content":[{"type":"image_url",'
        '"image_url":{"url":"data:image/png;base64,YQ=="}}]}],"seed":9223372036854775807}'
    )
    span = OTelProtoSpan(name="model_request", trace_id=b"1" * 16, span_id=b"2" * 8)
    envelope = {
        "schema_version": 1,
        "encoding": "json",
        "protocol": "openai_chat",
        "payload_attribute": SpanAttributeKey.INPUTS,
    }
    for key, value in {
        SpanAttributeKey.INPUTS: json.dumps(body) if encoded else body,
        SpanAttributeKey.MODEL_REQUEST: json.dumps(envelope) if encoded else envelope,
    }.items():
        attr = span.attributes.add(key=key)
        _set_otel_proto_anyvalue(attr.value, value)
    restored = Span.from_otel_proto(span, keep_json_string_attributes=True)
    assert restored.inputs == body
    assert json.loads(restored.inputs)["seed"] == 9223372036854775807
    assert Span.from_otel_proto(restored.to_otel_proto()).inputs == body
