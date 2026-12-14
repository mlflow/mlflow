import asyncio
import hashlib
import json

import httpx
import pytest
from mem0 import AsyncMemory, AsyncMemoryClient, Memory, MemoryClient
from mem0.exceptions import MemoryNotFoundError

import mlflow
import mlflow.mem0
from mlflow.entities import SpanStatusCode, SpanType

from tests.tracing.helper import get_traces

_EMBEDDING_DIMS = 8


def _fake_embed(text, memory_action=None):
    digest = hashlib.sha256(str(text).encode()).digest()
    return [byte / 255 for byte in digest[:_EMBEDDING_DIMS]]


def _memory_config(tmp_path):
    return {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "path": str(tmp_path / "qdrant"),
                "collection_name": "memories",
                "embedding_model_dims": _EMBEDDING_DIMS,
                "on_disk": False,
            },
        },
        "history_db_path": str(tmp_path / "history.db"),
    }


@pytest.fixture(autouse=True)
def openai_api_key(monkeypatch):
    # The default LLM and embedder are OpenAI clients, which need a key to be constructed.
    # The tests never call them: ``infer=False`` skips the LLM and the embedder is replaced.
    monkeypatch.setenv("OPENAI_API_KEY", "test")


@pytest.fixture
def memory(tmp_path):
    memory = Memory.from_config(_memory_config(tmp_path))
    memory.embedding_model.embed = _fake_embed
    return memory


@pytest.fixture
def async_memory(tmp_path):
    memory = AsyncMemory.from_config(_memory_config(tmp_path))
    memory.embedding_model.embed = _fake_embed
    return memory


_CLIENT_MEMORY = {
    "id": "mem-1",
    "memory": "Likes espresso",
    "user_id": "alice",
    "categories": ["food"],
    "score": 0.9,
}


def _client_handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/v1/ping/":
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "org_id": "org",
                "project_id": "project",
                "user_email": "test@example.com",
            },
        )
    if path == "/v3/memories/add/":
        return httpx.Response(
            200, json={"results": [{"id": "mem-1", "event": "ADD", "memory": "Likes espresso"}]}
        )
    if path == "/v3/memories/search/":
        return httpx.Response(
            200,
            json={
                "results": [_CLIENT_MEMORY],
                "relations": [{"source": "alice", "relationship": "likes", "target": "espresso"}],
            },
        )
    if path == "/v3/memories/":
        return httpx.Response(200, json={"count": 1, "results": [_CLIENT_MEMORY]})
    if path == "/v1/memories/mem-1/":
        if request.method == "GET":
            return httpx.Response(200, json=_CLIENT_MEMORY)
        if request.method == "PUT":
            return httpx.Response(200, json={"message": "Memory updated successfully!"})
        if request.method == "DELETE":
            return httpx.Response(200, json={"message": "Memory deleted successfully!"})
    return httpx.Response(404, json={"detail": "Not found"})


@pytest.fixture
def memory_client():
    http_client = httpx.Client(transport=httpx.MockTransport(_client_handler))
    return MemoryClient(api_key="test", client=http_client)


@pytest.fixture
def async_memory_client(monkeypatch):
    # ``AsyncMemoryClient`` validates its API key with ``requests`` rather than the given
    # client, so the validation is replaced with what a successful ping would set.
    def _validate_api_key(self):
        self.org_id = "org"
        self.project_id = "project"
        return "test@example.com"

    monkeypatch.setattr(AsyncMemoryClient, "_validate_api_key", _validate_api_key)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_client_handler))
    return AsyncMemoryClient(api_key="test", client=http_client)


def _single_span(trace):
    assert len(trace.data.spans) == 1
    return trace.data.spans[0]


def _assert_memory_operations_traced(traces, class_name):
    spans = [_single_span(trace) for trace in traces]
    assert [span.name for span in spans] == [
        f"{class_name}.add",
        f"{class_name}.search",
        f"{class_name}.get",
        f"{class_name}.get_all",
        f"{class_name}.update",
        f"{class_name}.delete",
    ]
    assert [span.span_type for span in spans] == [
        SpanType.MEMORY,
        SpanType.RETRIEVER,
        SpanType.RETRIEVER,
        SpanType.RETRIEVER,
        SpanType.MEMORY,
        SpanType.MEMORY,
    ]
    assert all(span.status.status_code == SpanStatusCode.OK for span in spans)
    return spans


def test_memory_operations_are_traced(memory):
    mlflow.mem0.autolog()

    added = memory.add("I like espresso", user_id="alice", infer=False)
    memory_id = added["results"][0]["id"]
    memory.search("coffee", filters={"user_id": "alice"})
    memory.get(memory_id)
    memory.get_all(filters={"user_id": "alice"})
    memory.update(memory_id, "I like french press coffee")
    memory.delete(memory_id)

    add, search, get, get_all, update, delete = _assert_memory_operations_traced(
        get_traces()[::-1], "Memory"
    )

    assert add.inputs["messages"] == "I like espresso"
    assert add.inputs["user_id"] == "alice"
    assert add.outputs == added
    assert add.attributes["mem0.user_id"] == "alice"

    assert search.inputs == {"query": "coffee", "filters": {"user_id": "alice"}}
    assert search.attributes["mem0.user_id"] == "alice"
    [document] = search.outputs
    assert document["id"] == memory_id
    assert document["page_content"] == "I like espresso"
    assert document["metadata"]["user_id"] == "alice"
    assert isinstance(document["metadata"]["score"], float)

    assert get.inputs == {"memory_id": memory_id}
    assert [doc["page_content"] for doc in get.outputs] == ["I like espresso"]
    assert [doc["page_content"] for doc in get_all.outputs] == ["I like espresso"]

    assert update.inputs["memory_id"] == memory_id
    # The new text is the second parameter, named ``data`` in early mem0ai 2.x and ``text`` later.
    assert list(update.inputs.values())[1] == "I like french press coffee"
    assert update.outputs == {"message": "Memory updated successfully!"}
    assert delete.inputs == {"memory_id": memory_id}
    assert delete.outputs == {"message": "Memory deleted successfully!"}


def test_async_memory_operations_are_traced(async_memory):
    mlflow.mem0.autolog()

    async def run():
        added = await async_memory.add("I like espresso", user_id="alice", infer=False)
        memory_id = added["results"][0]["id"]
        await async_memory.search("coffee", filters={"user_id": "alice"})
        await async_memory.get(memory_id)
        await async_memory.get_all(filters={"user_id": "alice"})
        await async_memory.update(memory_id, "I like french press coffee")
        await async_memory.delete(memory_id)

    asyncio.run(run())

    _, search, *_ = _assert_memory_operations_traced(get_traces()[::-1], "AsyncMemory")
    assert search.attributes["mem0.user_id"] == "alice"
    assert [doc["page_content"] for doc in search.outputs] == ["I like espresso"]


def test_memory_client_operations_are_traced(memory_client):
    mlflow.mem0.autolog()

    memory_client.add([{"role": "user", "content": "I like espresso"}], user_id="alice")
    memory_client.search("coffee", filters={"user_id": "alice"})
    memory_client.get("mem-1")
    memory_client.get_all(filters={"user_id": "alice"})
    memory_client.update("mem-1", text="I like french press coffee")
    memory_client.delete("mem-1")

    _, search, get, get_all, *_ = _assert_memory_operations_traced(
        get_traces()[::-1], "MemoryClient"
    )
    expected_document = {
        "id": "mem-1",
        "page_content": "Likes espresso",
        "metadata": {"user_id": "alice", "categories": ["food"], "score": 0.9},
    }
    assert search.outputs == [expected_document]
    assert get.outputs == [expected_document]
    assert get_all.outputs == [expected_document]
    assert search.attributes["mem0.relations"] == [
        {"source": "alice", "relationship": "likes", "target": "espresso"}
    ]


def test_async_memory_client_operations_are_traced(async_memory_client):
    mlflow.mem0.autolog()

    async def run():
        await async_memory_client.add("I like espresso", user_id="alice")
        await async_memory_client.search("coffee", filters={"user_id": "alice"})
        await async_memory_client.get("mem-1")
        await async_memory_client.get_all(filters={"user_id": "alice"})
        await async_memory_client.update("mem-1", text="I like french press coffee")
        await async_memory_client.delete("mem-1")

    asyncio.run(run())

    _assert_memory_operations_traced(get_traces()[::-1], "AsyncMemoryClient")


def test_memory_spans_nest_under_the_calling_span(memory):
    mlflow.mem0.autolog()

    @mlflow.trace(span_type=SpanType.AGENT)
    def respond(question):
        memories = memory.search(question, filters={"user_id": "alice"})
        memory.add(question, user_id="alice", infer=False)
        return memories

    memory.add("I like espresso", user_id="alice", infer=False)
    respond("What coffee do I like?")

    trace = get_traces()[0]
    root, search, add = trace.data.spans
    assert root.name == "respond"
    assert search.name == "Memory.search"
    assert add.name == "Memory.add"
    assert search.parent_id == root.span_id
    assert add.parent_id == root.span_id
    # The retrieved memories are exposed as retrieval context, e.g. for RAG scorers.
    [document] = search.outputs
    assert document["page_content"] == "I like espresso"


def test_failed_operation_is_traced_as_error(memory_client):
    mlflow.mem0.autolog()

    with pytest.raises(MemoryNotFoundError, match="Not found"):
        memory_client.get("missing")

    span = _single_span(get_traces()[0])
    assert span.name == "MemoryClient.get"
    assert span.status.status_code == SpanStatusCode.ERROR
    assert span.inputs == {"memory_id": "missing"}
    assert any(event.name == "exception" for event in span.events)


def test_autolog_disable(memory):
    mlflow.mem0.autolog()
    mlflow.mem0.autolog(disable=True)

    memory.add("I like espresso", user_id="alice", infer=False)
    memory.search("coffee", filters={"user_id": "alice"})

    assert get_traces() == []


def test_autolog_log_traces_false(memory):
    mlflow.mem0.autolog(log_traces=False)

    memory.add("I like espresso", user_id="alice", infer=False)

    assert get_traces() == []


def test_redaction_with_span_processor(memory):
    def redact(span):
        span.set_inputs(dict.fromkeys(span.inputs or {}, "[REDACTED]"))
        span.set_outputs("[REDACTED]")

    mlflow.tracing.configure(span_processors=[redact])
    try:
        mlflow.mem0.autolog()
        memory.add("I like espresso", user_id="alice", infer=False)
    finally:
        mlflow.tracing.configure(span_processors=[])

    span = _single_span(get_traces()[0])
    assert span.inputs["messages"] == "[REDACTED]"
    assert "espresso" not in json.dumps(span.to_dict())


def test_global_autolog_enables_mem0_tracing(memory):
    mlflow.autolog()

    memory.add("I like espresso", user_id="alice", infer=False)

    span = _single_span(get_traces()[0])
    assert span.name == "Memory.add"
