import asyncio
import hashlib
import subprocess
import sys
import types

import pytest

import mlflow
from mlflow.entities.span import SpanType
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS
from mlflow.utils.autologging_utils.safety import revert_patches

_SECRET_API_KEY = "sk-mem0-super-secret-api-key-12345"
_RAW_MEMORY_TEXT = "Alice lives at 742 Evergreen Terrace and prefers window seats."
_RAW_QUERY_TEXT = "where does Alice live?"


def _sha256_prefix(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()[:16]}"


def _build_fake_mem0_module() -> types.ModuleType:
    """Create a lightweight fake ``mem0`` module with sync and async client classes."""
    fake_mem0 = types.ModuleType("mem0")

    class _SyncBase:
        def __init__(self, api_key: str | None = None):
            self.api_key = api_key

        def add(self, messages, user_id=None, agent_id=None, run_id=None, infer=True):
            return {"results": [{"id": "mem-add-1", "memory": _RAW_MEMORY_TEXT, "event": "ADD"}]}

        def search(self, query, filters=None, top_k=5):
            return {
                "results": [
                    {"id": "mem-1", "memory": _RAW_MEMORY_TEXT, "score": 0.91},
                    {"id": "mem-2", "memory": "Another private memory", "score": 0.72},
                ]
            }

        def get(self, memory_id):
            return {"id": memory_id, "memory": _RAW_MEMORY_TEXT}

        def get_all(self, filters=None, limit=10):
            return {"results": [{"id": "mem-1", "memory": _RAW_MEMORY_TEXT}]}

        def update(self, memory_id, data):
            return {"id": memory_id, "message": "Memory updated"}

        def delete(self, memory_id):
            return {"id": memory_id, "message": "Memory deleted"}

        def delete_all(self, user_id=None, filters=None):
            return {"results": [{"id": "mem-1"}]}

        def history(self, memory_id):
            return [{"id": "hist-1", "old_memory": _RAW_MEMORY_TEXT}]

    class _AsyncBase:
        def __init__(self, api_key: str | None = None):
            self.api_key = api_key

        async def add(self, messages, user_id=None, agent_id=None, run_id=None, infer=True):
            return {"results": [{"id": "mem-async-1", "memory": _RAW_MEMORY_TEXT}]}

        async def search(self, query, filters=None, top_k=5):
            return {"results": [{"id": "mem-async-2", "memory": _RAW_MEMORY_TEXT}]}

        async def get(self, memory_id):
            return {"id": memory_id, "memory": _RAW_MEMORY_TEXT}

        async def get_all(self, filters=None, limit=10):
            return {"results": [{"id": "mem-async-1", "memory": _RAW_MEMORY_TEXT}]}

        async def update(self, memory_id, data):
            return {"id": memory_id, "message": "Memory updated"}

        async def delete(self, memory_id):
            return {"id": memory_id, "message": "Memory deleted"}

        async def delete_all(self, user_id=None, filters=None):
            return {"results": [{"id": "mem-async-1"}]}

        async def history(self, memory_id):
            return [{"id": "hist-async-1", "old_memory": _RAW_MEMORY_TEXT}]

    class Memory(_SyncBase):
        pass

    class MemoryClient(_SyncBase):
        pass

    class AsyncMemory(_AsyncBase):
        pass

    class AsyncMemoryClient(_AsyncBase):
        pass

    fake_mem0.Memory = Memory
    fake_mem0.MemoryClient = MemoryClient
    fake_mem0.AsyncMemory = AsyncMemory
    fake_mem0.AsyncMemoryClient = AsyncMemoryClient
    return fake_mem0


def _clear_mem0_autolog():
    revert_patches("mem0")
    AUTOLOGGING_INTEGRATIONS.pop("mem0", None)


@pytest.fixture
def fake_mem0(monkeypatch):
    module = _build_fake_mem0_module()
    monkeypatch.setitem(sys.modules, "mem0", module)
    _clear_mem0_autolog()
    yield module
    _clear_mem0_autolog()


@pytest.fixture
def captured_spans(monkeypatch):
    """Capture spans emitted via ``mlflow.start_span`` without needing a tracking server."""
    spans = []

    class _FakeSpan:
        def __init__(self, name, span_type):
            self.name = name
            self.span_type = span_type
            self.inputs = None
            self.outputs = None

        def set_inputs(self, inputs):
            self.inputs = inputs

        def set_outputs(self, outputs):
            self.outputs = outputs

        def __enter__(self):
            spans.append(self)
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    monkeypatch.setattr(
        mlflow,
        "start_span",
        lambda name, span_type=None, **kwargs: _FakeSpan(name, span_type),
    )
    return spans


def test_import_mlflow_does_not_import_mem0():
    result = subprocess.run(
        [sys.executable, "-c", "import sys, mlflow; assert 'mem0' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_autolog_patches_sync_and_async_add_search_privacy(fake_mem0, captured_spans):
    mlflow.mem0.autolog()

    # Sync MemoryClient.add + search
    client = fake_mem0.MemoryClient(api_key=_SECRET_API_KEY)
    add_res = client.add(
        messages=[{"role": "user", "content": _RAW_MEMORY_TEXT}],
        user_id="alice",
        agent_id="planner-agent",
        run_id="run-99",
        infer=False,
    )
    search_res = client.search(
        query=_RAW_QUERY_TEXT,
        filters={"user_id": "alice", "session_id": "sess-7"},
        top_k=3,
    )

    # Async AsyncMemoryClient.add + search
    async_client = fake_mem0.AsyncMemoryClient(api_key=_SECRET_API_KEY)
    async_add_res = asyncio.run(
        async_client.add(
            messages=[{"role": "user", "content": _RAW_MEMORY_TEXT}],
            user_id="alice",
        )
    )
    async_search_res = asyncio.run(
        async_client.search(
            query=_RAW_QUERY_TEXT,
            filters={"user_id": "alice"},
        )
    )

    assert add_res["results"][0]["id"] == "mem-add-1"
    assert search_res["results"][0]["id"] == "mem-1"
    assert async_add_res["results"][0]["id"] == "mem-async-1"
    assert async_search_res["results"][0]["id"] == "mem-async-2"

    assert len(captured_spans) == 4
    expected_names = [
        "MemoryClient.add",
        "MemoryClient.search",
        "AsyncMemoryClient.add",
        "AsyncMemoryClient.search",
    ]
    assert [s.name for s in captured_spans] == expected_names
    assert all(s.span_type == SpanType.MEMORY for s in captured_spans)

    # Verify hashed identifiers, result IDs/counts, and zero raw payload / secret leaks
    sync_add, sync_search, async_add, async_search = captured_spans
    assert sync_add.inputs["operation"] == "add"
    assert sync_add.inputs["redacted"] is True
    assert sync_add.inputs["user_id_hash"] == _sha256_prefix("alice")
    assert sync_add.inputs["agent_id_hash"] == _sha256_prefix("planner-agent")
    assert sync_add.inputs["run_id_hash"] == _sha256_prefix("run-99")
    assert sync_add.inputs["has_payload"] is True
    assert sync_add.inputs["message_count"] == 1
    assert sync_add.inputs["infer"] is False
    assert sync_add.outputs == {"result_ids": ["mem-add-1"], "result_count": 1, "redacted": True}

    assert sync_search.inputs["operation"] == "search"
    assert sync_search.inputs["query_hash"] == _sha256_prefix(_RAW_QUERY_TEXT)
    assert sync_search.inputs["filters"]["user_id_hash"] == _sha256_prefix("alice")
    assert sync_search.inputs["filters"]["session_id_hash"] == _sha256_prefix("sess-7")
    assert sync_search.inputs["top_k"] == 3
    assert sync_search.outputs == {
        "result_ids": ["mem-1", "mem-2"],
        "result_count": 2,
        "redacted": True,
    }

    assert async_add.outputs == {"result_ids": ["mem-async-1"], "result_count": 1, "redacted": True}
    assert async_search.outputs == {
        "result_ids": ["mem-async-2"],
        "result_count": 1,
        "redacted": True,
    }

    for span in captured_spans:
        serialized = repr((span.inputs, span.outputs))
        assert _SECRET_API_KEY not in serialized
        assert _RAW_MEMORY_TEXT not in serialized
        assert _RAW_QUERY_TEXT not in serialized
        assert "alice" not in serialized
        assert "planner-agent" not in serialized
        assert "sess-7" not in serialized


def test_autolog_log_traces_false_still_returns_original_result(fake_mem0, captured_spans):
    mlflow.mem0.autolog(log_traces=False)

    mem = fake_mem0.Memory()
    sync_out = mem.search(query=_RAW_QUERY_TEXT, filters={"user_id": "alice"})
    assert sync_out["results"][0]["id"] == "mem-1"

    async_mem = fake_mem0.AsyncMemory()
    async_out = asyncio.run(async_mem.get("mem-42"))
    assert async_out["id"] == "mem-42"

    assert captured_spans == []
