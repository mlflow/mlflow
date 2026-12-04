import json
import os
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mlflow.assistant.providers.base import clear_config_cache
from mlflow.assistant.providers.codex import CodexProvider
from mlflow.assistant.types import EventType


def _make_stdout_lines(*dicts) -> list[bytes]:
    return [json.dumps(d).encode() + b"\n" for d in dicts]


def _mock_process(stdout_lines=None, returncode=0, stderr=b"", killed=False):
    process = MagicMock()
    process.pid = None
    process.returncode = returncode
    process.killed = killed

    async def _lines():
        for line in stdout_lines or []:
            yield line

    process.lines = _lines
    process.wait = AsyncMock(return_value=returncode)
    process.read_stderr = AsyncMock(return_value=stderr)
    process.kill = MagicMock()

    return process


@pytest.fixture(autouse=True)
def config(tmp_path):
    config_file = tmp_path / "config.json"
    config_file.write_text('{"providers": {"codex": {"model": "default"}}}')
    clear_config_cache()
    with patch("mlflow.assistant.config.CONFIG_PATH", config_file):
        yield config_file
    clear_config_cache()


@pytest.mark.parametrize(
    ("which_return", "expected"),
    [
        ("/usr/local/bin/codex", True),
        (None, False),
    ],
)
def test_is_available(which_return, expected):
    with patch("mlflow.assistant.providers.codex.shutil.which", return_value=which_return):
        provider = CodexProvider()
        assert provider.is_available() is expected


def test_uses_structured_client_tool_delivery():
    provider = CodexProvider()
    assert provider.client_tool_delivery == "structured"


def test_provider_name():
    assert CodexProvider().name == "codex"


def test_provider_display_name():
    assert CodexProvider().display_name == "Codex"


def test_check_connection_probe_does_not_get_the_server_internal_secrets(monkeypatch):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: False)
    monkeypatch.setenv("_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY", "secret")
    monkeypatch.setenv("_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN", "secret")
    monkeypatch.setenv("SOME_SETTING", "kept")
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=b"", stderr=b"")

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch("mlflow.assistant.providers.codex.subprocess.run", return_value=completed) as run,
    ):
        CodexProvider().check_connection()

    env = run.call_args.kwargs["env"]
    assert not {
        "_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY",
        "_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN",
    } & set(env)
    assert env["SOME_SETTING"] == "kept"


def test_check_connection_skips_host_probe_in_sandbox_mode(monkeypatch):
    # In sandbox mode the CLI lives in the image, so a missing host binary must not fail the check.
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    with patch("mlflow.assistant.providers.codex.shutil.which", return_value=None):
        CodexProvider().check_connection()  # does not raise


@pytest.mark.asyncio
async def test_astream_yields_error_when_codex_not_found():
    with patch("mlflow.assistant.providers.codex.shutil.which", return_value=None):
        provider = CodexProvider()
        events = [e async for e in provider.astream("test prompt", "http://localhost:5000")]

    assert len(events) == 1
    assert events[0].type == EventType.ERROR
    assert "codex" in events[0].data["error"].lower()


@pytest.mark.asyncio
async def test_astream_yields_agent_message_text():
    stdout_lines = _make_stdout_lines(
        {"type": "thread.started", "thread_id": "t1"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {"id": "i1", "type": "agent_message", "text": "Hello there!"},
        },
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}},
    )

    mock_proc = _mock_process(stdout_lines=stdout_lines)

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ),
    ):
        provider = CodexProvider()
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    message_events = [e for e in events if e.type == EventType.MESSAGE]
    assert len(message_events) == 1
    assert message_events[0].data["message"]["content"][0]["text"] == "Hello there!"

    done_events = [e for e in events if e.type == EventType.DONE]
    assert len(done_events) == 1


@pytest.mark.asyncio
async def test_astream_emits_usage_event_from_turn_completed():
    stdout_lines = _make_stdout_lines(
        {"type": "thread.started", "thread_id": "t1"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "done"}},
        {
            "type": "turn.completed",
            "usage": {"input_tokens": 10, "cached_input_tokens": 4, "output_tokens": 5},
        },
    )

    mock_proc = _mock_process(stdout_lines=stdout_lines)

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ),
        patch(
            "mlflow.assistant.providers.codex.calculate_cost_by_model_and_token_usage",
            return_value=None,
        ) as mock_cost,
    ):
        provider = CodexProvider()
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    usage_events = [
        e
        for e in events
        if e.type == EventType.STREAM_EVENT and e.data["event"].get("type") == "usage"
    ]
    assert len(usage_events) == 1
    usage = usage_events[0].data["event"]["usage"]
    assert usage["prompt_tokens"] == 10
    assert usage["completion_tokens"] == 5
    assert usage["total_tokens"] == 15
    assert usage["cache_read_tokens"] == 4
    assert usage["total_cost_usd"] is None
    mock_cost.assert_called_once()


@pytest.mark.asyncio
async def test_astream_ignores_non_agent_message_items():
    mcp_item = {"id": "i1", "type": "mcp_tool_call", "text": "ignored"}
    agent_item = {"id": "i2", "type": "agent_message", "text": "kept"}
    stdout_lines = _make_stdout_lines(
        {"type": "item.completed", "item": mcp_item},
        {"type": "item.completed", "item": agent_item},
    )

    mock_proc = _mock_process(stdout_lines=stdout_lines)

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ),
    ):
        provider = CodexProvider()
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    message_events = [e for e in events if e.type == EventType.MESSAGE]
    assert len(message_events) == 1
    assert message_events[0].data["message"]["content"][0]["text"] == "kept"


@pytest.mark.asyncio
async def test_astream_yields_error_on_nonzero_exit():
    mock_proc = _mock_process(returncode=1, stderr=b"OPENAI_API_KEY not set")

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ),
    ):
        provider = CodexProvider()
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    error_events = [e for e in events if e.type == EventType.ERROR]
    assert len(error_events) == 1
    assert "OPENAI_API_KEY" in error_events[0].data["error"]


@pytest.mark.asyncio
async def test_astream_prefers_structured_codex_error_over_stderr():
    stdout_lines = _make_stdout_lines(
        {
            "type": "error",
            "message": json.dumps({
                "error_code": "BAD_REQUEST",
                "message": json.dumps({
                    "error": {"message": "Invalid schema for response_format 'codex_output_schema'"}
                }),
            }),
        },
        {
            "type": "turn.failed",
            "error": {
                "message": json.dumps({
                    "error_code": "BAD_REQUEST",
                    "message": json.dumps({
                        "error": {
                            "message": "Invalid schema for response_format 'codex_output_schema'"
                        }
                    }),
                })
            },
        },
    )
    mock_proc = _mock_process(
        stdout_lines=stdout_lines,
        returncode=1,
        stderr=b"failed to refresh available models",
    )

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ),
    ):
        events = [e async for e in CodexProvider().astream("hi", "http://localhost:5000")]

    error_events = [e for e in events if e.type == EventType.ERROR]
    assert len(error_events) == 1
    assert error_events[0].data["error"] == (
        "Invalid schema for response_format 'codex_output_schema'"
    )


@pytest.mark.asyncio
async def test_astream_surfaces_non_empty_error_for_empty_exception():
    # A bare exception whose str() is "" (e.g. NotImplementedError()) must
    # still surface a diagnosable error rather than an empty `{"error": ""}`.
    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            side_effect=NotImplementedError(),
        ) as mock_exec,
    ):
        provider = CodexProvider()
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    mock_exec.assert_called_once()
    error_events = [e for e in events if e.type == EventType.ERROR]
    assert len(error_events) == 1
    assert error_events[0].data["error"] == "NotImplementedError()"


@pytest.mark.asyncio
async def test_astream_yields_interrupted_on_sigkill():
    mock_proc = _mock_process(returncode=-9)

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ),
    ):
        provider = CodexProvider()
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    assert len(events) == 1
    assert events[0].type == EventType.INTERRUPTED


@pytest.mark.asyncio
async def test_astream_builds_correct_command():
    mock_proc = _mock_process()

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ) as mock_exec,
    ):
        provider = CodexProvider()
        _ = [e async for e in provider.astream("test prompt", "http://localhost:5000")]

    args = mock_exec.call_args[0][0]
    assert "/usr/bin/codex" in args
    assert "exec" in args
    assert "--json" in args
    assert "--sandbox" in args
    assert _sandbox_args(args) == ["--sandbox", "workspace-write", *_NETWORK_ACCESS]
    assert "--dangerously-bypass-approvals-and-sandbox" not in args
    assert "--ephemeral" not in args
    assert "--skip-git-repo-check" in args
    assert args[-1] == "-"


_NETWORK_ACCESS = ["-c", "sandbox_workspace_write.network_access=true"]


def _sandbox_args(args: list[str]) -> list[str]:
    return args[args.index("--sandbox") : args.index("--skip-git-repo-check")]


_SANDBOX_PERMISSION_CASES = [
    ({"full_access": True}, ["--sandbox", "danger-full-access"]),
    (
        {"full_access": False, "allow_edit_files": True},
        ["--sandbox", "workspace-write", *_NETWORK_ACCESS],
    ),
    ({"full_access": False, "allow_edit_files": False}, ["--sandbox", "read-only"]),
    (
        {"full_access": False, "allow_edit_files": False, "allow_read_docs": False},
        ["--sandbox", "read-only"],
    ),
]


@pytest.mark.parametrize(("permissions", "expected"), _SANDBOX_PERMISSION_CASES)
@pytest.mark.asyncio
async def test_astream_sandbox_mode_follows_permissions(config, permissions, expected):
    config.write_text(json.dumps({"providers": {"codex": {"permissions": permissions}}}))
    clear_config_cache()
    mock_proc = _mock_process()

    with (
        patch(
            "mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"
        ) as mock_which,
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ) as mock_exec,
    ):
        provider = CodexProvider()
        _ = [e async for e in provider.astream("test prompt", "http://localhost:5000")]

    mock_which.assert_called_once_with("codex")
    args = mock_exec.call_args[0][0]
    assert _sandbox_args(args) == expected


@pytest.mark.parametrize(("permissions", "expected"), _SANDBOX_PERMISSION_CASES)
@pytest.mark.asyncio
async def test_astream_in_sandbox_mode_follows_permissions(
    monkeypatch, config, permissions, expected
):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    config.write_text(json.dumps({"providers": {"codex": {"permissions": permissions}}}))
    clear_config_cache()
    fake = _FakeSandboxProcess(lines=[])
    with patch("mlflow.server.sandbox.start_sandbox_process", return_value=fake) as start:
        _ = [e async for e in CodexProvider().astream("hi", "http://localhost:5000")]

    cmd = start.call_args.args[0]
    assert _sandbox_args(cmd) == expected


@pytest.mark.asyncio
async def test_astream_uses_custom_view_output_schema():
    response = {
        "type": "render_custom_view",
        "text": "Created the trace summary.",
        "title": "Trace Summary",
        "messages": json.dumps([{"version": "v0.9", "updateComponents": {}}]),
    }
    mock_proc = _mock_process(
        stdout_lines=_make_stdout_lines(
            {"type": "thread.started", "thread_id": "codex-thread"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": json.dumps(response)},
            },
            {"type": "turn.completed"},
        )
    )

    captured_schema = None

    def capture_schema(cmd, **kwargs):
        nonlocal captured_schema
        schema_path = cmd[cmd.index("--output-schema") + 1]
        captured_schema = json.loads(Path(schema_path).read_text())
        return mock_proc

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            side_effect=capture_schema,
        ) as mock_exec,
    ):
        events = [
            event
            async for event in CodexProvider().astream(
                "build a view",
                "http://localhost:5000",
                session_id="previous-codex-thread",
                context={"customTraceView": {"guide": "guide"}},
            )
        ]

    args = mock_exec.call_args.args[0]
    schema_path = args[args.index("--output-schema") + 1]
    assert not Path(schema_path).exists()
    assert captured_schema["properties"]["messages"]["type"] == "string"
    assert args[args.index("resume") + 1] == "previous-codex-thread"
    assert not any("mcp_servers" in str(arg) for arg in args)
    assert [event.type for event in events] == [
        EventType.MESSAGE,
        EventType.MESSAGE,
        EventType.CLIENT_TOOL_CALL,
        EventType.DONE,
    ]
    assert events[0].data["message"]["content"][0]["text"] == response["text"]
    assert events[2].data["tool_input"]["messages"] == [{"version": "v0.9", "updateComponents": {}}]
    assert events[2].data["continuation"] == "terminal"


@pytest.mark.asyncio
async def test_astream_cleans_up_custom_view_schema_when_fdopen_fails(tmp_path):
    schema_path = tmp_path / "custom-view.schema.json"
    schema_fd = None

    def make_schema_file(*args, **kwargs):
        nonlocal schema_fd
        schema_fd = os.open(schema_path, os.O_CREAT | os.O_RDWR)
        return schema_fd, str(schema_path)

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch("mlflow.assistant.providers.codex.tempfile.mkstemp", side_effect=make_schema_file),
        patch("mlflow.assistant.providers.codex.os.fdopen", side_effect=OSError("fdopen failed")),
    ):
        events = [
            event
            async for event in CodexProvider().astream(
                "build a view",
                "http://localhost:5000",
                context={"customTraceView": {"guide": "guide"}},
            )
        ]

    assert schema_fd is not None
    with pytest.raises(OSError, match="Bad file descriptor|The handle is invalid"):
        os.fstat(schema_fd)
    assert not schema_path.exists()
    assert len(events) == 1
    assert events[0].type == EventType.ERROR
    assert "fdopen failed" in events[0].data["error"]


@pytest.mark.asyncio
async def test_astream_cleans_up_custom_view_schema_when_serialization_fails(tmp_path):
    schema_path = tmp_path / "custom-view.schema.json"
    schema_fd = None

    def make_schema_file(*args, **kwargs):
        nonlocal schema_fd
        schema_fd = os.open(schema_path, os.O_CREAT | os.O_RDWR)
        return schema_fd, str(schema_path)

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch("mlflow.assistant.providers.codex.tempfile.mkstemp", side_effect=make_schema_file),
        patch(
            "mlflow.assistant.providers.codex.json.dump",
            side_effect=TypeError("schema serialization failed"),
        ),
    ):
        events = [
            event
            async for event in CodexProvider().astream(
                "build a view",
                "http://localhost:5000",
                context={"customTraceView": {"guide": "guide"}},
            )
        ]

    assert schema_fd is not None
    with pytest.raises(OSError, match="Bad file descriptor|The handle is invalid"):
        os.fstat(schema_fd)
    assert not schema_path.exists()
    assert len(events) == 1
    assert events[0].type == EventType.ERROR
    assert "schema serialization failed" in events[0].data["error"]


@pytest.mark.asyncio
async def test_astream_does_not_retry_invalid_custom_view_transport():
    invalid_response = {
        "type": "render_custom_view",
        "text": "Created the trace summary.",
        "title": "Trace Summary",
        "messages": "not-json",
    }
    process = _mock_process(
        stdout_lines=_make_stdout_lines(
            {"type": "thread.started", "thread_id": "thread-id"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": json.dumps(invalid_response)},
            },
            {"type": "turn.completed"},
        )
    )

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=process,
        ) as mock_exec,
    ):
        events = [
            event
            async for event in CodexProvider().astream(
                "build a view",
                "http://localhost:5000",
                context={"customTraceView": {"guide": "guide"}},
            )
        ]

    mock_exec.assert_called_once()
    errors = [event for event in events if event.type == EventType.ERROR]
    assert len(errors) == 1
    assert "messages must be a JSON-encoded array" in errors[0].data["error"]
    assert errors[0].data["session_id"] == "thread-id"


@pytest.mark.asyncio
async def test_astream_strips_trailing_delimiter_from_complete_custom_view_messages():
    messages = [{"version": "v0.9", "updateComponents": {}}]
    response = {
        "type": "render_custom_view",
        "text": "Created the trace summary.",
        "title": "Trace Summary",
        "messages": f"{json.dumps(messages)}}}",
    }
    process = _mock_process(
        stdout_lines=_make_stdout_lines(
            {"type": "thread.started", "thread_id": "thread-id"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": json.dumps(response)},
            },
            {"type": "turn.completed"},
        )
    )

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=process,
        ) as mock_exec,
    ):
        events = [
            event
            async for event in CodexProvider().astream(
                "build a view",
                "http://localhost:5000",
                context={"customTraceView": {"guide": "guide"}},
            )
        ]

    mock_exec.assert_called_once()
    assert not any(event.type == EventType.ERROR for event in events)
    client_tool_calls = [event for event in events if event.type == EventType.CLIENT_TOOL_CALL]
    assert len(client_tool_calls) == 1
    assert client_tool_calls[0].data["tool_input"]["messages"] == messages


@pytest.mark.asyncio
async def test_astream_forwards_empty_custom_view_messages_for_client_validation():
    response = {
        "type": "render_custom_view",
        "text": "Created the trace summary.",
        "title": "Trace Summary",
        "messages": "[]",
    }

    process = _mock_process(
        stdout_lines=_make_stdout_lines(
            {"type": "thread.started", "thread_id": "thread-id"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": json.dumps(response)},
            },
            {"type": "turn.completed"},
        )
    )

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=process,
        ) as mock_exec,
    ):
        events = [
            event
            async for event in CodexProvider().astream(
                "build a view",
                "http://localhost:5000",
                context={"customTraceView": {"guide": "guide"}},
            )
        ]

    mock_exec.assert_called_once()
    assert not any(event.type == EventType.ERROR for event in events)
    client_tool_calls = [event for event in events if event.type == EventType.CLIENT_TOOL_CALL]
    assert len(client_tool_calls) == 1
    assert client_tool_calls[0].data["tool_input"]["messages"] == []


@pytest.mark.asyncio
async def test_astream_reports_missing_structured_custom_view_response():
    process = _mock_process(
        stdout_lines=_make_stdout_lines(
            {"type": "thread.started", "thread_id": "thread-id"},
            {"type": "turn.completed"},
        )
    )

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=process,
        ),
    ):
        events = [
            event
            async for event in CodexProvider().astream(
                "build a view",
                "http://localhost:5000",
                context={"customTraceView": {"guide": "guide"}},
            )
        ]

    errors = [event for event in events if event.type == EventType.ERROR]
    assert len(errors) == 1
    assert errors[0].data["error"] == "Codex did not return a structured Custom View response"
    assert errors[0].data["session_id"] == "thread-id"


@pytest.mark.asyncio
async def test_astream_includes_model_flag_when_configured(tmp_path):
    config_file = tmp_path / "config.json"
    config_file.write_text('{"providers": {"codex": {"model": "o4-mini"}}}')

    mock_proc = _mock_process()

    clear_config_cache()
    with (
        patch("mlflow.assistant.config.CONFIG_PATH", config_file),
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ) as mock_exec,
    ):
        provider = CodexProvider()
        _ = [e async for e in provider.astream("prompt", "http://localhost:5000")]

    args = mock_exec.call_args[0][0]
    assert "-m" in args
    assert "o4-mini" in args


@pytest.mark.asyncio
async def test_astream_skips_model_flag_when_default(tmp_path):
    config_file = tmp_path / "config.json"
    config_file.write_text('{"providers": {"codex": {"model": "default"}}}')

    mock_proc = _mock_process()

    clear_config_cache()
    with (
        patch("mlflow.assistant.config.CONFIG_PATH", config_file),
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ) as mock_exec,
    ):
        provider = CodexProvider()
        _ = [e async for e in provider.astream("prompt", "http://localhost:5000")]

    args = mock_exec.call_args[0][0]
    assert "-m" not in args


@pytest.mark.asyncio
async def test_astream_sends_prompt_via_stdin():
    mock_proc = _mock_process()

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ) as mock_exec,
    ):
        provider = CodexProvider()
        _ = [e async for e in provider.astream("my question", "http://localhost:5000")]

    stdin_bytes = mock_exec.call_args.kwargs["input_bytes"]
    assert b"<system_instructions>" in stdin_bytes
    assert b"my question" in stdin_bytes


@pytest.mark.asyncio
async def test_astream_omits_system_instructions_on_resume():
    mock_proc = _mock_process()

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ) as mock_exec,
    ):
        provider = CodexProvider()
        _ = [
            e
            async for e in provider.astream(
                "follow up", "http://localhost:5000", session_id="abc-123"
            )
        ]

    stdin_bytes = mock_exec.call_args.kwargs["input_bytes"]
    assert b"<system_instructions>" not in stdin_bytes
    assert b"follow up" in stdin_bytes


@pytest.mark.asyncio
async def test_astream_captures_session_id_from_thread_started():
    stdout_lines = _make_stdout_lines(
        {"type": "thread.started", "thread_id": "abc-123"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "hi"}},
    )
    mock_proc = _mock_process(stdout_lines=stdout_lines)

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ),
    ):
        provider = CodexProvider()
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    done_events = [e for e in events if e.type == EventType.DONE]
    assert len(done_events) == 1
    assert done_events[0].data["session_id"] == "abc-123"


@pytest.mark.asyncio
async def test_astream_resumes_session_when_session_id_provided():
    mock_proc = _mock_process()

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ) as mock_exec,
    ):
        provider = CodexProvider()
        _ = [
            e
            async for e in provider.astream(
                "follow up", "http://localhost:5000", session_id="abc-123"
            )
        ]

    args = mock_exec.call_args[0][0]
    assert "resume" in args
    assert "abc-123" in args
    resume_idx = list(args).index("resume")
    assert args[resume_idx + 1] == "abc-123"


@pytest.mark.asyncio
async def test_astream_saves_and_clears_process_pid():
    mock_proc = _mock_process()
    mock_proc.pid = 12345

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ),
        patch("mlflow.assistant.providers.codex.save_process_pid") as mock_save,
        patch("mlflow.assistant.providers.codex.clear_process_pid") as mock_clear,
    ):
        provider = CodexProvider()
        _ = [
            e
            async for e in provider.astream(
                "hi", "http://localhost:5000", mlflow_session_id="session-xyz"
            )
        ]

    mock_save.assert_called_once_with("session-xyz", 12345)
    mock_clear.assert_called_once_with("session-xyz")


@pytest.mark.asyncio
async def test_astream_ignores_invalid_json_lines():
    valid_item = {
        "type": "item.completed",
        "item": {"type": "agent_message", "text": "valid"},
    }
    stdout_lines = [
        b"not json\n",
        json.dumps(valid_item).encode() + b"\n",
    ]

    mock_proc = _mock_process(stdout_lines=stdout_lines)

    with (
        patch("mlflow.assistant.providers.codex.shutil.which", return_value="/usr/bin/codex"),
        patch(
            "mlflow.assistant.providers.codex.SubprocessLineStream",
            return_value=mock_proc,
        ),
    ):
        provider = CodexProvider()
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    message_events = [e for e in events if e.type == EventType.MESSAGE]
    assert len(message_events) == 1
    assert message_events[0].data["message"]["content"][0]["text"] == "valid"


class _FakeSandboxProcess:
    """Stand-in for mlflow.server.sandbox.SandboxProcess used to drive the sandbox path."""

    def __init__(self, lines, returncode=0, stderr=b"", timed_out=False):
        self._lines = lines
        self._returncode = returncode
        self._stderr = stderr
        self.timed_out = timed_out
        self.container_id = "container-abc"
        self.cleaned_up = False
        self.killed = False

    async def iter_stdout_lines(self):
        for line in self._lines:
            yield line

    async def wait(self):
        return self._returncode

    async def read_stderr(self):
        return self._stderr

    def kill(self):
        self.killed = True

    async def akill(self):
        self.kill()

    def cleanup(self):
        self.cleaned_up = True

    async def aclose(self):
        self.cleanup()


@pytest.mark.asyncio
async def test_astream_uses_sandbox_when_flag_enabled(monkeypatch):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    provider = CodexProvider()
    sentinel = MagicMock(name="sandbox-event")

    async def fake_sandbox(self, *args, **kwargs):
        yield sentinel

    with patch.object(CodexProvider, "_astream_in_sandbox", fake_sandbox):
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    assert events == [sentinel]


@pytest.mark.asyncio
async def test_astream_does_not_use_sandbox_when_flag_off(monkeypatch):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: False)
    provider = CodexProvider()
    with (
        patch.object(CodexProvider, "_astream_in_sandbox") as sandbox,
        patch("mlflow.assistant.providers.codex.shutil.which", return_value=None),
    ):
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    sandbox.assert_not_called()
    # Host path with no CLI installed yields the not-found error.
    assert any(e.type == EventType.ERROR for e in events)


@pytest.mark.asyncio
async def test_astream_in_sandbox_streams_events_and_manages_container(monkeypatch):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    fake = _FakeSandboxProcess(
        lines=_make_stdout_lines(
            {"type": "thread.started", "thread_id": "t1"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "hi"}},
            {"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 5}},
        )
    )
    provider = CodexProvider()
    sid = "11111111-1111-1111-1111-111111111111"
    with (
        patch("mlflow.server.sandbox.start_sandbox_process", return_value=fake) as start,
        patch("mlflow.assistant.providers.codex.SubprocessLineStream") as host_stream,
        patch("mlflow.assistant.providers.codex.save_container_id") as save_cid,
        patch("mlflow.assistant.providers.codex.clear_container_id") as clear_cid,
    ):
        events = [
            e async for e in provider.astream("hi", "http://localhost:5000", mlflow_session_id=sid)
        ]

    start.assert_called_once()
    host_stream.assert_not_called()
    save_cid.assert_called_once_with(sid, "container-abc")
    clear_cid.assert_called_once_with(sid)
    assert fake.cleaned_up is True
    assert events
    assert not any(e.type == EventType.ERROR for e in events)
    # The result event carries the codex thread id as the session id.
    assert any(e.type == EventType.DONE for e in events)


@pytest.mark.asyncio
async def test_astream_in_sandbox_reports_nonzero_exit(monkeypatch):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    fake = _FakeSandboxProcess(lines=[], returncode=2, stderr=b"kaboom")
    provider = CodexProvider()
    with (
        patch("mlflow.server.sandbox.start_sandbox_process", return_value=fake),
        patch("mlflow.assistant.providers.codex.save_container_id"),
        patch("mlflow.assistant.providers.codex.clear_container_id"),
    ):
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    assert any(e.type == EventType.ERROR for e in events)
    assert fake.cleaned_up is True


@pytest.mark.asyncio
async def test_astream_in_sandbox_137_is_interrupted_not_error(monkeypatch):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    # A killed container exits 137 (128 + SIGKILL); it must surface as interrupted, not error.
    fake = _FakeSandboxProcess(lines=[], returncode=137)
    provider = CodexProvider()
    with (
        patch("mlflow.server.sandbox.start_sandbox_process", return_value=fake),
        patch("mlflow.assistant.providers.codex.save_container_id"),
        patch("mlflow.assistant.providers.codex.clear_container_id"),
    ):
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    assert not any(e.type == EventType.ERROR for e in events)
    assert fake.cleaned_up is True


@pytest.mark.asyncio
async def test_astream_in_sandbox_unavailable_surfaces_error(monkeypatch):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    from mlflow.server.sandbox import SandboxUnavailableError

    provider = CodexProvider()
    with patch(
        "mlflow.server.sandbox.start_sandbox_process",
        side_effect=SandboxUnavailableError("no daemon"),
    ):
        events = [e async for e in provider.astream("hi", "http://localhost:5000")]

    assert any(e.type == EventType.ERROR for e in events)


@pytest.mark.asyncio
async def test_astream_in_sandbox_aborts_on_persistent_connection_errors(monkeypatch):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    # codex streams "Reconnecting..." errors forever when it can't reach the API, so the container
    # idle-timeout never fires. Negative no-progress timeout makes the first such error trip the
    # guard deterministically. It must abort with an error rather than hang or reach later output.
    monkeypatch.setattr("mlflow.assistant.providers.codex._CODEX_NO_PROGRESS_TIMEOUT", -1.0)
    fake = _FakeSandboxProcess(
        lines=_make_stdout_lines(
            {"type": "error", "message": "Reconnecting... waiting for network"},
            {"type": "error", "message": "Reconnecting... waiting for network"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "SANDBOX_OK"}},
        )
    )
    provider = CodexProvider()
    with (
        patch("mlflow.server.sandbox.start_sandbox_process", return_value=fake),
        patch("mlflow.assistant.providers.codex.save_container_id"),
        patch("mlflow.assistant.providers.codex.clear_container_id"),
    ):
        events = [e async for e in provider.astream("hi", "http://host.docker.internal:5000")]

    errs = [e for e in events if e.type == EventType.ERROR]
    assert errs
    assert any("stopped after" in e.to_sse_event() for e in errs)
    assert fake.killed is True
    # Aborted before consuming the later agent message.
    assert "SANDBOX_OK" not in "".join(e.to_sse_event() for e in events)


def test_is_available_true_in_sandbox_mode(monkeypatch):
    # With the sandbox enabled the CLI runs in the operator image, not on the host, so the
    # provider is available even when the host binary is absent.
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    with patch("mlflow.assistant.providers.codex.shutil.which", return_value=None):
        assert CodexProvider().is_available() is True


def test_never_allows_remote_access(monkeypatch):
    # The CLI provider is local-only: it authenticates with host-side operator credentials, so it
    # must never serve remote clients, even when sandboxed. Only the Gateway provider serves remote.
    provider = CodexProvider()
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: False)
    assert provider.allows_remote_access is False
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    assert provider.allows_remote_access is False


@pytest.mark.asyncio
async def test_astream_in_sandbox_uses_external_uri_in_prompt(monkeypatch):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    fake = _FakeSandboxProcess(
        lines=_make_stdout_lines({"type": "thread.started", "thread_id": "t1"})
    )
    provider = CodexProvider()
    with (
        patch("mlflow.server.sandbox.start_sandbox_process", return_value=fake) as start,
        patch("mlflow.assistant.providers.codex.save_container_id"),
        patch("mlflow.assistant.providers.codex.clear_container_id"),
    ):
        _ = [e async for e in provider.astream("hi", "http://localhost:5000")]

    kwargs = start.call_args.kwargs
    # The CLI's env is the container-routable host...
    assert kwargs["environment"]["MLFLOW_TRACKING_URI"] == "http://host.docker.internal:5000"
    # ...but the prompt keeps the external URI, since UI links it builds open in the user's browser.
    assert b"localhost:5000" in kwargs["stdin_data"]
    assert b"host.docker.internal" not in kwargs["stdin_data"]


@pytest.mark.asyncio
async def test_astream_in_sandbox_does_not_forward_non_allowlisted_secret(monkeypatch):
    # Only allowlisted vars reach the CLI sandbox env; an arbitrary host secret must not leak in.
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi-super-secret")
    fake = _FakeSandboxProcess(
        lines=_make_stdout_lines({"type": "thread.started", "thread_id": "t1"})
    )
    provider = CodexProvider()
    with (
        patch("mlflow.server.sandbox.start_sandbox_process", return_value=fake) as start,
        patch("mlflow.assistant.providers.codex.save_container_id"),
        patch("mlflow.assistant.providers.codex.clear_container_id"),
    ):
        _ = [e async for e in provider.astream("hi", "http://localhost:5000")]

    env = start.call_args.kwargs["environment"]
    assert env["OPENAI_API_KEY"] == "sk-test"
    assert "DATABRICKS_TOKEN" not in env


async def _capture_sandbox_env(provider):
    """Run one sandboxed turn and return the environment passed to start_sandbox_process."""
    fake = _FakeSandboxProcess(
        lines=_make_stdout_lines({"type": "thread.started", "thread_id": "t1"})
    )
    with (
        patch("mlflow.server.sandbox.start_sandbox_process", return_value=fake) as start,
        patch("mlflow.assistant.providers.codex.save_container_id"),
        patch("mlflow.assistant.providers.codex.clear_container_id"),
    ):
        _ = [e async for e in provider.astream("hi", "http://localhost:5000")]
    return start.call_args.kwargs["environment"]


@pytest.mark.asyncio
async def test_astream_in_sandbox_forwards_registry_uri(monkeypatch):
    # A credential-free registry URI is forwarded (loopback-rewritten); one with embedded
    # credentials is dropped rather than leaked into the container.
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    provider = CodexProvider()

    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "http://localhost:5000")
    env = await _capture_sandbox_env(provider)
    assert env["MLFLOW_REGISTRY_URI"] == "http://host.docker.internal:5000"

    # Userinfo assembled from parts so no literal credential URI is committed to source.
    creds = "u:p"
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", f"postgresql://{creds}@db.internal/registry")
    env = await _capture_sandbox_env(provider)
    assert "MLFLOW_REGISTRY_URI" not in env


@pytest.mark.parametrize(
    ("codex_key", "openai_key", "expected_codex_key"),
    [
        # `codex exec` reads CODEX_API_KEY, so a server with only OPENAI_API_KEY still
        # authenticates.
        (None, "sk-openai", "sk-openai"),
        ("", "sk-openai", "sk-openai"),
        ("sk-codex", "sk-openai", "sk-codex"),
        ("sk-codex", None, "sk-codex"),
        (None, None, None),
    ],
)
@pytest.mark.asyncio
async def test_astream_in_sandbox_sets_codex_api_key(
    monkeypatch, codex_key, openai_key, expected_codex_key
):
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    for name, value in [("CODEX_API_KEY", codex_key), ("OPENAI_API_KEY", openai_key)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    env = await _capture_sandbox_env(CodexProvider())
    assert env.get("CODEX_API_KEY") == expected_codex_key
    assert env.get("OPENAI_API_KEY") == (openai_key or None)


@pytest.mark.asyncio
async def test_astream_in_sandbox_rewrites_loopback_base_url(monkeypatch):
    # A loopback OPENAI_BASE_URL is rewritten so the CLI can reach the host from the container;
    # the API key passes through unchanged.
    monkeypatch.setattr("mlflow.assistant.providers.codex.assistant_sandbox_enabled", lambda: True)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:4000/v1")
    env = await _capture_sandbox_env(CodexProvider())
    assert env["OPENAI_BASE_URL"] == "http://host.docker.internal:4000/v1"
    assert env["OPENAI_API_KEY"] == "sk-test"
