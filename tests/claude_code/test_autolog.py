import asyncio
import sys
from unittest.mock import MagicMock, patch

import pytest
from anyio import ClosedResourceError
from claude_agent_sdk import ClaudeSDKClient
from claude_agent_sdk.types import (
    AssistantMessage,
    ResultMessage,
    SystemMessage,
    TextBlock,
    UserMessage,
)

import mlflow.anthropic
from mlflow.anthropic.autolog import patched_claude_sdk_init

_UNSENT_PROMPT = "Unsent prompt"
_STREAM_END = object()


def test_anthropic_autolog_without_claude_sdk():
    sys.modules.pop("claude_agent_sdk", None)

    with (
        patch.dict(
            "sys.modules",
            {
                "anthropic": MagicMock(__version__="0.35.0"),
                "anthropic.resources": MagicMock(Messages=MagicMock, AsyncMessages=MagicMock),
            },
        ),
        patch("mlflow.anthropic.safe_patch"),
    ):
        mlflow.anthropic.autolog()


def test_patched_claude_sdk_init_wraps_receive_messages():
    mock_self = MagicMock()

    async def fake_receive_messages():
        yield "msg1"

    mock_self.receive_messages = fake_receive_messages
    original_init = MagicMock()
    patched_claude_sdk_init(original_init, mock_self)

    original_init.assert_called_once_with(mock_self)
    assert mock_self.receive_messages is not fake_receive_messages


def test_patched_claude_sdk_init_forwards_transport(monkeypatch: pytest.MonkeyPatch):
    original_init = MagicMock(wraps=ClaudeSDKClient.__init__)

    def init(self, *args, **kwargs):
        patched_claude_sdk_init(original_init, self, *args, **kwargs)

    monkeypatch.setattr(ClaudeSDKClient, "__init__", init)
    transport = MagicMock()
    client = ClaudeSDKClient(transport=transport)

    original_init.assert_called_once_with(client, transport=transport)
    assert {"query", "connect", "receive_messages"} <= vars(client).keys()


def _result_message(input_tokens, output_tokens):
    return ResultMessage(
        subtype="success",
        duration_ms=1000,
        duration_api_ms=800,
        is_error=False,
        num_turns=1,
        session_id="s",
        usage={"input_tokens": input_tokens, "output_tokens": output_tokens},
    )


def _answer(text, input_tokens, output_tokens):
    return [
        AssistantMessage(content=[TextBlock(text=text)], model="claude-sonnet-4-20250514"),
        _result_message(input_tokens, output_tokens),
    ]


def _fake_client(replies=None):
    """
    Returns a real ``ClaudeSDKClient`` that talks to an in-memory queue instead of the CLI, and
    that queue. The SDK's own ``receive_response()`` then reads through the patched
    ``receive_messages()``, as it does in production.

    The n-th prompt sent is answered with ``replies[n]``, a list of messages to emit. An
    exception in that list makes the message stream raise it, and ``_STREAM_END`` ends the stream.
    Connecting starts a new message stream: unread messages of the previous one are gone, and
    reading a stream opened on the previous connection raises ``ClosedResourceError``.
    """
    client = ClaudeSDKClient()
    inbox = asyncio.Queue()
    replies = iter(replies or [_answer("4", 100, 5), _answer("6", 150, 7)])
    connections = 0

    async def fake_connect(*args, **kwargs):
        nonlocal connections
        connections += 1
        while not inbox.empty():
            inbox.get_nowait()

    async def fake_disconnect():
        pass

    def send(content):
        if content == _UNSENT_PROMPT:
            raise ConnectionError("write failed")
        for msg in next(replies):
            inbox.put_nowait(msg)

    async def fake_query(prompt, *args, **kwargs):
        if isinstance(prompt, str):
            send(prompt)
        else:
            async for item in prompt:
                send(item["message"]["content"])

    async def fake_receive_messages():
        connection = connections
        while True:
            if connection != connections:
                raise ClosedResourceError("connection closed")
            msg = await inbox.get()
            if msg is _STREAM_END:
                return
            if isinstance(msg, Exception):
                raise msg
            yield msg

    client.connect = fake_connect
    client.disconnect = fake_disconnect
    client.query = fake_query
    client.receive_messages = fake_receive_messages
    patched_claude_sdk_init(MagicMock(), client)
    return client, inbox


def _user_message(content):
    return {"type": "user", "message": {"role": "user", "content": content}}


def _prompts(turn):
    return [msg.content for msg in turn if isinstance(msg, UserMessage)]


@pytest.fixture
def mock_process():
    with (
        patch("mlflow.utils.autologging_utils.autologging_is_disabled", return_value=False),
        patch("mlflow.claude_code.tracing.process_sdk_messages") as mock,
    ):
        yield mock


@pytest.mark.asyncio
async def test_receive_response_builds_trace(mock_process):
    client, inbox = _fake_client()
    messages = [
        UserMessage(content="Hello"),
        AssistantMessage(content=[TextBlock(text="Hi!")], model="claude-sonnet-4-20250514"),
        _result_message(100, 20),
    ]
    for msg in messages:
        inbox.put_nowait(msg)

    [msg async for msg in client.receive_response()]

    mock_process.assert_called_once()
    assert mock_process.call_args.args[0] == messages


@pytest.mark.asyncio
async def test_query_captures_async_generator_prompt(mock_process):
    client, _ = _fake_client()

    async def prompt_generator():
        yield _user_message("Hello from generator")

    await client.query(prompt_generator())
    [msg async for msg in client.receive_response()]

    mock_process.assert_called_once()
    assert _prompts(mock_process.call_args.args[0]) == ["Hello from generator"]


@pytest.mark.asyncio
async def test_receive_response_skips_when_autologging_disabled():
    client, _ = _fake_client()

    with (
        patch("mlflow.utils.autologging_utils.autologging_is_disabled", return_value=True),
        patch("mlflow.claude_code.tracing.process_sdk_messages") as mock_process,
    ):
        await client.query("What is 2 + 2?")
        [msg async for msg in client.receive_response()]

    mock_process.assert_not_called()


@pytest.mark.asyncio
async def test_receive_response_traces_each_turn_separately(mock_process):
    client, _ = _fake_client()

    for prompt in ["What is 2 + 2?", "And 3 + 3?"]:
        await client.query(prompt)
        [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert len(first_turn) == 3
    assert first_turn[0].content == "What is 2 + 2?"
    assert first_turn[1].content[0].text == "4"
    assert first_turn[2].usage == {"input_tokens": 100, "output_tokens": 5}
    assert len(second_turn) == 3
    assert second_turn[0].content == "And 3 + 3?"
    assert second_turn[1].content[0].text == "6"
    assert second_turn[2].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_receive_response_left_at_result_message_is_traced(mock_process):
    client, _ = _fake_client()

    await client.query("What is 2 + 2?")
    first_stream = client.receive_response()
    async for msg in first_stream:
        if isinstance(msg, ResultMessage):
            break

    # Send the next query before the first stream is closed
    await client.query("And 3 + 3?")
    await first_stream.aclose()
    [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert _prompts(first_turn) == ["What is 2 + 2?"]
    assert first_turn[-1].usage == {"input_tokens": 100, "output_tokens": 5}
    assert _prompts(second_turn) == ["And 3 + 3?"]
    assert second_turn[-1].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_receive_response_traces_each_turn_from_one_async_generator_prompt(mock_process):
    client, _ = _fake_client()
    first_turn_done = asyncio.Event()

    async def prompt_generator():
        yield _user_message("What is 2 + 2?")
        await first_turn_done.wait()
        yield _user_message("And 3 + 3?")

    query_task = asyncio.create_task(client.query(prompt_generator()))
    [msg async for msg in client.receive_response()]
    first_turn_done.set()
    [msg async for msg in client.receive_response()]
    await query_task

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert _prompts(first_turn) == ["What is 2 + 2?"]
    assert first_turn[-1].usage == {"input_tokens": 100, "output_tokens": 5}
    assert _prompts(second_turn) == ["And 3 + 3?"]
    assert second_turn[-1].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_receive_response_assigns_queued_async_generator_prompts_to_their_turns(
    mock_process,
):
    client, _ = _fake_client()

    async def prompt_generator():
        yield _user_message("What is 2 + 2?")
        yield _user_message("And 3 + 3?")

    # Both prompts are sent before the first response is consumed
    await client.query(prompt_generator())
    [msg async for msg in client.receive_response()]
    [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert _prompts(first_turn) == ["What is 2 + 2?"]
    assert first_turn[-1].usage == {"input_tokens": 100, "output_tokens": 5}
    assert _prompts(second_turn) == ["And 3 + 3?"]
    assert second_turn[-1].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_receive_response_pairs_prompt_sent_after_startup_messages(mock_process):
    client, inbox = _fake_client()

    # The CLI emits SessionStart hook events before the first prompt is sent
    inbox.put_nowait(SystemMessage(subtype="hook_started", data={}))
    startup_message_seen = asyncio.Event()

    async def read_first_turn():
        async for _ in client.receive_response():
            startup_message_seen.set()

    # The response stream is already being read when the first prompt is sent
    reader = asyncio.create_task(read_first_turn())
    await asyncio.wait_for(startup_message_seen.wait(), timeout=5)
    await client.query("What is 2 + 2?")
    await asyncio.wait_for(reader, timeout=5)
    await client.query("And 3 + 3?")
    [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert _prompts(first_turn) == ["What is 2 + 2?"]
    assert first_turn[-1].usage == {"input_tokens": 100, "output_tokens": 5}
    assert _prompts(second_turn) == ["And 3 + 3?"]
    assert second_turn[-1].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_turn_read_with_receive_messages_is_traced(mock_process):
    client, _ = _fake_client()

    await client.query("What is 2 + 2?")
    async for msg in client.receive_messages():
        if isinstance(msg, ResultMessage):
            break
    await client.query("And 3 + 3?")
    [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert _prompts(first_turn) == ["What is 2 + 2?"]
    assert first_turn[-1].usage == {"input_tokens": 100, "output_tokens": 5}
    assert _prompts(second_turn) == ["And 3 + 3?"]
    assert second_turn[-1].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_turn_read_after_timed_out_read_is_traced(mock_process):
    # The first prompt's answer arrives only after a read of it has timed out
    client, inbox = _fake_client([[], _answer("6", 150, 7)])

    await client.query("What is 2 + 2?")
    with pytest.raises(TimeoutError):  # noqa: PT011
        await asyncio.wait_for(anext(client.receive_response()), timeout=0.01)
    for msg in _answer("4", 100, 5):
        inbox.put_nowait(msg)
    [msg async for msg in client.receive_response()]
    await client.query("And 3 + 3?")
    [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert _prompts(first_turn) == ["What is 2 + 2?"]
    assert first_turn[-1].usage == {"input_tokens": 100, "output_tokens": 5}
    assert _prompts(second_turn) == ["And 3 + 3?"]
    assert second_turn[-1].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_turn_read_across_two_streams_is_traced_once(mock_process):
    client, _ = _fake_client()

    await client.query("What is 2 + 2?")
    first_stream = client.receive_response()
    await anext(first_stream)
    # Leave the stream before the ResultMessage, then read the rest of the turn
    await first_stream.aclose()
    [msg async for msg in client.receive_response()]

    mock_process.assert_called_once()
    turn = mock_process.call_args.args[0]
    assert len(turn) == 3
    assert turn[0].content == "What is 2 + 2?"
    assert turn[1].content[0].text == "4"
    assert turn[2].usage == {"input_tokens": 100, "output_tokens": 5}


@pytest.mark.asyncio
async def test_unfinished_turn_does_not_leak_into_next_connection(mock_process):
    client, _ = _fake_client()

    async with client:
        await client.query("What is 2 + 2?")
        stream = client.receive_response()
        await anext(stream)
        # Leave the stream before the ResultMessage, then disconnect mid-turn
        await stream.aclose()

    async with client:
        await client.query("And 3 + 3?")
        [msg async for msg in client.receive_response()]

    mock_process.assert_called_once()
    turn = mock_process.call_args.args[0]
    assert len(turn) == 3
    assert turn[0].content == "And 3 + 3?"
    assert turn[1].content[0].text == "6"
    assert turn[2].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_stream_of_previous_connection_keeps_next_connection_prompt(mock_process):
    client, _ = _fake_client()

    async with client:
        await client.query("What is 2 + 2?")
        old_stream = client.receive_response()
        await anext(old_stream)

    async with client:
        await client.query("And 3 + 3?")
        # Reading the previous connection's stream fails, which must not drop the new prompt
        with pytest.raises(ClosedResourceError, match="connection closed"):
            await anext(old_stream)
        [msg async for msg in client.receive_response()]

    mock_process.assert_called_once()
    turn = mock_process.call_args.args[0]
    assert len(turn) == 3
    assert turn[0].content == "And 3 + 3?"
    assert turn[1].content[0].text == "6"
    assert turn[2].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_failed_message_stream_drops_its_prompt(mock_process):
    client, _ = _fake_client([[ConnectionError("stream failed")], _answer("6", 150, 7)])

    await client.query("What is 2 + 2?")
    with pytest.raises(ConnectionError, match="stream failed"):
        [msg async for msg in client.receive_response()]
    await client.query("And 3 + 3?")
    [msg async for msg in client.receive_response()]

    mock_process.assert_called_once()
    second_turn = mock_process.call_args.args[0]
    assert len(second_turn) == 3
    assert second_turn[0].content == "And 3 + 3?"
    assert second_turn[2].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_ended_message_stream_drops_its_prompt(mock_process):
    client, _ = _fake_client([[_STREAM_END], _answer("6", 150, 7)])

    await client.query("What is 2 + 2?")
    assert [msg async for msg in client.receive_response()] == []
    await client.query("And 3 + 3?")
    [msg async for msg in client.receive_response()]

    mock_process.assert_called_once()
    second_turn = mock_process.call_args.args[0]
    assert len(second_turn) == 3
    assert second_turn[0].content == "And 3 + 3?"
    assert second_turn[2].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_turn_cut_short_by_stream_end_is_traced(mock_process):
    partial = AssistantMessage(content=[TextBlock(text="4")], model="claude-sonnet-4-20250514")
    client, _ = _fake_client([[partial, _STREAM_END], _answer("6", 150, 7)])

    await client.query("What is 2 + 2?")
    assert [msg async for msg in client.receive_response()] == [partial]
    await client.query("And 3 + 3?")
    [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert first_turn == [UserMessage(content="What is 2 + 2?"), partial]
    assert _prompts(second_turn) == ["And 3 + 3?"]
    assert second_turn[-1].usage == {"input_tokens": 150, "output_tokens": 7}


@pytest.mark.asyncio
async def test_stream_end_without_turn_in_progress_is_not_traced(mock_process):
    client, inbox = _fake_client()
    # e.g. hook events that arrive when no prompt has been sent
    inbox.put_nowait(SystemMessage(subtype="hook_started", data={}))
    inbox.put_nowait(_STREAM_END)

    [msg async for msg in client.receive_response()]

    mock_process.assert_not_called()


@pytest.mark.asyncio
async def test_query_failure_drops_its_prompt(mock_process):
    client, _ = _fake_client()

    with pytest.raises(ConnectionError, match="write failed"):
        await client.query(_UNSENT_PROMPT)
    await client.query("What is 2 + 2?")
    [msg async for msg in client.receive_response()]
    await client.query("And 3 + 3?")
    [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert _prompts(first_turn) == ["What is 2 + 2?"]
    assert _prompts(second_turn) == ["And 3 + 3?"]


@pytest.mark.asyncio
async def test_query_failure_drops_unsent_async_generator_prompt(mock_process):
    client, _ = _fake_client()

    async def prompt_generator():
        yield _user_message("What is 2 + 2?")
        yield _user_message(_UNSENT_PROMPT)

    with pytest.raises(ConnectionError, match="write failed"):
        await client.query(prompt_generator())
    [msg async for msg in client.receive_response()]
    await client.query("And 3 + 3?")
    [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert _prompts(first_turn) == ["What is 2 + 2?"]
    assert _prompts(second_turn) == ["And 3 + 3?"]


@pytest.mark.asyncio
@pytest.mark.parametrize("blank_content", ["   ", [{"type": "image"}]])
async def test_receive_response_keeps_turns_aligned_after_prompt_without_text(
    mock_process, blank_content
):
    client, _ = _fake_client()

    async def prompt_generator():
        yield _user_message(blank_content)
        yield _user_message("And 3 + 3?")

    await client.query(prompt_generator())
    [msg async for msg in client.receive_response()]
    [msg async for msg in client.receive_response()]

    assert mock_process.call_count == 2
    first_turn, second_turn = (c.args[0] for c in mock_process.call_args_list)
    assert _prompts(first_turn) == []
    assert _prompts(second_turn) == ["And 3 + 3?"]
    assert second_turn[-1].usage == {"input_tokens": 150, "output_tokens": 7}
