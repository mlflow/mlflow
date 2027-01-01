from typing import Any

import pytest

import mlflow
from mlflow.entities import SpanType, Trace
from mlflow.tracing.atif.exporter import (
    trace_to_atif_records,
)
from mlflow.tracing.constant import SpanAttributeKey

from tests.tracing.helper import get_traces

_SYSTEM = {"role": "system", "content": "You are helpful."}
_USER = {"role": "user", "content": "Weather in Tokyo?"}


def _chat_completion(content: str, response_id="resp") -> dict[str, Any]:
    message = {"role": "assistant", "content": content}
    return {"id": response_id, "choices": [{"message": message}]}


def _log_llm_span(messages, outputs, name="chat", fmt="openai"):
    with mlflow.start_span(name, span_type=SpanType.CHAT_MODEL) as span:
        span.set_inputs({"model": "gpt-5", "messages": messages})
        attributes = {
            SpanAttributeKey.MESSAGE_FORMAT: fmt,
            SpanAttributeKey.MODEL: "gpt-5",
            SpanAttributeKey.MODEL_PROVIDER: "openai",
        }
        span.set_attributes(attributes)
        span.set_outputs(outputs)


def _log_chat_agent_trace() -> Trace:
    followup = {"role": "user", "content": "And tomorrow?"}
    with mlflow.start_span("weather_agent", span_type=SpanType.AGENT) as root:
        root.set_inputs({"messages": [_SYSTEM, _USER]})
        mlflow.update_current_trace(
            metadata={"mlflow.trace.session": "session-1", "mlflow.trace.user": "alice"}
        )
        _log_llm_span(
            [_SYSTEM, _USER],
            _chat_completion("It is sunny.", response_id="resp_1"),
        )
        _log_llm_span(
            [_SYSTEM, _USER, {"role": "assistant", "content": "It is sunny."}, followup],
            _chat_completion("Rain tomorrow.", response_id="resp_2"),
        )
        root.set_outputs("Rain tomorrow.")
    return get_traces()[0]


def _steps(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r["step"] for r in records if r["type"] == "step"]


def _trajectory(records: list[dict[str, Any]]) -> dict[str, Any]:
    return next(r for r in records if r["type"] == "trajectory")


def test_chat_agent_trace():
    trace = _log_chat_agent_trace()
    records = trace_to_atif_records(trace)

    assert [r["type"] for r in records] == ["meta", "trajectory", "step", "step", "step", "step"]
    assert records[0]["meta"]["schema_version"] == "ATIF-v2.0"
    assert records[0]["meta"]["document_type"] == "trajectories"

    trajectory_record = _trajectory(records)
    assert trajectory_record["trajectory_id"] == trace.info.trace_id
    assert trajectory_record["session_id"] == "session-1"
    trajectory = trajectory_record["trajectory"]
    assert trajectory["agent"] == {
        "name": "weather_agent",
        "model": {"name": "gpt-5", "provider": "openai"},
        "system_instructions": "You are helpful.",
    }
    assert trajectory["status"] == "completed"
    assert trajectory["principal"] == {"identifier": "alice"}
    assert trajectory["step_count"] == 4
    assert trajectory["extensions"]["org.mlflow.trace"]["trace_id"] == trace.info.trace_id

    user, answer, followup, final_answer = _steps(records)
    assert user == {
        "step_id": 1,
        "source": "user",
        "content": [{"type": "text", "text": "Weather in Tokyo?"}],
    }
    assert answer["source"] == "agent"
    assert answer["stop_reason"] == "completed"
    assert answer["content"] == [{"type": "text", "text": "It is sunny."}]
    assert answer["extensions"]["org.mlflow.span"]["span_type"] == SpanType.CHAT_MODEL
    assert followup["content"] == [{"type": "text", "text": "And tomorrow?"}]
    assert final_answer["content"] == [{"type": "text", "text": "Rain tomorrow."}]
    assert [s["step_id"] for s in (user, answer, followup, final_answer)] == [1, 2, 3, 4]


_ROLES = {"s": "system", "u": "user", "a": "assistant"}


def _content(text: str) -> str | list[dict[str, Any]]:
    text, _, image = text.partition("+")
    if not image:
        return text
    url = {"url": f"data:image/png;base64,{image}"}
    return [{"type": "text", "text": text}, {"type": "image_url", "image_url": url}]


def _export_calls(calls: list[tuple[str, Any]]) -> str:
    # Calls are ("u:q1|a:a1|u:q2", answer); "u:text+<base64>" adds an image, a non-str answer is
    # logged as raw outputs. Returns the steps in that shorthand, "*" marking copied context.
    with mlflow.start_span("agent", span_type=SpanType.AGENT):
        for prompt, answer in calls:
            messages = [
                {"role": _ROLES[m[0]], "content": _content(m[2:])} for m in prompt.split("|")
            ]
            _log_llm_span(messages, _chat_completion(answer) if isinstance(answer, str) else answer)
    steps = _steps(trace_to_atif_records(get_traces()[0]))
    texts = [(s["source"][0], s.get("content", [{}])[0].get("text", ""), s) for s in steps]
    return " ".join(
        f"{src}:{text}{'*' * ('original_trajectory_id' in s)}" for src, text, s in texts
    )


# Rule 1: a prompt message is skipped only when the prompt extends an earlier call's complete
# messages and output; a duplicated step is better than a lost one.
@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        ([("u:q1", "a1"), ("u:q1|a:a1|u:q2", "a2")], "u:q1 a:a1 u:q2 a:a2"),
        (
            [("u:q1", "a1"), ("u:q1|a:a1|u:title?", "t"), ("u:q1|a:a1|u:q2", "a2")],
            "u:q1 a:a1 u:title? a:t u:q2 a:a2",
        ),
        (
            [("s:sys|u:q1", "a1"), ("s:sys|u:q1|a:a1|u:q2", "a2"), ("s:sys|u:sum|u:q3", "a3")],
            "u:q1 a:a1 u:q2 a:a2 u:sum u:q3 a:a3",
        ),
        (
            [("u:q1", "a1"), ("u:q1|a:a1|u:continue", "a2"), ("u:sum|u:continue", "a3")],
            "u:q1 a:a1 u:continue a:a2 u:sum u:continue a:a3",
        ),
        ([("u:hello|u:q1", "a1"), ("u:hello|u:q2", "a2")], "u:hello u:q1 a:a1 u:hello u:q2 a:a2"),
        ([("u:see+aGVsbG8=", "red"), ("u:see+d29ybGQ=", "blue")], "u:see a:red u:see a:blue"),
        ([("u:ok", None), ("u:hi", "A2"), ("u:ok", "A3")], "u:ok a: u:hi a:A2 u:ok a:A3"),
        ([("u:ok", {"bad": 1}), ("u:hi", "A2"), ("u:ok", "A3")], "u:ok a: u:hi a:A2 u:ok a:A3"),
        ([("s:sys|u:hi|a:hello!|u:weather?", "sunny")], "u:hi* a:hello!* u:weather? a:sunny"),
        (
            [("u:q1", "a1"), ("u:q1|a:a1|u:q2", "a2"), ("u:q1!|a:a1|u:q2|a:a2|u:q3", "a3")],
            "u:q1 a:a1 u:q2 a:a2 u:q1!* a:a1* u:q2* a:a2* u:q3 a:a3",
        ),
    ],
)
def test_history_never_drops_unproven_repeats(calls, expected):
    assert _export_calls(calls) == expected


# Rule 2: only an identical repeat of the previous call's prompt is a retry. Its user turn is
# exported once and both answers are kept, so every LLM call stays in the trajectory.
@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        ([("u:ok", "A1"), ("u:ok", "A2")], "u:ok a:A1 a:A2"),
        (
            [("u:q1", "a1"), ("u:q1|a:a1|u:q2", "a2"), ("u:q1|a:a1|u:q2", "a2b")],
            "u:q1 a:a1 u:q2 a:a2 a:a2b",
        ),
        (
            [("s:sys|u:ok", "A1"), ("s:sys|u:hi", "A2"), ("s:sys|u:ok", "A3")],
            "u:ok a:A1 u:hi a:A2 u:ok a:A3",
        ),
    ],
    ids=["retry", "retry-with-history", "repeat-after-other-prompt"],
)
def test_retry_is_only_a_repeat_of_the_previous_prompt(calls, expected):
    assert _export_calls(calls) == expected


# Sliding windows: a prompt starting with the end of the conversation so far continues it.
@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        (
            [("u:q1", "a1"), ("u:q1|a:a1|u:q2", "a2"), ("a:a1|u:q2|a:a2|u:q3", "a3")],
            "u:q1 a:a1 u:q2 a:a2 u:q3 a:a3",
        ),
        (
            [("s:d1|u:q1", "a1"), ("s:d2|u:q1|a:a1|u:q2", "a2"), ("s:d3|a:a2|u:q3", "a3")],
            "u:q1 a:a1 u:q2 a:a2 u:q3 a:a3",
        ),
    ],
    ids=["window", "window-with-new-system-prompt"],
)
def test_sliding_window_continues_the_conversation(calls, expected):
    assert _export_calls(calls) == expected
