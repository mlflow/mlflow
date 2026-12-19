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
    assert trajectory["first_step_id"] == 1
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


def _texts(steps: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [(s["source"], s["content"][0]["text"]) for s in steps]


def _user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def _assistant(text: str) -> dict[str, str]:
    return {"role": "assistant", "content": text}


def test_new_user_turn_kept_when_later_prompt_is_shorter():
    with mlflow.start_span("agent", span_type=SpanType.AGENT):
        _log_llm_span([_SYSTEM, _user("q1")], _chat_completion("a1"))
        _log_llm_span([_SYSTEM, _user("q1"), _assistant("a1"), _user("q2")], _chat_completion("a2"))
        _log_llm_span([_SYSTEM, _user("summary"), _user("q3")], _chat_completion("a3"))

    steps = _steps(trace_to_atif_records(get_traces()[0]))

    assert _texts(steps) == [
        ("user", "q1"),
        ("agent", "a1"),
        ("user", "q2"),
        ("agent", "a2"),
        ("user", "summary"),
        ("user", "q3"),
        ("agent", "a3"),
    ]
    assert [s["step_id"] for s in steps] == list(range(1, 8))


def test_prompt_history_is_exported_as_copied_context():
    history = [_SYSTEM, _user("hi"), _assistant("hello!"), _user("weather?")]
    with mlflow.start_span("agent", span_type=SpanType.AGENT):
        _log_llm_span(history, _chat_completion("sunny"))

    records = trace_to_atif_records(get_traces()[0])

    steps = _steps(records)
    assert _texts(steps) == [
        ("user", "hi"),
        ("agent", "hello!"),
        ("user", "weather?"),
        ("agent", "sunny"),
    ]
    assert [s.get("original_trajectory_id") for s in steps] == [
        "(unknown)",
        "(unknown)",
        None,
        None,
    ]
    assert steps[1]["extensions"] == {"com.harborframework.v1": {"llm_call_count": 0}}


def test_dynamic_system_prompt_does_not_recopy_history():
    turns = [_user("q1"), _assistant("a1"), _user("q2"), _assistant("a2"), _user("q3")]
    with mlflow.start_span("agent", span_type=SpanType.AGENT):
        for day, end in [(1, 1), (2, 3), (3, 5)]:
            _log_llm_span(
                [{"role": "system", "content": f"Today is day {day}."}, *turns[:end]],
                _chat_completion(f"a{day}"),
            )

    records = trace_to_atif_records(get_traces()[0])

    steps = _steps(records)
    assert _texts(steps) == [
        ("user", "q1"),
        ("agent", "a1"),
        ("user", "q2"),
        ("agent", "a2"),
        ("user", "q3"),
        ("agent", "a3"),
    ]
    assert all("original_trajectory_id" not in s for s in steps)
    assert _trajectory(records)["trajectory"]["agent"]["system_instructions"] == "Today is day 1."
    assert steps[3]["extensions"]["org.mlflow.span"]["system_instructions"] == "Today is day 2."


@pytest.mark.parametrize(
    "side_call",
    [
        [_user("q1"), _assistant("a1"), _user("Write a title.")],
        [_user("Summarize: q1 a1")],
    ],
)
def test_side_call_does_not_duplicate_conversation(side_call):
    with mlflow.start_span("agent", span_type=SpanType.AGENT):
        _log_llm_span([_user("q1")], _chat_completion("a1"))
        _log_llm_span(side_call, _chat_completion("side"))
        _log_llm_span([_user("q1"), _assistant("a1"), _user("q2")], _chat_completion("a2"))

    texts = _texts(_steps(trace_to_atif_records(get_traces()[0])))

    assert texts == [
        ("user", "q1"),
        ("agent", "a1"),
        (side_call[-1]["role"], side_call[-1]["content"]),
        ("agent", "side"),
        ("user", "q2"),
        ("agent", "a2"),
    ]


def test_sliding_window_does_not_duplicate_conversation():
    with mlflow.start_span("agent", span_type=SpanType.AGENT):
        _log_llm_span([_user("q1")], _chat_completion("a1"))
        _log_llm_span([_user("q1"), _assistant("a1"), _user("q2")], _chat_completion("a2"))
        _log_llm_span(
            [_assistant("a1"), _user("q2"), _assistant("a2"), _user("q3")], _chat_completion("a3")
        )

    texts = _texts(_steps(trace_to_atif_records(get_traces()[0])))

    assert texts == [
        ("user", "q1"),
        ("agent", "a1"),
        ("user", "q2"),
        ("agent", "a2"),
        ("user", "q3"),
        ("agent", "a3"),
    ]
