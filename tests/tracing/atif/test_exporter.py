import json
from typing import Any

import pytest

import mlflow
from mlflow.entities import SpanType, Trace
from mlflow.tracing.atif.exporter import (
    _format_time_ns,
    dumps_atif_records,
    trace_to_atif_records,
)
from mlflow.tracing.constant import SpanAttributeKey

from tests.tracing.helper import get_traces

_SYSTEM = {"role": "system", "content": "You are helpful."}
_USER = {"role": "user", "content": "Weather in Tokyo?"}


def _chat_completion(content: str, response_id="resp") -> dict[str, Any]:
    message = {"role": "assistant", "content": content}
    return {"id": response_id, "choices": [{"message": message}]}


def _log_llm_span(messages, outputs, usage=None, cost=None, name="chat", fmt="openai", error=None):
    with mlflow.start_span(name, span_type=SpanType.CHAT_MODEL) as span:
        span.set_inputs({"model": "gpt-5", "messages": messages})
        attributes = {
            SpanAttributeKey.MESSAGE_FORMAT: fmt,
            SpanAttributeKey.MODEL: "gpt-5",
            SpanAttributeKey.MODEL_PROVIDER: "openai",
        }
        if usage:
            attributes[SpanAttributeKey.CHAT_USAGE] = usage
        if cost:
            attributes[SpanAttributeKey.LLM_COST] = cost
        span.set_attributes(attributes)
        if error:
            raise error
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
            usage={
                "input_tokens": 120,
                "output_tokens": 20,
                "total_tokens": 140,
                "cache_read_input_tokens": 100,
            },
            cost={"input_cost": 0.001, "output_cost": 0.002, "total_cost": 0.003},
        )
        _log_llm_span(
            [_SYSTEM, _USER, {"role": "assistant", "content": "It is sunny."}, followup],
            _chat_completion("Rain tomorrow.", response_id="resp_2"),
            usage={"input_tokens": 160, "output_tokens": 10, "total_tokens": 170},
            cost={"input_cost": 0.001, "output_cost": 0.001, "total_cost": 0.002},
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
    assert answer["metrics"]["input_tokens"] == 120
    assert answer["metrics"]["output_tokens"] == 20
    assert answer["metrics"]["cache_read_tokens"] == 100
    assert answer["metrics"]["cost_usd"] == 0.003
    assert answer["metrics"]["cost_source"] == "estimated"
    assert answer["metrics"]["response_id"] == "resp_1"
    assert answer["extensions"]["org.mlflow.span"]["span_type"] == SpanType.CHAT_MODEL
    assert followup["content"] == [{"type": "text", "text": "And tomorrow?"}]
    assert final_answer["content"] == [{"type": "text", "text": "Rain tomorrow."}]
    assert [s["step_id"] for s in (user, answer, followup, final_answer)] == [1, 2, 3, 4]

    final_metrics = trajectory["final_metrics"]
    assert final_metrics["total_steps"] == 4
    assert final_metrics["total_llm_calls"] == 2
    assert final_metrics["total_input_tokens"] == 280
    assert final_metrics["total_output_tokens"] == 30
    assert final_metrics["total_cache_read_tokens"] == 100
    assert final_metrics["total_cost_usd"] == pytest.approx(0.005)
    assert final_metrics["total_duration_ms"] == trace.info.execution_duration


def test_failed_llm_call_and_trace():
    with pytest.raises(ValueError, match="rate limited"):
        with mlflow.start_span("agent", span_type=SpanType.AGENT):
            _log_llm_span([_USER], None, error=ValueError("rate limited"))

    records = trace_to_atif_records(get_traces()[0])

    trajectory = _trajectory(records)["trajectory"]
    assert trajectory["status"] == "failed"
    assert trajectory["error"] == {"code": "ValueError", "message": "rate limited"}
    [_, step] = _steps(records)
    assert step["stop_reason"] == "errored"
    assert step["error"] == {"code": "ValueError", "message": "rate limited"}


def test_total_cost_omitted_when_any_llm_call_lacks_cost():
    with mlflow.start_span("agent", span_type=SpanType.AGENT):
        _log_llm_span([_USER], _chat_completion("a"), cost={"total_cost": 0.1})
        _log_llm_span([_USER], _chat_completion("b"))

    final_metrics = _trajectory(trace_to_atif_records(get_traces()[0]))["trajectory"][
        "final_metrics"
    ]

    assert "total_cost_usd" not in final_metrics
    assert final_metrics["total_llm_calls"] == 2


def test_trace_without_llm_spans_has_no_steps():
    with mlflow.start_span("plain_function") as span:
        span.set_inputs({"x": 1})
        span.set_outputs(2)

    trajectory = _trajectory(trace_to_atif_records(get_traces()[0]))["trajectory"]

    assert trajectory["step_count"] == 0
    assert "first_step_id" not in trajectory
    assert trajectory["agent"]["name"] == "plain_function"


def test_dumps_atif_records_is_ndjson():
    records = trace_to_atif_records(_log_chat_agent_trace())

    lines = dumps_atif_records(records).splitlines()

    assert [json.loads(line) for line in lines] == records


@pytest.mark.parametrize(
    ("time_ns", "expected"),
    [
        (0, "1970-01-01T00:00:00.000000Z"),
        (1_797_647_689_123_456_789, "2026-12-19T02:34:49.123456Z"),
    ],
)
def test_format_time_ns(time_ns: int, expected: str):
    assert _format_time_ns(time_ns) == expected


def test_output_passes_atif_validator():
    atif = pytest.importorskip("atif")
    records = trace_to_atif_records(_log_chat_agent_trace())

    assert atif.validate_bytes(dumps_atif_records(records)) == []
