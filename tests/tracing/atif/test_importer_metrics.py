import json
from typing import Any

import pytest

import mlflow
from mlflow.entities import SpanType
from mlflow.tracing.atif import import_atif
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey

_META = {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}}
_USER = {"step_id": 1, "source": "user", "content": [{"type": "text", "text": "Hi"}]}
_PNG = "data:image/png;base64,iVBORw0KGgo="
_WAV = "data:audio/wav;base64,UklGRg=="


def _import(steps: list[dict[str, Any]], **trajectory: Any) -> mlflow.entities.Trace:
    records = [
        _META,
        {"type": "trajectory", "trajectory_id": "t", "trajectory": {"agent": {}, **trajectory}},
        *({"type": "step", "trajectory_id": "t", "step": step} for step in steps),
    ]
    [trace_id] = import_atif(records)
    return mlflow.get_trace(trace_id)


def _agent_step(**fields: Any) -> dict[str, Any]:
    return {"step_id": 2, "source": "agent", "content": [{"type": "text", "text": "Ok"}], **fields}


def _span(trace: mlflow.entities.Trace, span_type: str):
    return next(s for s in trace.data.spans if s.span_type == span_type)


def test_step_reasoning_tokens_and_string_numbers():
    metrics = {
        "input_tokens": "100",
        "output_tokens": 50,
        "reasoning_tokens": 30,
        "cost_usd": "0.5",
    }
    trace = _import([_USER, _agent_step(metrics=metrics)])
    llm = _span(trace, SpanType.CHAT_MODEL)
    assert llm.get_attribute(SpanAttributeKey.CHAT_USAGE) == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "reasoning_output_tokens": 30,
    }
    assert llm.get_attribute(SpanAttributeKey.LLM_COST) == {"total_cost": 0.5}
    assert _span(trace, SpanType.AGENT).get_attribute(SpanAttributeKey.CHAT_USAGE) is None


def test_action_metrics_go_on_the_tool_span():
    action = {
        "action_id": "a1",
        "name": "subquery",
        "output": [{"type": "text", "text": "done"}],
        "metrics": {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.01},
    }
    trace = _import([_USER, _agent_step(actions=[action], metrics={"input_tokens": 100})])
    tool = _span(trace, SpanType.TOOL)
    assert tool.get_attribute(SpanAttributeKey.CHAT_USAGE) == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }
    assert tool.get_attribute(SpanAttributeKey.LLM_COST) == {"total_cost": 0.01}


def test_final_metrics_fill_only_families_no_span_carries():
    final_metrics = {
        "total_input_tokens": 3800,
        "total_output_tokens": 75,
        "total_cache_read_tokens": 3400,
        "total_cost_usd": 0.0023,
    }
    trace = _import(
        [_USER, _agent_step(metrics={"input_tokens": 1200, "output_tokens": 45})],
        final_metrics=final_metrics,
    )
    root = _span(trace, SpanType.AGENT)
    # Tokens come from the step span, so only the cost is taken from final_metrics.
    assert root.get_attribute(SpanAttributeKey.CHAT_USAGE) is None
    assert root.get_attribute(SpanAttributeKey.LLM_COST) == {"total_cost": 0.0023}
    usage = json.loads(trace.info.trace_metadata[TraceMetadataKey.TOKEN_USAGE])
    assert usage == {"input_tokens": 1200, "output_tokens": 45, "total_tokens": 1245}


def test_final_metrics_tokens_used_when_steps_have_none():
    trace = _import(
        [_USER, _agent_step()],
        final_metrics={"total_input_tokens": 500, "total_output_tokens": 40, "total_steps": 2},
    )
    usage = json.loads(trace.info.trace_metadata[TraceMetadataKey.TOKEN_USAGE])
    assert usage == {"input_tokens": 500, "output_tokens": 40, "total_tokens": 540}


def test_media_parts_become_openai_content_parts():
    user = {
        "step_id": 1,
        "source": "user",
        "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image", "source": {"uri": _PNG, "media_type": "image/png"}},
            {"type": "audio", "source": {"uri": _WAV, "media_type": "audio/wav"}},
            {
                "type": "image",
                "source": {
                    "digest": "urn:sha256:ab",
                    "media_type": "image/png",
                    "filename": "x.png",
                },
            },
            {"type": "video", "source": {"uri": "blobs/sha256/cd", "media_type": "video/mp4"}},
            {
                "type": "video",
                "source": {"uri": "data:video/mp4;base64,AAAA", "media_type": "video/mp4"},
            },
        ],
    }
    trace = _import([user, _agent_step()])
    [message] = _span(trace, SpanType.CHAT_MODEL).inputs["messages"]
    image_url = message["content"][1]["image_url"]["url"]
    audio_data = message["content"][2]["input_audio"]["data"]
    # MLflow moves inline media into trace attachments when the span is logged.
    assert image_url.startswith("mlflow-attachment://")
    assert audio_data.startswith("mlflow-attachment://")
    assert message == {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "input_audio", "input_audio": {"data": audio_data, "format": "wav"}},
            {"type": "text", "text": "[image: x.png]"},
            {"type": "text", "text": "[video: blobs/sha256/cd]"},
            {"type": "text", "text": "[video: video/mp4]"},
        ],
    }


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        (
            "https://example.com/cat.png",
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
        ),
        ("file:///tmp/cat.png", {"type": "text", "text": "[image: file:///tmp/cat.png]"}),
    ],
)
def test_image_uri_schemes(uri, expected):
    part = {"type": "image", "source": {"uri": uri, "media_type": "image/png"}}
    action = {"action_id": "a1", "name": "screenshot", "output": [part]}
    trace = _import([_USER, _agent_step(actions=[action])])
    assert _span(trace, SpanType.TOOL).outputs == [expected]


def test_text_only_content_stays_a_string():
    trace = _import([_USER, _agent_step()])
    [message] = _span(trace, SpanType.CHAT_MODEL).inputs["messages"]
    assert message == {"role": "user", "content": "Hi"}


@pytest.mark.parametrize(
    ("step_metrics", "action_metrics", "final_metrics", "key", "expected"),
    [
        # A tool's own usage doesn't stand in for the trajectory's token totals.
        (
            None,
            {"input_tokens": 250, "output_tokens": 20},
            {"total_input_tokens": 5000, "total_output_tokens": 300},
            TraceMetadataKey.TOKEN_USAGE,
            {"input_tokens": 5000, "output_tokens": 300, "total_tokens": 5300},
        ),
        # A step reporting only reasoning tokens doesn't cover input and output tokens.
        (
            {"reasoning_tokens": 30},
            None,
            {"total_input_tokens": 500, "total_output_tokens": 40},
            TraceMetadataKey.TOKEN_USAGE,
            {"input_tokens": 500, "output_tokens": 40, "total_tokens": 540},
        ),
        # The sender's total cost wins over a partial tool cost.
        (
            {"input_tokens": 100, "output_tokens": 10},
            {"cost_usd": 0.0006},
            {"total_cost_usd": 0.5},
            TraceMetadataKey.COST,
            {"total_cost": 0.5},
        ),
    ],
)
def test_final_metrics_win_when_steps_report_a_family_partially(
    step_metrics, action_metrics, final_metrics, key, expected
):
    action = {"action_id": "a1", "name": "subquery", "metrics": action_metrics}
    trace = _import(
        [_USER, _agent_step(actions=[action], metrics=step_metrics)],
        final_metrics=final_metrics,
    )
    stored = json.loads(trace.info.trace_metadata[key])
    assert {k: v for k, v in stored.items() if k in expected} == expected


def test_final_metrics_without_input_or_output_tokens_keep_step_tokens():
    trace = _import(
        [
            _USER,
            _agent_step(metrics={"input_tokens": 100, "output_tokens": 10}),
            _agent_step(step_id=3),
        ],
        final_metrics={"total_cache_read_tokens": 50},
    )
    assert _span(trace, SpanType.AGENT).get_attribute(SpanAttributeKey.CHAT_USAGE) is None
    usage = json.loads(trace.info.trace_metadata[TraceMetadataKey.TOKEN_USAGE])
    assert usage == {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
