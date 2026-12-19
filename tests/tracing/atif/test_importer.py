import json

import pytest

import mlflow
from mlflow.entities import SpanStatusCode, SpanType, TraceState
from mlflow.exceptions import MlflowException
from mlflow.tracing.atif import import_atif
from mlflow.tracing.atif.importer import (
    PARENT_REASON_METADATA,
    PARENT_TRACE_ID_METADATA,
    PARENT_TRAJECTORY_ID_METADATA,
    TRAJECTORY_ID_METADATA,
)
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey

from tests.tracing.helper import skip_when_testing_trace_sdk

_META = {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}}


def _trajectory(tid, steps, session_id="sess-1", **extra):
    trajectory = {"agent": {"name": "claude-code", "model": {"name": "claude-sonnet-4-5"}}, **extra}
    rows = [{"type": "trajectory", "trajectory_id": tid, "trajectory": trajectory}]
    rows += [{"type": "step", "trajectory_id": tid, "step": s} for s in steps]
    if session_id:
        for row in rows:
            row["session_id"] = session_id
    return rows


_STEPS = [
    {
        "step_id": 1,
        "source": "user",
        "start_time": "2026-10-30T18:00:01Z",
        "content": [{"type": "text", "text": "Run pytest on auth."}],
    },
    {
        "step_id": 2,
        "source": "agent",
        "start_time": "2026-10-30T18:00:02Z",
        "end_time": "2026-10-30T18:00:04Z",
        "model": {"name": "claude-sonnet-4-5", "provider": "anthropic"},
        "content": [
            {"type": "reasoning", "reasoning": {"text": "I'll run pytest."}},
            {"type": "text", "text": "Running pytest now."},
            {"type": "action", "action_id": "toolu_01"},
        ],
        "actions": [
            {
                "action_id": "toolu_01",
                "type": "tool",
                "name": "Bash",
                "arguments": {"command": "pytest test_auth.py"},
                "output": [{"type": "text", "text": "1 passed in 0.12s"}],
                "end_time": "2026-10-30T18:00:03Z",
            }
        ],
        "stop_reason": "tools",
        "metrics": {
            "input_tokens": 1200,
            "output_tokens": 45,
            "cache_read_tokens": 1000,
            "cost_usd": 0.0015,
        },
    },
    {
        "step_id": 3,
        "source": "agent",
        "start_time": "2026-10-30T18:00:05Z",
        "end_time": "2026-10-30T18:00:06Z",
        "content": [{"type": "text", "text": "All auth tests pass."}],
        "stop_reason": "completed",
    },
]


def test_import_trajectory_as_trace(tmp_path):
    path = tmp_path / "run.atif.jsonl"
    records = [
        _META,
        *_trajectory("traj-1", _STEPS, principal={"identifier": "alice"}, status="completed"),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))

    [trace_id] = import_atif(path, tags={"source": "harbor"})
    [text_trace_id] = import_atif(path.read_text())
    assert mlflow.get_trace(text_trace_id).info.trace_metadata[TRAJECTORY_ID_METADATA] == "traj-1"

    trace = mlflow.get_trace(trace_id)
    assert trace.info.state == TraceState.OK
    assert trace.info.tags["source"] == "harbor"
    assert trace.info.trace_metadata[TRAJECTORY_ID_METADATA] == "traj-1"
    assert trace.info.trace_metadata[TraceMetadataKey.TRACE_SESSION] == "sess-1"
    assert trace.info.trace_metadata[TraceMetadataKey.TRACE_USER] == "alice"
    assert trace.info.request_time == 1793383201000
    assert trace.info.execution_duration == 5000

    root, llm1, tool, llm2 = sorted(trace.data.spans, key=lambda s: s.start_time_ns)
    assert (root.span_type, root.name) == (SpanType.AGENT, "claude-code")
    assert (root.inputs, root.outputs) == ("Run pytest on auth.", "All auth tests pass.")
    assert {s.parent_id for s in (llm1, tool, llm2)} == {root.span_id}

    assert llm1.span_type == SpanType.CHAT_MODEL
    assert llm1.inputs == {"messages": [{"role": "user", "content": "Run pytest on auth."}]}
    [choice] = llm1.outputs["choices"]
    assert choice["message"] == {
        "role": "assistant",
        "content": "Running pytest now.",
        "reasoning": "I'll run pytest.",
        "tool_calls": [
            {
                "id": "toolu_01",
                "type": "function",
                "function": {"name": "Bash", "arguments": '{"command": "pytest test_auth.py"}'},
            }
        ],
    }
    assert llm1.get_attribute(SpanAttributeKey.MODEL) == "claude-sonnet-4-5"
    assert llm1.get_attribute(SpanAttributeKey.MODEL_PROVIDER) == "anthropic"
    assert llm1.get_attribute(SpanAttributeKey.CHAT_USAGE) == {
        "input_tokens": 1200,
        "output_tokens": 45,
        "total_tokens": 1245,
        "cache_read_input_tokens": 1000,
    }
    assert llm1.get_attribute(SpanAttributeKey.LLM_COST) == {"total_cost": 0.0015}

    assert (tool.span_type, tool.name) == (SpanType.TOOL, "Bash")
    assert tool.start_time_ns == tool.end_time_ns
    assert (tool.inputs, tool.outputs) == ({"command": "pytest test_auth.py"}, "1 passed in 0.12s")

    assert [m["role"] for m in llm2.inputs["messages"]] == ["user", "assistant", "tool"]
    assert llm2.inputs["messages"][2]["tool_call_id"] == "toolu_01"
    assert llm2.get_attribute(SpanAttributeKey.MODEL) == "claude-sonnet-4-5"


def test_import_failures_and_lineage():
    failed_step = {
        "step_id": 1,
        "source": "agent",
        "content": [{"type": "action", "action_id": "a1"}],
        "actions": [{"action_id": "a1", "name": "Read", "errored": True}],
        "stop_reason": "errored",
    }
    records = [
        _META,
        *_trajectory("root", _STEPS[:1], status="completed"),
        *_trajectory(
            "child", [failed_step], session_id=None, status="failed", parent_trajectory_id="root"
        ),
        {"type": "extension", "extension": {"namespace": "com.example", "data": {}}},
    ]

    root_id, child_id = import_atif(records)

    assert mlflow.get_trace(root_id).info.state == TraceState.OK
    child = mlflow.get_trace(child_id)
    assert child.info.state == TraceState.ERROR
    assert child.info.trace_metadata[PARENT_TRAJECTORY_ID_METADATA] == "root"
    assert TraceMetadataKey.TRACE_SESSION not in child.info.trace_metadata
    statuses = {s.span_type: s.status.status_code for s in child.data.spans}
    assert statuses[SpanType.CHAT_MODEL] == statuses[SpanType.TOOL] == SpanStatusCode.ERROR


@pytest.mark.parametrize(
    ("records", "match"),
    [
        ([], "must start with a `meta` record"),
        ([{"type": "trajectory"}], "must start with a `meta` record"),
        ([{"type": "meta", "meta": {"schema_version": "ATIF-v1.6"}}], "Unsupported ATIF schema"),
        ([{"type": "meta", "meta": {**_META["meta"], "document_type": "events"}}], "Only ATIF"),
    ],
)
def test_import_rejects_invalid_documents(records, match):
    with pytest.raises(MlflowException, match=match):
        import_atif(records)


def test_import_ignores_trace_sampling(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_SAMPLING_RATIO", "0")
    mlflow.tracing.reset()
    records = [_META, *(r for i in range(3) for r in _trajectory(f"t{i}", _STEPS[:1]))]

    traces = [mlflow.get_trace(t) for t in import_atif(records)]

    assert [t.info.trace_metadata[TRAJECTORY_ID_METADATA] for t in traces] == ["t0", "t1", "t2"]


def test_import_rejects_unknown_experiment_and_disabled_tracing():
    records = [_META, *_trajectory("t", _STEPS[:1])]
    with pytest.raises(MlflowException, match="No Experiment with id=999"):
        import_atif(records, experiment_id="999")
    mlflow.tracing.disable()
    with pytest.raises(MlflowException, match="Tracing is disabled"):
        import_atif(records)


@skip_when_testing_trace_sdk
def test_import_run_id_defaults_to_the_runs_experiment():
    run = mlflow.MlflowClient().create_run(mlflow.create_experiment("runs"))
    [trace_id] = import_atif([_META, *_trajectory("t", _STEPS[:1])], run_id=run.info.run_id)
    assert mlflow.get_trace(trace_id).info.experiment_id == run.info.experiment_id


@pytest.mark.parametrize(
    ("bad_field", "error"),
    [({"end_time": "not-a-time"}, "Invalid isoformat"), ({"content": "hi"}, "no attribute 'get'")],
)
def test_import_rejects_malformed_trajectory(bad_field, error):
    bad_step = {**_STEPS[2], **bad_field}
    records = [_META, *_trajectory("good", _STEPS[:1]), *_trajectory("bad", [bad_step])]

    with pytest.raises(MlflowException, match=rf"Invalid ATIF trajectory 'bad'.*{error}") as e:
        import_atif(records)

    found = mlflow.search_traces(return_type="list")
    traces = {t.info.trace_metadata[TRAJECTORY_ID_METADATA]: t.info for t in found}
    assert all(t.trace_id in str(e.value) for t in traces.values())
    assert (traces["good"].state, traces["bad"].state) == (TraceState.OK, TraceState.ERROR)
    assert traces["bad"].execution_duration == 0


def _spawn_step(action_id):
    return {
        "step_id": 1,
        "source": "agent",
        "start_time": "2026-10-30T18:00:01Z",
        "end_time": "2026-10-30T18:00:02Z",
        "actions": [
            {
                "action_id": action_id,
                "name": "Task",
                "start_time": "2026-10-30T18:00:02Z",
                "end_time": "2026-10-30T18:00:03Z",
            }
        ],
    }


def test_import_nests_subagents_under_spawning_tool_span():
    records = [
        _META,
        *_trajectory("root", [_spawn_step("spawn_1")]),
        *_trajectory(
            "sub",
            _STEPS,
            parent_trajectory_id="root",
            parent_reason="subagent",
            parent_action_id="spawn_1",
            agent={"name": "reviewer"},
        ),
        *_trajectory(
            "orphan",
            _STEPS[:1],
            parent_trajectory_id="root",
            parent_reason="subagent",
            parent_action_id="missing",
            agent={"name": "helper"},
        ),
    ]

    [trace_id] = import_atif(records)

    spans = {s.name: s for s in mlflow.get_trace(trace_id).data.spans}
    root = spans["claude-code"]
    tool = spans["Task"]
    sub = spans["reviewer"]
    orphan = spans["helper"]
    assert sub.span_type == SpanType.AGENT
    assert sub.parent_id == tool.span_id
    assert orphan.parent_id == root.span_id
    assert sub.get_attribute("atif.trajectory_id") == "sub"
    assert sub.get_attribute("atif.parent_reason") == "subagent"
    # The spawning tool span and the root span cover the subagent's run.
    assert tool.end_time_ns == sub.end_time_ns == root.end_time_ns
    assert spans["Bash"].parent_id == sub.span_id


def test_import_keeps_partial_trace_when_a_nested_subagent_fails():
    bad_step = {**_STEPS[2], "end_time": "not-a-time"}
    sub = _trajectory("sub", [bad_step], parent_trajectory_id="root", parent_reason="subagent")
    sub[0]["trajectory"]["parent_action_id"] = "spawn_1"
    records = [_META, *_trajectory("root", [_spawn_step("spawn_1")]), *sub]

    with pytest.raises(MlflowException, match="Invalid ATIF trajectory 'root'"):
        import_atif(records)

    [trace] = mlflow.search_traces(return_type="list")
    assert trace.info.state == TraceState.ERROR
    spans = {s.name: s.status.status_code for s in trace.data.spans}
    assert spans["Task"] == spans["claude-code"] == SpanStatusCode.ERROR


def test_import_nests_subagent_of_a_non_agent_action_under_the_root_span():
    step = {**_spawn_step("x"), "source": "system"}
    sub = _trajectory("sub", _STEPS[:1], parent_trajectory_id="root", parent_reason="subagent")
    sub[0]["trajectory"].update(parent_action_id="x", agent={"name": "helper"})

    [trace_id] = import_atif([_META, *_trajectory("root", [step]), *sub])

    spans = {s.name: s for s in mlflow.get_trace(trace_id).data.spans}
    assert spans["helper"].parent_id == spans["claude-code"].span_id


def test_import_links_branch_trajectories_to_parent_trace():
    records = [
        _META,
        *_trajectory("root", [_spawn_step("spawn_1")]),
        *_trajectory("sub", _STEPS[:1], parent_trajectory_id="root", parent_reason="subagent"),
        *_trajectory("sub#retry", _STEPS[2:], parent_trajectory_id="sub", parent_reason="retry"),
        *_trajectory("fork", _STEPS[:1], parent_trajectory_id="gone", parent_reason="fork"),
    ]

    root_id, retry_id, fork_id = import_atif(records)

    retry = mlflow.get_trace(retry_id).info.trace_metadata
    assert retry[PARENT_REASON_METADATA] == "retry"
    assert retry[PARENT_TRAJECTORY_ID_METADATA] == "sub"
    # The retried subagent is nested, so the link points at the trace that holds it.
    assert retry[PARENT_TRACE_ID_METADATA] == root_id
    assert retry[TraceMetadataKey.TRACE_SESSION] == "sess-1"
    fork = mlflow.get_trace(fork_id).info.trace_metadata
    assert fork[PARENT_REASON_METADATA] == "fork"
    assert PARENT_TRACE_ID_METADATA not in fork


def test_import_principal_falls_back_to_parent_then_session():
    records = [
        _META,
        {
            "type": "session",
            "session_id": "sess-1",
            "session": {"principal": {"identifier": "bob"}},
        },
        *_trajectory("root", _STEPS[:1]),
        *_trajectory("alice-root", _STEPS[:1], principal={"identifier": "alice"}),
        *_trajectory("retry", _STEPS[:1], parent_trajectory_id="alice-root", parent_reason="retry"),
    ]

    users = [
        mlflow.get_trace(t).info.trace_metadata[TraceMetadataKey.TRACE_USER]
        for t in import_atif(records)
    ]

    assert users == ["bob", "alice", "alice"]


@pytest.mark.parametrize(
    ("a_parent", "b_parent"),
    [
        (("b", "retry"), ("a", "retry")),
        (("b", "subagent"), ("a", "subagent")),
        (("a", "subagent"), ("a", "retry")),
    ],
)
def test_import_rejects_lineage_cycles(a_parent, b_parent):
    records = [_META]
    for tid, (parent, reason) in [("a", a_parent), ("b", b_parent)]:
        records += _trajectory(tid, _STEPS[:1], parent_trajectory_id=parent, parent_reason=reason)
    with pytest.raises(MlflowException, match="is its own ancestor"):
        import_atif(records)
