import json

import pytest

import mlflow
from mlflow.entities import SpanType
from mlflow.exceptions import MlflowException
from mlflow.tracing.atif import import_atif
from mlflow.tracing.atif.importer import PARENT_TRAJECTORY_ID_METADATA, TRAJECTORY_ID_METADATA
from mlflow.tracing.atif.v1 import upgrade_v1
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey

_V1_DOC = {
    "schema_version": "ATIF-v1.8",
    "session_id": "sess-1",
    "trajectory_id": "traj-1",
    "agent": {
        "name": "claude-code",
        "version": "2.1.0",
        "model_name": "claude-sonnet-4-6",
        "extra": {"system_instructions": "Be terse."},
    },
    "steps": [
        {
            "step_id": 1,
            "timestamp": "2026-11-28T20:00:00Z",
            "source": "user",
            "message": [
                {"type": "text", "text": "Review the image."},
                {"type": "image", "source": {"media_type": "image/png", "path": "images/1.png"}},
            ],
        },
        {
            "step_id": 2,
            "timestamp": "2026-11-28T20:00:05Z",
            "source": "agent",
            "model_name": "claude-sonnet-4-6",
            "reasoning_content": "Delegate to a subagent.",
            "message": "Checked media.",
            "tool_calls": [
                {"tool_call_id": "call_1", "function_name": "Task", "arguments": {"p": "look"}}
            ],
            "observation": {
                "results": [
                    {
                        "source_call_id": "call_1",
                        "content": "looks fine",
                        "subagent_trajectory_ref": [{"trajectory_id": "sub-1"}],
                    },
                    {"source_call_id": None, "content": "env: 1 file changed"},
                ]
            },
            "metrics": {
                "prompt_tokens": 150,
                "completion_tokens": 42,
                "cached_tokens": 100,
                "cost_usd": 0.0012,
            },
        },
    ],
    "final_metrics": {"total_prompt_tokens": 150, "total_steps": 2},
    "subagent_trajectories": [
        {
            "agent": {"name": "explorer"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "subagent task"},
                {"step_id": 2, "source": "agent", "message": "done"},
            ],
        },
        {"trajectory_id": "sub-1", "steps": [{"step_id": 1, "source": "agent", "message": "ok"}]},
    ],
}


def test_upgrade_v1_maps_fields():
    meta, root, user, agent, sub0, *_ = upgrade_v1(_V1_DOC)

    assert meta["meta"] == {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}
    assert root["trajectory_id"] == "traj-1"
    assert root["trajectory"] == {
        "agent": {
            "name": "claude-code",
            "version": "2.1.0",
            "model": {"name": "claude-sonnet-4-6"},
            "system_instructions": "Be terse.",
        },
        "final_metrics": {"total_input_tokens": 150, "total_steps": 2},
    }
    assert user["step"]["content"][1]["source"] == {
        "media_type": "image/png",
        "uri": "images/1.png",
    }
    assert user["step"]["start_time"] == user["step"]["end_time"] == "2026-11-28T20:00:00Z"

    step = agent["step"]
    assert [p["type"] for p in step["content"]] == ["reasoning", "text", "action", "action"]
    assert step["model"] == {"name": "claude-sonnet-4-6"}
    assert step["metrics"] == {
        "input_tokens": 150,
        "output_tokens": 42,
        "cache_read_tokens": 100,
        "cost_usd": 0.0012,
    }
    tool, observation = step["actions"]
    assert tool == {
        "action_id": "call_1",
        "type": "tool",
        "name": "Task",
        "arguments": {"p": "look"},
        "output": [{"type": "text", "text": "looks fine"}],
    }
    assert (observation["action_id"], observation["type"]) == ("2-obs-0", "internal")

    assert sub0["trajectory_id"] == "traj-1#sub-0"
    assert sub0["session_id"] == "sess-1"
    assert sub0["trajectory"]["parent_trajectory_id"] == "traj-1"
    assert "parent_action_id" not in sub0["trajectory"]


def test_import_v1_file(tmp_path):
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(_V1_DOC, indent=2))

    root_id, sub0_id, sub1_id = import_atif(path)

    root = mlflow.get_trace(root_id)
    assert root.info.trace_metadata[TRAJECTORY_ID_METADATA] == "traj-1"
    assert root.info.trace_metadata[TraceMetadataKey.TRACE_SESSION] == "sess-1"
    spans = {s.span_type: s for s in root.data.spans}
    llm = spans[SpanType.CHAT_MODEL]
    assert llm.inputs["messages"][0] == {"role": "system", "content": "Be terse."}
    assert llm.outputs["choices"][0]["message"]["reasoning"] == "Delegate to a subagent."
    assert llm.get_attribute(SpanAttributeKey.CHAT_USAGE)["cache_read_input_tokens"] == 100
    tools = [s for s in root.data.spans if s.span_type == SpanType.TOOL]
    assert [(t.name, t.outputs) for t in tools] == [
        ("Task", "looks fine"),
        ("observation", "env: 1 file changed"),
    ]

    sub1 = mlflow.get_trace(sub1_id)
    assert sub1.info.trace_metadata[TRAJECTORY_ID_METADATA] == "sub-1"
    assert sub1.info.trace_metadata[PARENT_TRAJECTORY_ID_METADATA] == "traj-1"
    assert mlflow.get_trace(sub0_id).data.spans[0].outputs == "done"


def test_import_v1_dict_without_trajectory_id_uses_session_id():
    doc = {"schema_version": "ATIF-v1.0", "session_id": "s", "steps": []}
    [trace_id] = import_atif(doc)
    assert mlflow.get_trace(trace_id).info.trace_metadata[TRAJECTORY_ID_METADATA] == "s"


def test_upgrade_v1_requires_an_id():
    with pytest.raises(MlflowException, match="needs a `trajectory_id` or `session_id`"):
        upgrade_v1({"schema_version": "ATIF-v1.6", "steps": []})


def test_upgrade_v1_scopes_subagent_ids_reused_under_different_parents():
    def worker(tid):
        return {
            "trajectory_id": tid,
            "steps": [],
            "subagent_trajectories": [{"trajectory_id": "helper"}],
        }

    doc = {**_V1_DOC, "subagent_trajectories": [worker("worker-a"), worker("worker-b")]}
    rows = [r for r in upgrade_v1(doc) if r["type"] == "trajectory"]
    assert [(r["trajectory_id"], r["trajectory"].get("parent_trajectory_id")) for r in rows] == [
        ("traj-1", None),
        ("worker-a", "traj-1"),
        ("helper", "worker-a"),
        ("worker-b", "traj-1"),
        ("worker-b#helper", "worker-b"),
    ]


def _sub(tid, *children):
    return {"trajectory_id": tid, "subagent_trajectories": list(children)}


@pytest.mark.parametrize(
    ("subagents", "expected"),
    [
        (
            [_sub("A", _sub("B")), _sub("B")],
            [("A", "traj-1"), ("B", "A"), ("traj-1#B", "traj-1")],
        ),
        (
            [_sub("X", _sub("A#B"), _sub("B")), _sub("A", _sub("B"))],
            [("X", "traj-1"), ("A#B", "X"), ("B", "X"), ("A", "traj-1"), ("A#A#B", "A")],
        ),
    ],
)
def test_upgrade_v1_scopes_subagent_ids_already_in_the_file(subagents, expected):
    rows = upgrade_v1({**_V1_DOC, "subagent_trajectories": subagents})
    rows = [r for r in rows if r["type"] == "trajectory"][1:]
    assert [(r["trajectory_id"], r["trajectory"]["parent_trajectory_id"]) for r in rows] == expected


@pytest.mark.parametrize(
    "steps", [[{"source": "agent", "tool_calls": [{"function_name": "x"}]}], ["oops"]]
)
def test_import_rejects_malformed_v1(steps):
    with pytest.raises(MlflowException, match="Invalid ATIF v1.x trajectory"):
        import_atif({**_V1_DOC, "steps": steps})
