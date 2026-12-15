"""Offline tests for align stage 5 (memalign + agent optimizers, report, resume).

No network: judges, the optimizer LLM call, and MemAlign are all fakes that
record what they were called with. Human labels come from fake assessments
constructed here (test data only; the CLI never generates data).
"""

import mlflow
import pytest
from types import SimpleNamespace

from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.alignment.align import align_judge
from mlflow.genai.judges.alignment.state import load_split, load_state
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    experiment_id = mlflow.create_experiment(
        "align-test", artifact_location=f"file://{tmp_path}/artifacts"
    )
    yield experiment_id
    mlflow.set_tracking_uri(None)


N = 12
HUMAN = [i % 2 == 0 for i in range(N)]  # alternating bool labels


class FakeJudge:
    """A judge whose train accuracy depends on its instructions.

    correct_counts maps instructions -> how many traces (by index) it labels
    correctly. `record` collects (instructions, trace_id) for every judged call.
    """

    def __init__(self, instructions, record, correct_counts):
        self.instructions = instructions
        self.record = record
        self.correct_counts = correct_counts

    def __call__(self, *, trace):
        self.record.append((self.instructions, trace.info.trace_id))
        idx = int(trace.info.trace_id[1:])
        correct = idx < self.correct_counts.get(self.instructions, 0)
        return HUMAN[idx] if correct else not HUMAN[idx]

    def align(self, traces, optimizer):
        return optimizer.align(self, traces)

    def register(self, **kw):
        self.record.append(("registered:" + self.instructions, kw.get("name")))


def _fake_trace(trace_id):
    idx = int(trace_id[1:])
    return SimpleNamespace(
        info=SimpleNamespace(
            trace_id=trace_id,
            assessments=[
                SimpleNamespace(
                    name="j",
                    source=SimpleNamespace(source_type=AssessmentSourceType.HUMAN),
                    feedback=SimpleNamespace(value=HUMAN[idx]),
                )
            ],
        )
    )


@pytest.fixture
def stage5_env(local_store, monkeypatch):
    """Fake labeling, schemas, LLM, and judge factory; returns the recorder."""
    session = SimpleNamespace(
        labeling_session_id="sess-1",
        mlflow_run_id="run-1",
        url="https://review-app.example/sess-1",
        added=[],
        add_traces=lambda traces: None,
    )
    monkeypatch.setattr("mlflow.genai.labeling.create_labeling_session", lambda **kw: session)
    monkeypatch.setattr("mlflow.genai.labeling.get_labeling_session", lambda run_id: session)
    monkeypatch.setattr(
        "mlflow.genai.label_schemas.get_label_schema",
        lambda **kw: (
            _ for _ in ()
        ).throw(MlflowException("not found", error_code=RESOURCE_DOES_NOT_EXIST)),
    )
    monkeypatch.setattr(
        "mlflow.genai.label_schemas.create_label_schema", lambda **kw: None
    )

    record = []
    correct_counts = {}

    def make_judge(**kw):
        return FakeJudge(kw["instructions"], record, correct_counts)

    monkeypatch.setattr("mlflow.genai.judges.make_judge", make_judge)
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.align._trace_summary",
        lambda t: f"summary of {t.info.trace_id}",
    )
    traces = [_fake_trace(f"t{i}") for i in range(N)]
    monkeypatch.setattr(mlflow, "search_traces", lambda *a, **kw: list(traces))
    return SimpleNamespace(record=record, correct_counts=correct_counts)


def _run(experiment_id, **kw):
    defaults = dict(
        instructions="Rate {{ outputs }}",
        value_type="bool",
        min_labels=10,
        test_fraction=0.5,
        seed=0,
    )
    defaults.update(kw)
    return align_judge(experiment_id, "j", **defaults)


class TestAgentOptimizer:
    def test_keeps_best_candidate_and_never_touches_test(self, stage5_env, local_store, monkeypatch):
        env = stage5_env
        env.correct_counts.update({"Rate {{ outputs }}": 2, "v1": 5, "v_worse": 1})
        revisions = iter(["v1", "v_worse"])

        import mlflow.genai.judges.alignment.align as align_mod

        monkeypatch.setattr(
            align_mod,
            "_ask_model",
            lambda endpoint, prompt: next(revisions),
        )
        result = _run(
            local_store,
            optimizer="agent",
            optimizer_model="databricks:/claude",
            iterations=5,
        )

        assert result["status"] == "aligned"
        state = load_state(local_store, "j")
        # v1 improved (2 -> 5 correct on train), v_worse did not -> hill climb stops
        assert state["aligned_instructions"] == "v1"
        split = load_split(local_store, "j")
        test_ids = set(split["test"])
        train_ids = set(split["train"])
        # every judged call on a test trace used only the base or final instructions
        for instr, trace_id in env.record:
            if trace_id in test_ids:
                assert instr in ("Rate {{ outputs }}", "v1"), (instr, trace_id)
        # the rejected candidate was scored on train only
        assert any(
            instr == "v_worse" and trace_id in train_ids for instr, trace_id in env.record
        )
        # the aligned judge was registered
        assert ("registered:v1", "j") in env.record

    def test_invalid_candidate_stops_cleanly(self, stage5_env, local_store, monkeypatch):
        env = stage5_env
        env.correct_counts.update({"Rate {{ outputs }}": 2})
        # candidate without a template variable: the fake factory raises like
        # make_judge's validation would
        def make_judge(**kw):
            if kw["instructions"] == "invalid":
                raise MlflowException("instructions must contain a template variable")
            return FakeJudge(kw["instructions"], env.record, env.correct_counts)

        monkeypatch.setattr("mlflow.genai.judges.make_judge", make_judge)

        import mlflow.genai.judges.alignment.align as align_mod

        monkeypatch.setattr(align_mod, "_ask_model", lambda endpoint, prompt: "invalid")
        result = _run(local_store, optimizer="agent", optimizer_model="databricks:/claude")
        assert result["status"] == "aligned"
        state = load_state(local_store, "j")
        assert state["aligned_instructions"] == "Rate {{ outputs }}"


class TestMemalignOptimizer:
    def test_aligns_on_train_only_with_explicit_models(
        self, stage5_env, local_store, monkeypatch
    ):
        env = stage5_env
        env.correct_counts.update({"Rate {{ outputs }}": 2, "aligned": N})
        aligned_calls = []
        constructed = []

        class FakeMemAlign:
            def __init__(self, **kw):
                constructed.append(kw)

            def align(self, judge, traces):
                aligned_calls.append([t.info.trace_id for t in traces])
                return FakeJudge("aligned", env.record, env.correct_counts)

        monkeypatch.setattr("mlflow.genai.judges.optimizers.MemAlignOptimizer", FakeMemAlign)

        result = _run(
            local_store,
            optimizer="memalign",
            reflection_model="databricks:/reflection",
            embedding_model="databricks:/embed",
        )
        assert result["status"] == "aligned"
        assert constructed == [
            {
                "reflection_lm": "databricks:/reflection",
                "embedding_model": "databricks:/embed",
                "embedding_dim": 1024,  # default dim (matches default gte-large-en model)
            }
        ]
        split = load_split(local_store, "j")
        assert sorted(aligned_calls[0]) == sorted(split["train"])
        # aligned judge keeps base instructions (memory carries the change) and registers
        state = load_state(local_store, "j")
        assert state["aligned_instructions"] == "Rate {{ outputs }}"
        assert ("registered:aligned", "j") in env.record


class TestResume:
    def test_rerun_after_aligned_prints_stored_result(
        self, stage5_env, local_store, monkeypatch
    ):
        env = stage5_env
        env.correct_counts.update({"base v0": 2, "v1": 5})
        monkeypatch.setattr(
            "mlflow.genai.judges.alignment.align._ask_model", lambda e, p: "v1"
        )
        first = _run(local_store, optimizer="agent", optimizer_model="databricks:/claude")
        calls_after_first = len(env.record)

        again = _run(local_store, optimizer="agent")
        assert again["status"] == "aligned"
        assert again["message"] == first["message"]
        # nothing re-ran
        assert len(env.record) == calls_after_first

        forced = _run(local_store, optimizer="agent", force_realign=True)
        assert forced["status"] == "aligned"
        assert len(env.record) > calls_after_first
