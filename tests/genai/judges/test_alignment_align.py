"""Offline tests for align stages 1-4: split, state persistence, resume logic.

No network: the tracking store is a local tmp file store, and the Databricks
labeling/label-schema APIs and judge registration are monkeypatched with fakes.
"""

import mlflow
import pytest
from types import SimpleNamespace

from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.genai.judges.alignment.align import (
    _feedback_value_type,
    align_judge,
    make_split,
)
from mlflow.genai.judges.alignment.state import load_split, load_state, save_state
from mlflow.tracking import MlflowClient


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    # sqlite backend: file store is in maintenance mode in this MLflow version
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    experiment_id = mlflow.create_experiment(
        "align-test", artifact_location=f"file://{tmp_path}/artifacts"
    )
    yield experiment_id
    mlflow.set_tracking_uri(None)


class FakeSession:
    labeling_session_id = "sess-1"
    mlflow_run_id = "run-1"
    url = "https://review-app.example/sess-1"

    def __init__(self):
        self.added = []

    def add_traces(self, traces):
        self.added.extend(traces)


def _fake_trace(trace_id, labeled=False):
    assessments = []
    if labeled:
        assessments.append(
            SimpleNamespace(
                name="j",
                source=SimpleNamespace(source_type=AssessmentSourceType.HUMAN),
                feedback=SimpleNamespace(value=True),
            )
        )
    return SimpleNamespace(info=SimpleNamespace(trace_id=trace_id, assessments=assessments))


class TestHumanLabelCoercion:
    """ReviewApp bool schemas store categorical strings; _human_label coerces them."""

    def _trace_with_value(self, value):
        from mlflow.genai.judges.alignment.evaluate import _human_label

        trace = SimpleNamespace(
            info=SimpleNamespace(
                assessments=[
                    SimpleNamespace(
                        name="j",
                        source=SimpleNamespace(source_type=AssessmentSourceType.HUMAN),
                        feedback=SimpleNamespace(value=value),
                    )
                ]
            )
        )
        return _human_label(trace, "j")

    def test_string_true_false(self):
        assert self._trace_with_value("true") is True
        assert self._trace_with_value("False") is False

    def test_native_bool_unchanged(self):
        assert self._trace_with_value(True) is True

    def test_other_values_unchanged(self):
        assert self._trace_with_value("good") == "good"
        assert self._trace_with_value(0.5) == 0.5


def _fake_judge():
    return SimpleNamespace(
        register=lambda **kw: None,
    )


@pytest.fixture
def stub_stage5(monkeypatch):
    """These tests stop at the split; stage 5 has its own test file."""
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.align._align_stage_five",
        lambda *a, **kw: {"status": "aligned", "message": "stage 5 stubbed"},
    )


@pytest.fixture
def patched_labeling(monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(
        "mlflow.genai.labeling.create_labeling_session", lambda **kw: session
    )
    monkeypatch.setattr("mlflow.genai.labeling.get_labeling_session", lambda run_id: session)
    monkeypatch.setattr(
        "mlflow.genai.label_schemas.get_label_schema",
        lambda **kw: (
            _ for _ in ()
        ).throw(MlflowException("not found", error_code=RESOURCE_DOES_NOT_EXIST)),
    )
    created = []
    monkeypatch.setattr("mlflow.genai.label_schemas.create_label_schema", lambda **kw: created.append(kw))
    monkeypatch.setattr("mlflow.genai.judges.make_judge", lambda **kw: _fake_judge())
    return SimpleNamespace(session=session, created=created)


class TestMakeSplit:
    def test_deterministic(self):
        ids = [f"trace-{i}" for i in range(100)]
        assert make_split(ids, 0.3, seed=0) == make_split(ids, 0.3, seed=0)

    def test_seed_changes_assignment(self):
        ids = [f"trace-{i}" for i in range(100)]
        assert make_split(ids, 0.3, seed=0) != make_split(ids, 0.3, seed=1)

    def test_fraction_approximate(self):
        ids = [f"trace-{i}" for i in range(1000)]
        split = make_split(ids, test_fraction=0.3, seed=0)
        assert 0.2 < len(split["test"]) / 1000 < 0.4

    def test_preserves_all_ids(self):
        ids = [f"trace-{i}" for i in range(50)]
        split = make_split(ids, 0.3, seed=0)
        assert sorted(split["train"] + split["test"]) == sorted(ids)

    def test_empty(self):
        assert make_split([], 0.3, seed=0) == {"train": [], "test": []}


class TestStateRoundTrip:
    def test_save_and_load(self, local_store):
        client = MlflowClient()
        save_state(client, local_store, "j", {"name": "j", "trace_ids": ["t1", "t2"]})
        assert load_state(local_store, "j") == {"name": "j", "trace_ids": ["t1", "t2"]}

    def test_latest_version_wins(self, local_store):
        client = MlflowClient()
        save_state(client, local_store, "j", {"version_seen": 1})
        save_state(client, local_store, "j", {"version_seen": 2})
        assert load_state(local_store, "j")["version_seen"] == 2

    def test_load_missing_returns_none(self, local_store):
        assert load_state(local_store, "j") is None
        assert load_split(local_store, "j") is None

    def test_split_survives_long_trace_id_lists(self, local_store):
        # a state larger than the experiment-tag value cap must round-trip
        ids = [f"tr-{i:06d}-{'x' * 64}" for i in range(200)]
        client = MlflowClient()
        save_state(client, local_store, "j", {"split": {"train": ids, "test": []}})
        assert load_split(local_store, "j") == {"train": ids, "test": []}


class TestFeedbackValueType:
    def test_bool(self):
        assert _feedback_value_type("bool", None) is bool

    def test_numeric(self):
        assert _feedback_value_type("numeric", None) is float

    def test_categorical_requires_categories(self):
        with pytest.raises(MlflowException):
            _feedback_value_type("categorical", None)


class TestAlignFlow:
    def test_first_run_awaits_labels(self, local_store, patched_labeling, monkeypatch):
        traces = [_fake_trace(f"t{i}") for i in range(20)]
        monkeypatch.setattr(mlflow, "search_traces", lambda *a, **kw: traces)
        messages = []
        result = align_judge(
            local_store, "j", instructions="Rate {{ outputs }}", min_labels=10, log=messages.append
        )
        assert result["status"] == "awaiting_labels"
        assert result["labeled"] == 0 and result["total"] == 20
        assert "10 more" in result["message"] and result["url"] in result["message"]
        assert any("Stage 3/4" in m for m in messages)
        # traces were queued once, schema created once with feedback type
        assert len(patched_labeling.session.added) == 20
        assert patched_labeling.created[0]["type"] == "feedback"
        state = load_state(local_store, "j")
        assert len(state["trace_ids"]) == 20
        assert state["labeling_session_run_id"] == "run-1"

    def test_first_run_requires_instructions(self, local_store, patched_labeling):
        with pytest.raises(MlflowException, match="--instructions"):
            align_judge(local_store, "j")

    def test_rerun_resumes_without_requeuing(
        self, local_store, patched_labeling, stub_stage5, monkeypatch
    ):
        traces = [_fake_trace(f"t{i}") for i in range(20)]
        monkeypatch.setattr(mlflow, "search_traces", lambda *a, **kw: list(traces))
        result = align_judge(local_store, "j", instructions="Rate {{ outputs }}", min_labels=10)
        assert result["status"] == "awaiting_labels"
        assert len(patched_labeling.session.added) == 20

        # labels appear; rerun without --instructions resumes and finishes the split
        labeled = [_fake_trace(f"t{i}", labeled=(i < 10)) for i in range(20)]
        monkeypatch.setattr(mlflow, "search_traces", lambda *a, **kw: labeled)
        result = align_judge(local_store, "j", min_labels=10)
        assert result["status"] == "aligned"  # stage 5 stubbed in these tests
        # no double-queuing of traces
        assert len(patched_labeling.session.added) == 20
        # no second schema
        assert len(patched_labeling.created) == 1
        split = load_split(local_store, "j")
        assert sorted(split["train"] + split["test"]) == [f"t{i}" for i in range(10)]

    def test_labels_ready_first_run_splits_immediately(
        self, local_store, patched_labeling, stub_stage5, monkeypatch
    ):
        traces = [_fake_trace(f"t{i}", labeled=(i < 12)) for i in range(20)]
        monkeypatch.setattr(mlflow, "search_traces", lambda *a, **kw: traces)
        result = align_judge(local_store, "j", instructions="Rate {{ outputs }}", min_labels=10)
        assert result["status"] == "aligned"  # stage 5 stubbed in these tests
        split = load_split(local_store, "j")
        assert sorted(split["train"] + split["test"]) == sorted(f"t{i}" for i in range(12))
        # split is deterministic on rerun
        again = align_judge(local_store, "j", min_labels=10)
        assert load_split(local_store, "j") == split

    def test_no_traces_raises(self, local_store, patched_labeling, monkeypatch):
        monkeypatch.setattr(mlflow, "search_traces", lambda *a, **kw: [])
        with pytest.raises(MlflowException, match="No traces found"):
            align_judge(local_store, "j", instructions="Rate {{ outputs }}")
