# Offline tests for align stages 1-4: split, state persistence, resume logic.
# No network: the tracking store is a local sqlite store, and the Databricks
# labeling/label-schema APIs and judge registration are monkeypatched with fakes.
from types import SimpleNamespace

import pytest

import mlflow
from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.alignment.align import (
    _feedback_value_type,
    align_judge,
    make_split,
)
from mlflow.genai.judges.alignment.evaluate import _human_label, _judge_values, evaluate_judge
from mlflow.genai.judges.alignment.state import load_split, load_state, save_state
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.tracking import MlflowClient

ALIGN_SEARCH = "mlflow.genai.judges.alignment.align.search_traces"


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


def _fake_judge():
    return SimpleNamespace(
        register=lambda **kw: None,
    )


@pytest.fixture
def stub_stage5(monkeypatch):
    # these tests stop at the split; stage 5 has its own test file
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.align._align_stage_five",
        lambda *a, **kw: {"status": "aligned", "message": "stage 5 stubbed"},
    )


@pytest.fixture
def patched_labeling(monkeypatch):
    session = FakeSession()
    monkeypatch.setattr("mlflow.genai.labeling.create_labeling_session", lambda **kw: session)
    monkeypatch.setattr("mlflow.genai.labeling.get_labeling_session", lambda run_id: session)
    monkeypatch.setattr(
        "mlflow.genai.label_schemas.get_label_schema",
        lambda **kw: (_ for _ in ()).throw(
            MlflowException("not found", error_code=RESOURCE_DOES_NOT_EXIST)
        ),
    )
    created = []
    monkeypatch.setattr(
        "mlflow.genai.label_schemas.create_label_schema", lambda **kw: created.append(kw)
    )
    monkeypatch.setattr("mlflow.genai.judges.make_judge", lambda **kw: _fake_judge())
    return SimpleNamespace(session=session, created=created)


def test_make_split_deterministic():
    ids = [f"trace-{i}" for i in range(100)]
    assert make_split(ids, 0.3, seed=0) == make_split(ids, 0.3, seed=0)


def test_make_split_seed_changes_assignment():
    ids = [f"trace-{i}" for i in range(100)]
    assert make_split(ids, 0.3, seed=0) != make_split(ids, 0.3, seed=1)


def test_make_split_fraction_approximate():
    ids = [f"trace-{i}" for i in range(1000)]
    split = make_split(ids, test_fraction=0.3, seed=0)
    assert 0.2 < len(split["test"]) / 1000 < 0.4


def test_make_split_preserves_all_ids():
    ids = [f"trace-{i}" for i in range(50)]
    split = make_split(ids, 0.3, seed=0)
    assert sorted(split["train"] + split["test"]) == sorted(ids)


def test_make_split_empty():
    assert make_split([], 0.3, seed=0) == {"train": [], "test": []}


def test_state_save_and_load(local_store):
    client = MlflowClient()
    save_state(client, local_store, "j", {"name": "j", "trace_ids": ["t1", "t2"]})
    assert load_state(local_store, "j") == {"name": "j", "trace_ids": ["t1", "t2"]}


def test_state_latest_version_wins(local_store):
    client = MlflowClient()
    save_state(client, local_store, "j", {"version_seen": 1})
    save_state(client, local_store, "j", {"version_seen": 2})
    assert load_state(local_store, "j")["version_seen"] == 2


def test_state_load_missing_returns_none(local_store):
    assert load_state(local_store, "j") is None
    assert load_split(local_store, "j") is None


def test_state_split_survives_long_trace_id_lists(local_store):
    # a state larger than the experiment-tag value cap must round-trip
    ids = [f"tr-{i:06d}-{'x' * 64}" for i in range(200)]
    client = MlflowClient()
    save_state(client, local_store, "j", {"split": {"train": ids, "test": []}})
    assert load_split(local_store, "j") == {"train": ids, "test": []}


def test_feedback_value_type_bool():
    assert _feedback_value_type("bool", None) is bool


def test_feedback_value_type_numeric():
    assert _feedback_value_type("numeric", None) is float


def test_feedback_value_type_categorical_requires_categories():
    with pytest.raises(MlflowException, match="--categories"):
        _feedback_value_type("categorical", None)


def _trace_with_human_value(value):
    # ReviewApp bool schemas store categorical strings; _human_label coerces them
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


def test_human_label_coerces_string_true_false():
    assert _trace_with_human_value("true") is True
    assert _trace_with_human_value("False") is False


def test_human_label_native_bool_unchanged():
    assert _trace_with_human_value(True) is True


def test_human_label_other_values_unchanged():
    assert _trace_with_human_value("good") == "good"
    assert _trace_with_human_value(0.5) == 0.5


def test_align_first_run_awaits_labels(local_store, patched_labeling, monkeypatch):
    traces = [_fake_trace(f"t{i}") for i in range(20)]
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: traces)
    messages = []
    result = align_judge(
        local_store, "j", instructions="Rate {{ outputs }}", min_labels=10, log=messages.append
    )
    assert result["status"] == "awaiting_labels"
    assert result["labeled"] == 0
    assert result["total"] == 20
    assert "10 more" in result["message"]
    assert result["url"] in result["message"]
    assert any("Stage 3/4" in m for m in messages)
    # traces were queued once, schema created once with feedback type
    assert len(patched_labeling.session.added) == 20
    assert patched_labeling.created[0]["type"] == "feedback"
    state = load_state(local_store, "j")
    assert len(state["trace_ids"]) == 20
    assert state["labeling_session_run_id"] == "run-1"


def test_align_first_run_requires_instructions(local_store, patched_labeling):
    with pytest.raises(MlflowException, match="--instructions"):
        align_judge(local_store, "j")


def test_align_rerun_resumes_without_requeuing(
    local_store, patched_labeling, stub_stage5, monkeypatch
):
    traces = [_fake_trace(f"t{i}") for i in range(20)]
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: list(traces))
    result = align_judge(local_store, "j", instructions="Rate {{ outputs }}", min_labels=10)
    assert result["status"] == "awaiting_labels"
    assert len(patched_labeling.session.added) == 20

    # labels appear; rerun without --instructions resumes and finishes the split
    labeled = [_fake_trace(f"t{i}", labeled=(i < 10)) for i in range(20)]
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: labeled)
    result = align_judge(local_store, "j", min_labels=10)
    assert result["status"] == "aligned"  # stage 5 stubbed in these tests
    # no double-queuing of traces
    assert len(patched_labeling.session.added) == 20
    # no second schema
    assert len(patched_labeling.created) == 1
    split = load_split(local_store, "j")
    assert sorted(split["train"] + split["test"]) == [f"t{i}" for i in range(10)]


def test_align_labels_ready_first_run_splits_immediately(
    local_store, patched_labeling, stub_stage5, monkeypatch
):
    traces = [_fake_trace(f"t{i}", labeled=(i < 12)) for i in range(20)]
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: traces)
    result = align_judge(local_store, "j", instructions="Rate {{ outputs }}", min_labels=10)
    assert result["status"] == "aligned"  # stage 5 stubbed in these tests
    split = load_split(local_store, "j")
    assert sorted(split["train"] + split["test"]) == sorted(f"t{i}" for i in range(12))
    # split is deterministic on rerun
    align_judge(local_store, "j", min_labels=10)
    assert load_split(local_store, "j") == split


def test_align_no_traces_raises(local_store, patched_labeling, monkeypatch):
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: [])
    with pytest.raises(MlflowException, match="No traces found"):
        align_judge(local_store, "j", instructions="Rate {{ outputs }}")


class _RateLimited(Exception):
    pass


def test_add_traces_retries_then_succeeds(local_store, patched_labeling, stub_stage5, monkeypatch):
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.time.sleep", lambda s: None)
    session = patched_labeling.session
    calls = {"n": 0}

    def flaky_add(traces):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _RateLimited("HTTPError: 429 RESOURCE_EXHAUSTED Too many requests")
        session.added.extend(traces)

    session.add_traces = flaky_add
    traces = [_fake_trace(f"t{i}", labeled=(i < 12)) for i in range(20)]
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: traces)
    result = align_judge(local_store, "j", instructions="Rate {{ outputs }}", min_labels=10)
    assert result["status"] == "aligned"  # stage 5 stubbed
    assert calls["n"] == 3
    state = load_state(local_store, "j")
    assert state["traces_added"] is True
    assert len(session.added) == 20


def test_add_traces_gives_up_but_continues_when_labels_exist(
    local_store, patched_labeling, stub_stage5, monkeypatch
):
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.time.sleep", lambda s: None)
    session = patched_labeling.session

    def always_rate_limited(traces):
        raise _RateLimited("HTTPError: 429 RESOURCE_EXHAUSTED Too many requests")

    session.add_traces = always_rate_limited
    traces = [_fake_trace(f"t{i}", labeled=(i < 12)) for i in range(20)]
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: traces)
    messages = []
    result = align_judge(
        local_store, "j", instructions="Rate {{ outputs }}", min_labels=10, log=messages.append
    )
    assert result["status"] == "aligned"  # stage 5 stubbed
    assert any("review queue could not be populated" in m for m in messages)
    state = load_state(local_store, "j")
    assert "traces_added" not in state or not state["traces_added"]


def test_add_traces_gives_up_and_raises_when_unlabeled(local_store, patched_labeling, monkeypatch):
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.time.sleep", lambda s: None)
    session = patched_labeling.session

    def always_rate_limited(traces):
        raise _RateLimited("HTTPError: 429 RESOURCE_EXHAUSTED Too many requests")

    session.add_traces = always_rate_limited
    traces = [_fake_trace(f"t{i}") for i in range(20)]  # no labels
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: traces)
    with pytest.raises(_RateLimited, match="RESOURCE_EXHAUSTED"):
        align_judge(local_store, "j", instructions="Rate {{ outputs }}", min_labels=10)
    state = load_state(local_store, "j")
    assert "traces_added" not in state or not state["traces_added"]


def test_add_traces_non_rate_limit_error_propagates_immediately(
    local_store, patched_labeling, monkeypatch
):
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.time.sleep", lambda s: None)
    session = patched_labeling.session
    calls = {"n": 0}

    def other_error(traces):
        calls["n"] += 1
        raise ValueError("boom")

    session.add_traces = other_error
    traces = [_fake_trace(f"t{i}") for i in range(20)]
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: traces)
    with pytest.raises(ValueError, match="boom"):
        align_judge(local_store, "j", instructions="Rate {{ outputs }}", min_labels=10)
    assert calls["n"] == 1


class _BadResponse(Exception):
    pass


def test_judge_values_returns_none_for_bad_response():
    def judge(*, trace):
        if trace.info.trace_id == "t1":
            raise _BadResponse("Failed to parse response from the scorer model")
        return True

    values = _judge_values(judge, [_fake_trace("t0"), _fake_trace("t1"), _fake_trace("t2")])
    assert values == [True, None, True]


def test_judge_values_parallel_preserves_order():
    # more traces than the default thread pool exercises the parallel path
    traces = [_fake_trace(f"t{i}") for i in range(12)]

    def judge(*, trace):
        if trace.info.trace_id == "t5":
            raise _BadResponse("Failed to parse response from the scorer model")
        return int(trace.info.trace_id[1:]) * 10

    values = _judge_values(judge, traces)
    assert values == [i * 10 for i in range(12) if i != 5][:5] + [None] + [
        i * 10 for i in range(6, 12)
    ]


def test_evaluate_skips_bad_traces_and_counts_errors(local_store, monkeypatch):
    traces = [_fake_trace(f"t{i}", labeled=True) for i in range(4)]
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.evaluate.search_traces", lambda *a, **kw: traces
    )

    class FlakyJudge:
        def __call__(self, *, trace):
            if trace.info.trace_id == "t1":
                raise _BadResponse("Failed to parse response from the scorer model")
            return True

    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.evaluate.get_scorer", lambda **kw: FlakyJudge()
    )
    summary = evaluate_judge(local_store, "j", split="all", repeats=2, seed=0)
    assert summary["scorer_errors"] == 2  # one bad trace x two repeats
    assert summary["n_traces"] == 3  # the bad trace is skipped in metrics
    assert summary["agreement_mean"] == 1.0


def test_evaluate_raises_when_majority_of_calls_fail(local_store, monkeypatch):
    traces = [_fake_trace(f"t{i}", labeled=True) for i in range(4)]
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.evaluate.search_traces", lambda *a, **kw: traces
    )

    class BrokenJudge:
        def __call__(self, *, trace):
            if trace.info.trace_id != "t0":
                raise _BadResponse("Failed to parse response from the scorer model")
            return True

    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.evaluate.get_scorer", lambda **kw: BrokenJudge()
    )
    # 3 of 4 traces fail on every repeat -> 6 of 8 calls, over half
    with pytest.raises(MlflowException, match="scorer calls failed"):
        evaluate_judge(local_store, "j", split="all", repeats=2, seed=0)


def test_active_experiment_set_before_first_labeling_call(
    local_store, patched_labeling, monkeypatch
):
    # The Databricks labeling store resolves sessions against the ACTIVE
    # experiment; align must set it before the first labeling call.
    import mlflow.genai.labeling as labeling_mod
    from mlflow.tracking.fluent import _get_experiment_id

    seen = {}
    session = patched_labeling.session
    monkeypatch.setattr(
        labeling_mod,
        "create_labeling_session",
        lambda **kw: (seen.setdefault("create", _get_experiment_id()), session)[1],
    )
    monkeypatch.setattr(
        labeling_mod,
        "get_labeling_session",
        lambda run_id: (seen.setdefault("get", _get_experiment_id()), session)[1],
    )
    traces = [_fake_trace(f"t{i}") for i in range(20)]
    monkeypatch.setattr(ALIGN_SEARCH, lambda *a, **kw: traces)
    align_judge(local_store, "j", instructions="Rate {{ outputs }}", min_labels=10)
    assert seen["create"] == local_store
    assert seen["get"] == local_store
