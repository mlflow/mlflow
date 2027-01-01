import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

import mlflow.store.tracing.sqlalchemy_store as sqlalchemy_store_module
from mlflow.entities import (
    AssessmentSource,
    AssessmentSourceType,
    Expectation,
    Feedback,
    trace_location,
)
from mlflow.entities.assessment import ExpectationValue, FeedbackValue
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_state import TraceState
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.store.db.db_types import MYSQL, SQLITE
from mlflow.store.tracking.dbmodels.models import SqlAssessments, SqlSpan
from mlflow.tracing.utils import generate_assessment_id
from mlflow.utils.time import get_current_time_millis

from tests.store.tracking.sqlalchemy_store.conftest import _create_trace, create_test_span

pytestmark = pytest.mark.notrackingurimock


def test_create_and_get_assessment(store_and_trace_info):
    store, trace_info = store_and_trace_info

    feedback = Feedback(
        trace_id=trace_info.request_id,
        name="correctness",
        value=True,
        rationale="The response is correct and well-formatted",
        source=AssessmentSource(
            source_type=AssessmentSourceType.HUMAN, source_id="evaluator@company.com"
        ),
        metadata={"project": "test-project", "version": "1.0"},
        span_id="span-123",
    )

    created_feedback = store.create_assessment(feedback)
    assert created_feedback.assessment_id is not None
    assert created_feedback.assessment_id.startswith("a-")
    assert created_feedback.trace_id == trace_info.request_id
    assert created_feedback.create_time_ms is not None
    assert created_feedback.name == "correctness"
    assert created_feedback.value is True
    assert created_feedback.rationale == "The response is correct and well-formatted"
    assert created_feedback.metadata == {"project": "test-project", "version": "1.0"}
    assert created_feedback.span_id == "span-123"
    assert created_feedback.valid
    with store.ManagedSessionMaker() as session:
        sql_assessment = session.get(SqlAssessments, created_feedback.assessment_id)
        assert sql_assessment.experiment_id == int(trace_info.experiment_id)
        assert sql_assessment.trace_timestamp_ms == trace_info.timestamp_ms
        assert sql_assessment.aggregate_value == 1.0
        assert sql_assessment.is_numeric_value is False

    expectation = Expectation(
        trace_id=trace_info.request_id,
        name="expected_response",
        value="The capital of France is Paris.",
        source=AssessmentSource(
            source_type=AssessmentSourceType.HUMAN, source_id="annotator@company.com"
        ),
        metadata={"context": "geography-qa", "difficulty": "easy"},
        span_id="span-456",
    )

    created_expectation = store.create_assessment(expectation)
    assert created_expectation.assessment_id != created_feedback.assessment_id
    assert created_expectation.trace_id == trace_info.request_id
    assert created_expectation.value == "The capital of France is Paris."
    assert created_expectation.metadata == {"context": "geography-qa", "difficulty": "easy"}
    assert created_expectation.span_id == "span-456"
    assert created_expectation.valid

    retrieved_feedback = store.get_assessment(trace_info.request_id, created_feedback.assessment_id)
    assert retrieved_feedback.name == "correctness"
    assert retrieved_feedback.value is True
    assert retrieved_feedback.rationale == "The response is correct and well-formatted"
    assert retrieved_feedback.metadata == {"project": "test-project", "version": "1.0"}
    assert retrieved_feedback.span_id == "span-123"
    assert retrieved_feedback.trace_id == trace_info.request_id
    assert retrieved_feedback.valid

    retrieved_expectation = store.get_assessment(
        trace_info.request_id, created_expectation.assessment_id
    )
    assert retrieved_expectation.value == "The capital of France is Paris."
    assert retrieved_expectation.metadata == {"context": "geography-qa", "difficulty": "easy"}
    assert retrieved_expectation.span_id == "span-456"
    assert retrieved_expectation.trace_id == trace_info.request_id
    assert retrieved_expectation.valid


def test_start_trace_sent_again_with_the_same_assessment_ids_stores_them_once(store):
    exp_id = store.create_experiment("test")
    feedback = Feedback(name="quality", value=True)
    feedback.assessment_id = generate_assessment_id()
    trace_info = TraceInfo(
        trace_id=f"tr-{uuid.uuid4().hex}",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=0,
        state=TraceState.OK,
        assessments=[feedback],
    )

    store.start_trace(trace_info)
    store.start_trace(trace_info)

    stored = store.get_trace_info(trace_info.trace_id).assessments
    assert [a.assessment_id for a in stored] == [feedback.assessment_id]


def test_log_spans_syncs_assessment_trace_timestamp(store):
    exp_id = store.create_experiment("sync-assessment-trace-timestamp")
    trace_id = "tr-sync-assessment-trace-timestamp"
    store.log_spans(
        exp_id,
        [create_test_span(trace_id, span_id=1, start_ns=2_000_000_000)],
    )
    assessment = store.create_assessment(
        Feedback(
            trace_id=trace_id,
            name="quality",
            value=True,
            source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
        )
    )

    store.log_spans(
        exp_id,
        [create_test_span(trace_id, span_id=2, start_ns=1_000_000_000)],
    )

    with store.ManagedSessionMaker() as session:
        sql_assessment = session.get(SqlAssessments, assessment.assessment_id)
        assert sql_assessment.trace_timestamp_ms == 1000
    assert store.get_trace_info(trace_id).timestamp_ms == 1000


def test_create_assessment_racing_with_earlier_span_uses_updated_trace_timestamp(
    store, monkeypatch
):
    if store.db_type in (MYSQL, SQLITE):
        pytest.skip(f"{store.db_type} does not support this concurrent row-lock test")

    exp_id = store.create_experiment("concurrent-assessment-trace-timestamp")
    trace_id = "tr-concurrent-assessment-trace-timestamp"
    store.log_spans(
        exp_id,
        [create_test_span(trace_id, span_id=1, start_ns=2_000_000_000)],
    )

    assessment_has_trace_lock = Event()
    release_assessment = Event()
    log_worker_started = Event()
    log_spans_started = Event()
    original_get_sql_trace_info = store.trace_store._get_sql_trace_info

    def get_sql_trace_info_and_hold_lock(*args, **kwargs):
        sql_trace_info = original_get_sql_trace_info(*args, **kwargs)
        if kwargs.get("for_update"):
            assessment_has_trace_lock.set()
            assert release_assessment.wait(timeout=10)
        return sql_trace_info

    original_bulk_upsert = sqlalchemy_store_module._bulk_upsert

    def bulk_upsert_and_signal(session, model, rows):
        if model is SqlSpan:
            log_spans_started.set()
        return original_bulk_upsert(session, model, rows)

    monkeypatch.setattr(store.trace_store, "_get_sql_trace_info", get_sql_trace_info_and_hold_lock)
    monkeypatch.setattr(sqlalchemy_store_module, "_bulk_upsert", bulk_upsert_and_signal)

    feedback = Feedback(
        trace_id=trace_id,
        name="quality",
        value=True,
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
    )

    def log_earlier_span():
        log_worker_started.set()
        store.log_spans(
            exp_id,
            [create_test_span(trace_id, span_id=2, start_ns=1_000_000_000)],
        )

    with ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="test-assessment-trace-timestamp"
    ) as executor:
        create_future = executor.submit(store.create_assessment, feedback)
        assert assessment_has_trace_lock.wait(timeout=10)
        log_future = executor.submit(log_earlier_span)
        assert log_worker_started.wait(timeout=10)
        try:
            assert not log_spans_started.wait(timeout=0.5)
        finally:
            release_assessment.set()
        assessment = create_future.result(timeout=10)
        log_future.result(timeout=10)

    with store.ManagedSessionMaker() as session:
        sql_assessment = session.get(SqlAssessments, assessment.assessment_id)
        assert sql_assessment.trace_timestamp_ms == 1000
    assert store.get_trace_info(trace_id).timestamp_ms == 1000


def test_get_assessment_errors(store_and_trace_info):
    store, trace_info = store_and_trace_info

    with pytest.raises(MlflowException, match=r"Trace with (ID|request_id) 'fake_trace' not found"):
        store.get_assessment("fake_trace", "fake_assessment")

    with pytest.raises(
        MlflowException,
        match=r"Assessment with ID 'fake_assessment' not found for trace",
    ):
        store.get_assessment(trace_info.request_id, "fake_assessment")


def test_update_assessment_feedback(store_and_trace_info):
    store, trace_info = store_and_trace_info

    original_feedback = Feedback(
        trace_id=trace_info.request_id,
        name="correctness",
        value=True,
        rationale="Original rationale",
        source=AssessmentSource(
            source_type=AssessmentSourceType.HUMAN, source_id="evaluator@company.com"
        ),
        metadata={"project": "test-project", "version": "1.0"},
        span_id="span-123",
    )

    created_feedback = store.create_assessment(original_feedback)
    original_id = created_feedback.assessment_id

    updated_feedback = store.update_assessment(
        trace_id=trace_info.request_id,
        assessment_id=original_id,
        name="correctness_updated",
        feedback=FeedbackValue(value=False),
        rationale="Updated rationale",
        metadata={"project": "test-project", "version": "2.0", "new_field": "added"},
    )

    assert updated_feedback.assessment_id == original_id
    assert updated_feedback.name == "correctness_updated"
    assert updated_feedback.value is False
    assert updated_feedback.rationale == "Updated rationale"
    assert updated_feedback.metadata == {
        "project": "test-project",
        "version": "2.0",
        "new_field": "added",
    }
    assert updated_feedback.span_id == "span-123"
    assert updated_feedback.source.source_id == "evaluator@company.com"
    assert updated_feedback.valid is True
    with store.ManagedSessionMaker() as session:
        sql_assessment = session.get(SqlAssessments, original_id)
        assert sql_assessment.aggregate_value == 0.0
        assert sql_assessment.is_numeric_value is False

    retrieved = store.get_assessment(trace_info.request_id, original_id)
    assert retrieved.value is False
    assert retrieved.name == "correctness_updated"
    assert retrieved.rationale == "Updated rationale"


def test_update_assessment_expectation(store_and_trace_info):
    store, trace_info = store_and_trace_info

    original_expectation = Expectation(
        trace_id=trace_info.request_id,
        name="expected_response",
        value="The capital of France is Paris.",
        source=AssessmentSource(
            source_type=AssessmentSourceType.HUMAN, source_id="annotator@company.com"
        ),
        metadata={"context": "geography-qa"},
        span_id="span-456",
    )

    created_expectation = store.create_assessment(original_expectation)
    original_id = created_expectation.assessment_id

    updated_expectation = store.update_assessment(
        trace_id=trace_info.request_id,
        assessment_id=original_id,
        expectation=ExpectationValue(value="The capital and largest city of France is Paris."),
        metadata={"context": "geography-qa", "updated": "true"},
    )

    assert updated_expectation.assessment_id == original_id
    assert updated_expectation.name == "expected_response"
    assert updated_expectation.value == "The capital and largest city of France is Paris."
    assert updated_expectation.metadata == {"context": "geography-qa", "updated": "true"}
    assert updated_expectation.span_id == "span-456"
    assert updated_expectation.source.source_id == "annotator@company.com"


def test_update_assessment_partial_fields(store_and_trace_info):
    store, trace_info = store_and_trace_info

    original_feedback = Feedback(
        trace_id=trace_info.request_id,
        name="quality",
        value=5,
        rationale="Original rationale",
        source=AssessmentSource(source_type=AssessmentSourceType.CODE),
        metadata={"scorer": "automated"},
    )

    created_feedback = store.create_assessment(original_feedback)
    original_id = created_feedback.assessment_id

    updated_feedback = store.update_assessment(
        trace_id=trace_info.request_id,
        assessment_id=original_id,
        rationale="Updated rationale only",
    )

    assert updated_feedback.assessment_id == original_id
    assert updated_feedback.name == "quality"
    assert updated_feedback.value == 5
    assert updated_feedback.rationale == "Updated rationale only"
    assert updated_feedback.metadata == {"scorer": "automated"}


def test_update_assessment_type_validation(store_and_trace_info):
    store, trace_info = store_and_trace_info

    feedback = Feedback(
        trace_id=trace_info.request_id,
        name="test_feedback",
        value="original",
        source=AssessmentSource(source_type=AssessmentSourceType.CODE),
    )
    created_feedback = store.create_assessment(feedback)

    with pytest.raises(
        MlflowException, match=r"Cannot update expectation value on a Feedback assessment"
    ):
        store.update_assessment(
            trace_id=trace_info.request_id,
            assessment_id=created_feedback.assessment_id,
            expectation=ExpectationValue(value="This should fail"),
        )

    expectation = Expectation(
        trace_id=trace_info.request_id,
        name="test_expectation",
        value="original_expected",
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
    )
    created_expectation = store.create_assessment(expectation)

    with pytest.raises(
        MlflowException, match=r"Cannot update feedback value on an Expectation assessment"
    ):
        store.update_assessment(
            trace_id=trace_info.request_id,
            assessment_id=created_expectation.assessment_id,
            feedback=FeedbackValue(value="This should fail"),
        )


def test_update_assessment_errors(store_and_trace_info):
    store, trace_info = store_and_trace_info

    with pytest.raises(MlflowException, match=r"Trace with (ID|request_id) 'fake_trace' not found"):
        store.update_assessment(
            trace_id="fake_trace", assessment_id="fake_assessment", rationale="This should fail"
        )

    with pytest.raises(
        MlflowException,
        match=r"Assessment with ID 'fake_assessment' not found for trace",
    ):
        store.update_assessment(
            trace_id=trace_info.request_id,
            assessment_id="fake_assessment",
            rationale="This should fail",
        )


def test_update_assessment_metadata_merging(store_and_trace_info):
    store, trace_info = store_and_trace_info

    original = Feedback(
        trace_id=trace_info.request_id,
        name="test",
        value="original",
        source=AssessmentSource(source_type=AssessmentSourceType.CODE),
        metadata={"keep": "this", "override": "old_value", "remove_me": "will_stay"},
    )

    created = store.create_assessment(original)

    updated = store.update_assessment(
        trace_id=trace_info.request_id,
        assessment_id=created.assessment_id,
        metadata={"override": "new_value", "new_key": "new_value"},
    )

    expected_metadata = {
        "keep": "this",
        "override": "new_value",
        "remove_me": "will_stay",
        "new_key": "new_value",
    }
    assert updated.metadata == expected_metadata


def test_update_assessment_timestamps(store_and_trace_info):
    store, trace_info = store_and_trace_info

    original = Feedback(
        trace_id=trace_info.request_id,
        name="test",
        value="original",
        source=AssessmentSource(source_type=AssessmentSourceType.CODE),
    )

    created = store.create_assessment(original)
    original_create_time = created.create_time_ms
    original_update_time = created.last_update_time_ms

    time.sleep(0.001)

    updated = store.update_assessment(
        trace_id=trace_info.request_id,
        assessment_id=created.assessment_id,
        name="updated_name",
    )

    assert updated.create_time_ms == original_create_time
    assert updated.last_update_time_ms > original_update_time


def test_create_assessment_with_overrides(store_and_trace_info):
    store, trace_info = store_and_trace_info

    original_feedback = Feedback(
        trace_id=trace_info.request_id,
        name="quality",
        value="poor",
        source=AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE),
    )

    created_original = store.create_assessment(original_feedback)

    override_feedback = Feedback(
        trace_id=trace_info.request_id,
        name="quality",
        value="excellent",
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
        overrides=created_original.assessment_id,
    )

    created_override = store.create_assessment(override_feedback)

    assert created_override.overrides == created_original.assessment_id
    assert created_override.value == "excellent"
    assert created_override.valid is True

    retrieved_original = store.get_assessment(trace_info.request_id, created_original.assessment_id)
    assert retrieved_original.valid is False
    assert retrieved_original.value == "poor"


def test_create_expectation_with_rationale_and_overrides(store_and_trace_info):
    store, trace_info = store_and_trace_info

    original = store.create_assessment(
        Expectation(
            trace_id=trace_info.request_id,
            name="should_escalate",
            value="yes",
            rationale="Asked for a human twice.",
        )
    )
    override = store.create_assessment(
        Expectation(
            trace_id=trace_info.request_id,
            name="should_escalate",
            value="no",
            rationale="Changed my mind.",
            overrides=original.assessment_id,
        )
    )

    retrieved_override = store.get_assessment(trace_info.request_id, override.assessment_id)
    assert retrieved_override.rationale == "Changed my mind."
    assert retrieved_override.overrides == original.assessment_id
    assert retrieved_override.valid is True

    retrieved_original = store.get_assessment(trace_info.request_id, original.assessment_id)
    assert retrieved_original.rationale == "Asked for a human twice."
    assert retrieved_original.valid is False


def test_update_expectation_preserves_and_replaces_rationale(store_and_trace_info):
    store, trace_info = store_and_trace_info

    created = store.create_assessment(
        Expectation(
            trace_id=trace_info.request_id,
            name="should_escalate",
            value="yes",
            rationale="Asked for a human twice.",
        )
    )

    updated = store.update_assessment(
        trace_id=trace_info.request_id,
        assessment_id=created.assessment_id,
        expectation=ExpectationValue(value="no"),
    )
    assert updated.rationale == "Asked for a human twice."
    retrieved = store.get_assessment(trace_info.request_id, created.assessment_id)
    assert retrieved.value == "no"
    assert retrieved.rationale == "Asked for a human twice."

    updated = store.update_assessment(
        trace_id=trace_info.request_id,
        assessment_id=created.assessment_id,
        rationale="Changed my mind.",
    )
    assert updated.rationale == "Changed my mind."
    retrieved = store.get_assessment(trace_info.request_id, created.assessment_id)
    assert retrieved.rationale == "Changed my mind."


def test_create_assessment_override_nonexistent(store_and_trace_info):
    store, trace_info = store_and_trace_info

    override_feedback = Feedback(
        trace_id=trace_info.request_id,
        name="quality",
        value="excellent",
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
        overrides="nonexistent-assessment-id",
    )

    with pytest.raises(
        MlflowException, match=r"Assessment with ID 'nonexistent-assessment-id' not found"
    ):
        store.create_assessment(override_feedback)


def test_delete_assessment_idempotent(store_and_trace_info):
    store, trace_info = store_and_trace_info

    feedback = Feedback(
        trace_id=trace_info.request_id,
        name="test",
        value="test_value",
        source=AssessmentSource(source_type=AssessmentSourceType.CODE),
    )

    created_feedback = store.create_assessment(feedback)

    retrieved = store.get_assessment(trace_info.request_id, created_feedback.assessment_id)
    assert retrieved.assessment_id == created_feedback.assessment_id

    store.delete_assessment(trace_info.request_id, created_feedback.assessment_id)

    with pytest.raises(
        MlflowException,
        match=rf"Assessment with ID '{created_feedback.assessment_id}' not found for trace",
    ):
        store.get_assessment(trace_info.request_id, created_feedback.assessment_id)

    store.delete_assessment(trace_info.request_id, created_feedback.assessment_id)
    store.delete_assessment(trace_info.request_id, "fake_assessment_id")


def test_delete_assessment_override_behavior(store_and_trace_info):
    store, trace_info = store_and_trace_info

    original = store.create_assessment(
        Feedback(
            trace_id=trace_info.request_id,
            name="original",
            value="original_value",
            source=AssessmentSource(source_type=AssessmentSourceType.CODE),
        ),
    )

    override = store.create_assessment(
        Feedback(
            trace_id=trace_info.request_id,
            name="override",
            value="override_value",
            source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
            overrides=original.assessment_id,
        ),
    )

    assert store.get_assessment(trace_info.request_id, original.assessment_id).valid is False
    assert store.get_assessment(trace_info.request_id, override.assessment_id).valid is True

    store.delete_assessment(trace_info.request_id, override.assessment_id)

    with pytest.raises(MlflowException, match="not found"):
        store.get_assessment(trace_info.request_id, override.assessment_id)
    assert store.get_assessment(trace_info.request_id, original.assessment_id).valid is True


def _create_original_and_overrides(store, trace_id, reviewers):
    original = store.create_assessment(
        Feedback(
            trace_id=trace_id,
            name="correctness",
            value=False,
            source=AssessmentSource(source_type=AssessmentSourceType.CODE),
        ),
    )
    overrides = [_create_override(store, trace_id, original, user) for user in reviewers]
    return original, overrides


def _create_override(store, trace_id, original, user):
    return store.create_assessment(
        Feedback(
            trace_id=trace_id,
            name="correctness",
            value=True,
            source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id=user),
            overrides=original.assessment_id,
        ),
    )


@pytest.mark.parametrize("delete_order", [(0, 1), (1, 0)])
def test_delete_assessment_with_multiple_overrides(store_and_trace_info, delete_order):
    store, trace_info = store_and_trace_info
    trace_id = trace_info.request_id

    original, overrides = _create_original_and_overrides(
        store, trace_id, ["reviewer-a", "reviewer-b"]
    )
    first, second = (overrides[i] for i in delete_order)

    store.delete_assessment(trace_id, first.assessment_id)
    assert store.get_assessment(trace_id, original.assessment_id).valid is False
    assert store.get_assessment(trace_id, second.assessment_id).valid is True

    store.delete_assessment(trace_id, second.assessment_id)
    assert store.get_assessment(trace_id, original.assessment_id).valid is True


def _run_while_holding_trace_lock(store, monkeypatch, first_op, second_op):
    """
    Run ``first_op`` and pause it right after it takes the trace row lock, then run ``second_op``
    and check that it blocks on the same lock until ``first_op`` commits.
    """
    first_has_lock = Event()
    release_first = Event()
    second_reached_lock = Event()
    second_has_lock = Event()
    original_get_sql_trace_info = store.trace_store._get_sql_trace_info

    def get_sql_trace_info_and_hold_lock(*args, **kwargs):
        if not kwargs.get("for_update"):
            return original_get_sql_trace_info(*args, **kwargs)
        if not first_has_lock.is_set():
            sql_trace_info = original_get_sql_trace_info(*args, **kwargs)
            first_has_lock.set()
            assert release_first.wait(timeout=10)
            return sql_trace_info
        second_reached_lock.set()
        sql_trace_info = original_get_sql_trace_info(*args, **kwargs)
        second_has_lock.set()
        return sql_trace_info

    monkeypatch.setattr(store.trace_store, "_get_sql_trace_info", get_sql_trace_info_and_hold_lock)

    with ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="test-override-trace-lock"
    ) as executor:
        first_future = executor.submit(first_op)
        assert first_has_lock.wait(timeout=10)
        second_future = executor.submit(second_op)
        try:
            assert second_reached_lock.wait(timeout=10)
            assert not second_has_lock.wait(timeout=0.5)
        finally:
            release_first.set()
        first_future.result(timeout=10)
        return second_future.result(timeout=10)


def test_concurrent_delete_of_overrides_restores_original(store_and_trace_info, monkeypatch):
    store, trace_info = store_and_trace_info
    if store.db_type == SQLITE:
        pytest.skip("SQLite does not support this concurrent row-lock test")

    trace_id = trace_info.request_id
    original, (first, second) = _create_original_and_overrides(
        store, trace_id, ["reviewer-a", "reviewer-b"]
    )

    _run_while_holding_trace_lock(
        store,
        monkeypatch,
        lambda: store.delete_assessment(trace_id, first.assessment_id),
        lambda: store.delete_assessment(trace_id, second.assessment_id),
    )

    # Without the lock, each deletion would see the other override and skip the restore
    assert store.get_assessment(trace_id, original.assessment_id).valid is True


@pytest.mark.parametrize("delete_first", [True, False])
def test_concurrent_create_and_delete_of_overrides_keeps_original_invalid(
    store_and_trace_info, monkeypatch, delete_first
):
    store, trace_info = store_and_trace_info
    if store.db_type == SQLITE:
        pytest.skip("SQLite does not support this concurrent row-lock test")

    trace_id = trace_info.request_id
    original, (existing,) = _create_original_and_overrides(store, trace_id, ["reviewer-a"])
    created = []

    def delete_existing():
        store.delete_assessment(trace_id, existing.assessment_id)

    def create_new():
        created.append(_create_override(store, trace_id, original, "reviewer-b"))

    ops = (delete_existing, create_new) if delete_first else (create_new, delete_existing)
    _run_while_holding_trace_lock(store, monkeypatch, *ops)

    assert store.get_assessment(trace_id, original.assessment_id).valid is False
    assert store.get_assessment(trace_id, created[0].assessment_id).valid is True


def test_assessment_with_run_id(store_and_trace_info):
    store, trace_info = store_and_trace_info

    run = store.create_run(
        experiment_id=trace_info.experiment_id,
        user_id="test_user",
        start_time=get_current_time_millis(),
        tags=[],
        run_name="test_run",
    )

    feedback = Feedback(
        trace_id=trace_info.request_id,
        name="run_feedback",
        value="excellent",
        source=AssessmentSource(source_type=AssessmentSourceType.CODE),
    )
    feedback.run_id = run.info.run_id

    created_feedback = store.create_assessment(feedback)
    assert created_feedback.run_id == run.info.run_id

    retrieved_feedback = store.get_assessment(trace_info.request_id, created_feedback.assessment_id)
    assert retrieved_feedback.run_id == run.info.run_id


def test_assessment_with_error(store_and_trace_info):
    store, trace_info = store_and_trace_info

    try:
        raise ValueError("Test error message")
    except ValueError as test_error:
        feedback = Feedback(
            trace_id=trace_info.request_id,
            name="error_feedback",
            value=None,
            error=test_error,
            source=AssessmentSource(source_type=AssessmentSourceType.CODE),
        )

    created_feedback = store.create_assessment(feedback)
    assert created_feedback.error.error_message == "Test error message"
    assert created_feedback.error.error_code == "ValueError"
    assert created_feedback.error.stack_trace is not None
    assert "ValueError: Test error message" in created_feedback.error.stack_trace
    assert "test_assessment_with_error" in created_feedback.error.stack_trace

    retrieved_feedback = store.get_assessment(trace_info.request_id, created_feedback.assessment_id)
    assert retrieved_feedback.error.error_message == "Test error message"
    assert retrieved_feedback.error.error_code == "ValueError"
    assert retrieved_feedback.error.stack_trace is not None
    assert "ValueError: Test error message" in retrieved_feedback.error.stack_trace
    assert created_feedback.error.stack_trace == retrieved_feedback.error.stack_trace


def test_start_trace_with_assessments_missing_trace_id(store):
    """
    Regression test for NOT NULL constraint on assessments.trace_id during trace export.

    During normal trace export (MlflowV3SpanExporter), two things happen:

    1. log_spans() is called incrementally as each span completes. Internally this calls
       start_trace(), creating the trace row in the DB.
    2. When the root span finishes, _log_trace() calls start_trace() again with the full
       TraceInfo — including any assessments attached to the trace.

    Because the trace row already exists from step 1, the second start_trace() hits an
    IntegrityError and falls back to session.merge(). Assessments created standalone
    (e.g. returned by custom metric functions) have trace_id=None by design. Without
    backfilling trace_id before the merge, SQLAlchemy updates the assessment row with
    trace_id=NULL, violating the NOT NULL constraint on assessments.trace_id.
    """
    exp_id = store.create_experiment("test_assessment_trace_id")
    timestamp_ms = get_current_time_millis()
    trace_id = f"tr-{uuid.uuid4()}"

    # Step 1: log_spans() creates the trace row as spans are exported incrementally.
    store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=timestamp_ms,
            execution_duration=0,
            state=TraceState.OK,
            tags={},
            trace_metadata={},
            client_request_id=f"cr-{uuid.uuid4()}",
            request_preview=None,
            response_preview=None,
        ),
    )

    # Assessment with trace_id=None, as returned by custom metric functions.
    assessment = Feedback(
        name="test_feedback",
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="user1"),
        trace_id=None,
        value="good",
    )

    # Step 2: _log_trace() calls start_trace() with the full TraceInfo (including
    # assessments) after the root span finishes. The trace already exists from step 1,
    # so this hits the IntegrityError -> session.merge() path. Before the fix, this
    # raised sqlite3.IntegrityError because assessment.trace_id was None.
    result = store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=timestamp_ms,
            execution_duration=100,
            state=TraceState.OK,
            tags={},
            trace_metadata={},
            client_request_id=f"cr-{uuid.uuid4()}",
            request_preview="request",
            response_preview="response",
            assessments=[assessment],
        ),
    )

    assert len(result.assessments) == 1
    assert result.assessments[0].trace_id == trace_id
    assert result.assessments[0].name == "test_feedback"


def test_create_assessment_for_deleted_trace_returns_not_found(store):
    # The actual repro: a trace that exists is deleted (e.g. while still attached to a
    # review queue), then a review is submitted for it. The assessment insert trips the
    # trace_id foreign key; the store must surface a clean "not found" rather than the raw
    # SQL error. Runs in both fixture modes: workspace mode raises in
    # `_validate_trace_accessible`; single-tenant mode hits the IntegrityError fallback.
    exp_id = store.create_experiment("assess_deleted_trace")
    _create_trace(store, "tr-doomed", experiment_id=exp_id)
    store.delete_traces(exp_id, trace_ids=["tr-doomed"])

    feedback = Feedback(
        trace_id="tr-doomed",
        name="quality",
        value="looks good",
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="reviewer"),
    )
    with pytest.raises(MlflowException, match="not found") as exc:
        store.create_assessment(feedback)
    assert exc.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
    message = str(exc.value)
    assert "IntegrityError" not in message
    assert "INSERT INTO" not in message


def test_create_assessment_constraint_violation_is_not_reported_as_missing_trace(
    store_and_trace_info,
):
    # An IntegrityError unrelated to the trace foreign key (here a duplicate
    # assessment_id primary key, on a trace that exists) must not be mislabeled as
    # "trace not found". It should raise a generic, non-SQL-leaking error instead.
    store, trace_info = store_and_trace_info
    source = AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="reviewer")

    first = Feedback(trace_id=trace_info.request_id, name="quality", value="a", source=source)
    first.assessment_id = "a-duplicate-id"
    store.create_assessment(first)

    second = Feedback(trace_id=trace_info.request_id, name="quality", value="b", source=source)
    second.assessment_id = "a-duplicate-id"
    with pytest.raises(MlflowException, match="constraint violation") as exc:
        store.create_assessment(second)
    assert exc.value.error_code == ErrorCode.Name(INTERNAL_ERROR)
    message = str(exc.value)
    assert "not found" not in message
    assert "IntegrityError" not in message
    assert "INSERT INTO" not in message


def test_start_trace_rejects_assessment_from_another_trace(store):
    exp_id = store.create_experiment("assessment_owner")
    _create_trace(store, "tr-victim", experiment_id=exp_id)
    victim = store.create_assessment(
        Feedback(
            trace_id="tr-victim",
            name="quality",
            value="good",
            source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="user1"),
        )
    )
    _create_trace(store, "tr-other", experiment_id=exp_id)

    stolen = Feedback(
        trace_id="tr-other",
        name="quality",
        value="bad",
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="user2"),
    )
    stolen.assessment_id = victim.assessment_id
    with pytest.raises(MlflowException, match="belongs to another trace"):
        store.start_trace(
            TraceInfo(
                trace_id="tr-other",
                trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
                request_time=get_current_time_millis(),
                execution_duration=0,
                state=TraceState.OK,
                assessments=[stolen],
            )
        )

    kept = store.get_assessment("tr-victim", victim.assessment_id)
    assert kept.value == "good"


@pytest.mark.parametrize(
    "assessment_id",
    [
        "",
        "../../../workspaces/other",
        "a-1/other",
        "a-1\\other",
        ".",
        "..",
        "a-1?x=1",
        "a-1#x",
        "a-1%2F",
        "a-1\nx",
    ],
)
def test_create_assessment_rejects_assessment_id_outside_one_path_segment(
    store_and_trace_info, assessment_id
):
    store, trace_info = store_and_trace_info
    feedback = Feedback(
        trace_id=trace_info.request_id,
        name="correctness",
        value=True,
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="user1"),
    )
    feedback.assessment_id = assessment_id

    with pytest.raises(MlflowException, match="assessment_id") as e:
        store.create_assessment(feedback)
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"
    assert store.get_trace_info(trace_info.request_id).assessments == []


@pytest.mark.parametrize(
    "assessment_id", ["a-0123456789abcdef", "my_assessment.v1", "...", "a-1.", ".. "]
)
def test_create_assessment_accepts_client_assessment_id(store_and_trace_info, assessment_id):
    store, trace_info = store_and_trace_info
    feedback = Feedback(
        trace_id=trace_info.request_id,
        name="correctness",
        value=True,
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="user1"),
    )
    feedback.assessment_id = assessment_id

    created = store.create_assessment(feedback)

    assert created.assessment_id == assessment_id
    assert store.get_assessment(trace_info.request_id, assessment_id).name == "correctness"


@pytest.mark.parametrize("assessment_id", ["", "../../../workspaces/other"])
def test_start_trace_rejects_assessment_id_outside_one_path_segment(store, assessment_id):
    exp_id = store.create_experiment("test_start_trace_assessment_id")
    trace_id = f"tr-{uuid.uuid4().hex}"
    feedback = Feedback(
        name="correctness",
        value=True,
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="user1"),
    )
    feedback.assessment_id = assessment_id

    with pytest.raises(MlflowException, match="assessment_id") as e:
        store.start_trace(
            TraceInfo(
                trace_id=trace_id,
                trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
                request_time=get_current_time_millis(),
                execution_duration=0,
                state=TraceState.OK,
                assessments=[feedback],
            )
        )
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"
    with pytest.raises(MlflowException, match="not found"):
        store.get_trace_info(trace_id)
