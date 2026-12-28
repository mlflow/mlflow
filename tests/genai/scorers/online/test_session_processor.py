import json
import subprocess
import sys
import time
import uuid
from unittest.mock import MagicMock, patch

import pytest

from mlflow.entities import AssessmentSource, AssessmentSourceType, Trace, TraceData, TraceInfo
from mlflow.entities.assessment import Assessment, Feedback
from mlflow.entities.span import create_mlflow_span
from mlflow.entities.trace_location import (
    MlflowExperimentLocation,
    TraceLocation,
    TraceLocationType,
)
from mlflow.entities.trace_state import TraceState
from mlflow.genai import scorer
from mlflow.genai.evaluation.entities import EvalItem, EvalResult
from mlflow.genai.scorers.base import _UnexecutedDecoratorScorer
from mlflow.genai.scorers.builtin_scorers import ConversationCompleteness
from mlflow.genai.scorers.online.container_scoring import OnlineContainerScorer
from mlflow.genai.scorers.online.entities import CompletedSession, OnlineScorer, OnlineScoringConfig
from mlflow.genai.scorers.online.sampler import OnlineScorerSampler
from mlflow.genai.scorers.online.session_checkpointer import (
    OnlineSessionCheckpointManager,
    OnlineSessionScoringCheckpoint,
    OnlineSessionScoringTimeWindow,
)
from mlflow.genai.scorers.online.session_processor import (
    OnlineSessionScoringProcessor,
    SessionScoringTask,
)
from mlflow.genai.scorers.online.trace_loader import OnlineTraceLoader
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracing.constant import (
    AssessmentMetadataKey,
    SpanAttributeKey,
    SpansLocation,
    TraceMetadataKey,
    TraceTagKey,
)

from tests.tracing.helper import create_mock_otel_span, create_otlp_ingested_span


def make_online_scorer(scorer, sample_rate: float = 1.0, filter_string: str | None = None):
    config = OnlineScoringConfig(
        online_scoring_config_id=uuid.uuid4().hex,
        scorer_id=uuid.uuid4().hex,
        sample_rate=sample_rate,
        experiment_id="exp1",
        filter_string=filter_string,
    )
    return OnlineScorer(
        name=scorer.name, serialized_scorer=json.dumps(scorer.model_dump()), online_config=config
    )


def make_completed_session(
    session_id: str, first_trace_timestamp_ms: int, last_trace_timestamp_ms: int
):
    return CompletedSession(
        session_id=session_id,
        first_trace_timestamp_ms=first_trace_timestamp_ms,
        last_trace_timestamp_ms=last_trace_timestamp_ms,
    )


@pytest.fixture(autouse=True)
def reset_session_level_online_warned(monkeypatch):
    """Isolate the once-per-process session_level warning set between tests."""
    monkeypatch.setattr("mlflow.genai.scorers.base._SESSION_LEVEL_ONLINE_WARNED", set())


def make_trace_info(trace_id: str, timestamp_ms: int = 1000):
    return TraceInfo(
        trace_id=trace_id,
        trace_location=TraceLocation(
            type=TraceLocationType.MLFLOW_EXPERIMENT,
            mlflow_experiment=MlflowExperimentLocation(experiment_id="exp1"),
        ),
        request_time=timestamp_ms,
        state=TraceState.OK,
    )


def make_trace(trace_id: str, timestamp_ms: int = 1000, assessments=None):
    return Trace(
        info=TraceInfo(
            trace_id=trace_id,
            trace_location=TraceLocation(
                type=TraceLocationType.MLFLOW_EXPERIMENT,
                mlflow_experiment=MlflowExperimentLocation(experiment_id="exp1"),
            ),
            request_time=timestamp_ms,
            state=TraceState.OK,
            assessments=assessments or [],
        ),
        data=TraceData(spans=[]),
    )


def make_processor(loader, checkpoint_mgr, sampler, store):
    return OnlineSessionScoringProcessor(
        trace_loader=loader,
        checkpoint_manager=checkpoint_mgr,
        sampler=sampler,
        experiment_id="exp1",
        tracking_store=store,
    )


def make_assessment(
    assessment_id: str,
    name: str,
    session_id: str | None = None,
    source_type: str = AssessmentSourceType.LLM_JUDGE,
):
    assessment = MagicMock(spec=Assessment)
    assessment.assessment_id = assessment_id
    assessment.name = name
    assessment.source = AssessmentSource(source_type=source_type, source_id="source")
    assessment.metadata = (
        {AssessmentMetadataKey.ONLINE_SCORING_SESSION_ID: session_id} if session_id else {}
    )
    return assessment


@pytest.fixture
def mock_trace_loader():
    return MagicMock(spec=OnlineTraceLoader)


@pytest.fixture
def mock_checkpoint_manager():
    manager = MagicMock(spec=OnlineSessionCheckpointManager)
    manager.calculate_time_window.return_value = OnlineSessionScoringTimeWindow(
        min_last_trace_timestamp_ms=1000, max_last_trace_timestamp_ms=2000
    )
    manager.get_checkpoint.return_value = None
    return manager


@pytest.fixture
def mock_tracking_store():
    return MagicMock()


@pytest.fixture
def sampler_with_scorers():
    return OnlineScorerSampler([make_online_scorer(ConversationCompleteness(), sample_rate=1.0)])


@pytest.fixture
def empty_sampler():
    return OnlineScorerSampler([])


@pytest.fixture
def mock_evaluate():
    with patch("mlflow.genai.evaluation.session_utils.evaluate_session_level_scorers") as mock:
        yield mock


@pytest.fixture
def mock_log_assessments():
    with patch("mlflow.genai.evaluation.harness._log_assessments") as mock:
        yield mock


@pytest.fixture
def mock_score_session():
    with patch(
        "mlflow.genai.scorers.online.session_processor.OnlineSessionScoringProcessor._score_session"
    ) as mock:
        yield mock


def test_process_sessions_skips_when_no_scorers(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store, empty_sampler
):
    """
    Scenario: No online scorers are configured.

    When there are no scorers, the processor should skip all processing work
    (no time window calculation, no session fetching) to avoid unnecessary overhead.
    """
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, empty_sampler, mock_tracking_store
    )
    processor.process_sessions()

    mock_checkpoint_manager.calculate_time_window.assert_not_called()
    mock_tracking_store.find_completed_sessions.assert_not_called()


def test_process_sessions_updates_checkpoint_when_no_sessions(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store, sampler_with_scorers
):
    """
    Scenario: Scorers are configured but no completed sessions are found in the time window.

    The processor should advance the checkpoint to the end of the time window
    (max_last_trace_timestamp_ms) to avoid reprocessing the same empty window on the next run.
    """
    mock_tracking_store.find_completed_sessions.return_value = []
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    processor.process_sessions()

    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == 2000
    assert checkpoint.session_id is None


@pytest.mark.parametrize("max_last_trace_timestamp_ms", [1500, 2000])
def test_process_sessions_waits_when_window_end_is_not_after_checkpoint(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_score_session,
    max_last_trace_timestamp_ms,
):
    # e.g. the completion buffer was increased after the checkpoint was written
    mock_checkpoint_manager.calculate_time_window.return_value = OnlineSessionScoringTimeWindow(
        min_last_trace_timestamp_ms=2000,
        max_last_trace_timestamp_ms=max_last_trace_timestamp_ms,
    )
    mock_checkpoint_manager.get_checkpoint.return_value = OnlineSessionScoringCheckpoint(
        timestamp_ms=2000, session_id="sess-001"
    )
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    processor.process_sessions()

    mock_tracking_store.find_completed_sessions.assert_not_called()
    mock_score_session.assert_not_called()
    mock_checkpoint_manager.persist_checkpoint.assert_not_called()


def test_process_sessions_repairs_future_checkpoint(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_score_session,
):
    current_time_ms = 1_000_000
    future_timestamp_ms = current_time_ms + 86_400_000
    mock_checkpoint_manager.calculate_time_window.return_value = OnlineSessionScoringTimeWindow(
        min_last_trace_timestamp_ms=future_timestamp_ms,
        max_last_trace_timestamp_ms=current_time_ms - 60_000,
    )
    mock_checkpoint_manager.get_checkpoint.return_value = OnlineSessionScoringCheckpoint(
        timestamp_ms=future_timestamp_ms, session_id="sess-001"
    )
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )

    with patch("mlflow.genai.scorers.online.session_processor.time.time", return_value=1000):
        processor.process_sessions()

    mock_tracking_store.find_completed_sessions.assert_not_called()
    mock_score_session.assert_not_called()
    mock_checkpoint_manager.persist_checkpoint.assert_called_once()
    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == current_time_ms - 60_000
    assert checkpoint.session_id is None


def test_process_sessions_filters_checkpoint_boundary(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_score_session,
):
    """
    Scenario: Four sessions exist at the checkpoint boundary (timestamp=1000),
    where sessions sess-001 and sess-002 were already scored in a previous run
    (checkpoint at timestamp=1000, session_id=sess-002).

    The processor should only score sess-003 (at same timestamp but after checkpoint
    session_id) and sess-004 (at later timestamp), filtering out sess-001 and sess-002
    to avoid duplicate scoring.
    """
    mock_checkpoint_manager.get_checkpoint.return_value = OnlineSessionScoringCheckpoint(
        timestamp_ms=1000, session_id="sess-002"
    )
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1000),
        make_completed_session("sess-002", 500, 1000),
        make_completed_session("sess-003", 500, 1000),
        make_completed_session("sess-004", 500, 1500),
    ]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    processor.process_sessions()

    assert mock_score_session.call_count == 2
    scored_tasks = [call[0][0] for call in mock_score_session.call_args_list]
    assert scored_tasks[0].session.session_id == "sess-003"
    assert scored_tasks[1].session.session_id == "sess-004"


def test_session_rescored_when_new_trace_added_after_checkpoint(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_evaluate,
):
    """
    Scenario: A session (sess-001) was previously scored when its last trace was at
    timestamp 1000, but a new trace (tr-002) was added at timestamp 2000, making the
    session "complete" again with a new last_trace_timestamp.

    The processor should re-score the session with all traces (including the new one)
    and update old assessments with new scores that incorporate the additional trace.
    """
    mock_checkpoint_manager.get_checkpoint.return_value = OnlineSessionScoringCheckpoint(
        timestamp_ms=1000, session_id="sess-001"
    )
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 2000)
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [
        make_trace_info("tr-001", 500),
        make_trace_info("tr-002", 2000),
    ]
    mock_trace_loader.fetch_traces.return_value = [
        make_trace("tr-001", 500),
        make_trace("tr-002", 2000),
    ]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    mock_evaluate.return_value = EvalResult(
        eval_item=EvalItem.from_trace(make_trace("tr-001", 500)),
        assessments=[
            make_assessment("assess-1", "ConversationCompleteness/v1"),
            make_assessment("assess-2", "ConversationCompleteness/v1"),
        ],
        scorer_stats={},
    )
    processor.process_sessions()

    call_kwargs = mock_evaluate.call_args[1]
    assert call_kwargs["session_id"] == "sess-001"
    assert len(call_kwargs["session_items"]) == 2
    assert len(call_kwargs["multi_turn_scorers"]) == 1


def test_process_sessions_samples_and_scores(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_evaluate,
    mock_log_assessments,
):
    """
    Scenario: A completed session is found with traces, and sampling selects scorers to run.

    The processor should evaluate the session with the selected scorers and log the
    resulting assessments to the trace. This is the happy path for session scoring.
    """
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1500)
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1000)]
    mock_trace_loader.fetch_traces.return_value = [make_trace("tr-001", 1000)]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    mock_evaluate.return_value = EvalResult(
        eval_item=EvalItem.from_trace(make_trace("tr-001", 1000)),
        assessments=[MagicMock()],
        scorer_stats={},
    )
    processor.process_sessions()

    call_kwargs = mock_evaluate.call_args[1]
    assert call_kwargs["session_id"] == "sess-001"
    assert len(call_kwargs["session_items"]) == 1
    assert len(call_kwargs["multi_turn_scorers"]) == 1
    mock_log_assessments.assert_called_once()


def test_process_sessions_updates_checkpoint_on_success(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_score_session,
):
    """
    Scenario: Two sessions are successfully scored (sess-001 at timestamp 1000,
    sess-002 at timestamp 1500).

    The processor should update the checkpoint to the last scored session (sess-002
    at timestamp 1500) to resume from this point in the next run.
    """
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1000),
        make_completed_session("sess-002", 500, 1500),
    ]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    processor.process_sessions()

    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == 1500
    assert checkpoint.session_id == "sess-002"


def test_execute_session_scoring_handles_failures(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_score_session,
):
    """
    Scenario: Two sessions need scoring, but the first one (sess-001) fails with an error
    while the second one (sess-002) succeeds.

    The processor should log the failure, continue processing sess-002, and still update
    the checkpoint after both attempts. This ensures one failing session doesn't block
    progress on other sessions.
    """
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1000),
        make_completed_session("sess-002", 500, 1500),
    ]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    mock_score_session.side_effect = [Exception("Session failed"), None]
    processor.process_sessions()

    assert mock_score_session.call_count == 2
    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == 1500
    assert checkpoint.session_id == "sess-002"


def test_host_session_scoring_imports_the_evaluation_harness_before_starting_workers():
    # Fresh process: the harness eagerly imports optional dependencies such as litellm, which
    # can deadlock if first imported concurrently from worker threads.
    code = """
import sys
from unittest.mock import MagicMock, patch

from mlflow.genai.scorers.online.session_processor import (
    OnlineSessionScoringProcessor,
    SessionScoringTask,
)

assert "mlflow.genai.evaluation.harness" not in sys.modules
loaded_in_worker = []
processor = OnlineSessionScoringProcessor(
    trace_loader=MagicMock(),
    checkpoint_manager=MagicMock(),
    sampler=MagicMock(),
    experiment_id="exp1",
    tracking_store=MagicMock(),
)
with patch.object(
    OnlineSessionScoringProcessor,
    "_score_session",
    side_effect=lambda task: loaded_in_worker.append(
        "mlflow.genai.evaluation.harness" in sys.modules
    ),
):
    processor._execute_session_scoring_on_host([SessionScoringTask(MagicMock(), [])])
assert loaded_in_worker == [True]
"""
    subprocess.check_call([sys.executable, "-c", code])


def test_score_session_logs_assessments_to_first_trace(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_evaluate,
    mock_log_assessments,
):
    """
    Scenario: A session has multiple traces. The scorer evaluates the session and
    produces assessments. Session-level assessments are logged to the first (chronologically
    earliest) trace in the session.

    The processor should log all assessments to the first trace (tr-001), and if logging
    fails, it should log a warning with trace_id and session_id, and still update the
    checkpoint.
    """
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1500)
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [
        make_trace_info("tr-001", 1000),
        make_trace_info("tr-002", 1200),
    ]
    mock_trace_loader.fetch_traces.return_value = [
        make_trace("tr-001", 1000),
        make_trace("tr-002", 1200),
    ]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    mock_evaluate.return_value = EvalResult(
        eval_item=EvalItem.from_trace(make_trace("tr-001", 1000)),
        assessments=[
            make_assessment("assess-1", "ConversationCompleteness/v1"),
            make_assessment("assess-2", "ConversationCompleteness/v1"),
        ],
        scorer_stats={},
    )
    # Logging fails
    mock_log_assessments.side_effect = [Exception("Failed to log")]

    with patch("mlflow.genai.scorers.online.session_processor._logger") as mock_logger:
        processor.process_sessions()

        # Assessments should be logged once (to the first trace)
        assert mock_log_assessments.call_count == 1

        # Verify warning was logged with trace_id and session_id
        mock_logger.warning.assert_called_once()
        warning_call = mock_logger.warning.call_args
        assert "tr-001" in warning_call[0][0]
        assert "sess-001" in warning_call[0][0]

        # Checkpoint should still be updated
        checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
        assert checkpoint.timestamp_ms == 1500
        assert checkpoint.session_id == "sess-001"


def test_fetch_session_traces_breaks_request_time_ties_by_root_span_start(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store, sampler_with_scorers
):
    later = make_trace("later")
    early = make_trace("early")
    for trace, start_time_ns in [(later, 1_000_600_000), (early, 1_000_000_000)]:
        otel_span = create_mock_otel_span(trace_id=1, span_id=1, start_time=start_time_ns)
        trace.data.spans = [create_mlflow_span(otel_span, trace.info.trace_id)]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [later.info, early.info]
    mock_trace_loader.fetch_traces.return_value = [later, early]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )

    traces = processor._fetch_session_traces(make_completed_session("sess-001", 1000, 1000))

    assert traces == [early, later]
    mock_trace_loader.fetch_trace_infos_in_range.assert_called_once_with(
        experiment_id="exp1",
        start_time_ms=1000,
        end_time_ms=1000,
        filter_string=(
            "metadata.mlflow.sourceRun IS NULL AND metadata.`mlflow.trace.session` = 'sess-001'"
        ),
        max_traces=None,
    )
    mock_trace_loader.fetch_traces.assert_called_once_with(["later", "early"])


def test_create_factory_method(mock_tracking_store):
    """
    Scenario: Creating a processor using the factory method instead of direct instantiation.

    The factory method should properly initialize all dependencies (trace loader,
    checkpoint manager, sampler) with the correct configuration.
    """
    configs = [make_online_scorer(ConversationCompleteness())]
    processor = OnlineSessionScoringProcessor.create(
        experiment_id="exp1", online_scorers=configs, tracking_store=mock_tracking_store
    )

    assert processor._experiment_id == "exp1"
    assert isinstance(processor._trace_loader, OnlineTraceLoader)
    assert isinstance(processor._checkpoint_manager, OnlineSessionCheckpointManager)
    assert isinstance(processor._sampler, OnlineScorerSampler)
    assert processor._tracking_store == mock_tracking_store
    assert processor._checkpoint_manager._tracking_store == mock_tracking_store
    assert processor._checkpoint_manager._experiment_id == "exp1"
    assert processor._sampler._online_scorers == configs


def test_score_session_excludes_eval_run_traces(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store, sampler_with_scorers
):
    """
    Scenario: A session exists, but we need to ensure eval-generated traces are filtered out.

    The processor should apply the "metadata.mlflow.sourceRun IS NULL" filter when
    fetching traces to exclude traces generated during MLflow evaluation runs
    (which already have assessments and shouldn't be scored again).
    """
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1500)
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = []
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    processor.process_sessions()

    filter_string = mock_trace_loader.fetch_trace_infos_in_range.call_args[1]["filter_string"]
    assert (
        filter_string
        == "metadata.mlflow.sourceRun IS NULL AND metadata.`mlflow.trace.session` = 'sess-001'"
    )


def test_score_session_adds_session_metadata_to_assessments(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_evaluate,
    mock_log_assessments,
):
    """
    Scenario: Session scoring produces assessments that need to be logged.

    The processor should add session metadata (ONLINE_SCORING_SESSION_ID) to each
    assessment before logging it, enabling cleanup of old assessments when the session
    is re-scored later.
    """
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1500)
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1000)]
    mock_trace_loader.fetch_traces.return_value = [make_trace("tr-001", 1000)]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    feedback = make_assessment("new-id", "ConversationCompleteness/v1")
    mock_evaluate.return_value = EvalResult(
        eval_item=EvalItem.from_trace(make_trace("tr-001", 1000)),
        assessments=[feedback],
        scorer_stats={},
    )
    processor.process_sessions()

    logged_feedbacks = mock_log_assessments.call_args[1]["assessments"]
    assert (
        logged_feedbacks[0].metadata[AssessmentMetadataKey.ONLINE_SCORING_SESSION_ID] == "sess-001"
    )


def test_score_session_skips_when_no_traces_found(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_evaluate,
):
    """
    Scenario: A session is marked as completed, but no traces are found for it
    (possibly all traces were filtered out as eval-generated traces).

    The processor should skip scoring this session since there's no data to evaluate,
    logging a warning and moving on to process other sessions.
    """
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1500)
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = []
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    processor.process_sessions()

    mock_evaluate.assert_not_called()


def test_score_session_skips_when_no_applicable_scorers(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store, mock_evaluate
):
    """
    Scenario: A session exists with traces, but sampling excludes all scorers
    (e.g., all scorers have sample_rate=0.0 for this session).

    The processor should skip scoring since no scorers were selected to run,
    avoiding unnecessary evaluation work.
    """
    sampler = OnlineScorerSampler([make_online_scorer(ConversationCompleteness(), sample_rate=0.0)])
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1500)
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1000)]
    mock_trace_loader.fetch_traces.return_value = [make_trace("tr-001", 1000)]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler, mock_tracking_store
    )
    processor.process_sessions()

    mock_evaluate.assert_not_called()


def test_checkpoint_advances_when_all_traces_are_from_eval_runs(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store, sampler_with_scorers
):
    """
    Scenario: Two sessions exist, but all their traces are from evaluation runs
    (filtered out by the eval run exclusion filter).

    The processor should still advance the checkpoint to the last session (sess-002)
    even though no actual scoring occurred, preventing the processor from getting
    stuck repeatedly attempting to score eval-only sessions.
    """
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1000),
        make_completed_session("sess-002", 500, 1500),
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = []
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    processor.process_sessions()

    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == 1500
    assert checkpoint.session_id == "sess-002"


def test_clean_up_old_assessments_removes_duplicates(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_evaluate,
    mock_log_assessments,
):
    """
    Scenario: A session is re-scored, and there's an old assessment from a previous
    scoring run for the same session/scorer combination.

    The processor should delete the old assessment (old-id) after logging the new one,
    preventing accumulation of duplicate assessments when sessions are re-scored
    (e.g., when new traces are added).
    """
    old_assessment = make_assessment("old-id", "ConversationCompleteness/v1", session_id="sess-001")
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1500)
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1000)]
    trace_with_old_assessment = make_trace("tr-001", 1000, assessments=[old_assessment])
    mock_trace_loader.fetch_traces.return_value = [trace_with_old_assessment]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    new_assessment = make_assessment("new-id", "ConversationCompleteness/v1")
    mock_evaluate.return_value = EvalResult(
        eval_item=EvalItem.from_trace(trace_with_old_assessment),
        assessments=[new_assessment],
        scorer_stats={},
    )
    processor.process_sessions()

    mock_tracking_store.delete_assessment.assert_called_once_with(
        trace_id="tr-001", assessment_id="old-id"
    )


def test_clean_up_old_assessments_preserves_different_sessions(
    mock_trace_loader,
    mock_checkpoint_manager,
    mock_tracking_store,
    sampler_with_scorers,
    mock_evaluate,
    mock_log_assessments,
):
    """
    Scenario: A trace has an old assessment from a different session (sess-002),
    and we're now scoring sess-001 which produces a new assessment.

    The processor should NOT delete the old assessment since it belongs to a different
    session, preserving assessments from all sessions that the trace participates in.
    """
    old_assessment = make_assessment("old-id", "ConversationCompleteness/v1", session_id="sess-002")
    mock_tracking_store.find_completed_sessions.return_value = [
        make_completed_session("sess-001", 500, 1500)
    ]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1000)]
    trace_with_old_assessment = make_trace("tr-001", 1000, assessments=[old_assessment])
    mock_trace_loader.fetch_traces.return_value = [trace_with_old_assessment]
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )
    new_assessment = make_assessment("new-id", "ConversationCompleteness/v1")
    mock_evaluate.return_value = EvalResult(
        eval_item=EvalItem.from_trace(trace_with_old_assessment),
        assessments=[new_assessment],
        scorer_stats={},
    )
    processor.process_sessions()

    mock_tracking_store.delete_assessment.assert_not_called()


def test_fetch_sessions_calls_once_per_filter_when_scorers_have_different_filters(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store
):
    """
    Scenario: Two scorers have different filter strings (scorer1 with 'tag.env=prod',
    scorer2 with 'tag.env=dev').

    The processor should call find_completed_sessions once per unique filter to
    efficiently fetch sessions that match each filter, avoiding duplicate work
    and ensuring each session is evaluated by the correct scorers.
    """
    scorer1 = ConversationCompleteness()
    scorer2 = ConversationCompleteness()
    scorer1.name = "scorer1"
    scorer2.name = "scorer2"
    sampler = OnlineScorerSampler([
        make_online_scorer(scorer1, filter_string="tag.env = 'prod'"),
        make_online_scorer(scorer2, filter_string="tag.env = 'dev'"),
    ])
    mock_tracking_store.find_completed_sessions.return_value = []
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler, mock_tracking_store
    )
    processor.process_sessions()

    assert mock_tracking_store.find_completed_sessions.call_count == 2
    filter_strings = [
        call[1]["filter_string"]
        for call in mock_tracking_store.find_completed_sessions.call_args_list
    ]
    assert set(filter_strings) == {"tag.env = 'prod'", "tag.env = 'dev'"}


def test_fetch_sessions_calls_once_per_filter_when_any_scorer_has_no_filter(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store
):
    """
    Scenario: Two scorers, one with a filter ('tag.env=prod') and one without (None).

    The processor should call find_completed_sessions twice: once with the specific
    filter for scorer1, and once with no filter for scorer2. This ensures both filtered
    and unfiltered scorers get the appropriate sessions.
    """
    scorer1 = ConversationCompleteness()
    scorer2 = ConversationCompleteness()
    scorer1.name = "scorer1"
    scorer2.name = "scorer2"
    sampler = OnlineScorerSampler([
        make_online_scorer(scorer1, filter_string="tag.env = 'prod'"),
        make_online_scorer(scorer2, filter_string=None),
    ])
    mock_tracking_store.find_completed_sessions.return_value = []
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler, mock_tracking_store
    )
    processor.process_sessions()

    assert mock_tracking_store.find_completed_sessions.call_count == 2
    filter_strings = [
        call[1]["filter_string"]
        for call in mock_tracking_store.find_completed_sessions.call_args_list
    ]
    assert set(filter_strings) == {"tag.env = 'prod'", None}


@pytest.fixture
def small_session_cap():
    with patch("mlflow.genai.scorers.online.session_processor.MAX_SESSIONS_PER_JOB", 3):
        yield 3


@pytest.fixture
def store(db_uri, tmp_path):
    return SqlAlchemyStore(db_uri, (tmp_path / "artifacts").as_uri())


class _SessionBacklog:
    """
    Runs scoring jobs over single-trace sessions in a real store, recording what each job scores.
    `offsets_ms` are the sessions' timestamps relative to `start_ms`; `vip` holds the indices of
    tagged sessions.
    """

    def __init__(self, store, online_scorers, offsets_ms, vip=()):
        experiment_id = store.create_experiment("backlog")
        self.start_ms = int(time.time() * 1000) - 30 * 60 * 1000
        self.session_ids = [f"sess-{i:03d}" for i in range(len(offsets_ms))]
        for i, offset_ms in enumerate(offsets_ms):
            store.start_trace(
                TraceInfo(
                    trace_id=f"tr-{i:03d}",
                    trace_location=TraceLocation.from_experiment_id(experiment_id),
                    request_time=self.start_ms + offset_ms,
                    state=TraceState.OK,
                    tags={"tier": "vip"} if i in vip else {},
                    trace_metadata={TraceMetadataKey.TRACE_SESSION: self.session_ids[i]},
                )
            )
        self.store = store
        self.experiment_id = experiment_id
        self.set_scorers(online_scorers)

    def set_scorers(self, online_scorers):
        self.processor = OnlineSessionScoringProcessor.create(
            self.experiment_id, online_scorers, self.store
        )

    def run_job(self) -> dict[str, list[str]]:
        scored: dict[str, list[str]] = {}

        def record(tasks):
            for task in tasks:
                for s in task.scorers:
                    scored.setdefault(s.name, []).append(task.session.session_id)

        with patch.object(self.processor, "_execute_session_scoring", side_effect=record):
            self.processor.process_sessions()
        return scored

    @property
    def checkpoint(self) -> tuple[int, str | None]:
        checkpoint = self.processor._checkpoint_manager.get_checkpoint()
        return checkpoint.timestamp_ms - self.start_ms, checkpoint.session_id

    @property
    def scorer_positions(self) -> dict[str, tuple[int, str]]:
        checkpoint = self.processor._checkpoint_manager.get_checkpoint()
        return {
            name: (timestamp_ms - self.start_ms, item_id)
            for name, (timestamp_ms, item_id) in checkpoint.scorer_positions.items()
        }


def test_process_sessions_skips_only_scorers_with_disabled_rlike(store, caplog):
    backlog = _SessionBacklog(
        store,
        [
            make_online_scorer(
                ConversationCompleteness(name="regex"), filter_string="tags.tier RLIKE '^vip'"
            ),
            make_online_scorer(ConversationCompleteness(name="plain")),
        ],
        offsets_ms=[0],
        vip={0},
    )

    assert backlog.run_job() == {"plain": ["sess-000"]}
    assert backlog.checkpoint == (0, "sess-000")
    assert "Skipping scorer 'regex'" in caplog.text


def test_process_sessions_capped_filter_group_keeps_its_own_position(store, small_session_cap):
    backlog = _SessionBacklog(
        store,
        [
            # Skips sess-000, so that the tasks fit in one job
            make_online_scorer(ConversationCompleteness(name="broad"), sample_rate=0.73),
            make_online_scorer(
                ConversationCompleteness(name="narrow"), filter_string="tags.tier = 'vip'"
            ),
        ],
        offsets_ms=[0, 10, 20, 30, 40],
        vip={4},
    )

    assert backlog.run_job() == {"broad": ["sess-001", "sess-002"], "narrow": ["sess-004"]}
    assert backlog.checkpoint == (40, "sess-004")
    assert backlog.scorer_positions == {"broad": (20, "sess-002")}

    assert backlog.run_job() == {"broad": ["sess-003", "sess-004"]}
    assert backlog.checkpoint == (40, "sess-004")
    assert backlog.scorer_positions == {}


def test_process_sessions_advances_to_last_fetched_session_when_capped_page_samples_nothing(
    store, small_session_cap
):
    backlog = _SessionBacklog(
        store,
        [make_online_scorer(ConversationCompleteness(), sample_rate=0.0)],
        offsets_ms=[0, 10, 20, 30],
    )

    assert backlog.run_job() == {}
    assert backlog.checkpoint == (20, "sess-002")

    # The page is no longer full, so the checkpoint moves to the end of the time window
    assert backlog.run_job() == {}
    offset_ms, session_id = backlog.checkpoint
    assert offset_ms > 30
    assert session_id is None


def test_process_sessions_advances_to_last_fetched_session_when_all_sampled_sessions_are_scored(
    store, small_session_cap
):
    backlog = _SessionBacklog(
        store,
        # Of the first page, selects only sess-000
        [make_online_scorer(ConversationCompleteness(name="low"), sample_rate=0.38)],
        offsets_ms=[0, 10, 20, 30],
    )

    assert backlog.run_job() == {"low": ["sess-000"]}
    assert backlog.checkpoint == (20, "sess-002")


def test_process_sessions_judges_with_overlapping_filters_converge(store):
    backlog = _SessionBacklog(
        store,
        [
            make_online_scorer(ConversationCompleteness(name="behind")),
            make_online_scorer(ConversationCompleteness(name="ahead")),
        ],
        offsets_ms=[i * 10 for i in range(30)],
    )
    ids = backlog.session_ids
    backlog.processor._checkpoint_manager.persist_checkpoint(
        OnlineSessionScoringCheckpoint(
            timestamp_ms=backlog.start_ms + 70,
            session_id=ids[7],
            scorer_positions={"behind": (backlog.start_ms, "")},
        )
    )

    with patch("mlflow.genai.scorers.online.session_processor.MAX_SESSIONS_PER_JOB", 8):
        assert backlog.run_job() == {"behind": ids[:6], "ahead": ids[8:10]}
        assert backlog.run_job() == {"behind": ids[6:13], "ahead": ids[10:14]}
        # The judges now share almost every item. Each scores 7 new ones, because a fetch that
        # resumes also returns the last processed item.
        assert backlog.run_job() == {"behind": ids[13:20], "ahead": ids[14:21]}


def test_process_sessions_backlog_of_one_judge_does_not_delay_another(store, small_session_cap):
    broad = make_online_scorer(ConversationCompleteness(name="broad"))
    narrow = make_online_scorer(
        ConversationCompleteness(name="narrow"), filter_string="tags.tier = 'vip'"
    )
    backlog = _SessionBacklog(
        store, [broad, narrow], offsets_ms=[i * 10 for i in range(12)], vip={10, 11}
    )

    assert backlog.run_job() == {"broad": ["sess-000", "sess-001"], "narrow": ["sess-010"]}
    assert backlog.run_job() == {"broad": ["sess-002", "sess-003"], "narrow": ["sess-011"]}
    assert backlog.checkpoint == (110, "sess-011")
    assert backlog.scorer_positions == {"broad": (30, "sess-003")}

    # A judge that switches to the filter of a judge with a backlog must not re-score that backlog
    backlog.set_scorers([broad, make_online_scorer(ConversationCompleteness(name="narrow"))])
    jobs = [backlog.run_job() for _ in range(5)]
    assert [i for job in jobs for i in job.get("broad", [])] == backlog.session_ids[4:]
    assert not any("narrow" in job for job in jobs)
    assert backlog.scorer_positions == {}


@pytest.mark.parametrize(
    "offsets_ms",
    [
        pytest.param([i * 10 for i in range(11)], id="distinct-timestamps"),
        # More sessions than the limit share a timestamp, so processed ones fill the whole page
        pytest.param([0] * 8 + [10] * 3, id="tied-timestamps"),
    ],
)
def test_process_sessions_drains_backlog_across_jobs(store, small_session_cap, offsets_ms):
    vip = {1, 9, 10}
    backlog = _SessionBacklog(
        store,
        [
            make_online_scorer(ConversationCompleteness(name="broad")),
            make_online_scorer(
                ConversationCompleteness(name="narrow"), filter_string="tags.tier = 'vip'"
            ),
        ],
        offsets_ms=offsets_ms,
        vip=vip,
    )

    jobs = [backlog.run_job() for _ in range(8)]

    # Every session is scored exactly once, in order
    assert [s for job in jobs for s in job.get("broad", [])] == backlog.session_ids
    assert [s for job in jobs for s in job.get("narrow", [])] == [
        backlog.session_ids[i] for i in sorted(vip)
    ]


def test_process_sessions_doubles_fetch_limit_past_processed_tied_sessions(
    store, small_session_cap
):
    backlog = _SessionBacklog(
        store,
        [make_online_scorer(ConversationCompleteness(name="broad"))],
        offsets_ms=[0] * 20,
    )
    # The larger fetches return more unprocessed sessions than one job may score
    jobs = [backlog.run_job()["broad"] for _ in range(6)]
    assert jobs == [backlog.session_ids[i : i + 3] for i in range(0, 18, 3)]

    with patch.object(
        store, "find_completed_sessions", wraps=store.find_completed_sessions
    ) as mock_find:
        assert backlog.run_job() == {"broad": backlog.session_ids[18:]}
    assert [call.kwargs["max_results"] for call in mock_find.call_args_list] == [3, 6, 12, 24]


def _session_trace(trace_id: str, session_id: str = "s1"):
    trace = make_trace(trace_id)
    trace.info.trace_metadata = {TraceMetadataKey.TRACE_SESSION: session_id}
    return trace


def _custom_session_scorer():
    @scorer
    def turns(session) -> int:
        return len(session)

    return turns


@pytest.mark.parametrize("trace_count", [1, 100, 500, 501, 1205])
def test_score_session_loads_every_page(
    trace_count, mock_checkpoint_manager, mock_tracking_store, mock_evaluate
):
    traces = [make_trace(f"tr-{i:04}", 1000 + i // 2) for i in range(trace_count)]

    # Use the real loader to catch sessions inheriting its default trace limit.
    def search_traces(*, max_results, page_token, **kwargs):
        offset = int(page_token or 0)
        end = offset + max_results
        return [t.info for t in traces[offset:end]], str(end) if end < trace_count else None

    mock_tracking_store.search_traces.side_effect = search_traces
    mock_tracking_store.batch_get_traces.return_value = list(reversed(traces))
    processor = make_processor(
        OnlineTraceLoader(mock_tracking_store),
        mock_checkpoint_manager,
        OnlineScorerSampler([]),
        mock_tracking_store,
    )
    task = SessionScoringTask(
        session=make_completed_session("s1", 1000, 1000 + trace_count),
        scorers=[_custom_session_scorer()],
    )
    mock_evaluate.return_value = EvalResult(
        eval_item=EvalItem.from_trace(traces[0]), assessments=[], scorer_stats={}
    )

    processor._score_session(task)

    scored_traces = [item.trace for item in mock_evaluate.call_args.kwargs["session_items"]]
    assert [t.info.trace_id for t in scored_traces] == [t.info.trace_id for t in traces]


def test_score_session_loads_large_db_backed_session(
    db_uri, tmp_path, limit_sqlite_variables, mock_checkpoint_manager
):
    store = SqlAlchemyStore(db_uri, str(tmp_path / "artifacts"))
    experiment_id = store.create_experiment("large-session")
    trace_ids = [f"tr-{i:032x}" for i in range(1205)]
    spans = []
    for i, trace_id in enumerate(trace_ids):
        otel_span = create_mock_otel_span(
            trace_id=i + 1,
            span_id=i + 1,
            start_time=(1000 + i) * 1_000_000,
            end_time=(1001 + i) * 1_000_000,
        )
        otel_span.set_attribute(SpanAttributeKey.SESSION_ID, "s1")
        spans.append(create_mlflow_span(otel_span, trace_id, "LLM"))
    store.log_spans(experiment_id, spans)
    limit_sqlite_variables(store.engine)
    scored_trace_ids = []

    @scorer
    def turns(session) -> int:
        scored_trace_ids.extend(trace.info.trace_id for trace in session)
        return len(session)

    processor = OnlineSessionScoringProcessor(
        trace_loader=OnlineTraceLoader(store),
        checkpoint_manager=mock_checkpoint_manager,
        sampler=OnlineScorerSampler([]),
        experiment_id=experiment_id,
        tracking_store=store,
    )
    processor._score_session(
        SessionScoringTask(session=make_completed_session("s1", 1000, 2204), scorers=[turns])
    )

    assert scored_trace_ids == trace_ids
    assessments = store.get_trace_info(trace_ids[0]).assessments
    assert len(assessments) == 1
    assert assessments[0].feedback.value == 1205


def test_score_session_does_not_score_when_a_later_page_fails(
    mock_checkpoint_manager, mock_tracking_store, mock_evaluate
):
    mock_tracking_store.search_traces.side_effect = [
        ([make_trace_info("tr-1")], "next-page"),
        RuntimeError("page unavailable"),
    ]
    processor = make_processor(
        OnlineTraceLoader(mock_tracking_store),
        mock_checkpoint_manager,
        OnlineScorerSampler([]),
        mock_tracking_store,
    )
    task = SessionScoringTask(
        session=make_completed_session("s1", 1000, 2000),
        scorers=[_custom_session_scorer()],
    )

    with pytest.raises(RuntimeError, match="page unavailable"):
        processor._score_session(task)

    mock_evaluate.assert_not_called()
    mock_tracking_store.batch_get_traces.assert_not_called()


@pytest.mark.parametrize("loaded_count", [0, 1])
def test_score_session_skips_incomplete_trace_payloads(
    loaded_count, mock_checkpoint_manager, mock_tracking_store, mock_evaluate, caplog
):
    traces = [make_trace("tr-1"), make_trace("tr-2")]
    for trace in traces:
        trace.info.tags[TraceTagKey.SPANS_LOCATION] = SpansLocation.TRACKING_STORE.value
    mock_tracking_store.search_traces.return_value = ([t.info for t in traces], None)
    mock_tracking_store.batch_get_traces.return_value = traces[:loaded_count]
    mock_tracking_store.batch_get_trace_infos.return_value = [t.info for t in traces[loaded_count:]]
    processor = make_processor(
        OnlineTraceLoader(mock_tracking_store),
        mock_checkpoint_manager,
        OnlineScorerSampler([]),
        mock_tracking_store,
    )
    task = SessionScoringTask(
        session=make_completed_session("s1", 1000, 2000),
        scorers=[_custom_session_scorer()],
    )

    processor._score_session(task)

    mock_evaluate.assert_not_called()
    assert f"Skipping scoring for session s1: loaded {loaded_count} of 2 traces" in caplog.text


@pytest.mark.parametrize("archive_available", [True, False])
def test_score_session_requires_archived_payloads(
    archive_available, mock_checkpoint_manager, mock_tracking_store, mock_evaluate, caplog
):
    archived = make_trace("tr-archived")
    live = make_trace("tr-live")
    archived.info.tags[TraceTagKey.SPANS_LOCATION] = SpansLocation.ARCHIVE_REPO.value
    for trace in [archived, live] if archive_available else [live]:
        trace.data.spans = [
            create_otlp_ingested_span({SpanAttributeKey.REQUEST_ID: trace.info.trace_id})
        ]
    traces = [archived, live]
    mock_tracking_store.search_traces.return_value = ([t.info for t in traces], None)
    mock_tracking_store.batch_get_traces.return_value = traces
    processor = make_processor(
        OnlineTraceLoader(mock_tracking_store),
        mock_checkpoint_manager,
        OnlineScorerSampler([]),
        mock_tracking_store,
    )
    mock_evaluate.return_value = EvalResult(
        eval_item=EvalItem.from_trace(archived), assessments=[], scorer_stats={}
    )

    processor._score_session(
        SessionScoringTask(
            session=make_completed_session("s1", 1000, 2000),
            scorers=[_custom_session_scorer()],
        )
    )

    if archive_available:
        assert [item.trace for item in mock_evaluate.call_args.kwargs["session_items"]] == traces
    else:
        mock_evaluate.assert_not_called()
        mock_tracking_store.delete_assessment.assert_not_called()
        assert "Skipping scoring for session s1: loaded 1 of 2 traces" in caplog.text


def test_create_loads_custom_scorers_without_their_code_when_given_a_container_scorer(
    mock_tracking_store,
):
    processor = OnlineSessionScoringProcessor.create(
        "exp1",
        [make_online_scorer(_custom_session_scorer())],
        mock_tracking_store,
        container_scorer=MagicMock(spec=OnlineContainerScorer),
    )

    assert isinstance(processor._sampler.scorer("turns"), _UnexecutedDecoratorScorer)


def test_custom_session_scorers_run_in_containers_and_the_host_logs_their_results(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store
):
    custom = make_online_scorer(_custom_session_scorer())
    builtin = make_online_scorer(ConversationCompleteness())
    sampler = OnlineScorerSampler([custom, builtin], run_custom_scorers_on_host=False)
    container_scorer = MagicMock(spec=OnlineContainerScorer)
    processor = OnlineSessionScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler,
        experiment_id="exp1",
        tracking_store=mock_tracking_store,
        container_scorer=container_scorer,
    )
    session = make_completed_session("s1", 1000, 2000)
    traces = [_session_trace("tr-1"), _session_trace("tr-2")]
    task = SessionScoringTask(
        session=session,
        scorers=[sampler.scorer("turns"), sampler.scorer("conversation_completeness")],
    )

    with (
        patch.object(processor, "_execute_session_scoring_on_host") as on_host,
        patch.object(processor, "_fetch_session_traces", return_value=traces),
        patch.object(processor, "_log_session_assessments") as log_session,
    ):
        processor._execute_session_scoring([task])

        assert [s.name for s in on_host.call_args.args[0][0].scorers] == [
            "conversation_completeness"
        ]
        work, on_result, on_failure = container_scorer.score_sessions.call_args.args
        assert work == [(custom, traces)]

        feedback = Feedback(name="turns", value=2, trace_id="tr-1")
        on_result(custom, traces, [feedback])
        assert log_session.call_args.args == (traces[0], "s1", [feedback])
        assert log_session.call_args.kwargs == {"only_replace_code_assessments": True}

        # A failed session gets an error assessment on its first trace, as on the host, with the
        # scorer's provenance.
        with patch("mlflow.genai.evaluation.utils.add_scorer_metadata") as add_metadata:
            on_failure(custom, traces, "scorer crashed")
        assert add_metadata.call_args.args[0] is sampler.scorer("turns")
        trace, session_id, (error_feedback,) = log_session.call_args.args
        assert (trace, session_id) == (traces[0], "s1")
        assert error_feedback.name == "turns"
        assert error_feedback.error.error_code == "SCORER_ERROR"
        assert error_feedback.error.error_message == "scorer crashed"
        assert error_feedback.source == AssessmentSource(
            source_type=AssessmentSourceType.CODE, source_id="turns"
        )
        assert error_feedback.metadata[TraceMetadataKey.TRACE_SESSION] == "s1"


def test_clean_up_old_assessments_preserves_human_overrides(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store, empty_sampler
):
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, empty_sampler, mock_tracking_store
    )
    judge = make_assessment("a-judge", "quality", session_id="s1")
    # The UI copies the overridden assessment's metadata, including the session ID.
    override = make_assessment(
        "a-human", "quality", session_id="s1", source_type=AssessmentSourceType.HUMAN
    )
    trace = make_trace("tr-1", assessments=[judge, override])
    new = make_assessment("a-new", "quality", session_id="s1")

    processor._clean_up_old_assessments(trace, "s1", [new])

    mock_tracking_store.delete_assessment.assert_called_once_with(
        trace_id="tr-1", assessment_id="a-judge"
    )


def test_container_results_only_replace_assessments_code_scorers_logged(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store, empty_sampler
):
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, empty_sampler, mock_tracking_store
    )
    judge = make_assessment("a-judge", "quality", session_id="s1")
    judge.source = AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE, source_id="judge")
    code = make_assessment("a-code", "quality", session_id="s1")
    code.source = AssessmentSource(source_type=AssessmentSourceType.CODE, source_id="custom")
    trace = make_trace("tr-1", assessments=[judge, code])
    new = make_assessment("a-new", "quality", session_id="s1")

    processor._clean_up_old_assessments(trace, "s1", [new], only_replace_code_assessments=True)

    mock_tracking_store.delete_assessment.assert_called_once_with(
        trace_id="tr-1", assessment_id="a-code"
    )


def test_process_sessions_warns_once_per_scorer_for_session_level(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store
):
    """session_level is not yet supported online: one warning per scorer name per
    process (not one per job tick), and processing continues with full sessions.
    """
    sampler = OnlineScorerSampler([
        make_online_scorer(ConversationCompleteness(session_level="episode"))
    ])
    mock_tracking_store.find_completed_sessions.return_value = []
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler, mock_tracking_store
    )

    with patch("mlflow.genai.scorers.base._logger.warning") as mock_warning:
        processor.process_sessions()
        processor.process_sessions()

    warnings = [c for c in mock_warning.call_args_list if "session_level" in str(c)]
    assert len(warnings) == 1
    assert any("not yet supported for online scoring" in str(c) for c in warnings)
    # Processing continues: the checkpoint still advances on every tick.
    assert mock_checkpoint_manager.persist_checkpoint.call_count == 2


def test_process_sessions_warns_for_session_level_custom_scorers_run_in_containers(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store
):
    @scorer(session_level="episode")
    def turns(session) -> int:
        return len(session)

    sampler = OnlineScorerSampler([make_online_scorer(turns)], run_custom_scorers_on_host=False)
    assert isinstance(sampler.scorer("turns"), _UnexecutedDecoratorScorer)
    mock_tracking_store.find_completed_sessions.return_value = []
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler, mock_tracking_store
    )

    with patch("mlflow.genai.scorers.base._logger.warning") as mock_warning:
        processor.process_sessions()

    warned = [c.args[1] for c in mock_warning.call_args_list if "session_level" in c.args[0]]
    assert warned == ["turns"]


def test_process_sessions_no_session_level_warning_without_level(
    mock_trace_loader, mock_checkpoint_manager, mock_tracking_store, sampler_with_scorers
):
    mock_tracking_store.find_completed_sessions.return_value = []
    processor = make_processor(
        mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, mock_tracking_store
    )

    with patch("mlflow.genai.scorers.base._logger.warning") as mock_warning:
        processor.process_sessions()

    assert not [c for c in mock_warning.call_args_list if "session_level" in str(c)]
