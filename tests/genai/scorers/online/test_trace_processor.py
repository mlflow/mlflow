import contextlib
import json
import threading
import time
import uuid
from unittest.mock import MagicMock, patch

import pytest

from mlflow.entities import AssessmentSourceType, Trace, TraceData, TraceInfo
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_state import TraceState
from mlflow.exceptions import MlflowException
from mlflow.genai import scorer
from mlflow.genai.evaluation.rate_limiter import NoOpRateLimiter, RPSRateLimiter
from mlflow.genai.judges.adapters.rate_limit_retry_adapters import (
    _RETRY_ADAPTER_REGISTRY,
    RateLimitRetryAdapter,
    register_retry_adapter,
)
from mlflow.genai.scorers.base import _UnexecutedDecoratorScorer
from mlflow.genai.scorers.builtin_scorers import Completeness
from mlflow.genai.scorers.online.container_scoring import OnlineContainerScorer
from mlflow.genai.scorers.online.entities import OnlineScorer, OnlineScoringConfig
from mlflow.genai.scorers.online.sampler import OnlineScorerSampler
from mlflow.genai.scorers.online.trace_checkpointer import (
    OnlineTraceCheckpointManager,
    OnlineTraceScoringCheckpoint,
    OnlineTraceScoringTimeWindow,
)
from mlflow.genai.scorers.online.trace_loader import OnlineTraceLoader
from mlflow.genai.scorers.online.trace_processor import (
    OnlineTraceScoringProcessor,
    TraceScoringTask,
)
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore


def make_online_scorer(scorer, sample_rate: float = 1.0, filter_string: str | None = None):
    config = OnlineScoringConfig(
        online_scoring_config_id=uuid.uuid4().hex,
        scorer_id=uuid.uuid4().hex,
        sample_rate=sample_rate,
        experiment_id="exp1",
        filter_string=filter_string,
    )
    return OnlineScorer(
        name=scorer.name,
        serialized_scorer=json.dumps(scorer.model_dump()),
        online_config=config,
    )


def make_trace_info(trace_id: str, timestamp_ms: int = 1000):
    return MagicMock(spec=TraceInfo, trace_id=trace_id, timestamp_ms=timestamp_ms)


def make_trace(trace_id: str, timestamp_ms: int = 1000):
    info = MagicMock(spec=TraceInfo, trace_id=trace_id, timestamp_ms=timestamp_ms)
    data = MagicMock(spec=TraceData)
    return MagicMock(spec=Trace, info=info, data=data)


@pytest.fixture
def mock_trace_loader():
    return MagicMock(spec=OnlineTraceLoader)


@pytest.fixture
def mock_checkpoint_manager():
    manager = MagicMock(spec=OnlineTraceCheckpointManager)
    manager.calculate_time_window.return_value = OnlineTraceScoringTimeWindow(
        min_trace_timestamp_ms=1000, max_trace_timestamp_ms=2000
    )
    manager.get_checkpoint.return_value = None
    return manager


@pytest.fixture
def sampler_with_scorers():
    configs = [make_online_scorer(Completeness(), sample_rate=1.0)]
    return OnlineScorerSampler(configs)


@pytest.fixture
def empty_sampler():
    return OnlineScorerSampler([])


def test_process_traces_skips_when_no_scorers(
    mock_trace_loader, mock_checkpoint_manager, empty_sampler
):
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=empty_sampler,
        experiment_id="exp1",
    )

    processor.process_traces()

    # When there are no scorers, _build_scoring_tasks returns empty dict,
    # so checkpoint is still advanced but no trace fetching occurs
    mock_checkpoint_manager.persist_checkpoint.assert_called_once()
    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == 2000
    assert checkpoint.trace_id is None
    mock_trace_loader.fetch_traces.assert_not_called()


def test_process_traces_updates_checkpoint_when_no_traces(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    mock_trace_loader.fetch_trace_infos_in_range.return_value = []
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    processor.process_traces()

    mock_checkpoint_manager.persist_checkpoint.assert_called_once()
    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == 2000
    assert checkpoint.trace_id is None


def test_process_traces_skips_until_buffered_window_advances(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    mock_checkpoint_manager.calculate_time_window.return_value = OnlineTraceScoringTimeWindow(
        min_trace_timestamp_ms=1000, max_trace_timestamp_ms=900
    )
    mock_checkpoint_manager.get_checkpoint.return_value = OnlineTraceScoringCheckpoint(
        timestamp_ms=1000, trace_id="tr-001"
    )
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    processor.process_traces()
    processor.process_traces()

    mock_trace_loader.fetch_trace_infos_in_range.assert_not_called()
    mock_checkpoint_manager.persist_checkpoint.assert_not_called()


def test_process_traces_repairs_future_checkpoint(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    current_time_ms = 1_000_000
    future_timestamp_ms = current_time_ms + 86_400_000
    mock_checkpoint_manager.calculate_time_window.return_value = OnlineTraceScoringTimeWindow(
        min_trace_timestamp_ms=future_timestamp_ms,
        max_trace_timestamp_ms=future_timestamp_ms,
    )
    mock_checkpoint_manager.get_checkpoint.return_value = OnlineTraceScoringCheckpoint(
        timestamp_ms=future_timestamp_ms, trace_id="tr-001"
    )
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    with patch("mlflow.genai.scorers.online.trace_processor.time.time", return_value=1000):
        processor.process_traces()

    mock_trace_loader.fetch_trace_infos_in_range.assert_not_called()
    mock_checkpoint_manager.persist_checkpoint.assert_called_once()
    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == current_time_ms
    assert checkpoint.trace_id is None


def test_process_traces_updates_checkpoint_when_full_traces_empty(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    """
    Test that when traces are sampled but fetch_traces returns empty
    (e.g., traces deleted between sampling and fetching), we still
    advance the checkpoint using the time window end.
    """
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [
        make_trace_info("tr-001", 1500),
        make_trace_info("tr-002", 1800),
    ]
    mock_trace_loader.fetch_traces.return_value = []
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    with patch("mlflow.genai.evaluation.harness._compute_eval_scores") as mock_compute:
        mock_compute.return_value = []
        processor.process_traces()

    mock_checkpoint_manager.persist_checkpoint.assert_called_once()
    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == 2000
    assert checkpoint.trace_id is None


def test_process_traces_uses_search_timestamp_for_checkpoint(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1500)]
    mock_trace_loader.fetch_traces.return_value = [make_trace("tr-001", 86_401_500)]
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    with patch("mlflow.genai.evaluation.harness._compute_eval_scores") as mock_compute:
        mock_compute.return_value = []
        processor.process_traces()

    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == 1500
    assert checkpoint.trace_id == "tr-001"


def test_process_traces_filters_checkpoint_boundary(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    mock_checkpoint_manager.get_checkpoint.return_value = OnlineTraceScoringCheckpoint(
        timestamp_ms=1000, trace_id="tr-002"
    )
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [
        make_trace_info("tr-001", 1000),
        make_trace_info("tr-002", 1000),
        make_trace_info("tr-003", 1000),
        make_trace_info("tr-004", 1500),
    ]
    mock_trace_loader.fetch_traces.return_value = [
        make_trace("tr-003", 1000),
        make_trace("tr-004", 1500),
    ]
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    with patch("mlflow.genai.evaluation.harness._compute_eval_scores") as mock_compute:
        mock_compute.return_value = []
        processor.process_traces()

    mock_trace_loader.fetch_traces.assert_called_once_with(["tr-003", "tr-004"])


def test_process_traces_groups_by_filter(mock_trace_loader, mock_checkpoint_manager):
    configs = [
        make_online_scorer(Completeness(), filter_string="tags.env = 'prod'"),
        make_online_scorer(Completeness(name="c2"), filter_string="tags.env = 'staging'"),
    ]
    sampler = OnlineScorerSampler(configs)
    mock_trace_loader.fetch_trace_infos_in_range.return_value = []
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler,
        experiment_id="exp1",
    )

    processor.process_traces()

    assert mock_trace_loader.fetch_trace_infos_in_range.call_count == 2
    call_args = [c[0] for c in mock_trace_loader.fetch_trace_infos_in_range.call_args_list]
    filters = [args[3] for args in call_args]
    assert any("tags.env = 'prod'" in f for f in filters)
    assert any("tags.env = 'staging'" in f for f in filters)


def test_process_traces_excludes_eval_run_traces(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    mock_trace_loader.fetch_trace_infos_in_range.return_value = []
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    processor.process_traces()

    call_args = mock_trace_loader.fetch_trace_infos_in_range.call_args[0]
    filter_string = call_args[3]
    assert "metadata.mlflow.sourceRun IS NULL" in filter_string


def test_process_traces_samples_and_scores(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    trace = make_trace("tr-001", 1500)
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1500)]
    mock_trace_loader.fetch_traces.return_value = [trace]
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    with (
        patch("mlflow.genai.evaluation.harness._compute_eval_scores") as mock_compute,
        patch("mlflow.genai.evaluation.harness._log_assessments") as mock_log,
    ):
        mock_compute.return_value = [MagicMock()]
        processor.process_traces()

        mock_compute.assert_called_once()
        mock_log.assert_called_once()


def test_process_traces_updates_checkpoint_on_success(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [
        make_trace_info("tr-001", 1000),
        make_trace_info("tr-002", 1500),
    ]
    mock_trace_loader.fetch_traces.return_value = [
        make_trace("tr-001", 1000),
        make_trace("tr-002", 1500),
    ]
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    with patch("mlflow.genai.evaluation.harness._compute_eval_scores") as mock_compute:
        mock_compute.return_value = []
        processor.process_traces()

    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint.timestamp_ms == 1500
    assert checkpoint.trace_id == "tr-002"


def test_execute_scoring_handles_failures(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [
        make_trace_info("tr-001", 1000),
        make_trace_info("tr-002", 1500),
    ]
    mock_trace_loader.fetch_traces.return_value = [
        make_trace("tr-001", 1000),
        make_trace("tr-002", 1500),
    ]
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    with (
        patch("mlflow.genai.evaluation.harness._compute_eval_scores") as mock_compute,
        patch("mlflow.genai.evaluation.harness._log_assessments") as mock_log,
    ):
        mock_compute.side_effect = [Exception("Scorer failed"), [MagicMock()]]
        processor.process_traces()

        assert mock_compute.call_count == 2
        # Now we log error assessments for failures + successful assessments
        assert mock_log.call_count == 2

        # Verify error assessments were logged for the failed trace
        error_log_call = mock_log.call_args_list[0]
        error_assessments = error_log_call[1]["assessments"]
        assert len(error_assessments) == 1  # One error per scorer
        assert error_assessments[0].error is not None

    mock_checkpoint_manager.persist_checkpoint.assert_called_once()


def test_process_traces_truncates_and_sorts_across_filters(
    mock_trace_loader, mock_checkpoint_manager
):
    """
    Test that when multiple filters return MAX_TRACES_PER_JOB traces each,
    we truncate to MAX_TRACES_PER_JOB total while preserving chronological order. Half of the
    job is split evenly between the filters, and the oldest traces get the rest. Each filter
    resumes after its own last trace.

    Uses overlapping timestamp ranges to verify correct chronological sorting
    across filters when truncating.
    """
    from mlflow.genai.scorers.online.constants import MAX_TRACES_PER_JOB

    # Create two scorers with different filters
    configs = [
        make_online_scorer(Completeness(), filter_string="tags.env = 'prod'"),
        make_online_scorer(Completeness(name="c2"), filter_string="tags.env = 'staging'"),
    ]
    sampler = OnlineScorerSampler(configs)

    # Compute timestamp ranges dynamically based on MAX_TRACES_PER_JOB
    # Staging: starts at the start of the time window, covers a full MAX_TRACES_PER_JOB range
    # Prod: starts at 80% through staging range, creating 20% overlap
    staging_start = 1000
    prod_start = staging_start + int(0.8 * MAX_TRACES_PER_JOB)

    # Each filter returns MAX_TRACES_PER_JOB traces
    filter1_traces = [
        make_trace_info(f"tr-prod-{i}", prod_start + i) for i in range(MAX_TRACES_PER_JOB)
    ]
    filter2_traces = [
        make_trace_info(f"tr-staging-{i}", staging_start + i) for i in range(MAX_TRACES_PER_JOB)
    ]

    def mock_fetch_trace_infos(exp_id, min_ts, max_ts, filter_str, limit):
        if "tags.env = 'prod'" in filter_str:
            return filter1_traces
        elif "tags.env = 'staging'" in filter_str:
            return filter2_traces
        return []

    mock_trace_loader.fetch_trace_infos_in_range.side_effect = mock_fetch_trace_infos

    # Mock fetch_traces to return full traces for sampled IDs
    def mock_fetch_traces(trace_ids):
        result = []
        for tid in trace_ids:
            if tid.startswith("tr-prod-"):
                idx = int(tid.split("-")[-1])
                result.append(make_trace(tid, prod_start + idx))
            elif tid.startswith("tr-staging-"):
                idx = int(tid.split("-")[-1])
                result.append(make_trace(tid, staging_start + idx))
        return result

    mock_trace_loader.fetch_traces.side_effect = mock_fetch_traces

    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler,
        experiment_id="exp1",
    )

    with patch("mlflow.genai.evaluation.harness._compute_eval_scores") as mock_compute:
        mock_compute.return_value = []
        processor.process_traces()

    # Verify we only processed MAX_TRACES_PER_JOB traces total
    fetched_trace_ids = mock_trace_loader.fetch_traces.call_args[0][0]
    assert len(fetched_trace_ids) == MAX_TRACES_PER_JOB

    # Each filter gets a quarter of the job, and staging has the oldest traces for the other half
    num_prod = MAX_TRACES_PER_JOB // 4
    num_staging = MAX_TRACES_PER_JOB - num_prod
    assert fetched_trace_ids == [
        *(f"tr-staging-{i}" for i in range(num_staging)),
        *(f"tr-prod-{i}" for i in range(num_prod)),
    ]

    checkpoint = mock_checkpoint_manager.persist_checkpoint.call_args[0][0]
    assert checkpoint == OnlineTraceScoringCheckpoint(
        timestamp_ms=prod_start + num_prod - 1,
        trace_id=f"tr-prod-{num_prod - 1}",
        scorer_positions={"c2": (staging_start + num_staging - 1, f"tr-staging-{num_staging - 1}")},
    )


@pytest.fixture
def small_trace_cap():
    with patch("mlflow.genai.scorers.online.trace_processor.MAX_TRACES_PER_JOB", 3):
        yield 3


@pytest.fixture
def store(db_uri, tmp_path):
    return SqlAlchemyStore(db_uri, (tmp_path / "artifacts").as_uri())


class _TraceBacklog:
    """
    Runs scoring jobs over traces in a real store, recording what each job scores. `offsets_ms`
    are the traces' timestamps relative to `start_ms`; `vip` holds the indices of tagged traces.
    """

    def __init__(self, store, online_scorers, offsets_ms, vip=()):
        experiment_id = store.create_experiment("backlog")
        self.start_ms = int(time.time() * 1000) - 30 * 60 * 1000
        self.trace_ids = [f"tr-{i:03d}" for i in range(len(offsets_ms))]
        for i, offset_ms in enumerate(offsets_ms):
            store.start_trace(
                TraceInfo(
                    trace_id=self.trace_ids[i],
                    trace_location=TraceLocation.from_experiment_id(experiment_id),
                    request_time=self.start_ms + offset_ms,
                    state=TraceState.OK,
                    tags={"tier": "vip"} if i in vip else {},
                )
            )
        self.store = store
        self.experiment_id = experiment_id
        self.set_scorers(online_scorers)

    def set_scorers(self, online_scorers):
        self.processor = OnlineTraceScoringProcessor.create(
            self.experiment_id, online_scorers, self.store
        )

    def run_job(self) -> dict[str, list[str]]:
        scored: dict[str, list[str]] = {}

        def record(tasks):
            for trace_id, task in tasks.items():
                for s in task.scorers:
                    scored.setdefault(s.name, []).append(trace_id)

        with (
            patch.object(
                self.processor._trace_loader,
                "fetch_traces",
                side_effect=lambda ids: [make_trace(i) for i in ids],
            ),
            patch.object(self.processor, "_execute_scoring", side_effect=record),
        ):
            self.processor.process_traces()
        return scored

    @property
    def checkpoint(self) -> tuple[int, str | None]:
        checkpoint = self.processor._checkpoint_manager.get_checkpoint()
        return checkpoint.timestamp_ms - self.start_ms, checkpoint.trace_id

    @property
    def scorer_positions(self) -> dict[str, tuple[int, str]]:
        checkpoint = self.processor._checkpoint_manager.get_checkpoint()
        return {
            name: (timestamp_ms - self.start_ms, item_id)
            for name, (timestamp_ms, item_id) in checkpoint.scorer_positions.items()
        }


def test_process_traces_skips_only_scorers_with_disabled_rlike(store, caplog):
    backlog = _TraceBacklog(
        store,
        [
            make_online_scorer(Completeness(name="regex"), filter_string="tags.tier RLIKE '^vip'"),
            make_online_scorer(Completeness(name="plain")),
        ],
        offsets_ms=[0],
        vip={0},
    )

    assert backlog.run_job() == {"plain": ["tr-000"]}
    assert backlog.checkpoint == (0, "tr-000")
    assert "Skipping scorer 'regex'" in caplog.text


def test_process_traces_capped_filter_group_keeps_its_own_position(store, small_trace_cap):
    backlog = _TraceBacklog(
        store,
        [
            # Skips tr-000 and tr-004, so that the tasks fit in one job
            make_online_scorer(Completeness(name="broad"), sample_rate=0.8),
            make_online_scorer(Completeness(name="narrow"), filter_string="tags.tier = 'vip'"),
        ],
        offsets_ms=[0, 10, 20, 30, 40],
        vip={4},
    )

    assert backlog.run_job() == {"broad": ["tr-001", "tr-002"], "narrow": ["tr-004"]}
    assert backlog.checkpoint == (40, "tr-004")
    assert backlog.scorer_positions == {"broad": (20, "tr-002")}

    assert backlog.run_job() == {"broad": ["tr-003"]}
    assert backlog.checkpoint == (40, "tr-004")


def test_process_traces_advances_to_last_fetched_trace_when_capped_page_samples_nothing(
    store, small_trace_cap
):
    backlog = _TraceBacklog(
        store,
        [make_online_scorer(Completeness(), sample_rate=0.0)],
        offsets_ms=[0, 10, 20, 30],
    )

    assert backlog.run_job() == {}
    assert backlog.checkpoint == (20, "tr-002")

    # The page is no longer full, so the checkpoint moves to the end of the time window
    assert backlog.run_job() == {}
    offset_ms, trace_id = backlog.checkpoint
    assert offset_ms > 30
    assert trace_id is None


def test_process_traces_advances_to_last_fetched_trace_when_all_sampled_traces_are_scored(
    store, small_trace_cap
):
    backlog = _TraceBacklog(
        store,
        # Of the first page, selects only tr-001
        [make_online_scorer(Completeness(name="low"), sample_rate=0.23)],
        offsets_ms=[0, 10, 20, 30],
    )

    assert backlog.run_job() == {"low": ["tr-001"]}
    assert backlog.checkpoint == (20, "tr-002")


def test_process_traces_judges_with_overlapping_filters_converge(store):
    backlog = _TraceBacklog(
        store,
        [
            make_online_scorer(Completeness(name="behind")),
            make_online_scorer(Completeness(name="ahead")),
        ],
        offsets_ms=[i * 10 for i in range(30)],
    )
    ids = backlog.trace_ids
    backlog.processor._checkpoint_manager.persist_checkpoint(
        OnlineTraceScoringCheckpoint(
            timestamp_ms=backlog.start_ms + 70,
            trace_id=ids[7],
            scorer_positions={"behind": (backlog.start_ms, "")},
        )
    )

    with patch("mlflow.genai.scorers.online.trace_processor.MAX_TRACES_PER_JOB", 8):
        assert backlog.run_job() == {"behind": ids[:6], "ahead": ids[8:10]}
        assert backlog.run_job() == {"behind": ids[6:13], "ahead": ids[10:14]}
        # The judges now share almost every item. Each scores 7 new ones, because a fetch that
        # resumes also returns the last processed item.
        assert backlog.run_job() == {"behind": ids[13:20], "ahead": ids[14:21]}


def test_process_traces_backlog_of_one_judge_does_not_delay_another(store, small_trace_cap):
    broad = make_online_scorer(Completeness(name="broad"))
    narrow = make_online_scorer(Completeness(name="narrow"), filter_string="tags.tier = 'vip'")
    backlog = _TraceBacklog(
        store, [broad, narrow], offsets_ms=[i * 10 for i in range(12)], vip={10, 11}
    )

    assert backlog.run_job() == {"broad": ["tr-000", "tr-001"], "narrow": ["tr-010"]}
    assert backlog.run_job() == {"broad": ["tr-002", "tr-003"], "narrow": ["tr-011"]}
    assert backlog.checkpoint == (110, "tr-011")
    assert backlog.scorer_positions == {"broad": (30, "tr-003")}

    # A judge that switches to the filter of a judge with a backlog must not re-score that backlog
    backlog.set_scorers([broad, make_online_scorer(Completeness(name="narrow"))])
    jobs = [backlog.run_job() for _ in range(5)]
    assert [i for job in jobs for i in job.get("broad", [])] == backlog.trace_ids[4:]
    assert not any("narrow" in job for job in jobs)
    assert backlog.scorer_positions == {}


@pytest.mark.parametrize(
    "offsets_ms",
    [
        pytest.param([i * 10 for i in range(11)], id="distinct-timestamps"),
        # More traces than the limit share a timestamp, so processed traces fill the whole page
        pytest.param([0] * 8 + [10] * 3, id="tied-timestamps"),
    ],
)
def test_process_traces_drains_backlog_across_jobs(store, small_trace_cap, offsets_ms):
    vip = {1, 9, 10}
    backlog = _TraceBacklog(
        store,
        [
            make_online_scorer(Completeness(name="broad")),
            make_online_scorer(Completeness(name="narrow"), filter_string="tags.tier = 'vip'"),
        ],
        offsets_ms=offsets_ms,
        vip=vip,
    )

    jobs = [backlog.run_job() for _ in range(8)]

    # Every trace is scored exactly once, in order
    assert [t for job in jobs for t in job.get("broad", [])] == backlog.trace_ids
    assert [t for job in jobs for t in job.get("narrow", [])] == [
        backlog.trace_ids[i] for i in sorted(vip)
    ]


def test_process_traces_doubles_fetch_limit_past_processed_tied_traces(store, small_trace_cap):
    backlog = _TraceBacklog(
        store, [make_online_scorer(Completeness(name="broad"))], offsets_ms=[0] * 20
    )
    # The larger fetches return more unprocessed traces than one job may score
    jobs = [backlog.run_job()["broad"] for _ in range(6)]
    assert jobs == [backlog.trace_ids[i : i + 3] for i in range(0, 18, 3)]

    loader = backlog.processor._trace_loader
    with patch.object(
        loader, "fetch_trace_infos_in_range", wraps=loader.fetch_trace_infos_in_range
    ) as mock_fetch:
        assert backlog.run_job() == {"broad": backlog.trace_ids[18:]}
    assert [call.args[4] for call in mock_fetch.call_args_list] == [3, 6, 12, 24]


@pytest.mark.parametrize(
    ("trace_infos_by_filter", "expected_trace_ids"),
    [
        pytest.param(
            {"prod": [1100, 1200, 1300], "dev": [1900]},
            ["tr-1100", "tr-1200", "tr-1900"],
            id="filter-capped",
        ),
        # Neither filter hits the limit, but together they exceed it
        pytest.param(
            {"prod": [1100, 1300], "dev": [1200, 1900]},
            ["tr-1100", "tr-1200", "tr-1300"],
            id="tasks-truncated",
        ),
    ],
)
def test_process_traces_checkpoint_stays_within_bound_when_full_traces_empty(
    mock_trace_loader,
    mock_checkpoint_manager,
    small_trace_cap,
    trace_infos_by_filter,
    expected_trace_ids,
):
    def fetch_trace_infos(exp_id, min_ts, max_ts, filter_string, limit):
        env = next(env for env in trace_infos_by_filter if f"'{env}'" in filter_string)
        return [make_trace_info(f"tr-{ts}", ts) for ts in trace_infos_by_filter[env]]

    mock_trace_loader.fetch_trace_infos_in_range.side_effect = fetch_trace_infos
    mock_trace_loader.fetch_traces.return_value = []
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=OnlineScorerSampler([
            make_online_scorer(Completeness(name=env), filter_string=f"tags.env = '{env}'")
            for env in trace_infos_by_filter
        ]),
        experiment_id="exp1",
    )

    processor.process_traces()

    mock_trace_loader.fetch_traces.assert_called_once_with(expected_trace_ids)
    mock_checkpoint_manager.persist_checkpoint.assert_called_once_with(
        OnlineTraceScoringCheckpoint(timestamp_ms=1200, trace_id="tr-1200")
    )


def test_process_traces_deduplicates_scorers_across_filters(
    mock_trace_loader, mock_checkpoint_manager
):
    """
    Test that when a trace matches multiple filters that would select the same scorer,
    the scorer only appears once in the task's scorer list.
    """
    # Create the same scorer with two different filters
    completeness_scorer = Completeness()
    configs = [
        make_online_scorer(completeness_scorer, filter_string="tags.env = 'prod'"),
        make_online_scorer(completeness_scorer, filter_string="tags.priority = 'high'"),
    ]
    sampler = OnlineScorerSampler(configs)

    # Same trace returned by both filters (trace matches both conditions)
    shared_trace = make_trace_info("tr-001", 1500)

    def mock_fetch_trace_infos(exp_id, min_ts, max_ts, filter_str, limit):
        # Both filters return the same trace
        return [shared_trace]

    mock_trace_loader.fetch_trace_infos_in_range.side_effect = mock_fetch_trace_infos
    mock_trace_loader.fetch_traces.return_value = [make_trace("tr-001", 1500)]

    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler,
        experiment_id="exp1",
    )

    with patch("mlflow.genai.evaluation.harness._compute_eval_scores") as mock_compute:
        mock_compute.return_value = []
        processor.process_traces()

        # Verify the scorer was called only once per trace (not duplicated)
        assert mock_compute.call_count == 1
        call_args = mock_compute.call_args[1]
        scorers_used = call_args["scorers"]

        # Should only have one instance of Completeness scorer despite matching 2 filters
        assert len(scorers_used) == 1
        assert scorers_used[0].name == completeness_scorer.name


def test_create_factory_method():
    mock_store = MagicMock()
    configs = [make_online_scorer(Completeness())]

    processor = OnlineTraceScoringProcessor.create(
        experiment_id="exp1",
        online_scorers=configs,
        tracking_store=mock_store,
    )

    assert processor._experiment_id == "exp1"
    assert isinstance(processor._trace_loader, OnlineTraceLoader)
    assert isinstance(processor._checkpoint_manager, OnlineTraceCheckpointManager)
    assert isinstance(processor._sampler, OnlineScorerSampler)


# ── Rate limiting tests ──


def test_execute_scoring_uses_aimd_rate_limiter_by_default(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, monkeypatch
):
    trace = make_trace("tr-001", 1500)
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1500)]
    mock_trace_loader.fetch_traces.return_value = [trace]

    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    captured_limiter = {}

    def capture_compute(eval_item, scorers, rate_limiter=None, max_retries=0):
        captured_limiter["rate_limiter"] = rate_limiter
        captured_limiter["max_retries"] = max_retries
        return MagicMock(assessments=[])

    monkeypatch.setenv("MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT", "auto")
    with (
        patch("mlflow.genai.evaluation.harness._compute_eval_scores", side_effect=capture_compute),
        patch("mlflow.genai.evaluation.rate_limiter.eval_retry_context"),
    ):
        processor.process_traces()

    assert isinstance(captured_limiter["rate_limiter"], RPSRateLimiter)
    assert captured_limiter["rate_limiter"]._adaptive is True


def test_execute_scoring_uses_noop_rate_limiter_when_disabled(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, monkeypatch
):
    trace = make_trace("tr-001", 1500)
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1500)]
    mock_trace_loader.fetch_traces.return_value = [trace]

    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    captured_limiter = {}

    def capture_compute(eval_item, scorers, rate_limiter=None, max_retries=0):
        captured_limiter["rate_limiter"] = rate_limiter
        return MagicMock(assessments=[])

    monkeypatch.setenv("MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT", "0")
    with (
        patch("mlflow.genai.evaluation.harness._compute_eval_scores", side_effect=capture_compute),
        patch("mlflow.genai.evaluation.rate_limiter.eval_retry_context"),
    ):
        processor.process_traces()

    assert isinstance(captured_limiter["rate_limiter"], NoOpRateLimiter)


def test_execute_scoring_passes_max_retries_from_env(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, monkeypatch
):
    trace = make_trace("tr-001", 1500)
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1500)]
    mock_trace_loader.fetch_traces.return_value = [trace]

    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    captured = {}

    def capture_compute(eval_item, scorers, rate_limiter=None, max_retries=0):
        captured["max_retries"] = max_retries
        return MagicMock(assessments=[])

    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_RETRIES", "5")
    with (
        patch("mlflow.genai.evaluation.harness._compute_eval_scores", side_effect=capture_compute),
        patch("mlflow.genai.evaluation.rate_limiter.eval_retry_context"),
    ):
        processor.process_traces()

    assert captured["max_retries"] == 5


def test_execute_scoring_uses_fixed_rate_limiter_for_numeric_rate(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, monkeypatch
):
    trace = make_trace("tr-001", 1500)
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1500)]
    mock_trace_loader.fetch_traces.return_value = [trace]

    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    captured = {}

    def capture_compute(eval_item, scorers, rate_limiter=None, max_retries=0):
        captured["rate_limiter"] = rate_limiter
        return MagicMock(assessments=[])

    monkeypatch.setenv("MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT", "25")
    with (
        patch("mlflow.genai.evaluation.harness._compute_eval_scores", side_effect=capture_compute),
        patch("mlflow.genai.evaluation.rate_limiter.eval_retry_context"),
    ):
        processor.process_traces()

    assert isinstance(captured["rate_limiter"], RPSRateLimiter)
    assert captured["rate_limiter"]._adaptive is False
    assert captured["rate_limiter"]._rps == pytest.approx(25.0)


def test_execute_scoring_honors_scorer_rate_limit_env(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers, monkeypatch
):
    trace = make_trace("tr-001", 1500)
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [make_trace_info("tr-001", 1500)]
    mock_trace_loader.fetch_traces.return_value = [trace]

    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    captured = {}

    def capture_compute(eval_item, scorers, rate_limiter=None, max_retries=0):
        captured["rate_limiter"] = rate_limiter
        return MagicMock(assessments=[])

    monkeypatch.setenv("MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT", "25")
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT", "7")
    with (
        patch("mlflow.genai.evaluation.harness._compute_eval_scores", side_effect=capture_compute),
        patch("mlflow.genai.evaluation.rate_limiter.eval_retry_context"),
    ):
        processor.process_traces()

    assert captured["rate_limiter"]._rps == pytest.approx(7.0)


def test_execute_scoring_scales_rate_by_distinct_scorers(
    mock_trace_loader, mock_checkpoint_manager, monkeypatch
):
    # Disjoint scorer subsets across traces: 3 distinct scorers run, so rate is 10 * 3, not the
    # per-trace peak of 2.
    configs = [
        make_online_scorer(Completeness(name="a"), filter_string="tags.env = 'prod'"),
        make_online_scorer(Completeness(name="b"), filter_string="tags.env = 'prod'"),
        make_online_scorer(Completeness(name="c"), filter_string="tags.env = 'staging'"),
    ]
    sampler = OnlineScorerSampler(configs)

    def mock_fetch_trace_infos(exp_id, min_ts, max_ts, filter_str, limit):
        if "prod" in filter_str:
            return [make_trace_info("tr-prod", 1500)]
        return [make_trace_info("tr-staging", 1600)]

    mock_trace_loader.fetch_trace_infos_in_range.side_effect = mock_fetch_trace_infos
    mock_trace_loader.fetch_traces.return_value = [
        make_trace("tr-prod", 1500),
        make_trace("tr-staging", 1600),
    ]

    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler,
        experiment_id="exp1",
    )

    captured = {}

    def capture_compute(eval_item, scorers, rate_limiter=None, max_retries=0):
        captured["rate_limiter"] = rate_limiter
        return MagicMock(assessments=[])

    monkeypatch.setenv("MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT", "10")
    with (
        patch("mlflow.genai.evaluation.harness._compute_eval_scores", side_effect=capture_compute),
        patch("mlflow.genai.evaluation.rate_limiter.eval_retry_context"),
    ):
        processor.process_traces()

    assert captured["rate_limiter"]._rps == pytest.approx(30.0)


def test_execute_scoring_wraps_in_eval_retry_context(
    mock_trace_loader, mock_checkpoint_manager, sampler_with_scorers
):
    traces = [make_trace(f"tr-{i:03d}", 1000 + i * 100) for i in range(3)]
    mock_trace_loader.fetch_trace_infos_in_range.return_value = [
        make_trace_info(f"tr-{i:03d}", 1000 + i * 100) for i in range(3)
    ]
    mock_trace_loader.fetch_traces.return_value = traces

    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler_with_scorers,
        experiment_id="exp1",
    )

    entered_threads: list[str] = []
    main_thread_name = threading.current_thread().name

    class _TrackingCtx:
        def __enter__(self):
            entered_threads.append(threading.current_thread().name)
            return self

        def __exit__(self, *args):
            return False

    with (
        patch("mlflow.genai.evaluation.harness._compute_eval_scores") as mock_compute,
        patch(
            "mlflow.genai.evaluation.rate_limiter.eval_retry_context",
            side_effect=lambda: _TrackingCtx(),
        ),
    ):
        mock_compute.return_value = MagicMock(assessments=[])
        processor.process_traces()

    # One context entry per trace
    assert len(entered_threads) == 3
    # Every entry happened on a worker thread, not the main thread
    assert all(t != main_thread_name for t in entered_threads)


def test_register_retry_adapter_deduplicates_by_name():
    original = list(_RETRY_ADAPTER_REGISTRY)
    try:
        adapter_v1 = RateLimitRetryAdapter(
            name="test-dedup",
            is_adapter_active=lambda: False,
            disable_internal_retries=contextlib.nullcontext,
        )
        adapter_v2 = RateLimitRetryAdapter(
            name="test-dedup",
            is_adapter_active=lambda: True,
            disable_internal_retries=contextlib.nullcontext,
        )
        register_retry_adapter(adapter_v1)
        register_retry_adapter(adapter_v2)

        names = [a.name for a in _RETRY_ADAPTER_REGISTRY]
        assert names.count("test-dedup") == 1
        match = next(a for a in _RETRY_ADAPTER_REGISTRY if a.name == "test-dedup")
        # v2 should have replaced v1
        assert match.is_adapter_active() is True
    finally:
        _RETRY_ADAPTER_REGISTRY[:] = original


def test_custom_scorers_run_in_containers_and_other_scorers_on_the_host(
    mock_trace_loader, mock_checkpoint_manager
):
    @scorer
    def output_length(outputs) -> int:
        return len(str(outputs))

    custom = make_online_scorer(output_length)
    builtin = make_online_scorer(Completeness())
    sampler = OnlineScorerSampler([custom, builtin], run_custom_scorers_on_host=False)
    container_scorer = MagicMock(spec=OnlineContainerScorer)
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler,
        experiment_id="exp1",
        container_scorer=container_scorer,
    )
    trace = make_trace("tr-1")
    tasks = {
        "tr-1": TraceScoringTask(
            trace=trace,
            scorers=[sampler.scorer("output_length"), sampler.scorer("completeness")],
            timestamp_ms=1000,
        )
    }

    with (
        patch.object(processor, "_execute_scoring_on_host") as on_host,
        patch.object(processor, "_log_error_assessments") as log_errors,
    ):
        processor._execute_scoring(tasks)

        host_tasks = on_host.call_args.args[0]
        assert [s.name for s in host_tasks["tr-1"].scorers] == ["completeness"]
        work, on_failure = container_scorer.score.call_args.args
        assert work == [(custom, [trace])]

        on_failure(custom, [trace], "scorer crashed")
        error, scorers, failed_trace = log_errors.call_args.args
        assert str(error) == "scorer crashed"
        assert scorers == [sampler.scorer("output_length")]
        assert failed_trace is trace


def test_create_loads_custom_scorers_without_their_code_when_given_a_container_scorer():
    @scorer
    def output_length(outputs) -> int:
        return len(str(outputs))

    container_scorer = MagicMock(spec=OnlineContainerScorer)
    processor = OnlineTraceScoringProcessor.create(
        "exp1", [make_online_scorer(output_length)], MagicMock(), container_scorer=container_scorer
    )

    assert isinstance(processor._sampler.scorer("output_length"), _UnexecutedDecoratorScorer)


def test_error_assessments_of_custom_scorers_have_a_code_source(
    mock_trace_loader, mock_checkpoint_manager
):
    @scorer
    def output_length(outputs) -> int:
        return len(str(outputs))

    sampler = OnlineScorerSampler(
        [make_online_scorer(output_length), make_online_scorer(Completeness())],
        run_custom_scorers_on_host=False,
    )
    processor = OnlineTraceScoringProcessor(
        trace_loader=mock_trace_loader,
        checkpoint_manager=mock_checkpoint_manager,
        sampler=sampler,
        experiment_id="exp1",
        container_scorer=MagicMock(spec=OnlineContainerScorer),
    )

    with patch("mlflow.genai.evaluation.harness._log_assessments") as log_assessments:
        processor._log_error_assessments(
            MlflowException("scorer crashed"),
            [sampler.scorer("output_length"), sampler.scorer("completeness")],
            make_trace("tr-1"),
        )

    sources = {
        a.name: (a.source.source_type, a.source.source_id)
        for a in log_assessments.call_args.kwargs["assessments"]
    }
    assert sources == {
        "output_length": (AssessmentSourceType.CODE, "output_length"),
        "completeness": (AssessmentSourceType.LLM_JUDGE, "default"),
    }
