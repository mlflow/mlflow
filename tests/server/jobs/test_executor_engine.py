import errno
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from mlflow.entities._job import Job
from mlflow.entities._job_status import JobStatus
from mlflow.environment_variables import (
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES,
    MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY,
    MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY,
)
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import TEMPORARILY_UNAVAILABLE
from mlflow.server.constants import PERIODIC_TASKS_LEASE_KEY
from mlflow.server.job_api import cancel_job as cancel_job_api
from mlflow.server.jobs import _ALLOWED_JOB_NAME_LIST, _SUPPORTED_JOB_FUNCTION_LIST, job, submit_job
from mlflow.server.jobs import _executor_runner as runner
from mlflow.server.jobs import docker_executor as de
from mlflow.server.jobs.executor import (
    EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE,
    JobExecutorConfig,
    JobRecoveryResult,
    JobResult,
)
from mlflow.server.jobs.executor_registry import (
    get_executor_registry,
    shutdown_executor_registry,
)
from mlflow.server.jobs.local_executor import LocalJobExecutor
from mlflow.server.jobs.lock_manager import JobLockManager
from mlflow.server.jobs.utils import (
    _build_job_name_to_fn_fullname_map,
    _exec_job,
    _job_name_to_fn_fullname_map,
    register_periodic_tasks,
)
from mlflow.store.jobs.abstract_store import JobUpdateStatus, SchedulerLeaseOwner
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.store.jobs.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyJobStore
from mlflow.store.tracking.dbmodels.models import SqlJob
from mlflow.utils.workspace_context import WorkspaceContext, get_request_workspace

from tests.server.jobs.docker_fakes import FakeClient
from tests.server.jobs.helpers import RecordingHuey

pytestmark = [
    pytest.mark.skipif(os.name == "nt", reason="MLflow job execution is not supported on Windows"),
]


class _EngineTransientError(RuntimeError):
    pass


@job(name="executor_engine_add", max_workers=1)
def executor_engine_add(x, y):
    return x + y


@job(name="executor_engine_boom", max_workers=1)
def executor_engine_boom():
    raise RuntimeError("boom")


@job(name="executor_engine_sleep", max_workers=1)
def executor_engine_sleep(sleep_secs):
    time.sleep(sleep_secs)


@job(name="executor_engine_parallel", max_workers=2)
def executor_engine_parallel(x):
    return x


@job(
    name="executor_engine_flaky",
    max_workers=1,
    transient_error_classes=[_EngineTransientError],
)
def executor_engine_flaky(marker_path):
    # Fail transiently on the first attempt, then succeed. The attempt count is tracked in
    # a file so it survives across the per-attempt subprocesses the executor spawns.
    marker = Path(marker_path)
    attempts = (int(marker.read_text()) if marker.exists() else 0) + 1
    marker.write_text(str(attempts))
    if attempts < 2:
        raise _EngineTransientError("flaky")
    return attempts


@job(name="executor_engine_exclusive", max_workers=2, exclusive=True)
def executor_engine_exclusive(sleep_secs, key):
    # max_workers=2 so two same-key jobs are both attempted in one tick; the exclusive lock
    # (not the worker-slot limit) is what keeps the duplicate from running.
    time.sleep(sleep_secs)
    return key


@job(
    name="executor_engine_exclusive_flaky",
    max_workers=1,
    exclusive=True,
    transient_error_classes=[_EngineTransientError],
)
def executor_engine_exclusive_flaky(marker_path, key):
    marker = Path(marker_path)
    attempts = (int(marker.read_text()) if marker.exists() else 0) + 1
    marker.write_text(str(attempts))
    if attempts < 2:
        raise _EngineTransientError("flaky")
    return key


_JOB_FULLNAMES = [
    "tests.server.jobs.test_executor_engine.executor_engine_add",
    "tests.server.jobs.test_executor_engine.executor_engine_boom",
    "tests.server.jobs.test_executor_engine.executor_engine_sleep",
    "tests.server.jobs.test_executor_engine.executor_engine_parallel",
    "tests.server.jobs.test_executor_engine.executor_engine_flaky",
    "tests.server.jobs.test_executor_engine.executor_engine_exclusive",
    "tests.server.jobs.test_executor_engine.executor_engine_exclusive_flaky",
]
_JOB_NAMES = [
    "executor_engine_add",
    "executor_engine_boom",
    "executor_engine_sleep",
    "executor_engine_parallel",
    "executor_engine_flaky",
    "executor_engine_exclusive",
    "executor_engine_exclusive_flaky",
]


@pytest.fixture
def registered_jobs():
    _SUPPORTED_JOB_FUNCTION_LIST.extend(_JOB_FULLNAMES)
    _ALLOWED_JOB_NAME_LIST.extend(_JOB_NAMES)
    _build_job_name_to_fn_fullname_map()
    try:
        yield
    finally:
        for name in _JOB_NAMES:
            _job_name_to_fn_fullname_map.pop(name, None)
            if name in _ALLOWED_JOB_NAME_LIST:
                _ALLOWED_JOB_NAME_LIST.remove(name)
        for fullname in _JOB_FULLNAMES:
            if fullname in _SUPPORTED_JOB_FUNCTION_LIST:
                _SUPPORTED_JOB_FUNCTION_LIST.remove(fullname)


@pytest.fixture
def job_store(tmp_path):
    return SqlAlchemyJobStore(f"sqlite:///{tmp_path / 'jobs.db'}")


@pytest.fixture(autouse=True)
def _backend_store_uri(tmp_path, monkeypatch):
    # _build_execution_context hands jobs the backend store URI, which the real server always sets.
    # The test jobs don't touch the store from their subprocess, so any valid URI suffices here.
    from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR

    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, f"sqlite:///{tmp_path / 'backend.db'}")


@pytest.fixture(autouse=True)
def _reset_executor_registry():
    # _select_executors() builds the process-global executor registry singleton; tear it
    # down after each test so it does not leak into later tests.
    yield
    shutdown_executor_registry()


@pytest.fixture
def executor():
    ex = LocalJobExecutor(JobExecutorConfig(default_timeout=60.0))
    ex.start_executor()
    try:
        yield ex
    finally:
        ex.stop_executor()


def _wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def _expire_job_claim(store, job_id, *, hard_timeout=False):
    with store.ManagedSessionMaker(read_only=False) as session:
        column = SqlJob.hard_timeout_at if hard_timeout else SqlJob.lease_expires_at
        session.query(SqlJob).filter(SqlJob.id == job_id).update({column: 0})


def test_live_recovery_adopts_and_cancels_without_resubmitting(db_uri, registered_jobs):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    pending = store.create_job(job.job_name, job.params)
    assert store.claim_executor_job(job.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    healthy = store.create_job(job.job_name, job.params)
    assert store.claim_executor_job(healthy.job_id, "healthy", 60, 60) == JobUpdateStatus.APPLIED
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({SqlJob.token_hash: "token"})
    _expire_job_claim(store, job.job_id)
    assert store.mark_stale_executor_jobs(None) == 1
    assert store.get_job(healthy.job_id).status == JobStatus.RUNNING

    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 0.6)
    with mock.patch.object(
        executor,
        "recover_jobs",
        return_value=[JobRecoveryResult(job.job_id, "reattach")],
        create=True,
    ) as recover:
        scheduler._recover_job(job, None, "old")
        recover.assert_called_once_with([job.job_id])
        assert store.get_job(job.job_id).status == JobStatus.RUNNING
        assert store.renew_job_lease(job.job_id, 60, claim_id="old") == JobUpdateStatus.WRONG_STATE
        assert (
            store.finish_executor_job(job.job_id, "old", JobStatus.SUCCEEDED, stopped=True)
            == JobUpdateStatus.WRONG_STATE
        )
        with store.ManagedSessionMaker() as session:
            row = session.get(SqlJob, job.job_id)
            assert row.token_hash == "token"
            assert row.claim_id != "old"
            assert row.execution_attempt_id == "old"
        assert scheduler._schedule_pending() == 0
        assert store.get_job(pending.job_id).status == JobStatus.PENDING

        def lease_expiration():
            with store.ManagedSessionMaker() as session:
                return session.get(SqlJob, job.job_id).lease_expires_at

        initial_expiration = lease_expiration()
        _wait_until(lambda: lease_expiration() > initial_expiration)
        store.cancel_job(job.job_id)
        with store.ManagedSessionMaker() as session:
            assert session.get(SqlJob, job.job_id).execution_attempt_id == "old"
        scheduler._forward_cancellations()
        scheduler.join(timeout=10)
        assert executor.submitted == []
        assert executor.canceled == [job.job_id]
        assert store.get_job(job.job_id).status == JobStatus.CANCELED
        with store.ManagedSessionMaker() as session:
            row = session.get(SqlJob, job.job_id)
            assert row.claim_id is None
            assert row.execution_attempt_id is None


@pytest.mark.parametrize("stop_status", [JobStatus.CANCELED, JobStatus.TIMEOUT])
def test_adopted_stop_monitor_releases_lease_when_backend_wait_hangs(db_uri, stop_status):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", "{}")
    assert store.claim_executor_job(job.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    assert JobLockManager(store).acquire_exclusive_lock("key", job.job_id, claim_id="old")
    if stop_status == JobStatus.CANCELED:
        store.cancel_job(job.job_id)
        _expire_job_claim(store, job.job_id)
    else:
        _expire_job_claim(store, job.job_id, hard_timeout=True)
        assert store.mark_stale_executor_jobs(None) == 1

    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 1.5)
    waiting = threading.Event()
    release = threading.Event()

    def wait(job_id):
        waiting.set()
        assert release.wait(10)
        return JobResult(JobStatus.CANCELED)

    with (
        mock.patch.object(executor, "wait_for_job", side_effect=wait) as monitor,
        mock.patch.object(
            executor, "recover_jobs", return_value=[JobRecoveryResult(job.job_id, "reattach")]
        ) as recover,
        mock.patch.object(store, "renew_job_lease", wraps=store.renew_job_lease) as renew,
    ):
        try:
            scheduler._recover_job(job, None, "old")
            assert waiting.wait(5)
            handle = scheduler._in_flight[job.job_id]
            assert store.list_executor_jobs_for_recovery() == []
            _wait_until(lambda: store.list_executor_jobs_for_recovery(), timeout=6)
            assert handle.thread.is_alive()
            assert store.claim_executor_recovery(job.job_id, handle.claim_id, "successor", 60) == (
                JobUpdateStatus.APPLIED
            )
        finally:
            release.set()
            scheduler.join(timeout=10)
        recover.assert_called_once_with([job.job_id])
        monitor.assert_called_once_with(job.job_id)
        renew.assert_called()

    assert executor.canceled == [job.job_id]
    assert executor.submitted == []
    expected = JobStatus.CANCELED if stop_status == JobStatus.CANCELED else JobStatus.NEEDS_RECOVERY
    assert store.owns_executor_job(job.job_id, "successor", expected)
    contender = store.create_job(job.job_name, "{}")
    assert store.claim_executor_job(contender.job_id, "contender", 60, 60) == (
        JobUpdateStatus.APPLIED
    )
    assert JobLockManager(store).acquire_exclusive_lock("key", contender.job_id) is None


def test_hard_timeout_takes_precedence_over_a_healthy_lease(db_uri, registered_jobs):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    assert store.claim_executor_job(job.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    _expire_job_claim(store, job.job_id, hard_timeout=True)
    assert store.renew_job_lease(job.job_id, 60, claim_id="old") == JobUpdateStatus.APPLIED
    assert store.mark_stale_executor_jobs(None) == 1
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60)
    with mock.patch.object(
        executor,
        "recover_jobs",
        return_value=[JobRecoveryResult(job.job_id, "requeue")],
        create=True,
    ) as recover:
        scheduler._recover_job(job, None, "old")
        recover.assert_called_once_with([job.job_id])
    assert store.get_job(job.job_id).status == JobStatus.TIMEOUT


def test_adoption_does_not_require_the_job_function(db_uri):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("removed_job_function", "{}")
    assert store.claim_executor_job(job.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    _expire_job_claim(store, job.job_id)
    assert store.mark_stale_executor_jobs(None) == 1
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60)

    with mock.patch.object(
        executor, "recover_jobs", return_value=[JobRecoveryResult(job.job_id, "reattach")]
    ) as recover:
        try:
            scheduler._recover_job(job, None, "old")
            recover.assert_called_once_with([job.job_id])
            assert store.get_job(job.job_id).status == JobStatus.RUNNING
            store.cancel_job(job.job_id)
            scheduler._forward_cancellations()
            assert executor.canceled == [job.job_id]
        finally:
            executor._release.set()
            scheduler.join(timeout=10)

    assert executor.submitted == []
    assert store.get_job(job.job_id).status == JobStatus.CANCELED
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlJob, job.job_id).claim_id is None


def test_adoption_counts_as_one_worker_above_capacity(db_uri, registered_jobs):
    store = SqlAlchemyJobStore(db_uri)
    jobs = [store.create_job("executor_engine_parallel", '{"x": 1}') for _ in range(3)]
    adopted = jobs[2]
    assert store.claim_executor_job(adopted.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    _expire_job_claim(store, adopted.job_id)
    assert store.mark_stale_executor_jobs(None) == 1
    release = {job.job_id: threading.Event() for job in jobs}
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60)

    def wait(job_id):
        assert release[job_id].wait(15)
        return JobResult(JobStatus.SUCCEEDED)

    with (
        mock.patch.object(executor, "wait_for_job", side_effect=wait),
        mock.patch.object(
            executor, "recover_jobs", return_value=[JobRecoveryResult(adopted.job_id, "reattach")]
        ) as recover,
    ):
        try:
            assert scheduler._schedule_pending() == 2
            pending = store.create_job(adopted.job_name, adopted.params)
            release[pending.job_id] = threading.Event()
            scheduler._recover_job(adopted, None, "old")
            recover.assert_called_once_with([adopted.job_id])
            assert store.get_job(adopted.job_id).status == JobStatus.RUNNING

            for initial, expected in zip(jobs[:2], [0, 1], strict=True):
                monitor = scheduler._in_flight[initial.job_id].thread
                release[initial.job_id].set()
                monitor.join(timeout=10)
                assert not monitor.is_alive()
                assert scheduler._schedule_pending() == expected
            assert store.get_job(pending.job_id).status == JobStatus.RUNNING
            assert store.get_job(adopted.job_id).status == JobStatus.RUNNING
        finally:
            for event in release.values():
                event.set()
            scheduler.join(timeout=10)

    assert set(executor.submitted) == {jobs[0].job_id, jobs[1].job_id, pending.job_id}


@pytest.mark.parametrize("original_finishes_first", [True, False])
def test_same_runner_reattachment_reuses_capacity_and_result(
    db_uri, registered_jobs, tmp_path, original_finishes_first
):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60)
    original_waiting = threading.Event()
    adopted_waiting = threading.Event()
    release_original = threading.Event()
    release_adopted = threading.Event()
    result_path = tmp_path / "backend-result.json"
    payload = '{"score": 3}'
    old = adopted = None

    def wait(job_id):
        if job_id != job.job_id:
            return JobResult(JobStatus.SUCCEEDED)
        if not original_waiting.is_set():
            original_waiting.set()
            assert release_original.wait(15)
        else:
            adopted_waiting.set()
            assert release_adopted.wait(15)
        return JobResult(JobStatus.SUCCEEDED, result=result_path.read_text())

    with (
        mock.patch.object(executor, "wait_for_job", side_effect=wait) as wait_for_job,
        mock.patch.object(
            executor, "recover_jobs", return_value=[JobRecoveryResult(job.job_id, "reattach")]
        ) as recover,
    ):
        try:
            assert scheduler._schedule_pending() == 1
            old = scheduler._in_flight[job.job_id]
            assert original_waiting.wait(10)
            _expire_job_claim(store, job.job_id)
            assert store.mark_stale_executor_jobs(None) == 1
            scheduler._recover_job(job, None, old.claim_id)
            recover.assert_called_once_with([job.job_id])
            adopted = scheduler._in_flight[job.job_id]
            assert adopted is not old
            assert adopted_waiting.wait(10)
            result_path.write_text(payload)
            assert scheduler._active_workers == {job.job_name: 1}
            pending = store.create_job(job.job_name, job.params)
            assert scheduler._schedule_pending() == 0

            if original_finishes_first:
                release_original.set()
                old.thread.join(timeout=10)
                assert not old.thread.is_alive()
                assert scheduler._in_flight[job.job_id] is adopted
                assert store.owns_executor_job(job.job_id, adopted.claim_id, JobStatus.RUNNING)
                assert store.get_job(job.job_id).result is None
                assert scheduler._schedule_pending() == 0

            release_adopted.set()
            adopted.thread.join(timeout=10)
            assert not adopted.thread.is_alive()
            assert old.thread.is_alive() is not original_finishes_first
            finished = store.get_job(job.job_id)
            assert finished.status == JobStatus.SUCCEEDED
            assert finished.result == payload
            assert job.job_id not in scheduler._in_flight
            assert scheduler._schedule_pending() == 1
            scheduler.join(timeout=10)
            assert store.get_job(pending.job_id).status == JobStatus.SUCCEEDED
        finally:
            release_original.set()
            release_adopted.set()
            for handle in (old, adopted):
                if handle is not None:
                    handle.thread.join(timeout=10)
            scheduler.join(timeout=10)

        assert wait_for_job.call_args_list == [
            mock.call(job.job_id),
            mock.call(job.job_id),
            mock.call(pending.job_id),
        ]
    assert not old.thread.is_alive()
    assert scheduler._active_workers == {}
    assert executor.submitted == [job.job_id, pending.job_id]


def test_failed_adopted_monitor_start_preserves_original_monitor(db_uri, registered_jobs):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60)
    assert scheduler._schedule_pending() == 1
    old = scheduler._in_flight[job.job_id]
    try:
        _wait_submitted(scheduler, job.job_id)
        _expire_job_claim(store, job.job_id)
        assert store.mark_stale_executor_jobs(None) == 1
        assert store.claim_executor_recovery(job.job_id, old.claim_id, "new", 60) == (
            JobUpdateStatus.APPLIED
        )

        with (
            mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")),
            pytest.raises(RuntimeError, match="no threads"),
        ):
            scheduler._adopt_job(job, None, executor, "new", timed_out=False)

        assert scheduler._in_flight[job.job_id] is old
        assert not scheduler._try_reserve_worker(job.job_name)
    finally:
        executor._release.set()
        old.thread.join(timeout=10)

    assert not old.thread.is_alive()
    assert scheduler._try_reserve_worker(job.job_name)


def test_plugin_requeue_releases_capacity_but_keeps_same_id_guard(db_uri, registered_jobs):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60)
    release = threading.Event()
    release_other = threading.Event()
    waiting = threading.Event()

    def wait(job_id):
        if job_id == job.job_id:
            waiting.set()
            assert release.wait(15)
        else:
            assert release_other.wait(15)
        return JobResult(JobStatus.SUCCEEDED)

    with (
        mock.patch.object(executor, "wait_for_job", side_effect=wait),
        mock.patch.object(
            executor, "recover_jobs", return_value=[JobRecoveryResult(job.job_id, "requeue")]
        ) as recover,
    ):
        try:
            assert scheduler._schedule_pending() == 1
            assert waiting.wait(10)
            old = scheduler._in_flight[job.job_id]
            _expire_job_claim(store, job.job_id)
            assert store.mark_stale_executor_jobs(None) == 1
            scheduler._recover_job(job, None, old.claim_id)
            recover.assert_called_once_with([job.job_id])
            assert store.get_job(job.job_id).status == JobStatus.PENDING
            assert scheduler._schedule_pending() == 0

            other = store.create_job(job.job_name, job.params)
            assert scheduler._schedule_pending() == 1
            _wait_submitted(scheduler, other.job_id)
            assert executor.submitted == [job.job_id, other.job_id]
            assert old.thread.is_alive()

            release.set()
            old.thread.join(timeout=10)
            assert not old.thread.is_alive()
            assert store.get_job(job.job_id).status == JobStatus.PENDING
            assert scheduler._schedule_pending() == 0
        finally:
            release.set()
            release_other.set()
            scheduler.join(timeout=10)

        assert store.get_job(job.job_id).status == JobStatus.PENDING
        assert scheduler._schedule_pending() == 1
        scheduler.join(timeout=10)
    assert executor.submitted == [job.job_id, other.job_id, job.job_id]
    assert store.get_job(job.job_id).status == JobStatus.SUCCEEDED


def test_recovery_claim_has_one_winner_and_can_be_reclaimed_after_expiry(db_uri):
    store = SqlAlchemyJobStore(db_uri)
    another_runner = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", "{}")
    assert store.claim_executor_job(job.job_id, "original", 60, 60) == JobUpdateStatus.APPLIED
    _expire_job_claim(store, job.job_id)
    assert store.mark_stale_executor_jobs(None) == 1
    assert store.claim_executor_recovery(job.job_id, "original", "first", 60) == (
        JobUpdateStatus.APPLIED
    )
    assert another_runner.claim_executor_recovery(job.job_id, "original", "second", 60) == (
        JobUpdateStatus.WRONG_STATE
    )
    _expire_job_claim(store, job.job_id)
    assert another_runner.claim_executor_recovery(job.job_id, "first", "second", 60) == (
        JobUpdateStatus.APPLIED
    )
    assert store.reattach_job(job.job_id, 60, claim_id="first") == JobUpdateStatus.WRONG_STATE


def test_periodic_sweep_recovers_wedged_local_worker(
    db_uri, monkeypatch, registered_jobs, executor
):
    store = SqlAlchemyJobStore(db_uri)
    monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", "executor")
    monkeypatch.setattr("mlflow.server.handlers._get_job_store", lambda: store)
    huey = RecordingHuey()
    register_periodic_tasks(huey)
    _, sweep = huey.tasks["mark_stale_executor_jobs"]
    job = store.create_job("executor_engine_sleep", '{"sleep_secs": 60}')
    scheduler = runner._JobScheduler(store, executor, 60)
    original_wait = executor._wait_for_managed_job
    wait_entered = threading.Event()
    next_wait_entered = threading.Event()
    unwedge = threading.Event()
    finish_next = threading.Event()

    def wedged_wait(job_id):
        if job_id == job.job_id:
            wait_entered.set()
            assert unwedge.wait(15)
        else:
            next_wait_entered.set()
            assert finish_next.wait(15)
        return original_wait(job_id)

    with mock.patch.object(executor, "_wait_for_managed_job", side_effect=wedged_wait) as wait:
        try:
            assert scheduler._schedule_pending() == 1
            assert wait_entered.wait(10)
            old_monitor = scheduler._in_flight[job.job_id].thread
            _expire_job_claim(store, job.job_id, hard_timeout=True)
            sweep()
            scheduler.tick()
            _wait_until(lambda: store.get_job(job.job_id).status == JobStatus.TIMEOUT)
            assert not unwedge.is_set()
            wait.assert_called_once_with(job.job_id)
            next_job = store.create_job(job.job_name, '{"sleep_secs": 0}')
            _wait_until(lambda: scheduler._schedule_pending() == 1)
            assert next_wait_entered.wait(10)
            assert store.get_job(next_job.job_id).status == JobStatus.RUNNING
            unwedge.set()
            old_monitor.join(timeout=10)
            assert not old_monitor.is_alive()
            third = store.create_job(job.job_name, '{"sleep_secs": 0}')
            assert scheduler._schedule_pending() == 0
            assert store.get_job(third.job_id).status == JobStatus.PENDING
        finally:
            unwedge.set()
            finish_next.set()
            scheduler.join(timeout=10)


@pytest.mark.parametrize("mode", ["retry", "recover", "expired", "takeover"])
def test_local_completion_survives_failed_finalization(job_store, executor, registered_jobs, mode):
    store = job_store
    job = store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    scheduler = runner._JobScheduler(store, executor, 60)
    locks = JobLockManager(store)
    finish = store.finish_executor_job
    calls = []

    def finish_job(job_id, claim_id, status, *args, **kwargs):
        calls.append(claim_id)
        if len(calls) == 1:
            assert locks.acquire_exclusive_lock("key", job_id, claim_id=claim_id)
            if mode in {"expired", "takeover"}:
                _expire_job_claim(store, job_id)
                if mode == "takeover":
                    assert store.mark_stale_executor_jobs(None) == 1
                    scheduler._recover_job(job, None, claim_id)
                outcome = finish(job_id, claim_id, status, *args, **kwargs)
                assert outcome == JobUpdateStatus.WRONG_STATE
                return outcome
        if len(calls) <= (2 if mode == "recover" else 1):
            raise MlflowException("temporary failure", error_code=TEMPORARILY_UNAVAILABLE)
        return finish(job_id, claim_id, status, *args, **kwargs)

    with mock.patch.object(store, "finish_executor_job", side_effect=finish_job) as mocked:
        assert scheduler._schedule_pending() == 1
        scheduler.join(timeout=10)
        if mode == "expired":
            assert store.mark_stale_executor_jobs(None) == 1
        if mode in {"recover", "expired"}:
            assert store.get_job(job.job_id).status == JobStatus.NEEDS_RECOVERY
            assert executor._processes[job.job_id].result.status == JobStatus.SUCCEEDED
            scheduler._recover_job(job, None, calls[0])
        assert (calls[-1] == calls[0]) == (mode == "retry")
        assert mocked.call_count == (3 if mode == "recover" else 2)

    completed = store.get_job(job.job_id)
    assert completed.status == JobStatus.SUCCEEDED
    assert json.loads(completed.result) == 3
    assert job.job_id not in executor._processes
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlJob, job.job_id).claim_id is None
    contender = store.create_job(job.job_name, "{}")
    assert store.claim_executor_job(contender.job_id, "next", 60, 60) == JobUpdateStatus.APPLIED
    assert locks.acquire_exclusive_lock("key", contender.job_id, claim_id="next")


@pytest.mark.parametrize("mode", ["monitor", "recovery", "read_unavailable"])
def test_local_retry_after_lost_commit_reply(
    job_store, executor, registered_jobs, tmp_path, monkeypatch, mode
):
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES.name, "1")
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY.name, "0")
    store = job_store
    marker = tmp_path / "attempts"
    job = store.create_job("executor_engine_flaky", json.dumps({"marker_path": str(marker)}))
    scheduler = runner._JobScheduler(store, executor, 60)
    finish = store.finish_executor_job
    outcomes = []
    during_recovery = mode == "recovery"

    def finish_job(*args, **kwargs):
        if during_recovery and len(outcomes) < 2:
            outcomes.append(None)
            raise MlflowException("write unavailable", error_code=TEMPORARILY_UNAVAILABLE)
        outcome = finish(*args, **kwargs)
        outcomes.append(outcome)
        if len(outcomes) == (3 if during_recovery else 1):
            raise MlflowException("commit reply lost", error_code=TEMPORARILY_UNAVAILABLE)
        return outcome

    def claim_cleared(job_id):
        if mode == "read_unavailable":
            raise MlflowException("read unavailable", error_code=TEMPORARILY_UNAVAILABLE)
        return read_claim(job_id)

    read_claim = store.executor_job_claim_cleared
    with (
        mock.patch.object(store, "finish_executor_job", side_effect=finish_job) as mocked,
        mock.patch.object(store, "executor_job_claim_cleared", side_effect=claim_cleared) as read,
    ):
        assert scheduler._schedule_pending() == 1
        scheduler.join(timeout=10)
        if during_recovery:
            assert store.get_job(job.job_id).status == JobStatus.NEEDS_RECOVERY
            scheduler._recover_jobs()
        assert mocked.call_count == (4 if during_recovery else 2)
        assert read.call_args_list == [mock.call(job.job_id)] * (2 if during_recovery else 1)

    assert outcomes[-2:] == [JobUpdateStatus.APPLIED, JobUpdateStatus.WRONG_STATE]
    assert store.get_job(job.job_id).status == JobStatus.PENDING
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlJob, job.job_id).execution_attempt_id is None
    assert (job.job_id in executor._processes) == (mode == "read_unavailable")
    assert marker.read_text() == "1"
    assert scheduler._schedule_pending() == 1
    scheduler.join(timeout=10)
    assert store.get_job(job.job_id).status == JobStatus.SUCCEEDED
    assert marker.read_text() == "2"
    assert job.job_id not in executor._processes
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlJob, job.job_id).execution_attempt_id is None


def test_recovery_does_not_replay_stopped_attempt_from_another_execution(
    db_uri, executor, registered_jobs, tmp_path, monkeypatch
):
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES.name, "1")
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY.name, "0")
    first_store = SqlAlchemyJobStore(db_uri)
    retry_store = SqlAlchemyJobStore(db_uri)
    marker = tmp_path / "attempts"
    job = first_store.create_job("executor_engine_flaky", json.dumps({"marker_path": str(marker)}))
    first = runner._JobScheduler(first_store, executor, 60)
    retry_executor = LocalJobExecutor(executor.config)
    retry = runner._JobScheduler(retry_store, retry_executor, 60)
    finish = first_store.finish_executor_job
    error = MlflowException("reply unavailable", error_code=TEMPORARILY_UNAVAILABLE)

    def finish_job(*args, **kwargs):
        outcome = finish(*args, **kwargs)
        if outcome == JobUpdateStatus.APPLIED:
            raise error
        return outcome

    with (
        mock.patch.object(first_store, "finish_executor_job", side_effect=finish_job) as write,
        mock.patch.object(first_store, "executor_job_claim_cleared", side_effect=error) as read,
    ):
        assert first._schedule_pending() == 1
        first.join(timeout=10)
        assert write.call_count == 2
        read.assert_called_once_with(job.job_id)

    assert first_store.get_job(job.job_id).status == JobStatus.PENDING
    assert executor._processes[job.job_id].result.is_transient_error
    waiting = threading.Event()
    release = threading.Event()
    original_wait = retry_executor._wait_for_managed_job

    def wait(job_id):
        waiting.set()
        assert release.wait(10)
        return original_wait(job_id)

    try:
        with mock.patch.object(
            retry_executor, "_wait_for_managed_job", side_effect=wait
        ) as monitor:
            assert retry._schedule_pending() == 1
            assert waiting.wait(10)
            _wait_until(lambda: marker.read_text() == "2")
            handle = retry._in_flight[job.job_id]
            locks = JobLockManager(retry_store)
            assert locks.acquire_exclusive_lock("key", job.job_id, claim_id=handle.claim_id)
            assert retry_store.mark_job_needs_recovery(job.job_id, claim_id=handle.claim_id) == (
                JobUpdateStatus.APPLIED
            )
            first._recover_jobs()
            with first_store.ManagedSessionMaker() as session:
                row = session.get(SqlJob, job.job_id)
                assert row.claim_id not in (None, handle.claim_id)
                assert row.execution_attempt_id == handle.claim_id
                assert row.retry_count == 1
            finished = first_store.get_job(job.job_id)
            assert finished.status == JobStatus.FAILED
            assert "original local process could not be inspected" in finished.result
            contender = retry_store.create_job(job.job_name, "{}")
            assert retry_store.claim_executor_job(contender.job_id, "next", 60, 60) == (
                JobUpdateStatus.APPLIED
            )
            assert locks.acquire_exclusive_lock("key", contender.job_id, claim_id="next") is None
            monitor.assert_called_once_with(job.job_id)
    finally:
        release.set()
        retry.join(timeout=10)
        retry_executor.stop_executor()


@pytest.mark.parametrize("observed_before_expiry", [False, True])
def test_local_recovery_respects_hard_deadline(
    job_store, executor, registered_jobs, observed_before_expiry
):
    store = job_store
    job = store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    scheduler = runner._JobScheduler(store, executor, 60)
    ready = threading.Event()
    release = threading.Event()
    original_wait = executor._wait_for_managed_job

    def wait(job_id):
        stopped = original_wait(job_id) if observed_before_expiry else None
        ready.set()
        assert release.wait(10)
        return stopped if stopped is not None else original_wait(job_id)

    with mock.patch.object(executor, "_wait_for_managed_job", side_effect=wait) as mocked:
        try:
            assert scheduler._schedule_pending() == 1
            assert ready.wait(10)
            monitor = scheduler._in_flight[job.job_id].thread
            _expire_job_claim(store, job.job_id, hard_timeout=True)
            assert executor._processes[job.job_id].active_process.wait(timeout=10) == 0
            assert store.mark_stale_executor_jobs(None) == 1
            scheduler._recover_jobs()
        finally:
            release.set()
            scheduler.join(timeout=10)
        monitor.join(timeout=10)
        mocked.assert_called_once_with(job.job_id)

    expected = JobStatus.SUCCEEDED if observed_before_expiry else JobStatus.TIMEOUT
    assert store.get_job(job.job_id).status == expected
    assert job.job_id not in executor._processes


def test_recovery_unavailable_backend_does_not_reroute(db_uri, registered_jobs):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", "{}", executor_backend="missing")
    assert store.claim_executor_job(job.job_id, "initial", 60, 60) == JobUpdateStatus.APPLIED
    _expire_job_claim(store, job.job_id)
    assert store.mark_stale_executor_jobs(None) == 1
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60)
    scheduler._recover_job(job, None, "initial")

    finished = store.get_job(job.job_id)
    assert finished.status == JobStatus.FAILED
    assert "missing" in finished.error_message
    assert executor.submitted == []


def test_unverified_canceled_recovery_logs_reason_and_keeps_lock(db_uri, caplog):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_exclusive", "{}", timeout=60, executor_backend="test")
    assert store.claim_executor_job(job.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    assert JobLockManager(store).acquire_exclusive_lock("key", job.job_id, claim_id="old")
    store.cancel_job(job.job_id)
    _expire_job_claim(store, job.job_id)
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60, {"test": executor})
    with mock.patch.object(
        executor,
        "recover_jobs",
        return_value=[
            JobRecoveryResult(job.job_id, "fail", "Original workload could not be found")
        ],
    ) as recover:
        scheduler._recover_job(job, None, "old")
    recover.assert_called_once_with([job.job_id])

    assert store.get_job(job.job_id).status == JobStatus.CANCELED
    assert store.get_job(job.job_id).error_message is None
    contender = store.create_job(job.job_name, "{}", timeout=60)
    assert store.claim_executor_job(contender.job_id, "new", 60, 60) == JobUpdateStatus.APPLIED
    assert (
        JobLockManager(store).acquire_exclusive_lock("key", contender.job_id, claim_id="new")
        is None
    )
    assert (
        f"canceled job {job.job_id} on executor test: Original workload could not be found"
        in caplog.text
    )


def test_cancel_during_adoption_never_restores_running(db_uri, registered_jobs):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", "{}")
    assert store.claim_executor_job(job.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    _expire_job_claim(store, job.job_id)
    assert store.mark_stale_executor_jobs(None) == 1
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60)

    def cancel_during_lookup(ids):
        store.cancel_job(job.job_id)
        return [JobRecoveryResult(ids[0], "reattach")]

    with mock.patch.object(executor, "recover_jobs", side_effect=cancel_during_lookup) as recover:
        scheduler._recover_job(job, None, "old")
        scheduler.join(timeout=10)
    recover.assert_called_once_with([job.job_id])
    assert store.get_job(job.job_id).status == JobStatus.CANCELED
    assert executor.canceled == [job.job_id]
    assert executor.submitted == []
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlJob, job.job_id).claim_id is None


@pytest.mark.parametrize("outcome", [TimeoutError("backend unavailable"), []])
def test_failed_inspection_does_not_requeue(db_uri, registered_jobs, outcome):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", "{}")
    other = store.create_job(job.job_name, "{}", executor_backend="other")
    assert store.claim_executor_job(job.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    _expire_job_claim(store, job.job_id)
    assert store.mark_stale_executor_jobs(None) == 1
    assert store.claim_executor_job(other.job_id, "other", 60, 60) == JobUpdateStatus.APPLIED
    assert store.mark_job_needs_recovery(other.job_id, claim_id="other") == JobUpdateStatus.APPLIED
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({SqlJob.last_update_time: 0})
    executor = _BlockingExecutor()
    other_executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(
        store, executor, 60, {"local": executor, "other": other_executor}
    )
    with mock.patch.object(
        executor,
        "recover_jobs",
        side_effect=outcome if isinstance(outcome, Exception) else None,
        return_value=outcome,
    ) as recover:
        scheduler._recover_jobs()
    recover.assert_called_once_with([job.job_id])
    assert store.get_job(job.job_id).status == JobStatus.NEEDS_RECOVERY
    assert store.get_job(other.job_id).status == JobStatus.PENDING
    assert store.list_executor_jobs_for_recovery() == []
    _expire_job_claim(store, job.job_id)
    [(candidate, _)] = store.list_executor_jobs_for_recovery()
    assert candidate.job_id == job.job_id


def _wait_submitted(scheduler, job_id, timeout=10.0):
    # The worker marks the job submitted just after the executor's submit_job returns, on its own
    # thread. The scheduler forwards cancellation only after that, so tests wait for it here rather
    # than racing the worker.
    _wait_until(
        lambda: (h := scheduler._in_flight.get(job_id)) is not None and h.submitted, timeout
    )


def _run_to_completion(job_store, executor, lease_duration=60.0):
    """Schedule all currently-PENDING jobs and wait for their worker threads to finish.

    The scheduler runs each claimed job in a worker thread, so tests join before asserting the
    terminal state. Returns the number of jobs scheduled by the single tick.
    """
    scheduler = runner._JobScheduler(job_store, executor, lease_duration)
    scheduled = scheduler._schedule_pending()
    scheduler.join(timeout=60.0)
    return scheduled


class _BlockingExecutor:
    """Executor stub whose ``wait_for_job`` blocks until released.

    Holding a job in ``wait_for_job`` lets a test observe the scheduler's state while a job is
    in flight (e.g. concurrency limits, cancellation forwarding), which a real executor that runs
    to completion immediately would not allow.
    """

    def __init__(self):
        self._release = threading.Event()
        self._lock = threading.Lock()
        self.submitted = []
        self.canceled = []
        # run_executor_loop reads executor.config.job_lease_ttl.
        self.config = JobExecutorConfig(default_timeout=60.0)
        # job_id -> workspace resolved on the worker thread at submit time. Records what
        # get_request_workspace() returns inside each worker, to prove per-thread isolation.
        self.observed_workspace = {}

    def start_executor(self):
        pass

    def stop_executor(self):
        pass

    def submit_job(self, *, job_id, **kwargs):
        with self._lock:
            self.submitted.append(job_id)
            self.observed_workspace[job_id] = get_request_workspace()

    def wait_for_job(self, job_id):
        self._release.wait(30.0)
        return JobResult(status=JobStatus.SUCCEEDED, result="ok")

    def cancel_job(self, job_id):
        with self._lock:
            self.canceled.append(job_id)
        self._release.set()

    def recover_jobs(self, ids):
        return [JobRecoveryResult(job_id=job_id, action="requeue") for job_id in ids]

    def wait_until_submitted(self, count=1, timeout=10.0):
        # Workers submit from their own threads, so tests wait for the jobs to actually reach the
        # executor before inspecting or cancelling them, rather than racing the workers.
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                if len(self.submitted) >= count:
                    return
            if time.monotonic() > deadline:
                raise AssertionError(
                    f"only {len(self.submitted)} of {count} jobs submitted in time"
                )
            time.sleep(0.02)

    def release(self):
        self._release.set()


def test_loop_runs_pending_job_to_success(registered_jobs, job_store, executor):
    created = job_store.create_job("executor_engine_add", json.dumps({"x": 3, "y": 4}))

    executed = _run_to_completion(job_store, executor, lease_duration=60.0)

    assert executed == 1
    updated = job_store.get_job(created.job_id)
    assert updated.status == JobStatus.SUCCEEDED
    assert updated.result == "7"
    assert updated.retry_count == 0
    assert updated.executor_backend == "local"


def test_loop_records_failure(registered_jobs, job_store, executor):
    created = job_store.create_job("executor_engine_boom", "{}")

    _run_to_completion(job_store, executor, lease_duration=60.0)

    updated = job_store.get_job(created.job_id)
    assert updated.status == JobStatus.FAILED


def test_exclusive_job_skips_duplicate(registered_jobs, job_store, executor):
    # Two jobs with the same exclusive key: the scheduler runs one under a per-key lock and
    # cancels the other, so only one executes.
    params = json.dumps({"sleep_secs": 2, "key": "k"})
    j1 = job_store.create_job("executor_engine_exclusive", params, timeout=30.0)
    j2 = job_store.create_job("executor_engine_exclusive", params, timeout=30.0)

    _run_to_completion(job_store, executor, lease_duration=60.0)

    statuses = {job_store.get_job(j1.job_id).status, job_store.get_job(j2.job_id).status}
    assert statuses == {JobStatus.SUCCEEDED, JobStatus.CANCELED}


def test_exclusive_conflict_not_failed_when_cancel_errors(registered_jobs, job_store, executor):
    # If cancelling the just-claimed conflicting job cannot be recorded, it is NOT marked FAILED
    # (that would misrepresent an infra hiccup as a job failure); it is left for recovery, since
    # nothing renews its lease.
    params = json.dumps({"sleep_secs": 2, "key": "k"})
    j1 = job_store.create_job("executor_engine_exclusive", params, timeout=30.0)
    j2 = job_store.create_job("executor_engine_exclusive", params, timeout=30.0)

    finish = job_store.finish_executor_job

    def fail_cancel(job_id, claim_id, status, *args, **kwargs):
        if status == JobStatus.CANCELED:
            raise RuntimeError("boom")
        return finish(job_id, claim_id, status, *args, **kwargs)

    with mock.patch.object(job_store, "finish_executor_job", side_effect=fail_cancel) as finish_job:
        scheduler = runner._JobScheduler(job_store, executor, 60.0)
        assert scheduler._schedule_pending() == 1
        scheduler.join(timeout=10)

    assert sum(call.args[2] == JobStatus.CANCELED for call in finish_job.call_args_list) == 1
    # One runs to success; the conflicting job, whose cancel failed, is left RUNNING (no worker) for
    # recovery rather than being marked FAILED.
    statuses = {job_store.get_job(j1.job_id).status, job_store.get_job(j2.job_id).status}
    assert statuses == {JobStatus.SUCCEEDED, JobStatus.RUNNING}


def test_exclusive_job_allows_different_keys(registered_jobs, job_store, executor):
    # Different exclusive keys => different locks => both run.
    j1 = job_store.create_job(
        "executor_engine_exclusive", json.dumps({"sleep_secs": 1, "key": "k1"}), timeout=30.0
    )
    j2 = job_store.create_job(
        "executor_engine_exclusive", json.dumps({"sleep_secs": 1, "key": "k2"}), timeout=30.0
    )

    _run_to_completion(job_store, executor, lease_duration=60.0)

    assert job_store.get_job(j1.job_id).status == JobStatus.SUCCEEDED
    assert job_store.get_job(j2.job_id).status == JobStatus.SUCCEEDED


def test_exclusive_lock_released_after_completion(registered_jobs, job_store, executor):
    # The lock is released when the job finishes, so a later job with the same key runs rather
    # than being canceled as a duplicate.
    params = json.dumps({"sleep_secs": 0, "key": "k"})
    j1 = job_store.create_job("executor_engine_exclusive", params, timeout=30.0)
    _run_to_completion(job_store, executor, lease_duration=60.0)
    assert job_store.get_job(j1.job_id).status == JobStatus.SUCCEEDED

    j2 = job_store.create_job("executor_engine_exclusive", params, timeout=30.0)
    _run_to_completion(job_store, executor, lease_duration=60.0)
    assert job_store.get_job(j2.job_id).status == JobStatus.SUCCEEDED


def test_exclusive_lock_namespaced_by_workspace(registered_jobs, tmp_path, executor, monkeypatch):
    # With workspaces enabled the key is namespaced by workspace, so the same params in two
    # different workspaces are NOT duplicates and both run.
    from mlflow.entities import Workspace

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    store = WorkspaceAwareSqlAlchemyJobStore(f"sqlite:///{tmp_path / 'ws.db'}")
    params = json.dumps({"sleep_secs": 0, "key": "k"})
    with WorkspaceContext("workspace-a"):
        ja = store.create_job("executor_engine_exclusive", params, timeout=30.0)
    with WorkspaceContext("workspace-b"):
        jb = store.create_job("executor_engine_exclusive", params, timeout=30.0)

    mock_workspace_store = mock.MagicMock()
    mock_workspace_store.list_workspaces.return_value = [
        Workspace(name="workspace-a"),
        Workspace(name="workspace-b"),
    ]
    with mock.patch(
        "mlflow.server.workspace_helpers._get_workspace_store", return_value=mock_workspace_store
    ):
        _run_to_completion(store, executor, lease_duration=60.0)

    with WorkspaceContext("workspace-a"):
        assert store.get_job(ja.job_id).status == JobStatus.SUCCEEDED
    with WorkspaceContext("workspace-b"):
        assert store.get_job(jb.job_id).status == JobStatus.SUCCEEDED


def test_post_submission_failure_marks_needs_recovery_and_keeps_lock(registered_jobs, job_store):
    # A failure AFTER backend submission (e.g. lost monitoring) must not fail-and-release the lock,
    # since the backend work may still be running: the job goes NEEDS_RECOVERY and keeps its lock so
    # no same-key job starts alongside it (RFC 0002).
    from mlflow.server.jobs.executor import JobExecutorConfig
    from mlflow.server.jobs.lock_manager import JobLockManager
    from mlflow.server.jobs.utils import _compute_job_lock_key

    class _SubmitThenLoseMonitoring:
        config = JobExecutorConfig(default_timeout=60.0)

        def start_executor(self): ...

        def stop_executor(self): ...

        def submit_job(self, **kwargs): ...

        def wait_for_job(self, job_id):
            raise RuntimeError("monitoring lost")

        def cancel_job(self, job_id): ...

        def recover_jobs(self, ids):
            return []

        @property
        def remote_execution(self):
            return False

    params = {"sleep_secs": 0, "key": "k"}
    created = job_store.create_job("executor_engine_exclusive", json.dumps(params), timeout=30.0)

    _run_to_completion(job_store, _SubmitThenLoseMonitoring(), lease_duration=60.0)

    assert job_store.get_job(created.job_id).status == JobStatus.NEEDS_RECOVERY
    # The lock is retained: a different same-key job cannot acquire it.
    lock_key = _compute_job_lock_key("executor_engine_exclusive", params, True, None)
    other = job_store.create_job("executor_engine_exclusive", json.dumps(params), timeout=30.0)
    job_store.claim_job(other.job_id, lease_duration=60.0)
    assert JobLockManager(job_store).acquire_exclusive_lock(lock_key, other.job_id) is None


def test_exclusive_lock_reacquired_after_transient_retry(
    registered_jobs, job_store, executor, tmp_path, monkeypatch
):
    # A transient failure re-pends the job; its lock is released when the worker finishes, so the
    # retry on the next tick re-acquires the same key and succeeds.
    marker = tmp_path / "attempts.txt"
    created = job_store.create_job(
        "executor_engine_exclusive_flaky",
        json.dumps({"marker_path": str(marker), "key": "k"}),
        timeout=30.0,
    )
    # The store owns the retry backoff (it stamps next_attempt_at); zero it so the re-pended job is
    # immediately claimable and the test does not wait out a real delay.
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY.name, "0")
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY.name, "0")

    _run_to_completion(job_store, executor, lease_duration=60.0)
    assert job_store.get_job(created.job_id).status == JobStatus.PENDING

    _run_to_completion(job_store, executor, lease_duration=60.0)
    assert job_store.get_job(created.job_id).status == JobStatus.SUCCEEDED


def test_loop_no_pending_jobs_is_noop(registered_jobs, job_store, executor):
    assert _run_to_completion(job_store, executor, lease_duration=60.0) == 0


def test_loop_marks_timed_out_job(registered_jobs, job_store, executor):
    created = job_store.create_job(
        "executor_engine_sleep", json.dumps({"sleep_secs": 30}), timeout=1.0
    )

    _run_to_completion(job_store, executor, lease_duration=60.0)

    updated = job_store.get_job(created.job_id)
    assert updated.status == JobStatus.TIMEOUT


def test_loop_retries_transient_error_then_succeeds(
    registered_jobs, job_store, executor, tmp_path, monkeypatch
):
    marker = tmp_path / "attempts.txt"
    created = job_store.create_job(
        "executor_engine_flaky", json.dumps({"marker_path": str(marker)})
    )

    # The store owns the retry backoff (it stamps next_attempt_at); zero it so the re-pended job is
    # immediately claimable and the test does not wait out a real delay.
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY.name, "0")
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY.name, "0")

    # First poll: transient error -> retry_or_fail_job resets the job to PENDING.
    _run_to_completion(job_store, executor, lease_duration=60.0)
    after_first = job_store.get_job(created.job_id)
    assert after_first.status == JobStatus.PENDING
    assert after_first.retry_count == 1

    # Second poll: the retried job is re-claimed and succeeds.
    _run_to_completion(job_store, executor, lease_duration=60.0)
    after_second = job_store.get_job(created.job_id)
    assert after_second.status == JobStatus.SUCCEEDED
    assert after_second.result == "2"


def test_loop_runs_job_in_non_default_workspace(registered_jobs, tmp_path, executor, monkeypatch):
    from mlflow.entities import Workspace

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    store = WorkspaceAwareSqlAlchemyJobStore(f"sqlite:///{tmp_path / 'ws.db'}")

    with WorkspaceContext("workspace-b"):
        created = store.create_job("executor_engine_add", json.dumps({"x": 5, "y": 6}))

    # The loop enumerates workspaces via _workspace_contexts_for_recovery(), which reads the
    # workspace store. Without the per-workspace context the loop would not see this job.
    mock_workspace_store = mock.MagicMock()
    mock_workspace_store.list_workspaces.return_value = [Workspace(name="workspace-b")]
    with mock.patch(
        "mlflow.server.workspace_helpers._get_workspace_store",
        return_value=mock_workspace_store,
    ):
        executed = _run_to_completion(store, executor, lease_duration=60.0)

    assert executed == 1
    with WorkspaceContext("workspace-b"):
        updated = store.get_job(created.job_id)
    assert updated.status == JobStatus.SUCCEEDED
    assert updated.result == "11"


def test_scheduler_limits_concurrency_to_max_workers(registered_jobs, job_store):
    # executor_engine_add is declared with max_workers=1, so only one may run at a time; a second
    # PENDING job of the same type must stay queued until the first frees its slot.
    j1 = job_store.create_job("executor_engine_add", json.dumps({"x": 1, "y": 2}))
    j2 = job_store.create_job("executor_engine_add", json.dumps({"x": 3, "y": 4}))
    ex = _BlockingExecutor()
    scheduler = runner._JobScheduler(job_store, ex, lease_duration=60.0)

    # First tick fills the single slot with one job; the other cannot be claimed.
    assert scheduler.tick() == 1
    statuses = {job_store.get_job(j1.job_id).status, job_store.get_job(j2.job_id).status}
    assert statuses == {JobStatus.RUNNING, JobStatus.PENDING}
    # The slot is still held, so a further tick schedules nothing new.
    assert scheduler.tick() == 0

    # Let the in-flight job finish; its worker releases the slot.
    ex.release()
    scheduler.join(timeout=30.0)

    # With the slot free, the queued job is now schedulable.
    assert scheduler.tick() == 1
    scheduler.join(timeout=30.0)
    assert job_store.get_job(j1.job_id).status == JobStatus.SUCCEEDED
    assert job_store.get_job(j2.job_id).status == JobStatus.SUCCEEDED


def test_scheduler_forwards_cancellation_to_executor(registered_jobs, job_store):
    # A job cancelled while running must be stopped in the executor, not just marked CANCELED in
    # the store, so it cannot keep performing side effects after the caller cancelled it.
    created = job_store.create_job("executor_engine_add", json.dumps({"x": 1, "y": 2}))
    ex = _BlockingExecutor()
    scheduler = runner._JobScheduler(job_store, ex, lease_duration=60.0)

    assert scheduler.tick() == 1  # claims the job and starts its (blocked) worker
    _wait_submitted(scheduler, created.job_id)
    assert ex.submitted == [created.job_id]

    # The caller cancels the running job; the store row transitions to CANCELED.
    job_store.cancel_job(created.job_id)

    # The next tick's cancel sweep forwards the cancellation to the executor.
    scheduler.tick()
    scheduler.join(timeout=30.0)

    assert ex.canceled == [created.job_id]
    assert job_store.get_job(created.job_id).status == JobStatus.CANCELED
    # The worker finished and removed its bookkeeping, so nothing is left in flight.
    assert scheduler._in_flight == {}


def test_scheduler_isolates_concurrent_workspaces(registered_jobs, tmp_path, monkeypatch):
    from mlflow.entities import Workspace

    # Two jobs of a max_workers=2 type run concurrently, one per workspace. Each worker must
    # resolve its own workspace via the thread-local ContextVar; if they instead shared the
    # process-global env, the two in-flight workers would race and observe the wrong tenant.
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    store = WorkspaceAwareSqlAlchemyJobStore(f"sqlite:///{tmp_path / 'ws.db'}")
    with WorkspaceContext("workspace-a"):
        job_a = store.create_job("executor_engine_parallel", json.dumps({"x": 1}))
    with WorkspaceContext("workspace-b"):
        job_b = store.create_job("executor_engine_parallel", json.dumps({"x": 2}))

    ex = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, ex, lease_duration=60.0)
    mock_workspace_store = mock.MagicMock()
    mock_workspace_store.list_workspaces.return_value = [
        Workspace(name="workspace-a"),
        Workspace(name="workspace-b"),
    ]
    with mock.patch(
        "mlflow.server.workspace_helpers._get_workspace_store",
        return_value=mock_workspace_store,
    ):
        # Both jobs are scheduled in one tick (two slots) and their workers block in wait_for_job.
        assert scheduler.tick() == 2
        ex.wait_until_submitted(count=2)
        ex.release()
        scheduler.join(timeout=30.0)

    # Each worker resolved its own workspace, not the other's.
    assert ex.observed_workspace == {job_a.job_id: "workspace-a", job_b.job_id: "workspace-b"}
    with WorkspaceContext("workspace-a"):
        assert store.get_job(job_a.job_id).status == JobStatus.SUCCEEDED
    with WorkspaceContext("workspace-b"):
        assert store.get_job(job_b.job_id).status == JobStatus.SUCCEEDED


def test_scheduler_fails_job_with_unresolvable_function(registered_jobs, job_store):
    # A persisted job whose function can't be resolved (e.g. renamed or removed across an upgrade)
    # must reach a terminal FAILED state, not stay PENDING and re-log on every tick.
    created = job_store.create_job("executor_engine_unknown", "{}")
    ex = _BlockingExecutor()
    scheduler = runner._JobScheduler(job_store, ex, lease_duration=60.0)

    assert scheduler.tick() == 0
    assert ex.submitted == []
    assert job_store.get_job(created.job_id).status == JobStatus.FAILED


def test_scheduler_fails_job_with_invalid_default_timeout(registered_jobs, job_store):
    created = job_store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    ex = _BlockingExecutor()
    ex.config = JobExecutorConfig(default_timeout=float("inf"))
    scheduler = runner._JobScheduler(job_store, ex, lease_duration=60.0)

    assert scheduler.tick() == 0
    assert ex.submitted == []
    assert job_store.get_job(created.job_id).status == JobStatus.FAILED


@pytest.mark.parametrize("timeout", [0, -1])
def test_scheduler_finalizes_nonpositive_timeout_without_submitting(
    db_uri, registered_jobs, timeout
):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("executor_engine_add", '{"x": 1, "y": 2}', timeout=timeout)
    executor = _BlockingExecutor()
    scheduler = runner._JobScheduler(store, executor, 60)

    assert scheduler.tick() == 0
    assert store.get_job(job.job_id).status == JobStatus.TIMEOUT
    assert executor.submitted == []
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlJob, job.job_id).claim_id is None


def test_scheduler_skips_pending_job_already_in_flight(registered_jobs, job_store):
    # A job a prior worker re-pended (e.g. during a transient-retry backoff) is still in
    # _in_flight. Even with a free slot (max_workers=2), the scheduler must not re-claim it, or
    # the backoff would be bypassed by a concurrent re-run.
    created = job_store.create_job("executor_engine_parallel", json.dumps({"x": 1}))
    ex = _BlockingExecutor()
    scheduler = runner._JobScheduler(job_store, ex, lease_duration=60.0)
    with scheduler._in_flight_lock:
        scheduler._in_flight[created.job_id] = runner._InFlightJob(
            workspace=None, thread=threading.current_thread(), executor=ex, claim_id="old"
        )

    assert scheduler._schedule_pending() == 0
    assert ex.submitted == []
    assert job_store.get_job(created.job_id).status == JobStatus.PENDING


def test_scheduler_retries_cancel_forward_when_executor_raises(registered_jobs, job_store):
    # If forwarding a cancellation to the executor raises, the job must not be marked as
    # forwarded, so a later tick retries the cancel instead of letting the canceled job run on.
    created = job_store.create_job("executor_engine_add", json.dumps({"x": 1, "y": 2}))
    ex = _BlockingExecutor()
    cancel_calls = []
    forward_ok = ex.cancel_job

    def flaky_cancel(job_id):
        cancel_calls.append(job_id)
        if len(cancel_calls) == 1:
            raise RuntimeError("backend blip")
        forward_ok(job_id)

    ex.cancel_job = flaky_cancel
    scheduler = runner._JobScheduler(job_store, ex, lease_duration=60.0)

    assert scheduler.tick() == 1
    _wait_submitted(scheduler, created.job_id)
    job_store.cancel_job(created.job_id)

    scheduler.tick()  # first forward attempt raises and is not marked forwarded
    assert cancel_calls == [created.job_id]
    scheduler.tick()  # retried on the next tick
    scheduler.join(timeout=30.0)

    # The forward was attempted again after the first failure (the retry is the point here; the
    # row was already CANCELED by the cancel_job call above, so its status alone proves nothing).
    assert cancel_calls == [created.job_id, created.job_id]


def test_backend_cancellation_finalizes_running_job(registered_jobs, job_store):
    created = job_store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    assert job_store.claim_executor_job(created.job_id, "claim", 60, 60) == JobUpdateStatus.APPLIED
    runner._finish_monitored_job(job_store, created.job_id, "claim", JobResult(JobStatus.CANCELED))
    assert job_store.get_job(created.job_id).status == JobStatus.CANCELED


def test_scheduler_skips_submission_for_job_canceled_before_submit(registered_jobs, job_store):
    created = job_store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    assert job_store.claim_executor_job(created.job_id, "claim", 60, 60) == JobUpdateStatus.APPLIED
    job_store.cancel_job(created.job_id)
    ex = _BlockingExecutor()
    scheduler = runner._JobScheduler(job_store, ex, 60)
    assert scheduler._try_reserve_worker(created.job_name)
    assert scheduler._start_worker(created, None, ex, claim_id="claim")
    scheduler.join(timeout=10)
    assert ex.submitted == []
    assert job_store.get_job(created.job_id).status == JobStatus.CANCELED
    with job_store.ManagedSessionMaker() as session:
        assert session.get(SqlJob, created.job_id).claim_id is None


def test_build_execution_context_uses_backend_store_uri(monkeypatch, registered_jobs):
    from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR

    # The job runs privileged work against the store, so it gets the backend store URI directly
    # rather than the server's HTTP tracking URI (which has no general auth story when protected).
    # An HTTP MLFLOW_TRACKING_URI in the runner env must be ignored for the job's tracking URI.
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, "sqlite:///backend.db")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    job = _make_job(status=JobStatus.PENDING)

    context = runner._build_execution_context(job)

    assert context.tracking_uri == "sqlite:///backend.db"


def test_job_backend_falls_back_to_default_backend(monkeypatch):
    # A job without an assigned backend (Huey-submitted, or created before backends were recorded)
    # runs on the default backend; an assigned backend is used as is.
    monkeypatch.setenv("MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", "local")
    assert runner._job_backend(SimpleNamespace(executor_backend=None)) == "local"
    assert runner._job_backend(SimpleNamespace(executor_backend="sandbox")) == "sandbox"


def test_scheduler_fails_job_with_mismatched_backend_on_claim(registered_jobs, job_store, executor):
    # A PENDING job persisted with an executor_backend the runner does not serve is failed closed
    # at claim rather than run on the wrong backend. executor_backend is unset by create_job today,
    # so the mismatch is injected directly to exercise the guard.
    from mlflow.store.tracking.dbmodels.models import SqlJob

    created = job_store.create_job("executor_engine_add", json.dumps({"x": 1, "y": 2}))
    with job_store.ManagedSessionMaker() as session:
        session.query(SqlJob).filter(SqlJob.id == created.job_id).update({
            SqlJob.executor_backend: "some-other-backend"
        })

    scheduler = runner._JobScheduler(job_store, executor, lease_duration=60.0)
    scheduler.tick()
    scheduler.join(timeout=30.0)

    assert job_store.get_job(created.job_id).status == JobStatus.FAILED


def test_select_executors_includes_separate_custom_scorer_backend(monkeypatch):
    sandbox = _BlockingExecutor()
    get_executor_registry().register("sandbox", sandbox)
    monkeypatch.setenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", "sandbox")

    executors = runner._select_executors()

    assert sorted(executors) == ["local", "sandbox"]
    assert isinstance(executors["local"], LocalJobExecutor)
    assert executors["sandbox"] is sandbox


def test_scheduler_runs_each_job_on_its_assigned_backend(registered_jobs, job_store):
    # executor_engine_parallel allows 2 concurrent jobs, so both can be held in flight at once.
    default_ex = _BlockingExecutor()
    sandbox_ex = _BlockingExecutor()
    params = json.dumps({"x": 1})
    unassigned = job_store.create_job("executor_engine_parallel", params)
    on_sandbox = job_store.create_job(
        "executor_engine_parallel", params, executor_backend="sandbox"
    )

    scheduler = runner._JobScheduler(
        job_store,
        default_ex,
        lease_duration=60.0,
        executors={"local": default_ex, "sandbox": sandbox_ex},
    )
    scheduler.tick()
    default_ex.wait_until_submitted(1)
    sandbox_ex.wait_until_submitted(1)
    default_ex.release()
    sandbox_ex.release()
    scheduler.join(timeout=30.0)

    assert default_ex.submitted == [unassigned.job_id]
    assert sandbox_ex.submitted == [on_sandbox.job_id]
    for created in (unassigned, on_sandbox):
        assert job_store.get_job(created.job_id).status == JobStatus.SUCCEEDED


def test_scheduler_forwards_cancel_to_the_jobs_backend(registered_jobs, job_store):
    default_ex = _BlockingExecutor()
    sandbox_ex = _BlockingExecutor()
    created = job_store.create_job(
        "executor_engine_add", json.dumps({"x": 1, "y": 2}), executor_backend="sandbox"
    )
    scheduler = runner._JobScheduler(
        job_store,
        default_ex,
        lease_duration=60.0,
        executors={"local": default_ex, "sandbox": sandbox_ex},
    )
    try:
        scheduler.tick()
        sandbox_ex.wait_until_submitted(1)
        job_store.cancel_job(created.job_id)
        scheduler.tick()
    finally:
        default_ex.release()
        sandbox_ex.release()
        scheduler.join(timeout=30.0)

    assert sandbox_ex.canceled == [created.job_id]
    assert default_ex.canceled == []


def test_finish_unsubmitted_job_retries_once_on_transient_store_error(registered_jobs):
    # The managed session surfaces a transient DB error as MlflowException(TEMPORARILY_UNAVAILABLE)
    # — the type the real store actually raises — and it must be retried so a RUNNING row is not
    # stranded.
    store = mock.MagicMock()
    store.finish_executor_job.side_effect = [
        MlflowException("db unavailable", error_code=TEMPORARILY_UNAVAILABLE),
        None,
    ]
    scheduler = runner._JobScheduler(store, _BlockingExecutor(), lease_duration=60.0)

    scheduler._finish_unsubmitted_job("job-1", None, "boom", claim_id="claim")

    assert store.finish_executor_job.call_count == 2
    store.finish_executor_job.assert_called_with(
        "job-1", "claim", JobStatus.FAILED, "boom", stopped=True
    )


def test_finish_unsubmitted_job_logs_and_stops_on_unexpected_error(registered_jobs):
    # A non-MlflowException from the store is unexpected and not retryable: log once and stop
    # (don't retry, don't propagate out of the fail path).
    store = mock.MagicMock()
    store.finish_executor_job.side_effect = RuntimeError("unexpected")
    scheduler = runner._JobScheduler(store, _BlockingExecutor(), lease_duration=60.0)

    scheduler._finish_unsubmitted_job("job-1", None, "boom", claim_id="claim")

    store.finish_executor_job.assert_called_once_with(
        "job-1", "claim", JobStatus.FAILED, "boom", stopped=True
    )


def test_schedule_pending_releases_slot_if_start_worker_raises(registered_jobs, job_store):
    # If _start_worker raises unexpectedly after the slot is acquired and the job claimed, the
    # scheduler must release the slot so the job type is not permanently at capacity.
    job_store.create_job("executor_engine_add", json.dumps({"x": 1, "y": 2}))
    ex = _BlockingExecutor()
    scheduler = runner._JobScheduler(job_store, ex, lease_duration=60.0)

    with mock.patch.object(scheduler, "_start_worker", side_effect=RuntimeError("boom")):
        assert scheduler._schedule_pending() == 0

    # The slot (max_workers=1 for executor_engine_add) was released, so it can be acquired again.
    assert scheduler._try_reserve_worker("executor_engine_add")


def test_finish_unsubmitted_job_does_not_retry_invalid_transition(registered_jobs):
    # A rejected claim transition must not be retried.
    store = mock.MagicMock()
    store.finish_executor_job.return_value = JobUpdateStatus.WRONG_STATE
    scheduler = runner._JobScheduler(store, _BlockingExecutor(), lease_duration=60.0)

    scheduler._finish_unsubmitted_job("job-1", None, "boom", claim_id="claim")

    store.finish_executor_job.assert_called_once_with(
        "job-1", "claim", JobStatus.FAILED, "boom", stopped=True
    )


@pytest.mark.parametrize("legacy_status", [JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY])
def test_runner_restart_preserves_healthy_and_legacy_jobs(
    db_uri, registered_jobs, monkeypatch, legacy_status
):
    store = SqlAlchemyJobStore(db_uri)
    healthy = store.create_job("executor_engine_add", "{}")
    legacy = store.create_job("executor_engine_add", "{}", executor_backend="local")
    assert store.claim_executor_job(healthy.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    assert store.claim_job(legacy.job_id) == JobUpdateStatus.APPLIED
    if legacy_status == JobStatus.NEEDS_RECOVERY:
        assert store.mark_job_needs_recovery(legacy.job_id) == JobUpdateStatus.APPLIED
    executor = _BlockingExecutor()
    stop = threading.Event()
    tick = runner._JobScheduler.tick
    recovery_thread = None

    def run_one_tick(scheduler):
        nonlocal recovery_thread
        try:
            tick(scheduler)
            recovery_thread = scheduler._recovery_thread
            if recovery_thread is not None:
                recovery_thread.join(timeout=10)
        finally:
            stop.set()

    monkeypatch.setattr("mlflow.server.handlers._get_job_store", lambda: SqlAlchemyJobStore(db_uri))
    with (
        mock.patch.object(runner._JobScheduler, "tick", autospec=True, side_effect=run_one_tick),
        mock.patch.object(executor, "recover_jobs", wraps=executor.recover_jobs) as recover,
    ):
        runner.run_executor_loop(executor, stop_event=stop, poll_interval=0.01)
    assert recovery_thread is not None
    assert not recovery_thread.is_alive()
    recover.assert_not_called()
    assert store.get_job(healthy.job_id).status == JobStatus.RUNNING
    assert store.get_job(legacy.job_id).status == legacy_status
    assert executor.submitted == []

    with mock.patch("mlflow.server.jobs._get_job_store", return_value=store) as get_job_store:
        assert cancel_job_api(legacy.job_id).status == JobStatus.CANCELED
        get_job_store.assert_called_once_with()
    assert store.get_job(legacy.job_id).status == JobStatus.CANCELED
    assert store.list_executor_jobs_for_recovery() == []


def test_scheduler_marks_in_flight_jobs_for_recovery_on_shutdown(registered_jobs, job_store):
    # Flag daemon workers left at shutdown so recovery can inspect the original backend.
    created = job_store.create_job("executor_engine_add", json.dumps({"x": 1, "y": 2}))
    ex = _BlockingExecutor()
    scheduler = runner._JobScheduler(job_store, ex, lease_duration=60.0)
    assert scheduler.tick() == 1
    _wait_submitted(scheduler, created.job_id)

    scheduler.mark_orphans_for_recovery()

    assert job_store.get_job(created.job_id).status == JobStatus.NEEDS_RECOVERY
    ex.release()
    scheduler.join(timeout=30.0)


def _planner_error(**kwargs):
    raise ValueError("Missing traces")


@pytest.mark.parametrize("backend", ["local", "docker"])
@pytest.mark.parametrize("takeover", [True, False])
def test_stale_worker_does_not_launch(
    registered_jobs, db_uri, executor, tmp_path, monkeypatch, backend, takeover
):
    store = SqlAlchemyJobStore(db_uri)
    marker = tmp_path / "attempts"
    created = store.create_job(
        "executor_engine_flaky", json.dumps({"marker_path": str(marker)}), executor_backend=backend
    )
    client = FakeClient()
    if backend == "docker":
        executor = de.DockerJobExecutor(JobExecutorConfig())
        executor._client = client
        monkeypatch.setitem(
            de._JOB_PLANNERS,
            created.job_name,
            "tests.server.jobs.test_docker_executor._fake_planner",
        )
    scheduler = runner._JobScheduler(store, executor, 60, {backend: executor})
    ready = threading.Event()
    release = threading.Event()
    submit = executor.submit_job

    def delayed_submit(**kwargs):
        ready.set()
        assert release.wait(10)
        return submit(**kwargs)

    with mock.patch.object(executor, "submit_job", side_effect=delayed_submit) as mocked:
        try:
            assert scheduler._schedule_pending() == 1
            assert ready.wait(10)
            if takeover:
                handle = scheduler._in_flight[created.job_id]
                assert store.mark_job_needs_recovery(created.job_id, claim_id=handle.claim_id) == (
                    JobUpdateStatus.APPLIED
                )
                scheduler._recover_job(created, None, handle.claim_id)
            else:
                _expire_job_claim(store, created.job_id, hard_timeout=True)
        finally:
            release.set()
            scheduler.join(timeout=10)
        mocked.assert_called_once()
    expected = JobStatus.FAILED if takeover else JobStatus.TIMEOUT
    assert store.get_job(created.job_id).status == expected
    assert not marker.exists()
    assert client.started == []


@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        ("planner", "Missing traces"),
        ("unsupported", "does not support job type"),
        ("labels", "MLFLOW_JOB_EXTRA_LABELS must be a JSON object"),
        ("ambiguous", None),
        ("canceled", None),
    ],
)
def test_docker_submission_failure_preserves_stop_guarantees(
    registered_jobs, db_uri, monkeypatch, failure, expected_error
):
    store = SqlAlchemyJobStore(db_uri)
    created = store.create_job("executor_engine_add", '{"x":1,"y":2}', executor_backend="docker")
    executor = de.DockerJobExecutor(JobExecutorConfig())
    client = FakeClient()
    client.start_error = RuntimeError("Lost daemon reply")
    executor._client = client
    if failure != "unsupported":
        planner = (
            f"{__name__}._planner_error"
            if failure == "planner"
            else "tests.server.jobs.test_docker_executor._fake_planner"
        )
        monkeypatch.setitem(de._JOB_PLANNERS, created.job_name, planner)
    if failure == "labels":
        monkeypatch.setenv("MLFLOW_JOB_EXTRA_LABELS", "[]")
    scheduler = runner._JobScheduler(store, executor, 60, {"docker": executor})
    with (
        mock.patch.object(scheduler, "_exclusive_lock_key", return_value="key") as key,
        mock.patch.object(client.containers, "run", wraps=client.containers.run) as run,
    ):
        assert scheduler._schedule_pending() == 1
        scheduler.join(timeout=10)
        key.assert_called_once()
    finished = store.get_job(created.job_id)
    if expected_error is not None:
        run.assert_not_called()
        assert finished.status == JobStatus.FAILED
        assert expected_error in finished.result
        assert created.job_id not in executor._jobs
    else:
        run.assert_called_once()
        assert finished.status == JobStatus.NEEDS_RECOVERY
        record = executor._jobs[created.job_id]
        workdir = Path(record.workdir.name)
        assert workdir.is_dir()
        if failure == "canceled":
            assert store.cancel_job(created.job_id).status == JobStatus.CANCELED
        [(job, claim)] = store.list_executor_jobs_for_recovery()
        scheduler._recover_job(job, None, claim)
        finished = store.get_job(created.job_id)
        assert not record.recovery_stopped
        if failure == "canceled":
            assert finished.status == JobStatus.CANCELED
            assert workdir.is_dir()
        else:
            assert finished.status == JobStatus.FAILED
            assert finished.result == "Could not identify the original Docker container."
            assert not workdir.exists()
            assert created.job_id not in executor._jobs
        assert store.delete_jobs(job_ids=[created.job_id]) == []
    contender = store.create_job(created.job_name, "{}")
    assert store.claim_executor_job(contender.job_id, "next", 60, 60) == JobUpdateStatus.APPLIED
    lock = JobLockManager(store).acquire_exclusive_lock("key", contender.job_id, claim_id="next")
    assert (lock is not None) == (expected_error is not None)


@pytest.mark.parametrize("backend", ["local", "docker"])
def test_executor_allocation_failure_finishes_without_recovery(
    registered_jobs, db_uri, monkeypatch, backend
):
    store = SqlAlchemyJobStore(db_uri)
    created = store.create_job("executor_engine_add", "{}", executor_backend=backend)
    cls = runner.LocalJobExecutor if backend == "local" else de.DockerJobExecutor
    executor = cls(JobExecutorConfig())
    if backend == "docker":
        monkeypatch.setitem(de._JOB_PLANNERS, created.job_name, "unused")
    scheduler = runner._JobScheduler(store, executor, 60, {backend: executor})
    with (
        mock.patch.object(scheduler, "_exclusive_lock_key", return_value="key") as key,
        mock.patch(
            "tempfile.TemporaryDirectory", side_effect=OSError(errno.ENOSPC, "No space left")
        ) as allocate,
    ):
        assert scheduler._schedule_pending() == 1
        scheduler.join(timeout=10)
        key.assert_called_once()
        allocate.assert_called_once()
    finished = store.get_job(created.job_id)
    assert finished.status == JobStatus.FAILED
    assert "No space left" in finished.result
    contender = store.create_job(created.job_name, "{}")
    assert store.claim_executor_job(contender.job_id, "next", 60, 60) == JobUpdateStatus.APPLIED
    assert JobLockManager(store).acquire_exclusive_lock("key", contender.job_id, claim_id="next")


def test_stalled_docker_launch_does_not_block_store_or_allow_requeue(
    registered_jobs, db_uri, monkeypatch
):
    store = SqlAlchemyJobStore(db_uri)
    other_store = SqlAlchemyJobStore(db_uri)
    created = store.create_job("executor_engine_add", '{"x":1,"y":2}', executor_backend="docker")
    monkeypatch.setitem(
        de._JOB_PLANNERS, created.job_name, "tests.server.jobs.test_docker_executor._fake_planner"
    )
    executor = de.DockerJobExecutor(JobExecutorConfig())
    other_executor = de.DockerJobExecutor(executor.config)
    client = executor._client = other_executor._client = FakeClient()
    entered = threading.Event()
    release = threading.Event()

    def start():
        entered.set()
        assert release.wait(10)

    client.on_run = start
    scheduler = runner._JobScheduler(store, executor, 60, {"docker": executor})
    successor = runner._JobScheduler(other_store, other_executor, 60, {"docker": other_executor})
    with (
        mock.patch.object(scheduler, "_exclusive_lock_key", return_value="key") as key,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="stalled-docker-store") as pool,
    ):
        try:
            assert scheduler._schedule_pending() == 1
            assert entered.wait(10)
            key.assert_called_once()
            contender = pool.submit(other_store.create_job, "unrelated", "{}", None).result(
                timeout=3
            )
            original_claim = scheduler._in_flight[created.job_id].claim_id

            def sweep():
                lease = JobLockManager(other_store).acquire_scheduler_lease("probe", ttl_seconds=60)
                _expire_job_claim(other_store, created.job_id, hard_timeout=True)
                owner = SchedulerLeaseOwner(lease.lease_key, lease.owner_token)
                return other_store.mark_stale_executor_jobs(owner)

            assert pool.submit(sweep).result(timeout=3) == 1
            successor._recover_job(created, None, original_claim)
            assert store.get_job(created.job_id).status == JobStatus.FAILED
        finally:
            release.set()
            scheduler.join(timeout=10)
    assert client.started[0].removed
    assert store.get_job(created.job_id).status == JobStatus.FAILED
    assert store.claim_executor_job(contender.job_id, "next", 60, 60) == JobUpdateStatus.APPLIED
    assert (
        JobLockManager(store).acquire_exclusive_lock("key", contender.job_id, claim_id="next")
        is None
    )


def test_shutdown_records_verified_local_stop(registered_jobs, db_uri, executor):
    store = SqlAlchemyJobStore(db_uri)
    created = store.create_job("executor_engine_sleep", '{"sleep_secs":60}')
    scheduler = runner._JobScheduler(store, executor, 60)
    with mock.patch.object(scheduler, "_exclusive_lock_key", return_value="key") as key:
        assert scheduler._schedule_pending() == 1
        _wait_submitted(scheduler, created.job_id)
        key.assert_called_once()
    process = executor._processes[created.job_id].active_process

    scheduler.mark_orphans_for_recovery()
    scheduler.join(timeout=10)

    assert process.poll() is not None
    assert store.get_job(created.job_id).status == JobStatus.PENDING
    with store.ManagedSessionMaker() as session:
        row = session.get(SqlJob, created.job_id)
        assert row.claim_id is None
        assert row.execution_attempt_id is None
        assert row.retry_count == 0
    contender = store.create_job(created.job_name, "{}")
    assert store.claim_executor_job(contender.job_id, "next", 60, 60) == JobUpdateStatus.APPLIED
    assert JobLockManager(store).acquire_exclusive_lock("key", contender.job_id, claim_id="next")


@pytest.mark.parametrize("start_finishes", [True, False])
def test_shutdown_waits_for_docker_start_evidence(
    registered_jobs, db_uri, monkeypatch, start_finishes
):
    store = SqlAlchemyJobStore(db_uri)
    created = store.create_job("executor_engine_add", '{"x":1,"y":2}', executor_backend="docker")
    monkeypatch.setitem(
        de._JOB_PLANNERS, created.job_name, "tests.server.jobs.test_docker_executor._fake_planner"
    )
    executor = de.DockerJobExecutor(JobExecutorConfig())
    entered = threading.Event()
    release = threading.Event()
    client = executor._client = FakeClient()

    def start():
        entered.set()
        assert release.wait(10)

    client.on_run = start
    scheduler = runner._JobScheduler(store, executor, 60, {"docker": executor})
    if not start_finishes:
        monkeypatch.setattr(runner, "_SHUTDOWN_JOIN_TIMEOUT", 0)
    with (
        mock.patch.object(scheduler, "_exclusive_lock_key", return_value="key") as key,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="docker-shutdown") as pool,
    ):
        try:
            assert scheduler._schedule_pending() == 1
            assert entered.wait(10)
            record = executor._jobs[created.job_id]
            shutdown = pool.submit(scheduler.mark_orphans_for_recovery)
            if start_finishes:
                _wait_until(lambda: record.recovering)
                assert not shutdown.done()
                release.set()
            shutdown.result(timeout=10)
            key.assert_called_once()
            if start_finishes:
                assert client.started[0].removed
            expected = JobStatus.PENDING if start_finishes else JobStatus.NEEDS_RECOVERY
            assert store.get_job(created.job_id).status == expected
            contender = store.create_job(created.job_name, "{}")
            claimed = store.claim_executor_job(contender.job_id, "next", 60, 60)
            assert claimed == JobUpdateStatus.APPLIED
            locks = JobLockManager(store)
            acquired = locks.acquire_exclusive_lock("key", contender.job_id, claim_id="next")
            assert (acquired is not None) == start_finishes
        finally:
            release.set()
            scheduler.join(timeout=10)
            executor.stop_executor()


@pytest.mark.parametrize("daemon_available", [True, False])
def test_shutdown_records_only_verified_docker_stop(
    registered_jobs, db_uri, monkeypatch, daemon_available
):
    store = SqlAlchemyJobStore(db_uri)
    created = store.create_job("executor_engine_add", '{"x":1,"y":2}', executor_backend="docker")
    monkeypatch.setitem(
        de._JOB_PLANNERS, created.job_name, "tests.server.jobs.test_docker_executor._fake_planner"
    )
    executor = de.DockerJobExecutor(JobExecutorConfig())
    ready = threading.Event()
    release = threading.Event()

    def wait(container):
        ready.set()
        assert release.wait(10)
        return {"StatusCode": 137}

    client = FakeClient(on_wait=wait)
    executor._client = client
    scheduler = runner._JobScheduler(store, executor, 60, {"docker": executor})
    try:
        with mock.patch.object(scheduler, "_exclusive_lock_key", return_value="key") as key:
            assert scheduler._schedule_pending() == 1
            assert ready.wait(10)
            key.assert_called_once()
        if not daemon_available:
            client.get_error = RuntimeError("Daemon unavailable")
        scheduler.mark_orphans_for_recovery()
        assert client.started[0].removed == daemon_available
        expected = JobStatus.PENDING if daemon_available else JobStatus.NEEDS_RECOVERY
        assert store.get_job(created.job_id).status == expected
        with store.ManagedSessionMaker() as session:
            row = session.get(SqlJob, created.job_id)
            assert (row.execution_attempt_id is None) == daemon_available
            assert row.retry_count == 0
        contender = store.create_job(created.job_name, "{}")
        assert store.claim_executor_job(contender.job_id, "next", 60, 60) == JobUpdateStatus.APPLIED
        lock = JobLockManager(store).acquire_exclusive_lock(
            "key", contender.job_id, claim_id="next"
        )
        assert (lock is not None) == daemon_available
    finally:
        release.set()
        scheduler.join(timeout=10)
        client.get_error = None
        executor.stop_executor()


@pytest.mark.parametrize(
    ("job_name", "params", "expected_status"),
    [
        ("executor_engine_add", {"x": 3, "y": 4}, JobStatus.SUCCEEDED),
        ("executor_engine_boom", {}, JobStatus.FAILED),
    ],
)
def test_engines_produce_equivalent_terminal_state(
    registered_jobs,
    tmp_path,
    executor,
    monkeypatch,
    job_name,
    params,
    expected_status,
):
    # Executor engine: drive the loop directly.
    exec_store = SqlAlchemyJobStore(f"sqlite:///{tmp_path / 'exec.db'}")
    exec_job = exec_store.create_job(job_name, json.dumps(params))
    _run_to_completion(exec_store, executor, lease_duration=60.0)
    exec_result = exec_store.get_job(exec_job.job_id)

    # Huey engine: drive _exec_job directly, pointing _get_job_store at the huey store.
    huey_store = SqlAlchemyJobStore(f"sqlite:///{tmp_path / 'huey.db'}")
    monkeypatch.setattr("mlflow.server.handlers._get_job_store", lambda *args, **kwargs: huey_store)
    huey_job = huey_store.create_job(job_name, json.dumps(params))
    _exec_job(huey_job.job_id, None, job_name, params, None)
    huey_result = huey_store.get_job(huey_job.job_id)

    # Both engines must reach the same terminal state from the same input.
    assert exec_result.status == huey_result.status == expected_status
    assert exec_result.result == huey_result.result
    assert exec_result.retry_count == huey_result.retry_count == 0
    if expected_status == JobStatus.SUCCEEDED:
        assert exec_result.result == "7"


def _make_job(status=JobStatus.RUNNING, retry_count=0) -> Job:
    return Job(
        job_id="job-1",
        creation_time=0,
        job_name="executor_engine_add",
        params="{}",
        timeout=None,
        status=status,
        result=None,
        retry_count=retry_count,
        last_update_time=0,
    )


def test_scheduler_defers_transient_retry_until_backoff_elapses(
    registered_jobs, job_store, monkeypatch
):
    # A transiently re-pended job carries its retry deadline in the store (next_attempt_at). A
    # fresh scheduler with no in-flight state still refuses to claim it until that deadline passes,
    # so any replica -- not just the one that re-pended the job -- honors the same backoff window.
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY.name, "3600")
    monkeypatch.setenv(MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY.name, "3600")

    created = job_store.create_job("executor_engine_add", json.dumps({"x": 1, "y": 2}))
    assert job_store.claim_executor_job(created.job_id, "claim", 60, 60) == JobUpdateStatus.APPLIED
    runner._finish_monitored_job(
        job_store,
        created.job_id,
        "claim",
        JobResult(JobStatus.FAILED, error_message="temp", is_transient_error=True),
    )
    repended = job_store.get_job(created.job_id)
    assert repended.status == JobStatus.PENDING
    assert repended.retry_count == 1

    ex = _BlockingExecutor()
    scheduler = runner._JobScheduler(job_store, ex, lease_duration=60.0)

    # The deadline is ~1 hour out, so the fresh scheduler claims nothing on this tick.
    assert scheduler._schedule_pending() == 0
    assert ex.submitted == []
    assert job_store.get_job(created.job_id).status == JobStatus.PENDING


@pytest.mark.parametrize(
    ("result", "payload", "transient"),
    [
        (JobResult(JobStatus.SUCCEEDED, result="7"), "7", False),
        (JobResult(JobStatus.TIMEOUT), None, False),
        (JobResult(JobStatus.FAILED, error_message="boom"), "boom", False),
        (JobResult(JobStatus.FAILED, error_message="temp", is_transient_error=True), "temp", True),
    ],
)
def test_managed_result_mapping(result, payload, transient):
    store = mock.MagicMock()
    runner._finish_monitored_job(store, "job-1", "claim", result)
    store.finish_executor_job.assert_called_once_with(
        "job-1", "claim", result.status, payload, stopped=True, transient=transient
    )


def _submit_job_env(monkeypatch, engine=None):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    if engine is not None:
        monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", engine)


def test_submit_job_defaults_to_huey_enqueue(monkeypatch, registered_jobs):
    _submit_job_env(monkeypatch)  # engine unset -> defaults to "huey"
    store = mock.MagicMock()
    store.create_job.return_value = _make_job(status=JobStatus.PENDING)
    huey_instance = mock.MagicMock()
    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store),
        mock.patch("mlflow.server.jobs.utils._check_requirements"),
        mock.patch(
            "mlflow.server.jobs.utils._get_or_init_huey_instance", return_value=huey_instance
        ),
    ):
        submit_job(executor_engine_add, {"x": 1, "y": 2})

    # workspaces disabled -> workspace arg is None; exclusive=False and extra_envs=None.
    huey_instance.submit_task.assert_called_once_with(
        "job-1", None, "executor_engine_add", {"x": 1, "y": 2}, None, False, None
    )


@pytest.mark.parametrize("engine", ["executor", "Executor", "EXECUTOR"])
def test_submit_job_executor_engine_skips_huey(monkeypatch, registered_jobs, engine):
    _submit_job_env(monkeypatch, engine=engine)  # value is case-normalized
    store = mock.MagicMock()
    store.create_job.return_value = _make_job(status=JobStatus.PENDING)
    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store),
        mock.patch("mlflow.server.jobs.utils._check_requirements"),
        mock.patch("mlflow.server.jobs.utils._get_or_init_huey_instance") as get_huey,
    ):
        submit_job(executor_engine_add, {"x": 1, "y": 2})

    store.create_job.assert_called_once_with(
        "executor_engine_add",
        json.dumps({"x": 1, "y": 2}),
        None,
        creator=None,
        executor_backend="local",
        scheduler_owner=None,
    )
    get_huey.assert_not_called()


@pytest.mark.parametrize("engine", [None, "executor"], ids=["huey", "executor"])
def test_periodic_submission_is_fenced_after_lease_expiry_and_takeover(
    db_uri, monkeypatch, registered_jobs, engine
):
    _submit_job_env(monkeypatch, engine=engine)
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    store = WorkspaceAwareSqlAlchemyJobStore(db_uri)
    leader = JobLockManager(store)
    follower = JobLockManager(WorkspaceAwareSqlAlchemyJobStore(db_uri))
    now = 0
    for module in ("mlflow.server.jobs.lock_manager", "mlflow.store.jobs._scheduler_lease"):
        monkeypatch.setattr(f"{module}.get_current_time_millis_expression", lambda *a, **kw: now)

    def periodic_task(lease):
        assert lease.owner_token is not None
        huey = RecordingHuey()
        owner = SchedulerLeaseOwner(lease.lease_key, lease.owner_token)
        register_periodic_tasks(huey, scheduler_owner=owner)
        return huey.tasks["online_scoring_scheduler"][1]

    params = {"x": 1, "y": 2}
    submitted = []

    def dispatch():
        submitted.append(submit_job(executor_engine_add, params))

    original = leader.acquire_scheduler_lease(PERIODIC_TASKS_LEASE_KEY, ttl_seconds=10)
    assert original is not None
    old_task = periodic_task(original)
    now = 5_000
    renewed = leader.renew_scheduler_lease(original, ttl_seconds=10)
    assert renewed is not None
    assert renewed.owner_token == original.owner_token

    with (
        WorkspaceContext("workspace-b"),
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store) as get_store,
        mock.patch("mlflow.server.jobs.utils._check_requirements") as check_requirements,
        mock.patch("mlflow.server.jobs.utils._get_or_init_huey_instance") as get_huey,
        mock.patch(
            "mlflow.genai.scorers.job.run_online_scoring_scheduler", side_effect=dispatch
        ) as scheduler,
    ):
        now = 10_000  # The original deadline has passed, but renewal kept the old task valid.
        old_task()
        assert len(submitted) == 1
        now = 15_000
        old_task()
        assert len(submitted) == 1
        replacement = follower.acquire_scheduler_lease(PERIODIC_TASKS_LEASE_KEY, ttl_seconds=10)
        assert replacement is not None
        assert replacement.owner_token != original.owner_token
        old_task()
        assert len(submitted) == 1
        periodic_task(replacement)()
        assert len(submitted) == 2
        assert all(
            j.workspace == "workspace-b" and j.status == JobStatus.PENDING for j in submitted
        )
        assert {j.job_id for j in store.list_jobs()} == {j.job_id for j in submitted}

        # A regular submission is not subject to the scheduler lease, even after it expires.
        now = 25_000
        manual = submit_job(executor_engine_add, params)
        assert store.get_job(manual.job_id).status == JobStatus.PENDING

    with WorkspaceContext("workspace-a"):
        assert list(store.list_jobs()) == []

    assert scheduler.call_count == 4
    assert get_store.call_count == check_requirements.call_count == 5
    if engine is None:
        assert get_huey.call_count == 3
        assert get_huey.return_value.submit_task.call_args_list == [
            mock.call(j.job_id, "workspace-b", "executor_engine_add", params, None, False, None)
            for j in [*submitted, manual]
        ]
    else:
        get_huey.assert_not_called()


def test_submit_job_executor_engine_rejects_extra_envs(monkeypatch, registered_jobs):
    _submit_job_env(monkeypatch, engine="executor")
    store = mock.MagicMock()
    store.create_job.return_value = _make_job(status=JobStatus.PENDING)
    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store),
        mock.patch("mlflow.server.jobs.utils._check_requirements"),
        pytest.raises(MlflowException, match="extra_envs is not yet supported"),
    ):
        submit_job(executor_engine_add, {"x": 1, "y": 2}, extra_envs={"TOKEN": "secret"})

    # Rejected before persisting, so no runnable PENDING row is left behind.
    store.create_job.assert_not_called()


@pytest.mark.parametrize("timeout", [None, 0, -1.0, float("nan"), float("inf")])
def test_submit_job_executor_engine_defaults_timeout_for_exclusive(
    monkeypatch, registered_jobs, timeout
):
    # An exclusive job with no usable caller timeout (missing, zero, negative, NaN, or infinite)
    # falls back to the executor's configured default_timeout and persists it, rather than being
    # rejected -- the production online-scoring jobs submit without a timeout.
    _submit_job_env(monkeypatch, engine="executor")
    store = mock.MagicMock()
    store.create_job.return_value = _make_job(status=JobStatus.PENDING)
    fake_executor = mock.MagicMock()
    fake_executor.config.default_timeout = 1234.0
    fake_registry = mock.MagicMock()
    fake_registry.get.return_value = fake_executor
    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store) as get_store,
        mock.patch("mlflow.server.jobs.utils._check_requirements") as check_reqs,
        mock.patch(
            "mlflow.server.jobs.executor_registry.get_executor_registry",
            return_value=fake_registry,
        ) as get_registry,
    ):
        submit_job(executor_engine_exclusive, {"sleep_secs": 1, "key": "k"}, timeout=timeout)

    # Proves the intended resolution path ran: the unusable caller value was replaced by the
    # default backend's configured timeout (1234.0), which is only reachable by consulting the
    # executor registry. (get_executor_registry is also consulted for backend selection, so it is
    # asserted as called, not called-once.)
    check_reqs.assert_called_once()
    get_store.assert_called_once()
    get_registry.assert_called()
    fake_registry.get.assert_called()
    assert store.create_job.call_args.args[2] == 1234.0


def test_submit_job_executor_engine_keeps_valid_timeout_for_exclusive(monkeypatch, registered_jobs):
    _submit_job_env(monkeypatch, engine="executor")
    store = mock.MagicMock()
    store.create_job.return_value = _make_job(status=JobStatus.PENDING)
    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store) as get_store,
        mock.patch("mlflow.server.jobs.utils._check_requirements") as check_reqs,
    ):
        submit_job(executor_engine_exclusive, {"sleep_secs": 1, "key": "k"}, timeout=42.0)

    check_reqs.assert_called_once()
    get_store.assert_called_once()
    # A usable caller timeout is persisted as-is (no default lookup needed).
    assert store.create_job.call_args.args[2] == 42.0


# "huey" is explicitly rejected: unset uses the default engine, and "executor" is the only
# settable value, so pinning "huey" by name is not allowed (it would break once Huey is retired).
@pytest.mark.parametrize("engine", ["spark", "kubernetes", "huey", ""])
def test_submit_job_rejects_invalid_engine(monkeypatch, registered_jobs, engine):
    _submit_job_env(monkeypatch, engine=engine)
    store = mock.MagicMock()
    store.create_job.return_value = _make_job(status=JobStatus.PENDING)
    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store),
        mock.patch("mlflow.server.jobs.utils._check_requirements"),
        pytest.raises(MlflowException, match="may only be set to 'executor'"),
    ):
        submit_job(executor_engine_add, {"x": 1, "y": 2})

    # Invalid engine is rejected before persisting, so no PENDING row is left behind.
    store.create_job.assert_not_called()


def test_managed_result_preserves_cancellation(registered_jobs, job_store):
    created = job_store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    assert job_store.claim_executor_job(created.job_id, "claim", 60, 60) == JobUpdateStatus.APPLIED
    job_store.cancel_job(created.job_id)
    runner._finish_monitored_job(
        job_store, created.job_id, "claim", JobResult(JobStatus.SUCCEEDED, result="3")
    )
    assert job_store.get_job(created.job_id).status == JobStatus.CANCELED
    with job_store.ManagedSessionMaker() as session:
        assert session.get(SqlJob, created.job_id).claim_id is None


@pytest.mark.parametrize(
    ("engine", "expected"),
    [
        (None, "_launch_job_runner"),  # unset -> default engine (Huey)
        ("executor", "_launch_executor_runner"),
    ],
)
def test_launch_job_execution_runner_dispatch(monkeypatch, engine, expected):
    from mlflow.server.jobs.utils import _launch_job_execution_runner

    if engine is not None:
        monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", engine)
    env_map = {"FOO": "bar"}
    with (
        mock.patch("mlflow.server.jobs.utils._launch_executor_runner") as launch_executor,
        mock.patch("mlflow.server.jobs.utils._launch_job_runner") as launch_huey,
    ):
        _launch_job_execution_runner(env_map, 1234)

    launchers = {"_launch_executor_runner": launch_executor, "_launch_job_runner": launch_huey}
    launchers.pop(expected).assert_called_once_with(env_map, 1234)
    for unused in launchers.values():
        unused.assert_not_called()


# ---------------------------------------------------------------------------
# Job-lease renewal
# ---------------------------------------------------------------------------


def test_lease_renewer_renews_while_running_then_stops():
    store = mock.MagicMock()
    calls = []
    reached_two = threading.Event()

    def _renew(job_id, lease_duration, **kwargs):
        calls.append(job_id)
        if len(calls) >= 2:
            reached_two.set()
        return JobUpdateStatus.APPLIED

    store.renew_job_lease.side_effect = _renew
    with runner._LeaseRenewer(store, "job-1", lease_duration=0.6, workspace=None, claim_id="claim"):
        # Wait for two renewals to fire, then exit; no wall-clock sleep drives the count.
        assert reached_two.wait(timeout=5.0)
    # __exit__ joins the renewer thread, so the count is final and no renewals fire after.
    assert store.renew_job_lease.call_count >= 2
    store.renew_job_lease.assert_called_with("job-1", 0.6, claim_id="claim", recovering=False)


def test_lease_renewer_stops_when_lease_no_longer_renewable():
    store = mock.MagicMock()
    renewed = threading.Event()

    def _renew(job_id, lease_duration, **kwargs):
        renewed.set()
        return JobUpdateStatus.WRONG_STATE

    store.renew_job_lease.side_effect = _renew
    with runner._LeaseRenewer(store, "job-1", lease_duration=0.6, workspace=None, claim_id="claim"):
        assert renewed.wait(timeout=5.0)
    # A non-APPLIED status makes the renewer stop on its own after a single attempt.
    assert store.renew_job_lease.call_count == 1


def test_lease_renewer_survives_renew_error_and_keeps_renewing():
    store = mock.MagicMock()
    calls = []
    reached_second = threading.Event()

    def _renew(job_id, lease_duration, **kwargs):
        calls.append(job_id)
        if len(calls) == 1:
            raise RuntimeError("transient store error")
        reached_second.set()
        return JobUpdateStatus.APPLIED

    store.renew_job_lease.side_effect = _renew
    with mock.patch.object(runner, "_logger") as mock_logger:
        with runner._LeaseRenewer(
            store, "job-1", lease_duration=0.6, workspace=None, claim_id="claim"
        ):
            # The first renewal raises; the renewer must log and keep going to a second.
            assert reached_second.wait(timeout=5.0)
    mock_logger.exception.assert_called()
    assert store.renew_job_lease.call_count >= 2


@pytest.mark.parametrize("lease_duration", [runner._MIN_JOB_LEASE_TTL, 60.0])
def test_lease_renewer_interval_below_ttl_and_at_or_above_floor(lease_duration):
    # For any accepted TTL (>= _MIN_JOB_LEASE_TTL) the renewal interval fires before the lease
    # expires (strictly below the TTL) while never dropping below the busy-loop floor.
    renewer = runner._LeaseRenewer(
        mock.MagicMock(), "job-1", lease_duration, workspace=None, claim_id="claim"
    )
    assert runner._MIN_LEASE_RENEW_INTERVAL <= renewer._interval < lease_duration


def test_scheduler_rejects_lease_ttl_below_minimum():
    # A configured TTL too small to renew before expiry is rejected at startup rather than left to
    # busy-loop the store; the boundary value itself is accepted.
    with pytest.raises(MlflowException, match="job lease TTL must be at least"):
        runner._JobScheduler(mock.MagicMock(), mock.MagicMock(), lease_duration=0.1)
    runner._JobScheduler(
        mock.MagicMock(), mock.MagicMock(), lease_duration=runner._MIN_JOB_LEASE_TTL
    )


def test_lease_renewed_during_submit_job(registered_jobs, job_store, monkeypatch):
    # Block submit until the managed worker renews its lease.
    created = job_store.create_job("executor_engine_add", '{"x": 1, "y": 2}')
    renewed = threading.Event()
    real_renew = job_store.renew_job_lease

    def _spy(job_id, lease_duration, **kwargs):
        result = real_renew(job_id, lease_duration, **kwargs)
        if result == JobUpdateStatus.APPLIED:
            renewed.set()
        return result

    monkeypatch.setattr(job_store, "renew_job_lease", _spy)
    executor = mock.MagicMock(config=JobExecutorConfig())

    def submit(**kwargs):
        assert renewed.wait(timeout=5)

    executor.submit_job.side_effect = submit
    executor.wait_for_job.return_value = JobResult(JobStatus.SUCCEEDED, result='"ok"')
    scheduler = runner._JobScheduler(job_store, executor, 3)
    assert scheduler.tick() == 1
    scheduler.join(timeout=10)
    executor.submit_job.assert_called_once()
    executor.wait_for_job.assert_called_once_with(created.job_id)
    assert job_store.get_job(created.job_id).status == JobStatus.SUCCEEDED


def test_long_running_job_lease_is_renewed(registered_jobs, job_store, executor, monkeypatch):
    created = job_store.create_job("executor_engine_sleep", json.dumps({"sleep_secs": 1.0}))
    renewed_ok = []
    real_renew = job_store.renew_job_lease

    def _spy(job_id, lease_duration, **kwargs):
        # Record only successful renewals, so the assertion proves renewal actually landed rather
        # than merely that it was attempted.
        status = real_renew(job_id, lease_duration, **kwargs)
        if status == JobUpdateStatus.APPLIED:
            renewed_ok.append(job_id)
        return status

    monkeypatch.setattr(job_store, "renew_job_lease", _spy)
    # Short lease so renewal (~lease/3) fires several times during the ~1s job.
    _run_to_completion(job_store, executor, lease_duration=0.6)

    assert created.job_id in renewed_ok
    assert job_store.get_job(created.job_id).status == JobStatus.SUCCEEDED


def test_long_running_job_lease_is_renewed_with_workspaces(registered_jobs, tmp_path, monkeypatch):
    # The renewer runs on its own thread; with workspaces enabled it must rebind the workspace so
    # renew_job_lease resolves the tenant instead of raising "Active workspace is required". Without
    # the workspace threading this fails: no renewal lands and the job would still succeed, so the
    # renewal assertion is what proves the cross-thread workspace fix.
    from mlflow.entities import Workspace

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    store = WorkspaceAwareSqlAlchemyJobStore(f"sqlite:///{tmp_path / 'ws.db'}")
    with WorkspaceContext("workspace-b"):
        created = store.create_job("executor_engine_sleep", json.dumps({"sleep_secs": 1.0}))

    renewed_ok = []
    real_renew = store.renew_job_lease

    def _spy(job_id, lease_duration, **kwargs):
        # real_renew raises "Active workspace is required" if the renewer thread didn't rebind the
        # workspace (the bug), so recording only after it returns makes this assertion prove the
        # cross-thread workspace fix rather than just the attempt.
        status = real_renew(job_id, lease_duration, **kwargs)
        if status == JobUpdateStatus.APPLIED:
            renewed_ok.append(job_id)
        return status

    monkeypatch.setattr(store, "renew_job_lease", _spy)

    ex = LocalJobExecutor(JobExecutorConfig(default_timeout=60.0))
    ex.start_executor()
    mock_workspace_store = mock.MagicMock()
    mock_workspace_store.list_workspaces.return_value = [Workspace(name="workspace-b")]
    try:
        with mock.patch(
            "mlflow.server.workspace_helpers._get_workspace_store",
            return_value=mock_workspace_store,
        ):
            _run_to_completion(store, ex, lease_duration=0.6)
    finally:
        ex.stop_executor()

    assert created.job_id in renewed_ok
    with WorkspaceContext("workspace-b"):
        assert store.get_job(created.job_id).status == JobStatus.SUCCEEDED


def test_main_stops_a_backend_whose_start_failed(monkeypatch):
    ok = mock.Mock()
    broken = mock.Mock()
    broken.start_executor.side_effect = MlflowException("cannot reach the Docker daemon")
    monkeypatch.setattr(runner, "_select_executors", lambda: {"local": ok, "docker": broken})
    monkeypatch.setattr("mlflow.server.jobs.logging_utils.configure_logging_for_jobs", lambda: None)
    monkeypatch.setattr(
        "mlflow.server.jobs.utils._job_runner_stop_event",
        threading.Event,
    )
    with (
        mock.patch(
            "mlflow.server.jobs.utils._periodic_tasks_consumer_if_enabled"
        ) as launch_periodic_tasks,
        mock.patch.object(runner.os, "_exit") as exit_,
    ):
        runner.main()

    launch_periodic_tasks.assert_called_once()
    ok.stop_executor.assert_called_once()
    broken.stop_executor.assert_called_once()
    exit_.assert_called_once_with(EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE)
