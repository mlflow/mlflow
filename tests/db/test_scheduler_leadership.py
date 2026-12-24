import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import pytest
from sqlalchemy import delete, select, text, update
from sqlalchemy.exc import DBAPIError

from mlflow.entities import Workspace
from mlflow.entities._job_status import JobStatus
from mlflow.environment_variables import MLFLOW_TRACKING_URI
from mlflow.exceptions import MlflowException
from mlflow.server.constants import (
    ARTIFACT_ROOT_ENV_VAR,
    BACKEND_STORE_URI_ENV_VAR,
    HUEY_STORAGE_PATH_ENV_VAR,
    PERIODIC_TASKS_LEASE_KEY,
)
from mlflow.server.jobs import job, submit_job
from mlflow.server.jobs._executor_runner import _JobScheduler
from mlflow.server.jobs._scheduler_leadership import _SchedulerLeadershipCoordinator
from mlflow.server.jobs.executor import (
    AbstractJobExecutor,
    JobExecutorConfig,
    JobRecoveryResult,
    JobResult,
)
from mlflow.server.jobs.local_executor import LocalJobExecutor
from mlflow.server.jobs.lock_manager import JobLockManager
from mlflow.server.jobs.utils import (
    _get_or_init_huey_instance,
    _huey_instance_map,
    _job_name_to_fn_fullname_map,
    _prevent_concurrent_periodic_task,
)
from mlflow.store.db.db_types import MSSQL, MYSQL, POSTGRES
from mlflow.store.db.utils import get_current_time_millis_expression
from mlflow.store.jobs.abstract_store import JobUpdateStatus, SchedulerLeaseOwner
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.store.jobs.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyJobStore
from mlflow.store.tracking.dbmodels.models import SqlJob, SqlSchedulerLease
from mlflow.utils.uri import get_uri_scheme
from mlflow.utils.workspace_context import ServerWorkspaceContext, WorkspaceContext

from tests.server.jobs.helpers import _launch_job_runner_for_test

pytestmark = pytest.mark.notrackingurimock


@pytest.fixture
def scheduler_stores(monkeypatch):
    uri = MLFLOW_TRACKING_URI.get()
    if get_uri_scheme(uri) not in {POSTGRES, MYSQL, MSSQL}:
        pytest.skip("Requires PostgreSQL, MySQL, or MSSQL")
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")
    leader_store = WorkspaceAwareSqlAlchemyJobStore(uri)
    follower_store = WorkspaceAwareSqlAlchemyJobStore(uri)
    name = f"scheduler-takeover-{uuid.uuid4().hex}"
    try:
        yield leader_store, follower_store, name
    finally:
        with follower_store.ManagedSessionMaker(read_only=False) as session:
            session.execute(delete(SqlJob).where(SqlJob.job_name == name))
            session.execute(delete(SqlSchedulerLease).where(SqlSchedulerLease.lease_key == name))


def _expire_lease(lease_key):
    return (
        update(SqlSchedulerLease)
        .where(SqlSchedulerLease.lease_key == lease_key)
        .values(acquired_at=0)
    )


def _enqueue(store, lease):
    assert lease.owner_token is not None
    with WorkspaceContext("scheduler-workspace"):
        return store.create_job(
            lease.lease_key,
            "{}",
            scheduler_owner=SchedulerLeaseOwner(lease.lease_key, lease.owner_token),
        )


def test_stale_scheduler_cannot_queue_job_after_takeover(scheduler_stores):
    leader_store, follower_store, lease_key = scheduler_stores
    old_lease = JobLockManager(leader_store).acquire_scheduler_lease(lease_key, ttl_seconds=60)
    assert old_lease is not None
    with follower_store.ManagedSessionMaker(read_only=False) as session:
        session.execute(_expire_lease(lease_key))
    new_lease = JobLockManager(follower_store).acquire_scheduler_lease(lease_key, ttl_seconds=60)
    assert new_lease is not None
    assert new_lease.owner_token != old_lease.owner_token
    replacement = _enqueue(follower_store, new_lease)

    with pytest.raises(MlflowException, match="without an active scheduler lease") as exc:
        _enqueue(leader_store, old_lease)
    assert exc.value.error_code == "TEMPORARILY_UNAVAILABLE"

    with WorkspaceContext("scheduler-workspace"):
        jobs = list(leader_store.list_jobs(job_name=lease_key))
    assert [(j.job_id, j.workspace, j.status) for j in jobs] == [
        (replacement.job_id, "scheduler-workspace", JobStatus.PENDING)
    ]
    with WorkspaceContext("other-workspace"):
        assert list(leader_store.list_jobs(job_name=lease_key)) == []


def test_stale_leader_cannot_mark_executor_jobs_after_takeover(scheduler_stores):
    leader, follower, key = scheduler_stores
    old = JobLockManager(leader).acquire_scheduler_lease(key, ttl_seconds=60)
    stale = _enqueue(leader, old)
    healthy = _enqueue(leader, old)
    with WorkspaceContext(stale.workspace):
        assert leader.claim_executor_job(stale.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
        assert (
            leader.claim_executor_job(healthy.job_id, "healthy", 60, 60) == JobUpdateStatus.APPLIED
        )
    with follower.ManagedSessionMaker(read_only=False) as session:
        session.execute(_expire_lease(key))
        session.execute(update(SqlJob).where(SqlJob.id == stale.job_id).values(lease_expires_at=0))
    new = JobLockManager(follower).acquire_scheduler_lease(key, ttl_seconds=60)
    new_owner = SchedulerLeaseOwner(key, new.owner_token)
    with WorkspaceContext("other-workspace"):
        assert follower.mark_stale_executor_jobs(new_owner) == 0
    with WorkspaceContext(stale.workspace):
        with pytest.raises(MlflowException, match="without an active scheduler lease"):
            leader.mark_stale_executor_jobs(SchedulerLeaseOwner(key, old.owner_token))
        assert follower.mark_stale_executor_jobs(new_owner) == 1
        assert follower.get_job(stale.job_id).status == JobStatus.NEEDS_RECOVERY
        assert follower.get_job(healthy.job_id).status == JobStatus.RUNNING


def test_concurrent_recovery_claims_have_one_winner(scheduler_stores):
    leader, follower, key = scheduler_stores
    lease = JobLockManager(leader).acquire_scheduler_lease(key, ttl_seconds=60)
    job = _enqueue(leader, lease)
    with WorkspaceContext(job.workspace):
        assert leader.claim_executor_job(job.job_id, "original", 60, 60) == JobUpdateStatus.APPLIED
        assert leader.mark_job_needs_recovery(job.job_id, claim_id="original") == (
            JobUpdateStatus.APPLIED
        )

    barrier = threading.Barrier(2)

    def claim(store, claim_id):
        with ServerWorkspaceContext(job.workspace):
            barrier.wait(timeout=10)
            return store.claim_executor_recovery(job.job_id, "original", claim_id, 60)

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="recovery-claim") as pool:
        first = pool.submit(claim, leader, "first")
        second = pool.submit(claim, follower, "second")
        results = {"first": first.result(timeout=15), "second": second.result(timeout=15)}

    assert set(results.values()) == {JobUpdateStatus.APPLIED, JobUpdateStatus.WRONG_STATE}
    with ServerWorkspaceContext(job.workspace):
        for claim_id, outcome in results.items():
            expected_attempt = "original" if outcome == JobUpdateStatus.APPLIED else None
            assert follower.get_executor_job_attempt_id(job.job_id, claim_id) == expected_attempt
            with follower.guard_executor_recovery(job.job_id, claim_id, 60) as owns_recovery:
                assert owns_recovery == (outcome == JobUpdateStatus.APPLIED)
            assert (
                follower.finish_executor_job(job.job_id, claim_id, JobStatus.PENDING, stopped=True)
                == outcome
            )
        assert follower.get_job(job.job_id).status == JobStatus.PENDING
        with follower.ManagedSessionMaker() as session:
            assert session.get(SqlJob, job.job_id).execution_attempt_id is None
        assert follower.claim_executor_job(job.job_id, "retry", 60, 60) == JobUpdateStatus.APPLIED
        assert leader.get_executor_job_attempt_id(job.job_id, "retry") == "retry"


def test_slow_builtin_recovery_allows_cancel_and_takeover(scheduler_stores):
    leader, follower, key = scheduler_stores
    lease = JobLockManager(leader).acquire_scheduler_lease(key, ttl_seconds=60)
    job = _enqueue(leader, lease)
    job_id = job.job_id
    with ServerWorkspaceContext(job.workspace):
        assert leader.claim_executor_job(job_id, "original", 60, 60) == JobUpdateStatus.APPLIED
        assert leader.mark_job_needs_recovery(job_id, claim_id="original") == (
            JobUpdateStatus.APPLIED
        )

    entered = threading.Event()
    resume = threading.Event()
    executor = LocalJobExecutor(JobExecutorConfig())
    scheduler = _JobScheduler(leader, executor, 60)

    def recover():
        entered.set()
        assert resume.wait(15)
        return JobRecoveryResult(job_id, "requeue")

    def run_recovery():
        with ServerWorkspaceContext(job.workspace):
            scheduler._recover_job(job, job.workspace, "original")

    def cancel_and_take_over():
        with ServerWorkspaceContext(job.workspace):
            assert follower.cancel_job(job_id).status == JobStatus.CANCELED
            with follower.ManagedSessionMaker(read_only=False) as session:
                claim = session.get(SqlJob, job_id).claim_id
                session.execute(
                    update(SqlJob).where(SqlJob.id == job_id).values(lease_expires_at=0)
                )
            assert follower.claim_executor_recovery(job_id, claim, "successor", 60) == (
                JobUpdateStatus.APPLIED
            )

    with mock.patch.object(executor, "_bind_recovery", return_value=recover) as bind:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="recovery-takeover") as pool:
            recovery = pool.submit(run_recovery)
            try:
                assert entered.wait(10)
                pool.submit(cancel_and_take_over).result(timeout=5)
            finally:
                resume.set()
            recovery.result(timeout=10)
        bind.assert_called_once_with(job_id, attempt_id="original", timed_out=False)
    with ServerWorkspaceContext(job.workspace):
        assert follower.owns_executor_job(job_id, "successor", JobStatus.CANCELED)


class _DurableTestExecutor(AbstractJobExecutor):
    def __init__(self, directory: Path):
        super().__init__(JobExecutorConfig())
        self.directory = directory
        self.monitoring = threading.Event()
        self.release_monitor = threading.Event()

    def submit_job(self, job_id, **kwargs):
        # Exclusive creation makes a duplicate submission observable even across instances.
        with (self.directory / job_id).open("x") as workload:
            workload.write(JobStatus.RUNNING.value)

    def recover_jobs(self, unfinished_job_ids):
        return [
            JobRecoveryResult(job_id, "reattach" if (self.directory / job_id).exists() else "fail")
            for job_id in unfinished_job_ids
        ]

    def wait_for_job(self, job_id):
        self.monitoring.set()
        assert self.release_monitor.wait(20)
        status = JobStatus((self.directory / job_id).read_text())
        # Model a delayed old monitor returning a result while the new monitor owns the row.
        if status == JobStatus.RUNNING:
            return JobResult(JobStatus.SUCCEEDED, result="42")
        return JobResult(status)

    def cancel_job(self, job_id):
        (self.directory / job_id).write_text(JobStatus.CANCELED.value)
        self.release_monitor.set()


def test_executor_monitoring_handoff_between_runners(scheduler_stores, monkeypatch, tmp_path):
    original, successor, key = scheduler_stores
    lease = JobLockManager(original).acquire_scheduler_lease(key, ttl_seconds=60)
    assert lease is not None
    job = _enqueue(original, lease)
    job_id = job.job_id
    monkeypatch.setitem(
        _job_name_to_fn_fullname_map, key, f"{__name__}._scheduler_leadership_test_job"
    )
    monkeypatch.setattr(
        "mlflow.server.workspace_helpers._get_workspace_store",
        lambda: mock.Mock(**{"list_workspaces.return_value": [Workspace(name=job.workspace)]}),
    )
    first_executor = _DurableTestExecutor(tmp_path)
    second_executor = _DurableTestExecutor(tmp_path)
    first = _JobScheduler(original, first_executor, 60)
    second = _JobScheduler(successor, second_executor, 3)
    workload = tmp_path / job_id

    def claim_and_expiry():
        with successor.ManagedSessionMaker() as session:
            row = session.get(SqlJob, job_id)
            return row.claim_id, row.lease_expires_at, row.token_hash

    try:
        assert first.tick() == 1
        assert first_executor.monitoring.wait(10)
        first_monitor = first._in_flight[job_id].thread
        old_claim, _, _ = claim_and_expiry()
        with successor.ManagedSessionMaker(read_only=False) as session:
            session.execute(
                update(SqlJob)
                .where(SqlJob.id == job_id)
                .values(lease_expires_at=0, token_hash="attempt")
            )
        with ServerWorkspaceContext(job.workspace):
            owner = SchedulerLeaseOwner(key, lease.owner_token)
            assert original.mark_stale_executor_jobs(owner) == 1
            assert original.get_job(job_id).status == JobStatus.NEEDS_RECOVERY
        assert second.tick() == 0
        assert second_executor.monitoring.wait(10)
        new_claim, expiry, token = claim_and_expiry()
        assert new_claim != old_claim
        assert token == "attempt"
        assert workload.read_text() == JobStatus.RUNNING.value

        first_executor.release_monitor.set()
        first_monitor.join(timeout=10)
        assert not first_monitor.is_alive()
        with ServerWorkspaceContext(job.workspace):
            assert original.get_job(job_id).status == JobStatus.RUNNING
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and claim_and_expiry()[1] <= expiry:
            time.sleep(0.05)
        assert claim_and_expiry()[1] > expiry

        with ServerWorkspaceContext(job.workspace):
            original.cancel_job(job_id)
        second.tick()
        second.join(timeout=10)
        assert workload.read_text() == JobStatus.CANCELED.value
        assert claim_and_expiry()[0] is None
        with ServerWorkspaceContext(job.workspace):
            assert successor.get_job(job_id).status == JobStatus.CANCELED
    finally:
        first_executor.release_monitor.set()
        second_executor.release_monitor.set()
        first.join(timeout=10)
        second.join(timeout=10)


def test_periodic_job_insert_holds_lease_row_lock(scheduler_stores, monkeypatch):
    leader_store, follower_store, lease_key = scheduler_stores
    old_lease = JobLockManager(leader_store).acquire_scheduler_lease(lease_key, ttl_seconds=60)
    assert old_lease is not None
    validated = threading.Event()
    resume = threading.Event()
    validate_owner = leader_store._validate_scheduler_owner

    def pause_after_validation(session, owner):
        validate_owner(session, owner)
        validated.set()
        if not resume.wait(timeout=15):
            raise TimeoutError("Timed out waiting to resume the periodic job insert")

    monkeypatch.setattr(leader_store, "_validate_scheduler_owner", pause_after_validation)
    timeout_sql, timeout_error = {
        POSTGRES: ("SET LOCAL lock_timeout = '1s'", "lock timeout"),
        MYSQL: ("SET SESSION innodb_lock_wait_timeout = 1", "Lock wait timeout exceeded"),
        MSSQL: ("SET LOCK_TIMEOUT 1000", "Lock request time out period exceeded"),
    }[follower_store.db_type]
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scheduler-job-insert") as pool:
        submission = pool.submit(_enqueue, leader_store, old_lease)
        try:
            assert validated.wait(timeout=10)
            # Use an unconditional write to test the same row a takeover updates, without
            # depending on wall-clock expiry or how each DB evaluates the takeover predicate.
            with follower_store.engine.connect() as conn:
                # Discard session-level timeout settings instead of returning them to the pool.
                conn.detach()
                conn.execute(text(timeout_sql))
                with pytest.raises(DBAPIError, match=timeout_error):
                    conn.execute(_expire_lease(lease_key))
        finally:
            resume.set()
        submitted = submission.result(timeout=10)

    with follower_store.ManagedSessionMaker(read_only=False) as session:
        session.execute(_expire_lease(lease_key))
    successor = JobLockManager(follower_store).acquire_scheduler_lease(lease_key, ttl_seconds=60)
    assert successor is not None
    assert successor.owner_token != old_lease.owner_token
    with WorkspaceContext("scheduler-workspace"):
        assert follower_store.get_job(submitted.job_id).status == JobStatus.PENDING


def test_mysql_renewal_refuses_lease_that_expires_while_waiting(scheduler_stores):
    leader_store, follower_store, lease_key = scheduler_stores
    if leader_store.db_type != MYSQL:
        pytest.skip("Requires MySQL's statement-start clock")
    leader = JobLockManager(leader_store)
    lease = leader.acquire_scheduler_lease(lease_key, ttl_seconds=4)
    assert lease is not None
    expires_at = lease.acquired_at + lease.ttl_seconds * 1000
    db_now = select(get_current_time_millis_expression(MYSQL, wall_clock=True))
    renewal_query = text(
        "SELECT 1 FROM information_schema.processlist "
        "WHERE ID <> CONNECTION_ID() AND LOCATE(:lease_key, INFO) > 0"
    )

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scheduler-lease-renewal") as pool:
        with follower_store.engine.begin() as blocker:
            blocker.execute(
                select(SqlSchedulerLease.lease_key)
                .where(SqlSchedulerLease.lease_key == lease_key)
                .with_for_update()
            )
            renewal = pool.submit(leader.renew_scheduler_lease, lease, ttl_seconds=60)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if blocker.execute(renewal_query, {"lease_key": lease_key}).first() is not None:
                    break
                assert not renewal.done()
                time.sleep(0.05)
            else:
                pytest.fail("Renewal did not reach MySQL while the row was locked")

            # Observe the statement before expiry, then hold the lock until the DB clock passes it.
            assert blocker.scalar(db_now) < expires_at
            while time.monotonic() < deadline:
                if blocker.scalar(db_now) >= expires_at:
                    break
                time.sleep(0.05)
            else:
                pytest.fail("The lease did not expire while the row was locked")

        assert renewal.result(timeout=10) is None

    successor = JobLockManager(follower_store).acquire_scheduler_lease(lease_key, ttl_seconds=60)
    assert successor is not None
    assert successor.owner_token != lease.owner_token


def _run_job_operation_across_row_lock_wait(store, job_id, release_at, operation):
    db_now = select(get_current_time_millis_expression(store.db_type, wall_clock=True))
    if store.db_type == MYSQL:
        waiting_query = text(
            "SELECT 1 FROM information_schema.processlist "
            "WHERE ID <> CONNECTION_ID() AND LOCATE(:job_id, INFO) > 0"
        )
    else:
        waiting_query = text(
            "SELECT 1 FROM pg_locks WHERE NOT granted "
            "AND pg_backend_pid() = ANY(pg_blocking_pids(pid))"
        )
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="job-row-lock") as pool:
        with store.engine.begin() as blocker:
            blocker.execute(select(SqlJob.id).where(SqlJob.id == job_id).with_for_update())
            outcome = pool.submit(operation)
            deadline = time.monotonic() + 10
            while blocker.execute(waiting_query, {"job_id": job_id}).first() is None:
                assert not outcome.done()
                assert time.monotonic() < deadline
                time.sleep(0.05)
            assert blocker.scalar(db_now) < release_at
            while (now := blocker.scalar(db_now)) < release_at:
                assert time.monotonic() < deadline
                time.sleep(0.05)
        return outcome.result(timeout=10), now


@pytest.mark.parametrize("operation", ["renew", "guard", "reattach", "finish", "mark", "lock"])
def test_job_owner_cannot_act_after_waiting_past_expiry(scheduler_stores, operation):
    leader, follower, key = scheduler_stores
    if leader.db_type not in (MYSQL, POSTGRES):
        pytest.skip("Requires MySQL or PostgreSQL lock-wait inspection")
    lease = JobLockManager(leader).acquire_scheduler_lease(key, ttl_seconds=60)
    job = _enqueue(leader, lease)
    running = operation in {"mark", "lock"}
    with ServerWorkspaceContext(job.workspace):
        if running:
            assert leader.claim_executor_job(job.job_id, "old", 3, 60) == JobUpdateStatus.APPLIED
        else:
            assert leader.claim_executor_job(job.job_id, "initial", 60, 60) == (
                JobUpdateStatus.APPLIED
            )
            assert leader.mark_job_needs_recovery(job.job_id, claim_id="initial") == (
                JobUpdateStatus.APPLIED
            )
            assert leader.claim_executor_recovery(job.job_id, "initial", "old", 3) == (
                JobUpdateStatus.APPLIED
            )
        expires_at = leader.get_job(job.job_id).lease_expires_at

    def try_operation():
        with ServerWorkspaceContext(job.workspace):
            match operation:
                case "guard":
                    with leader.guard_executor_recovery(job.job_id, "old", 60) as owned:
                        return owned
                case "reattach":
                    return leader.reattach_job(job.job_id, 60, claim_id="old")
                case "finish":
                    return leader.finish_executor_job(
                        job.job_id, "old", JobStatus.TIMEOUT, stopped=True
                    )
                case "mark":
                    return leader.mark_job_needs_recovery(job.job_id, claim_id="old")
                case "lock":
                    return JobLockManager(leader).acquire_exclusive_lock(
                        key, job.job_id, claim_id="old"
                    )
                case _:
                    return leader.renew_job_lease(job.job_id, 60, claim_id="old", recovering=True)

    outcome, _ = _run_job_operation_across_row_lock_wait(
        follower, job.job_id, expires_at, try_operation
    )
    if operation == "guard":
        assert outcome is False
    elif operation == "lock":
        assert outcome is None
    else:
        assert outcome == JobUpdateStatus.WRONG_STATE

    with ServerWorkspaceContext(job.workspace):
        unchanged = follower.get_job(job.job_id)
        assert unchanged.lease_expires_at == expires_at
        assert unchanged.status == (JobStatus.RUNNING if running else JobStatus.NEEDS_RECOVERY)
        if running:
            owner = SchedulerLeaseOwner(key, lease.owner_token)
            assert follower.mark_stale_executor_jobs(owner) == 1
        assert follower.claim_executor_recovery(job.job_id, "old", "successor", 60) == (
            JobUpdateStatus.APPLIED
        )


@pytest.mark.parametrize("operation", ["claim", "takeover", "cancel"])
def test_job_deadlines_start_after_waiting_for_row_lock(scheduler_stores, operation):
    leader, follower, key = scheduler_stores
    if leader.db_type not in (MYSQL, POSTGRES):
        pytest.skip("Requires MySQL or PostgreSQL lock-wait inspection")
    lease = JobLockManager(leader).acquire_scheduler_lease(key, ttl_seconds=60)
    job = _enqueue(leader, lease)
    with ServerWorkspaceContext(job.workspace):
        if operation != "claim":
            assert leader.claim_executor_job(job.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
        if operation == "takeover":
            assert leader.mark_job_needs_recovery(job.job_id, claim_id="old") == (
                JobUpdateStatus.APPLIED
            )

    def try_operation():
        with ServerWorkspaceContext(job.workspace):
            match operation:
                case "claim":
                    return leader.claim_executor_job(job.job_id, "new", 60, 100)
                case "takeover":
                    return leader.claim_executor_recovery(job.job_id, "old", "new", 60)
                case _:
                    return leader.cancel_job(job.job_id)

    db_now = select(get_current_time_millis_expression(follower.db_type, wall_clock=True))
    with follower.engine.connect() as observer:
        release_at = observer.scalar(db_now) + 1_000
    outcome, unlocked_at = _run_job_operation_across_row_lock_wait(
        follower, job.job_id, release_at, try_operation
    )
    if operation == "cancel":
        assert outcome.status == JobStatus.CANCELED
        assert outcome.last_update_time >= unlocked_at
    else:
        assert outcome == JobUpdateStatus.APPLIED
        with follower.ManagedSessionMaker() as session:
            row = session.get(SqlJob, job.job_id)
            assert row.lease_expires_at >= unlocked_at + 60_000
            if operation == "claim":
                assert row.hard_timeout_at >= unlocked_at + 115_000


@job(name="scheduler_leadership_test_job", max_workers=1)
def _scheduler_leadership_test_job(value):
    return value


@pytest.fixture
def postgresql_job_runner(monkeypatch, tmp_path):
    uri = MLFLOW_TRACKING_URI.get()
    if get_uri_scheme(uri) != POSTGRES:
        pytest.skip("Requires PostgreSQL")
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "false")
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.delenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", raising=False)
    monkeypatch.delenv("MLFLOW_SERVER_JOB_HUEY_REDIS_URL", raising=False)
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, uri)
    monkeypatch.setenv(ARTIFACT_ROOT_ENV_VAR, str(tmp_path / "artifacts"))
    monkeypatch.setenv(HUEY_STORAGE_PATH_ENV_VAR, str(tmp_path))
    monkeypatch.setenv(
        "_MLFLOW_SUPPORTED_JOB_FUNCTION_LIST", f"{__name__}._scheduler_leadership_test_job"
    )
    job_name = _scheduler_leadership_test_job._job_fn_metadata.name
    monkeypatch.setenv("_MLFLOW_ALLOWED_JOB_NAME_LIST", job_name)
    yield SqlAlchemyJobStore(uri), job_name
    _huey_instance_map.pop(job_name, None)


@pytest.mark.skipif(os.name == "nt", reason="MLflow job execution is not supported on Windows")
def test_postgresql_only_successor_publishes_after_takeover(postgresql_job_runner, monkeypatch):
    store, job_name = postgresql_job_runner
    lease_key = f"scheduler-handoff-{uuid.uuid4().hex}"
    monkeypatch.setattr(
        "mlflow.server.jobs._scheduler_leadership.PERIODIC_TASKS_LEASE_KEY", lease_key
    )
    monkeypatch.setattr("mlflow.server.jobs._ALLOWED_JOB_NAME_LIST", [job_name])
    monkeypatch.setattr("mlflow.server.jobs._get_job_store", lambda: store)
    leader = JobLockManager(store)
    follower = JobLockManager(SqlAlchemyJobStore(store.db_uri))
    old_lease = leader.acquire_scheduler_lease(lease_key, ttl_seconds=60)
    assert old_lease is not None

    def coordinator(manager, started, stop):
        consumer = mock.Mock()
        consumer.poll.return_value = None

        def start(lease):
            started.set_result(lease)
            return consumer

        return _SchedulerLeadershipCoordinator(
            manager,
            start,
            stop_event=stop,
            renew_interval_seconds=0.1,
            child_poll_interval_seconds=0.01,
        ), consumer

    def publish(lease):
        assert lease.owner_token is not None
        submit = _prevent_concurrent_periodic_task(
            submit_job, scheduler_owner=SchedulerLeaseOwner(lease_key, lease.owner_token)
        )
        return submit(_scheduler_leadership_test_job, {"value": 7})

    leader_started = Future()
    follower_started = Future()
    leader_stop = threading.Event()
    follower_stop = threading.Event()
    first, first_consumer = coordinator(leader, leader_started, leader_stop)
    second, second_consumer = coordinator(follower, follower_started, follower_stop)
    try:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="scheduler-takeover") as pool:
            # Run just the first ownership cycle so the old replica cannot reacquire the lease.
            first_cycle = pool.submit(first._run_as_leader, old_lease)
            try:
                assert leader_started.result(timeout=10) == old_lease
                assert second._try_acquire() is None
                with store.ManagedSessionMaker(read_only=False) as session:
                    session.execute(_expire_lease(lease_key))
                second_cycle = pool.submit(second.run)
                successor = follower_started.result(timeout=10)
                assert successor.owner_token != old_lease.owner_token
                first_cycle.result(timeout=10)
                first_consumer.kill.assert_called_once()

                with pytest.raises(MlflowException, match="without an active scheduler lease"):
                    publish(old_lease)
                published = publish(successor)
                assert published is not None
                (task,) = _get_or_init_huey_instance(job_name).instance.pending()
                assert task.args[0] == published.job_id
                assert [j.job_id for j in store.list_jobs(job_name=job_name)] == [published.job_id]
            finally:
                leader_stop.set()
                follower_stop.set()
            second_cycle.result(timeout=10)
        second_consumer.kill.assert_called_once()
    finally:
        with store.ManagedSessionMaker(read_only=False) as session:
            session.execute(delete(SqlJob).where(SqlJob.job_name == job_name))
            session.execute(
                delete(SqlSchedulerLease).where(SqlSchedulerLease.lease_key == lease_key)
            )


@pytest.mark.skipif(os.name == "nt", reason="MLflow job execution is not supported on Windows")
def test_postgresql_runner_recovers_seeded_job_with_periodic_tasks_disabled(
    postgresql_job_runner, monkeypatch
):
    store, job_name = postgresql_job_runner
    monkeypatch.setenv("MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS", "false")
    seeded = store.create_job(job_name, '{"value": 7}')
    try:
        with _launch_job_runner_for_test() as runner:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                assert runner.poll() is None
                completed = store.get_job(seeded.job_id)
                if JobStatus.is_finalized(completed.status):
                    break
                time.sleep(0.5)
            else:
                pytest.fail("The worker did not finish the seeded job")
            assert completed.status == JobStatus.SUCCEEDED
            assert completed.parsed_result == 7
            with store.ManagedSessionMaker() as session:
                assert session.get(SqlSchedulerLease, PERIODIC_TASKS_LEASE_KEY) is None
    finally:
        store.delete_jobs(job_ids=[seeded.job_id])
