import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from unittest import mock

import pytest
from sqlalchemy import delete, select, text, update
from sqlalchemy.exc import DBAPIError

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
from mlflow.server.jobs._scheduler_leadership import _SchedulerLeadershipCoordinator
from mlflow.server.jobs.lock_manager import JobLockManager
from mlflow.server.jobs.utils import (
    _get_or_init_huey_instance,
    _huey_instance_map,
    _prevent_concurrent_periodic_task,
)
from mlflow.store.db.db_types import MSSQL, MYSQL, POSTGRES
from mlflow.store.db.utils import get_current_time_millis_expression
from mlflow.store.jobs.abstract_store import SchedulerLeaseOwner
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.store.jobs.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyJobStore
from mlflow.store.tracking.dbmodels.models import SqlJob, SqlSchedulerLease
from mlflow.utils.uri import get_uri_scheme
from mlflow.utils.workspace_context import WorkspaceContext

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
