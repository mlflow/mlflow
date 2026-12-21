import uuid
from dataclasses import replace
from logging import Logger
from unittest import mock

import pytest
import sqlalchemy
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Query
from sqlalchemy.orm.session import Session

from mlflow.entities._job_status import JobStatus
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import BAD_REQUEST, TEMPORARILY_UNAVAILABLE
from mlflow.server.jobs.lock_manager import (
    JobLock,
    JobLockManager,
    SchedulerLease,
    _check_time_drift_and_log,
)
from mlflow.store.jobs.abstract_store import JobUpdateStatus
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.store.tracking.dbmodels.models import SqlJob, SqlJobLock, SqlSchedulerLease
from mlflow.utils.time import get_current_time_millis


@pytest.fixture
def job_store() -> SqlAlchemyJobStore:
    return SqlAlchemyJobStore("sqlite:///:memory:")


@pytest.fixture
def lock_mgr(job_store: SqlAlchemyJobStore) -> JobLockManager:
    return JobLockManager(job_store)


@pytest.fixture
def sql_job() -> SqlJob:

    job_id = str(uuid.uuid4())
    creation_time = get_current_time_millis()
    return SqlJob(
        id=job_id,
        creation_time=creation_time,
        job_name="job-name",
        params="params",
        status=JobStatus.PENDING.to_int(),
        last_update_time=creation_time,
    )


@pytest.fixture
def sql_job_lock(sql_job: SqlJob) -> SqlJobLock:
    return SqlJobLock(lock_key="lock-key", job_id=sql_job.id, acquired_at=get_current_time_millis())


@pytest.mark.parametrize("invalid_ttl", [-1, 0], ids=["negative", "zero"])
def test_renew_scheduler_lease_raises_when_ttl_invalid(
    lock_mgr: JobLockManager, invalid_ttl: int
) -> None:

    missing_scheduler_lease = SchedulerLease(lease_key="doesnt-exist", acquired_at=0, ttl_seconds=0)
    match = f"ttl_seconds must be greater than zero, got {invalid_ttl}"
    with pytest.raises(MlflowException, match=match):
        _ = lock_mgr.renew_scheduler_lease(missing_scheduler_lease, ttl_seconds=invalid_ttl)


@pytest.mark.parametrize(
    ("app_now", "db_now", "drift"),
    [
        (0, 0, None),
        (0, 1000, None),
        (0, 1001, -1001),
        (1001, 0, 1001),
    ],
    ids=["no_drift", "exactly_1_second", "db_drift_ahead", "app_drift_ahead"],
)
def test_check_time_drift_and_log(app_now: int, db_now: int, drift: int | None) -> None:

    with mock.patch.object(Logger, "warning") as mock_logger_warning:
        _check_time_drift_and_log(app_now_millis=app_now, db_now_millis=db_now)

    if drift is not None:
        mock_logger_warning.assert_called_once_with(
            "Time drift > 1s detected APP_time - DB_time = %d ms", drift
        )
    else:
        mock_logger_warning.assert_not_called()


def test_guard_insert_race_success(lock_mgr: JobLockManager) -> None:

    def fn(a: int) -> int:
        return a**2

    assert lock_mgr._guard_insert_race(fn, 2) == 4


def test_guard_insert_race_integrity_error_returns_null(lock_mgr: JobLockManager) -> None:

    def fn(a: int) -> int:
        base = BaseException("unique constraint failed")
        e = IntegrityError(None, None, base)
        raise MlflowException(message=e, error_code=BAD_REQUEST) from e

    assert lock_mgr._guard_insert_race(fn, 2) is None


def test_guard_insert_race_value_error_raises(lock_mgr: JobLockManager) -> None:

    def fn(a: int) -> int:
        raise ValueError("value error")

    with pytest.raises(ValueError, match="value error"):
        _ = lock_mgr._guard_insert_race(fn, 2)


def test_guard_insert_race_operational_error_non_deadlock_raises(lock_mgr: JobLockManager) -> None:

    def fn(a: int) -> int:
        e = OperationalError("mock operational error", None, None)
        raise MlflowException(message=e, error_code=TEMPORARILY_UNAVAILABLE) from e

    with pytest.raises(MlflowException, match="mock operational error"):
        _ = lock_mgr._guard_insert_race(fn, 2)


def test_guard_insert_race_operational_error_raises_after_retries(lock_mgr: JobLockManager) -> None:

    def fn(a: int) -> int:
        e = OperationalError("mock deadlock error", None, None)
        raise MlflowException(message=e, error_code=TEMPORARILY_UNAVAILABLE) from e

    with mock.patch("mlflow.server.jobs.lock_manager.time.sleep") as mock_sleep:
        with pytest.raises(MlflowException, match="mock deadlock error"):
            _ = lock_mgr._guard_insert_race(fn, 2)
        mock_sleep.assert_called()


def test_guard_insert_race_operational_error_retries_and_succeeds(lock_mgr: JobLockManager) -> None:

    call_count = 0

    def fn(a: int) -> int:
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            e = OperationalError("mock deadlock error", None, None)
            raise MlflowException(message=e, error_code=TEMPORARILY_UNAVAILABLE) from e

        return a**2

    with mock.patch("mlflow.server.jobs.lock_manager.time.sleep") as mock_sleep:
        assert lock_mgr._guard_insert_race(fn, 2) == 4
        mock_sleep.assert_called()


def test_guard_insert_race_operational_error_retries_only_deadlock(
    lock_mgr: JobLockManager,
) -> None:

    call_count = 0

    def fn(a: int) -> int:
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            e = OperationalError("mock deadlock error", None, None)
            raise MlflowException(message=e, error_code=TEMPORARILY_UNAVAILABLE) from e

        base = BaseException("unique constraint failed")
        e = IntegrityError(None, None, base)
        raise MlflowException(message=e, error_code=BAD_REQUEST) from e

    with mock.patch("mlflow.server.jobs.lock_manager.time.sleep") as mock_sleep:
        assert lock_mgr._guard_insert_race(fn, 2) is None
        mock_sleep.assert_called_once()


def test_renew_scheduler_lease_fails_when_no_lease_exists(lock_mgr: JobLockManager) -> None:

    missing_scheduler_lease = SchedulerLease(lease_key="doesnt-exist", acquired_at=0, ttl_seconds=1)
    assert lock_mgr.renew_scheduler_lease(missing_scheduler_lease, ttl_seconds=1) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"lease_key": "wrong-key"},
        {"acquired_at": 1},
        {"ttl_seconds": 11},
        {"owner_token": "wrong-owner"},
    ],
    ids=["different_key", "different_acquired_at", "different_ttl", "different_owner"],
)
def test_renew_scheduler_lease_refused(
    lock_mgr: JobLockManager, changes: dict[str, str | int]
) -> None:
    patch_time_lock_mgr = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    with mock.patch(patch_time_lock_mgr, return_value=0) as mock_time:
        existing_lease = lock_mgr.acquire_scheduler_lease("lease-key", 10)
        assert existing_lease is not None
        caller_lease = replace(existing_lease, **changes)
        assert lock_mgr.renew_scheduler_lease(caller_lease, 10) is None

    mock_time.assert_called_once()


def test_scheduler_lease_with_null_owner_token(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:
    lease_key = "scheduler-with-null-owner"
    with job_store.ManagedSessionMaker(read_only=False) as session:
        session.add(SqlSchedulerLease(lease_key=lease_key, acquired_at=0, ttl_seconds=10))

    caller_lease = SchedulerLease(lease_key, 0, 10, "stale-owner")
    clock = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    with mock.patch(clock, return_value=5_000) as live_time:
        assert lock_mgr.renew_scheduler_lease(caller_lease, ttl_seconds=20) is None
        assert lock_mgr.acquire_scheduler_lease(lease_key, ttl_seconds=20) is None
        live_time.assert_called()

    with job_store.ManagedSessionMaker() as session:
        row = session.get(SqlSchedulerLease, lease_key)
        assert (row.acquired_at, row.ttl_seconds, row.owner_token) == (0, 10, None)

    with mock.patch(clock, return_value=10_000) as expiry_time:
        acquired = lock_mgr.acquire_scheduler_lease(lease_key, ttl_seconds=20)
        expiry_time.assert_called_once()

    assert acquired is not None
    assert acquired.owner_token
    assert acquired.owner_token != caller_lease.owner_token
    with job_store.ManagedSessionMaker() as session:
        row = session.get(SqlSchedulerLease, lease_key)
        assert row.acquired_at == acquired.acquired_at == 10_000
        assert row.ttl_seconds == acquired.ttl_seconds == 20
        assert row.owner_token == acquired.owner_token


def test_renew_scheduler_lease_granted_when_existing_lease_valid(lock_mgr: JobLockManager) -> None:

    patch_time_lock_mgr = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    with mock.patch(patch_time_lock_mgr, return_value=0) as mock_time:
        existing_lease = lock_mgr.acquire_scheduler_lease("lease-key", 10)
        assert existing_lease is not None
        mock_time.assert_called_once()

    with mock.patch(patch_time_lock_mgr, return_value=5) as renew_time:
        renewed_lease = lock_mgr.renew_scheduler_lease(existing_lease, 20)
        assert renewed_lease is not None
        assert renewed_lease.lease_key == existing_lease.lease_key
        assert renewed_lease.owner_token == existing_lease.owner_token
        assert renewed_lease.acquired_at == 5
        assert renewed_lease.ttl_seconds == 20
        renew_time.assert_called_once()

    with lock_mgr._session_maker(read_only=True) as session:
        updated_row = (
            session
            .query(SqlSchedulerLease)
            .filter(SqlSchedulerLease.lease_key == existing_lease.lease_key)
            .one()
        )

        assert updated_row.acquired_at == 5
        assert updated_row.ttl_seconds == 20
        assert updated_row.owner_token == existing_lease.owner_token


def test_renew_scheduler_lease_refused_when_existing_lease_expired(
    lock_mgr: JobLockManager,
) -> None:
    patch_time_lock_mgr = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    with mock.patch(patch_time_lock_mgr, return_value=0) as mock_time:
        existing_lease = lock_mgr.acquire_scheduler_lease("lease-key", 10)
        assert existing_lease is not None
        mock_time.assert_called_once()

    with mock.patch(patch_time_lock_mgr, return_value=10_000) as renew_time:
        assert lock_mgr.renew_scheduler_lease(existing_lease, 20) is None
        renew_time.assert_called_once()

    with lock_mgr._session_maker(read_only=True) as session:
        updated_row = (
            session
            .query(SqlSchedulerLease)
            .filter(SqlSchedulerLease.lease_key == existing_lease.lease_key)
            .one()
        )

        assert updated_row.acquired_at == 0
        assert updated_row.ttl_seconds == 10
        assert updated_row.owner_token == existing_lease.owner_token


def test_renew_scheduler_lease_works_once_with_original_lease(lock_mgr: JobLockManager) -> None:

    patch_time_lock_mgr = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    with mock.patch(patch_time_lock_mgr, return_value=0) as mock_time:
        existing_lease = lock_mgr.acquire_scheduler_lease("lease-key", 10)
        assert existing_lease is not None
        mock_time.assert_called_once()

    with mock.patch(patch_time_lock_mgr, return_value=5_000) as renew_time:
        renewed_lease = lock_mgr.renew_scheduler_lease(existing_lease, 20)
        assert renewed_lease is not None
        assert renewed_lease.acquired_at == 5_000
        assert lock_mgr.renew_scheduler_lease(existing_lease, 20) is None
        renew_time.assert_called_once()


def test_scheduler_lease_full_lifecycle(lock_mgr: JobLockManager) -> None:

    lease_key = "scheduler"
    ttl = 10
    patch_time = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"

    # 1. Replica A acquires the lease at T=0.
    with mock.patch(patch_time, return_value=0) as mock_t:
        lease_a = lock_mgr.acquire_scheduler_lease(lease_key, ttl_seconds=ttl)
        assert lease_a is not None
        assert lease_a.lease_key == lease_key
        mock_t.assert_called_once()

    # 2. Replica A renews within TTL at T=5s.
    with mock.patch(patch_time, return_value=5_000) as mock_t:
        lease_a = lock_mgr.renew_scheduler_lease(lease_a, ttl_seconds=ttl)
        assert lease_a is not None
        assert lease_a.acquired_at == 5_000
        mock_t.assert_called_once()

    # 3. Lease expires Replica B acquires the expired lease at T=16s.
    with mock.patch(patch_time, return_value=16_000) as mock_t:
        lease_b = lock_mgr.acquire_scheduler_lease(lease_key, ttl_seconds=ttl)
        assert lease_b is not None
        assert lease_b.acquired_at == 16_000
        assert lease_b.owner_token != lease_a.owner_token
        mock_t.assert_called_once()

    # 4. Replica A attempts renewal with its stale lease and fails
    assert lock_mgr.renew_scheduler_lease(lease_a, ttl_seconds=ttl) is None

    # 5. Replica B can still renew with its current lease.
    with mock.patch(patch_time, return_value=20_000) as mock_t:
        lease_b = lock_mgr.renew_scheduler_lease(lease_b, ttl_seconds=ttl)
        assert lease_b is not None
        assert lease_b.acquired_at == 20_000
        mock_t.assert_called_once()

    # 6. Verify final DB state matches Replica B's lease.
    with lock_mgr._session_maker() as session:
        row = (
            session.query(SqlSchedulerLease).filter(SqlSchedulerLease.lease_key == lease_key).one()
        )
        assert row.acquired_at == 20_000
        assert row.ttl_seconds == ttl


def test_acquire_scheduler_lease_succeeds_when_no_lease_exists(lock_mgr: JobLockManager) -> None:

    scheduler_lease = lock_mgr.acquire_scheduler_lease("scheduler-1", ttl_seconds=60)
    assert scheduler_lease.lease_key == "scheduler-1"
    assert scheduler_lease.ttl_seconds == 60


@pytest.mark.parametrize("invalid_ttl", [-1, 0], ids=["negative", "zero"])
def test_acquire_scheduler_lease_invalid_ttl(lock_mgr: JobLockManager, invalid_ttl: int) -> None:

    match = f"ttl_seconds must be greater than zero, got {invalid_ttl}"
    with pytest.raises(MlflowException, match=match):
        _ = lock_mgr.acquire_scheduler_lease("scheduler-1", ttl_seconds=invalid_ttl)


def test_acquire_scheduler_lease_fails_when_lease_held(lock_mgr: JobLockManager) -> None:

    # First call acquires
    scheduler_lease = lock_mgr.acquire_scheduler_lease("scheduler-1", ttl_seconds=60)
    assert scheduler_lease.lease_key == "scheduler-1"
    assert scheduler_lease.ttl_seconds == 60

    # Second call should fail
    assert lock_mgr.acquire_scheduler_lease("scheduler-1", ttl_seconds=60) is None


def test_multiple_scheduler_leases_can_coexist(lock_mgr: JobLockManager) -> None:

    scheduler_lease = lock_mgr.acquire_scheduler_lease("scheduler-1", ttl_seconds=60)
    assert scheduler_lease.lease_key == "scheduler-1"
    assert scheduler_lease.ttl_seconds == 60

    scheduler_lease = lock_mgr.acquire_scheduler_lease("scheduler-2", ttl_seconds=60)
    assert scheduler_lease.lease_key == "scheduler-2"
    assert scheduler_lease.ttl_seconds == 60

    # Both leases should be held
    assert lock_mgr.acquire_scheduler_lease("scheduler-1", ttl_seconds=60) is None
    assert lock_mgr.acquire_scheduler_lease("scheduler-2", ttl_seconds=60) is None


@pytest.mark.parametrize(
    ("attempt_delta_seconds", "expected"),
    [(5, False), (10, True), (11, True)],
    ids=["within_ttl", "at_ttl", "past_ttl"],
)
def test_acquire_scheduler_lease_when_a_lease_exists(
    lock_mgr: JobLockManager,
    attempt_delta_seconds: int,
    expected: bool,
) -> None:
    """Acquiring a job scheduler lock with an existing lease should fail when lease is valid and
    succeed when lease is expired.
    """

    lease_key = "scheduler-1"
    base_time = 1_000_000_000_000
    patch_time_lock_mgr = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"

    with mock.patch(patch_time_lock_mgr, return_value=base_time) as mock_time:
        scheduler_lease = lock_mgr.acquire_scheduler_lease("scheduler-1", ttl_seconds=10)
        assert scheduler_lease.lease_key == "scheduler-1"
        assert scheduler_lease.acquired_at == base_time
        assert scheduler_lease.ttl_seconds == 10
        mock_time.assert_called_once()

    new_time = base_time + (attempt_delta_seconds * 1000)
    with mock.patch(patch_time_lock_mgr, return_value=new_time) as mock_time:
        scheduler_lease = lock_mgr.acquire_scheduler_lease(lease_key, ttl_seconds=10)
        mock_time.assert_called_once()

    if expected:
        assert scheduler_lease.lease_key == "scheduler-1"
        assert scheduler_lease.acquired_at == new_time
        assert scheduler_lease.ttl_seconds == 10

        # Validate lease expiry updated when expected
        with lock_mgr._session_maker() as session:
            lock = (
                session
                .query(SqlSchedulerLease)
                .filter(SqlSchedulerLease.lease_key == lease_key)
                .one()
            )
            assert lock.acquired_at == new_time
            assert lock.ttl_seconds == 10

        # Validate new lease window when expected
        with mock.patch(patch_time_lock_mgr, return_value=(new_time + 1000)) as mock_time:
            assert lock_mgr.acquire_scheduler_lease(lease_key, ttl_seconds=10) is None
        mock_time.assert_called_once()
    else:
        assert scheduler_lease is None


def test_acquire_scheduler_lease_returns_none_on_concurrent_insert_race(
    lock_mgr: JobLockManager,
) -> None:

    base = BaseException("unique constraint failed")
    integrity_error = IntegrityError(None, None, base)
    with mock.patch.object(Session, "execute", side_effect=integrity_error) as mock_add:
        assert lock_mgr.acquire_scheduler_lease("scheduler", ttl_seconds=60) is None
        mock_add.assert_called_once()


def test_acquire_scheduler_lease_raises_non_integrity_errors(lock_mgr: JobLockManager) -> None:
    """Mock the session manager to raise a ValueError and ensure it is wrapped in an
    MlflowException
    """

    # Patching the get_current_time_millis call inside of the session context manager is the
    # easiest way to raise an arbitrary exception though it may not be the source.
    patch_time_lock_mgr = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    exception = ValueError("Non IntegrityError exception")

    with mock.patch(patch_time_lock_mgr, side_effect=exception) as mock_time:
        with pytest.raises(MlflowException, match="Non IntegrityError exception"):
            _ = lock_mgr.acquire_scheduler_lease("scheduler", ttl_seconds=60)
        mock_time.assert_called_once()


def test_acquire_scheduler_lease_returns_none_on_concurrent_insert_race_mock(
    lock_mgr: JobLockManager,
) -> None:

    # Insert the row so it exists in the DB
    lock_mgr.acquire_scheduler_lease("scheduler", ttl_seconds=60)

    # Mock only one_or_none to return None, simulating the race gap where
    # another replica committed after our SELECT but before our INSERT
    with mock.patch.object(Query, "one_or_none", return_value=None) as mock_one_or_none:
        assert lock_mgr.acquire_scheduler_lease("scheduler", ttl_seconds=60) is None
        mock_one_or_none.assert_called_once()


def test_acquire_exclusive_lock_succeeds_when_no_lock_exists(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job = job_store.create_job(job_name="test_job", params="{}", timeout=60.0)
    update_status = job_store.claim_job(job.job_id)
    assert update_status == JobUpdateStatus.APPLIED

    assert isinstance(lock_mgr.acquire_exclusive_lock("test-lock-key", job.job_id), JobLock)


def test_acquire_exclusive_lock_fails_when_live_job_holds_lock(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=60.0)
    job2 = job_store.create_job(job_name="job2", params="{}", timeout=60.0)

    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED

    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)
    assert lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id) is None


def test_acquire_exclusive_lock_evicts_stale_lock_terminal_job(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=60.0)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED
    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)
    job_store.report_job_result(job1.job_id, status=JobStatus.SUCCEEDED, result="done")

    job2 = job_store.create_job(job_name="job2", params="{}", timeout=60.0)
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED
    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id), JobLock)


def test_acquire_exclusive_lock_reacquires_own_valid_lock(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:
    """The same job_id reacquiring its own still-valid lock gets the held lock back, refreshed.

    This is the recovery path: a job keeps its lock while unfinished, is reset to PENDING, and
    re-claimed; the re-claimed run must resume ownership of its own lock rather than be refused.
    acquired_at is re-stamped so the recovered run gets a full staleness window instead of
    inheriting the pre-crash acquisition time (which could let the lock be stolen mid-run).
    """
    from mlflow.store.tracking.dbmodels.models import SqlJobLock

    job = job_store.create_job(job_name="job", params="{}", timeout=60.0)
    job_store.claim_job(job.job_id)

    first = lock_mgr.acquire_exclusive_lock("test-key", job.job_id)
    assert isinstance(first, JobLock)

    # Simulate a pre-crash acquisition in the past so the reacquire must refresh acquired_at rather
    # than inherit the stale timestamp.
    stale_acquired_at = first.acquired_at - 10_000
    with job_store.ManagedSessionMaker() as session:
        session.query(SqlJobLock).filter(SqlJobLock.lock_key == "test-key").update({
            SqlJobLock.acquired_at: stale_acquired_at
        })

    second = lock_mgr.acquire_exclusive_lock("test-key", job.job_id)
    assert isinstance(second, JobLock)
    assert second.lock_key == first.lock_key
    assert second.job_id == first.job_id
    # Refreshed forward to ~now, not left at the injected pre-crash time.
    assert second.acquired_at > stale_acquired_at
    assert second.acquired_at >= first.acquired_at


def test_acquire_exclusive_lock_evicts_stale_lock_terminal_job_for_same_job(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=60.0)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED
    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)
    job_store.report_job_result(job1.job_id, status=JobStatus.TIMEOUT, result=None)

    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)


def test_multiple_unique_locks_can_coexist(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=60.0)
    job2 = job_store.create_job(job_name="job2", params="{}", timeout=60.0)

    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED

    assert isinstance(lock_mgr.acquire_exclusive_lock("key-1", job1.job_id), JobLock)
    assert isinstance(lock_mgr.acquire_exclusive_lock("key-2", job2.job_id), JobLock)

    assert lock_mgr.acquire_exclusive_lock("key-1", job2.job_id) is None
    assert lock_mgr.acquire_exclusive_lock("key-2", job1.job_id) is None


def test_acquire_exclusive_lock_not_evicted_for_needs_recovery_job(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=60.0)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED

    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)
    job_store.mark_job_needs_recovery(job1.job_id)

    job2 = job_store.create_job(job_name="job2", params="{}", timeout=60.0)
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED
    assert lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id) is None


def test_aged_lock_can_be_taken_from_job_awaiting_recovery(job_store, lock_mgr):
    holder = job_store.create_job(job_name="holder", params="{}", timeout=60)
    contender = job_store.create_job(job_name="contender", params="{}", timeout=60)
    assert job_store.claim_job(holder.job_id) == JobUpdateStatus.APPLIED
    assert job_store.claim_job(contender.job_id) == JobUpdateStatus.APPLIED
    clock = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    with mock.patch(clock, return_value=1_000) as now:
        assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", holder.job_id), JobLock)
        now.assert_called()
    assert job_store.mark_job_needs_recovery(holder.job_id) == JobUpdateStatus.APPLIED

    with mock.patch(clock, return_value=71_000) as now:
        assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", contender.job_id), JobLock)
        now.assert_called()
    assert job_store.get_job(holder.job_id).status == JobStatus.NEEDS_RECOVERY


def test_managed_lock_requires_stop_confirmation(job_store, lock_mgr):
    holder = job_store.create_job(job_name="holder", params="{}", timeout=60)
    contender = job_store.create_job(job_name="contender", params="{}", timeout=60)
    assert job_store.claim_executor_job(holder.job_id, "old", 60, 60) == JobUpdateStatus.APPLIED
    assert isinstance(
        lock_mgr.acquire_exclusive_lock("key", holder.job_id, claim_id="old"), JobLock
    )
    assert job_store.claim_job(contender.job_id) == JobUpdateStatus.APPLIED
    with job_store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJobLock).filter_by(job_id=holder.job_id).update({
            SqlJobLock.acquired_at: 0
        })
    assert (
        job_store.mark_job_needs_recovery(holder.job_id, claim_id="old") == JobUpdateStatus.APPLIED
    )
    assert lock_mgr.acquire_exclusive_lock("key", contender.job_id) is None
    job_store.cancel_job(holder.job_id)
    assert job_store.delete_jobs(job_ids=[holder.job_id]) == []
    assert lock_mgr.acquire_exclusive_lock("key", contender.job_id) is None
    assert (
        job_store.claim_executor_recovery(holder.job_id, "old", "new", 60)
        == JobUpdateStatus.APPLIED
    )
    assert (
        job_store.finish_executor_job(holder.job_id, "old", JobStatus.CANCELED, stopped=True)
        == JobUpdateStatus.WRONG_STATE
    )
    assert lock_mgr.acquire_exclusive_lock("key", contender.job_id) is None
    assert (
        job_store.finish_executor_job(holder.job_id, "new", JobStatus.CANCELED, stopped=True)
        == JobUpdateStatus.APPLIED
    )
    assert isinstance(lock_mgr.acquire_exclusive_lock("key", contender.job_id), JobLock)


def test_acquire_exclusive_lock_held_by_deleted_job_cascade_failure_raises(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:
    """The logic in the lock acquisition method assumes the job_id belongs to an existing
    job and does not account for cascade failures. If the job_id for referenced by the lock
    doesnt exist, the method will raise when the job is not found.
    """

    lock_key = "orphan-key"
    job_id = "job-that-got-deleted"

    # Insert an orphaned lock row with FK enforcement off to simulate a cascade failure
    with job_store.engine.connect() as conn:
        conn.execute(sqlalchemy.text("PRAGMA foreign_keys = OFF"))
        conn.execute(
            sqlalchemy.text(
                "INSERT INTO job_locks (lock_key, job_id, acquired_at) VALUES (:key, :id, :at)"
            ),
            {"key": lock_key, "id": job_id, "at": get_current_time_millis()},
        )
        conn.commit()

    # Call with same job_id
    with pytest.raises(MlflowException, match="No row was found when one was required"):
        _ = lock_mgr.acquire_exclusive_lock(lock_key, job_id)

    # Call with different job_id
    with pytest.raises(MlflowException, match="No row was found when one was required"):
        _ = lock_mgr.acquire_exclusive_lock(lock_key, "different-job-id")


def test_acquire_exclusive_lock_with_no_timeout_and_active_lease_fails(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=None)
    assert job_store.claim_job(job1.job_id, lease_duration=3600.0) == JobUpdateStatus.APPLIED
    with pytest.raises(MlflowException, match="Exclusive job locks require non-null timeout."):
        _ = lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id)


def test_acquire_exclusive_lock_fails_when_no_lease_and_non_terminal_job(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=1000)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED
    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)

    job2 = job_store.create_job(job_name="job2", params="{}", timeout=1000)
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED
    assert lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id) is None


def test_acquire_exclusive_lock_granted_when_no_lease_and_holding_job_terminal(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=1000)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED
    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)

    job_store.finish_job(job1.job_id, "Job 1 finished")

    job2 = job_store.create_job(job_name="job2", params="{}", timeout=1000)
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED
    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id), JobLock)


def test_acquire_exclusive_lock_integrity_error_unique_job_ids_returns_false(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:
    """
    Two different jobs race to acquire the same lock. The loser receives
    False so it can mark the job as CANCELED.
    """

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=1000)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED
    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)

    job2 = job_store.create_job(job_name="job2", params="{}", timeout=1000)
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED

    original_one_or_none = Query.one_or_none
    call_count = 0

    def patched_one_or_none(self, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return None
        return original_one_or_none(self, *args, **kwargs)

    # Patch one_or_none so the first call returns None to simulate a race condition
    with mock.patch.object(
        Query, "one_or_none", side_effect=patched_one_or_none, autospec=True
    ) as mock_one_or_none:
        assert lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id) is None
        mock_one_or_none.assert_called_once()


def test_acquire_exclusive_lock_reraises_non_integrity_mlflow_exception(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=1000)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED

    non_integrity_error = RuntimeError("not integrity")

    with mock.patch.object(
        Query, "one_or_none", side_effect=non_integrity_error
    ) as mock_one_or_none:
        with pytest.raises(MlflowException, match="not integrity"):
            lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id)
        mock_one_or_none.assert_called_once()


def test_acquire_exclusive_lock_evicts_stale_lock_timeout_exceeded(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:
    base_time = 1_000_000_000_000
    patch_time_jobstore = "mlflow.store.jobs.sqlalchemy_store.get_current_time_millis"
    patch_time_lock_mgr = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    timeout = 60.0
    shared_job_lock = "shared-key"

    with mock.patch(patch_time_jobstore, return_value=base_time):
        job1 = job_store.create_job(job_name="job1", params="{}", timeout=timeout)
        assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED

    with mock.patch(patch_time_lock_mgr, return_value=base_time):
        assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)

    # 115% of timeout + 1 ms
    time_after_timeout = base_time + int(timeout * 1.15 * 1_000) + 1

    with mock.patch(patch_time_jobstore, return_value=time_after_timeout):
        job2 = job_store.create_job(job_name="job2", params="{}", timeout=timeout)
        assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED

    with mock.patch(patch_time_lock_mgr, return_value=time_after_timeout):
        assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id), JobLock)

    with lock_mgr._session_maker() as session:
        new_lock = (
            session.query(SqlJobLock).filter(SqlJobLock.lock_key == shared_job_lock).one_or_none()
        )

        assert new_lock is not None
        assert new_lock.lock_key == shared_job_lock
        assert new_lock.job_id == job2.job_id


def test_acquire_exclusive_lock_fails_when_job_not_timed_out_but_lease_has_expired(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:
    base_time = 1_000_000_000_000
    patch_time_jobstore = "mlflow.store.jobs.sqlalchemy_store.get_current_time_millis"
    patch_time_lock_mgr = "mlflow.server.jobs.lock_manager.get_current_time_millis"

    with mock.patch(patch_time_jobstore, return_value=base_time):
        job1 = job_store.create_job(job_name="job1", params="{}", timeout=60.0)
        assert job_store.claim_job(job1.job_id, lease_duration=10.0) == JobUpdateStatus.APPLIED

    with mock.patch(patch_time_lock_mgr, return_value=base_time):
        assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)

    # Advance past lease expiry but still within timeout
    after_lease = base_time + 11_000

    with mock.patch(patch_time_jobstore, return_value=after_lease):
        job2 = job_store.create_job(job_name="job2", params="{}", timeout=60.0)
        assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED

    with mock.patch(patch_time_lock_mgr, return_value=after_lease):
        assert lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id) is None


@pytest.mark.parametrize(
    ("lease_duration", "timeout", "time_delta", "acquisition_expected"),
    [
        (None, None, 0, False),
        (11.5, None, 11_500, False),
        (None, 10.0, 11_500, False),
        (11.5, 10.0, 11_500, False),
        (11.5, None, 12_000, False),
        (None, 10.0, 12_000, True),
        (11.5, 10.0, 12_000, True),
        (11.5, 20.0, 12_000, False),
        (20.0, 10.0, 12_000, True),
    ],
    ids=[
        "no_lease_or_timeout_is_valid",
        "valid_lease_no_timeout_is_valid",
        "no_lease_valid_timeout_is_valid",
        "valid_lease_valid_timeout_is_valid",
        "expired_lease_no_timeout_is_valid",
        "no_lease_expired_timeout_is_not_valid",
        "expired_lease_expired_timeout_is_not_valid",
        "expired_lease_valid_timeout_is_valid",
        "valid_lease_expired_timeout_is_not_valid",
    ],
)
def test_acquire_exclusive_lock_lease_and_timeout_interleaving(
    job_store: SqlAlchemyJobStore,
    lock_mgr: JobLockManager,
    lease_duration: float | None,
    timeout: float | None,
    time_delta: int,
    acquisition_expected: bool,
) -> None:

    base_time = 1_000_000_000_000
    patch_time_lock_mgr = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    patch_time_jobstore = "mlflow.store.jobs.sqlalchemy_store.get_current_time_millis"

    job1_timeout = 1000
    if timeout is not None:
        job1_timeout = timeout

    with mock.patch(patch_time_jobstore, return_value=base_time):
        job1 = job_store.create_job(job_name="job-name-1", params="{}", timeout=job1_timeout)
        assert job_store.claim_job(job1.job_id, lease_duration) == JobUpdateStatus.APPLIED

    with mock.patch(patch_time_lock_mgr, return_value=base_time):
        assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)

    check_time = base_time + time_delta
    with mock.patch(patch_time_jobstore, return_value=check_time):
        job2 = job_store.create_job(job_name="job-name-2", params="{}", timeout=timeout)
        assert job_store.claim_job(job2.job_id, lease_duration) == JobUpdateStatus.APPLIED

    with mock.patch(patch_time_lock_mgr, return_value=check_time):
        if timeout is None:
            match = "Exclusive job locks require non-null timeout."
            with pytest.raises(MlflowException, match=match):
                _ = lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id)
        elif acquisition_expected:
            assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id), JobLock)
        else:
            assert lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id) is None


@pytest.mark.parametrize(
    ("job_status", "acquisition_expected"),
    [
        (JobStatus.PENDING, True),
        (JobStatus.RUNNING, False),
        (JobStatus.SUCCEEDED, True),
        (JobStatus.FAILED, True),
        (JobStatus.TIMEOUT, True),
        (JobStatus.CANCELED, False),
        (JobStatus.NEEDS_RECOVERY, False),
    ],
)
def test_acquire_exclusive_lock_valid_status_values(
    job_store: SqlAlchemyJobStore,
    lock_mgr: JobLockManager,
    job_status: JobStatus,
    acquisition_expected: bool,
) -> None:

    job1 = job_store.create_job(job_name="job-name-1", params="{}", timeout=1000)
    assert job_store.claim_job(job1.job_id, 1000) == JobUpdateStatus.APPLIED
    assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id), JobLock)

    job2 = job_store.create_job(job_name="job-name-2", params="{}", timeout=1000)
    with lock_mgr._session_maker(read_only=False) as session:
        result = session.execute(
            update(SqlJob).filter(SqlJob.id == job1.job_id).values(status=job_status.to_int())
        )
        assert result.rowcount != 0

    if acquisition_expected:
        assert isinstance(lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id), JobLock)
    else:
        assert lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id) is None


def test_acquire_exclusive_lock_valid_null_timeout_raises(
    job_store: SqlAlchemyJobStore,
    lock_mgr: JobLockManager,
) -> None:

    job = job_store.create_job(job_name="job-name-1", params="{}", timeout=None)
    assert job_store.claim_job(job.job_id, 1000) == JobUpdateStatus.APPLIED

    with pytest.raises(MlflowException, match="Exclusive job locks require non-null timeout."):
        _ = lock_mgr.acquire_exclusive_lock("shared-key", job.job_id)


def test_release_exclusive_lock_deletes_lock_row(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job = job_store.create_job(job_name="job", params="{}", timeout=60.0)
    assert job_store.claim_job(job.job_id) == JobUpdateStatus.APPLIED

    job_lock = lock_mgr.acquire_exclusive_lock("test-key", job.job_id)
    assert isinstance(job_lock, JobLock)

    lock_mgr.release_exclusive_lock(job_lock)

    with lock_mgr._session_maker(read_only=True) as session:
        row = session.query(SqlJobLock).filter(SqlJobLock.lock_key == "test-key").one_or_none()
        assert row is None


def test_release_exclusive_lock_is_idempotent(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job = job_store.create_job(job_name="job", params="{}", timeout=60.0)
    assert job_store.claim_job(job.job_id) == JobUpdateStatus.APPLIED

    job_lock = lock_mgr.acquire_exclusive_lock("test-key", job.job_id)
    assert isinstance(job_lock, JobLock)

    lock_mgr.release_exclusive_lock(job_lock)
    lock_mgr.release_exclusive_lock(job_lock)

    with lock_mgr._session_maker(read_only=True) as session:
        row = session.query(SqlJobLock).filter(SqlJobLock.lock_key == "test-key").one_or_none()
        assert row is None


def test_release_exclusive_lock_allows_reacquisition(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=60.0)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED

    lock1 = lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id)
    assert isinstance(lock1, JobLock)

    lock_mgr.release_exclusive_lock(lock1)

    job2 = job_store.create_job(job_name="job2", params="{}", timeout=60.0)
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED

    lock2 = lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id)
    assert isinstance(lock2, JobLock)
    assert lock2.job_id == job2.job_id


def test_release_exclusive_lock_does_not_delete_other_jobs_lock(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=60.0)
    job2 = job_store.create_job(job_name="job2", params="{}", timeout=60.0)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED

    lock1 = lock_mgr.acquire_exclusive_lock("shared-key", job1.job_id)
    assert isinstance(lock1, JobLock)

    job_store.report_job_result(job1.job_id, status=JobStatus.SUCCEEDED, result="done")
    lock2 = lock_mgr.acquire_exclusive_lock("shared-key", job2.job_id)
    assert isinstance(lock2, JobLock)

    # Job1 tries to release with its stale JobLock — should not affect job2's lock
    lock_mgr.release_exclusive_lock(lock1)

    with lock_mgr._session_maker(read_only=True) as session:
        row = session.query(SqlJobLock).filter(SqlJobLock.lock_key == "shared-key").one()
        assert row.job_id == job2.job_id


def test_release_exclusive_lock_no_op_with_wrong_lock_key(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job = job_store.create_job(job_name="job", params="{}", timeout=60.0)
    assert job_store.claim_job(job.job_id) == JobUpdateStatus.APPLIED

    job_lock = lock_mgr.acquire_exclusive_lock("real-key", job.job_id)
    assert isinstance(job_lock, JobLock)

    fake_lock = JobLock(
        lock_key="wrong-key", job_id=job_lock.job_id, acquired_at=job_lock.acquired_at
    )
    lock_mgr.release_exclusive_lock(fake_lock)

    with lock_mgr._session_maker(read_only=True) as session:
        row = session.query(SqlJobLock).filter(SqlJobLock.lock_key == "real-key").one_or_none()
        assert row is not None


def test_release_exclusive_lock_no_op_with_wrong_job_id(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job = job_store.create_job(job_name="job", params="{}", timeout=60.0)
    assert job_store.claim_job(job.job_id) == JobUpdateStatus.APPLIED

    job_lock = lock_mgr.acquire_exclusive_lock("test-key", job.job_id)
    assert isinstance(job_lock, JobLock)

    fake_lock = JobLock(
        lock_key=job_lock.lock_key, job_id="wrong-id", acquired_at=job_lock.acquired_at
    )
    lock_mgr.release_exclusive_lock(fake_lock)

    with lock_mgr._session_maker(read_only=True) as session:
        row = session.query(SqlJobLock).filter(SqlJobLock.lock_key == "test-key").one_or_none()
        assert row is not None


def test_release_exclusive_lock_no_op_with_wrong_acquired_at(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job = job_store.create_job(job_name="job", params="{}", timeout=60.0)
    assert job_store.claim_job(job.job_id) == JobUpdateStatus.APPLIED

    job_lock = lock_mgr.acquire_exclusive_lock("test-key", job.job_id)
    assert isinstance(job_lock, JobLock)

    fake_lock = JobLock(lock_key=job_lock.lock_key, job_id=job_lock.job_id, acquired_at=0)
    lock_mgr.release_exclusive_lock(fake_lock)

    with lock_mgr._session_maker(read_only=True) as session:
        row = session.query(SqlJobLock).filter(SqlJobLock.lock_key == "test-key").one_or_none()
        assert row is not None


def test_release_exclusive_lock_does_not_affect_other_lock_keys(
    job_store: SqlAlchemyJobStore, lock_mgr: JobLockManager
) -> None:

    job1 = job_store.create_job(job_name="job1", params="{}", timeout=60.0)
    job2 = job_store.create_job(job_name="job2", params="{}", timeout=60.0)
    assert job_store.claim_job(job1.job_id) == JobUpdateStatus.APPLIED
    assert job_store.claim_job(job2.job_id) == JobUpdateStatus.APPLIED

    lock1 = lock_mgr.acquire_exclusive_lock("key-1", job1.job_id)
    lock2 = lock_mgr.acquire_exclusive_lock("key-2", job2.job_id)
    assert isinstance(lock1, JobLock)
    assert isinstance(lock2, JobLock)

    lock_mgr.release_exclusive_lock(lock1)

    with lock_mgr._session_maker(read_only=True) as session:
        row1 = session.query(SqlJobLock).filter(SqlJobLock.lock_key == "key-1").one_or_none()
        row2 = session.query(SqlJobLock).filter(SqlJobLock.lock_key == "key-2").one_or_none()
        assert row1 is None
        assert row2 is not None
