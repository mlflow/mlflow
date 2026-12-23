"""Lock coordination for multi-replica job execution."""

import logging
import random
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import ParamSpec, TypeVar

from sqlalchemy import Update, and_, delete, insert, join, or_, select, update
from sqlalchemy.exc import IntegrityError

from mlflow.entities._job_status import JobStatus
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import TEMPORARILY_UNAVAILABLE, ErrorCode
from mlflow.store.db.db_types import MSSQL, MYSQL, POSTGRES, SQLITE
from mlflow.store.db.utils import get_current_time_millis_expression
from mlflow.store.jobs._scheduler_lease import lock_scheduler_lease
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.store.tracking.dbmodels.models import SqlJob, SqlJobLock, SqlSchedulerLease
from mlflow.utils.time import get_current_time_millis

_logger = logging.getLogger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")
_JOB_LOCK_ACQUISITION_MAX_DEADLOCK_RETRIES = 2
_SUPPORTED_DRIVERS = {"pymysql", "psycopg2", "pymssql", "pysqlite"}


def _check_time_drift_and_log(app_now_millis: int, db_now_millis: int) -> None:
    """
    Compare the application clock with the database clock and log a warning if the difference is
    more than 1 second.

    Args:
        app_now_millis: Current application clock time in milliseconds since the Unix epoch.
        db_now_millis: Current database clock time in milliseconds since the Unix epoch.
    """

    drift = app_now_millis - db_now_millis
    if abs(drift) > 1000:
        _logger.warning("Time drift > 1s detected APP_time - DB_time = %d ms", drift)


@dataclass(frozen=True)
class SchedulerLease:
    lease_key: str
    acquired_at: int
    ttl_seconds: int
    owner_token: str | None = None


@dataclass(frozen=True)
class JobLock:
    lock_key: str
    job_id: str
    acquired_at: int


class JobLockManager:
    """
    Manages scheduler lease and job lock coordination for multi-replica
    MLflow deployments.

    Uses the ``scheduler_leases`` and ``job_locks`` tables with a
    SQLAlchemy session factory from a ``SqlAlchemyJobStore``.

    Example usage::

        lock_mgr = JobLockManager(job_store)

        # Acquire scheduler lease
        scheduler_lease = lock_mgr.acquire_scheduler_lease("scheduler", ttl_seconds=90)
        if scheduler_lease is not None:
            # This replica holds the scheduler lease.
            ...

            # Renew scheduler lease
            renewed_lease = lock_mgr.renew_scheduler_lease(scheduler_lease, ttl_seconds=90)
            if renewed_lease is not None:
                # This replica still holds the scheduler lease.
                ...

        # Acquire exclusive lock
        exclusive_lock = lock_mgr.acquire_exclusive_lock("exp-123:hash", "job-456")
        if exclusive_lock:
            try:
                # ... do work ...
    """

    def __init__(self, job_store: SqlAlchemyJobStore):
        self._job_store = job_store
        self.db_type = job_store.db_type
        self._session_maker = job_store.ManagedSessionMaker

    def _guard_insert_race(
        self, fn: Callable[_P, _R], *args: _P.args, **kwargs: _P.kwargs
    ) -> _R | None:
        """
        Call ``fn`` and return ``None`` if a unique constraint violation occurs.

        MySQL can raise a deadlock ``OperationalError`` instead of an ``IntegrityError`` when
        two replicas try to insert at the same time. This method tries deadlocks again with
        exponential backoff, up to ``_JOB_LOCK_ACQUISITION_MAX_DEADLOCK_RETRIES`` times.

        Args:
            fn: The function to call.
            *args: Positional arguments for ``fn``.
            **kwargs: Keyword arguments for ``fn``.

        Returns:
            The return value of ``fn``, or ``None`` on a unique constraint violation.
        """

        deadlock_error_code = ErrorCode.Name(TEMPORARILY_UNAVAILABLE)
        for attempt in range(_JOB_LOCK_ACQUISITION_MAX_DEADLOCK_RETRIES + 1):
            try:
                return fn(*args, **kwargs)
            except MlflowException as e:
                # ManagedSessionMaker wraps all SQLAlchemy exceptions in MlflowException.
                # An IntegrityError can occur at startup when two replicas both find no
                # existing row and race to insert the same lease key.
                if isinstance(e.__cause__, IntegrityError):
                    _logger.debug(
                        "Lease/Lock acquisition denied. A concurrent insert conflict occurred."
                    )
                    return None

                # MySQL may throw an OperationalError when replicas race to insert a new lock
                # instead of an IntegrityError. Raise if error is not a deadlock else retry.
                is_deadlock = e.error_code == deadlock_error_code and "deadlock" in str(e).lower()
                if not is_deadlock or attempt >= _JOB_LOCK_ACQUISITION_MAX_DEADLOCK_RETRIES:
                    raise

                # Exponential backoff with jitter, matching `_try_insert_tags`.
                sleep_duration = (2**attempt) - 1
                sleep_duration += random.uniform(0, 1)
                time.sleep(sleep_duration)

    def renew_scheduler_lease(
        self, scheduler_lease: SchedulerLease, ttl_seconds: int
    ) -> SchedulerLease | None:
        """
        Renew an existing scheduler lease. Lease renewal is best effort.

        Returns an updated lease with the same ownership token if the row still
        matches and has not expired. An expired lease must be acquired again
        with a new token so it cannot make a stale consumer eligible again.

        .. important::
            Callers must use the returned ``SchedulerLease`` for all subsequent
            operations. The original object becomes invalid after renewal because
            ``acquired_at`` and ``ttl_seconds`` change.

            Lease renewal is best effort. In the case of sub-millisecond lease
            renewal requests with the same ttl, there is no "renewal" and the
            retuned SchedulerLease will have the same values as the original
            lease.

        Args:
            scheduler_lease: The current lease that proves the caller holds it.
            ttl_seconds: Time-to-live for the renewed lease, in seconds.
                Must be greater than zero.

        Returns:
            A new ``SchedulerLease`` on success. ``None`` if the caller no
            longer holds the lease.

        Raises:
            MlflowException: If ``ttl_seconds`` is zero or negative.
        """

        if ttl_seconds <= 0:
            raise MlflowException.invalid_parameter_value(
                f"ttl_seconds must be greater than zero, got {ttl_seconds}"
            )

        with self._session_maker(read_only=False) as session:
            row = lock_scheduler_lease(session, self.db_type, scheduler_lease.lease_key)
            if row is None or scheduler_lease != SchedulerLease(
                row.lease_key, row.acquired_at, row.ttl_seconds, row.owner_token
            ):
                return None

            app_now_millis = get_current_time_millis()
            db_now = session.execute(
                select(get_current_time_millis_expression(self.db_type, wall_clock=True))
            ).scalar_one()
            if db_now >= row.acquired_at + row.ttl_seconds * 1000:
                return None

            row.acquired_at = int(db_now)
            row.ttl_seconds = ttl_seconds
            _check_time_drift_and_log(app_now_millis, row.acquired_at)
            return SchedulerLease(row.lease_key, row.acquired_at, row.ttl_seconds, row.owner_token)

    def _acquire_scheduler_lease(self, lease_key: str, ttl_seconds: int) -> SchedulerLease | None:

        with self._session_maker(read_only=False) as session:
            app_now_millis = get_current_time_millis()
            db_now = get_current_time_millis_expression(self.db_type, wall_clock=True)
            filter_args = (
                SqlSchedulerLease.lease_key == lease_key,
                SqlSchedulerLease.acquired_at + (SqlSchedulerLease.ttl_seconds * 1000) <= db_now,
            )

            update_values = {
                SqlSchedulerLease.acquired_at: db_now,
                SqlSchedulerLease.ttl_seconds: ttl_seconds,
                SqlSchedulerLease.owner_token: str(uuid.uuid4()),
            }

            rows_updated = (
                session
                .query(SqlSchedulerLease)
                .filter(*filter_args)
                .update(update_values, synchronize_session=False)
            )

            if rows_updated > 0:
                new_lease = (
                    session
                    .query(SqlSchedulerLease)
                    .filter(SqlSchedulerLease.lease_key == lease_key)
                    .one()
                )
                _check_time_drift_and_log(app_now_millis, new_lease.acquired_at)

                return SchedulerLease(
                    lease_key=new_lease.lease_key,
                    acquired_at=new_lease.acquired_at,
                    ttl_seconds=new_lease.ttl_seconds,
                    owner_token=new_lease.owner_token,
                )

            existing = (
                session
                .query(SqlSchedulerLease)
                .filter(SqlSchedulerLease.lease_key == lease_key)
                .one_or_none()
            )

            if existing is None:
                insert_values = {SqlSchedulerLease.lease_key: lease_key, **update_values}
                session.execute(insert(SqlSchedulerLease).values(insert_values))

                new_lease = (
                    session
                    .query(SqlSchedulerLease)
                    .filter(SqlSchedulerLease.lease_key == lease_key)
                    .one()
                )
                _check_time_drift_and_log(app_now_millis, new_lease.acquired_at)

                return SchedulerLease(
                    lease_key=new_lease.lease_key,
                    acquired_at=new_lease.acquired_at,
                    ttl_seconds=new_lease.ttl_seconds,
                    owner_token=new_lease.owner_token,
                )

        _logger.debug("Scheduler lease denied, a valid lease exists.")
        return None

    def acquire_scheduler_lease(self, lease_key: str, ttl_seconds: int) -> SchedulerLease | None:
        """
        Acquire the scheduler lease for this replica.

        The method uses ``lease_key`` to identify the lease in the database.

        If no lease exists, or the existing lease has expired, this method acquires
        a new lease and returns a ``SchedulerLease``.

        If a valid lease already exists, this method returns ``None`` without acquiring
        a lease.

        Args:
            lease_key: The key that identifies this scheduler lease in the database.
            ttl_seconds: The duration of the lease in seconds. Must be greater than zero.

        Returns:
            SchedulerLease if this replica now holds the lease. None otherwise.

        Raises:
            MlflowException: Invalid ttl_seconds value.
        """

        if ttl_seconds <= 0:
            raise MlflowException.invalid_parameter_value(
                f"ttl_seconds must be greater than zero, got {ttl_seconds}"
            )

        return self._guard_insert_race(
            fn=self._acquire_scheduler_lease,
            lease_key=lease_key,
            ttl_seconds=ttl_seconds,
        )

    def _stale_lock_update_statement(self, lock_key: str, job_id: str) -> Update:
        """
        Build an UPDATE statement that replaces a stale lock with a new one.

        The statement joins ``job_locks`` to ``jobs`` and updates the lock row only if the lock
        matches ``lock_key`` AND one of these conditions is true:

        - The job status is PENDING, SUCCEEDED, FAILED, or TIMEOUT. CANCELED is intentionally
          excluded: a job canceled through the store flips to CANCELED immediately, but its worker
          is still forwarding the cancellation to the executor and only releases the lock in its
          ``finally`` block, so treating CANCELED as stale here would let a second same-key job
          start while the canceled job's backend work is still stopping. RUNNING and NEEDS_RECOVERY
          are also excluded.
        - The job has a timeout and the lock age exceeds 115% of that timeout.

        If neither condition is true, the statement updates zero rows.

        Each database dialect uses a different UPDATE syntax:

        - PostgreSQL / MSSQL: ``UPDATE ... FROM`` (single atomic statement).
        - MySQL: ``UPDATE ... JOIN`` (single atomic statement).
        - SQLite: ``UPDATE ... WHERE IN (subquery)`` (not atomic; test use only).

        Args:
            lock_key: The lock row to target.
            job_id: The new job ID to write into the lock row.

        Returns:
            A SQLAlchemy ``Update`` statement. The caller must execute it in a session and inspect
            ``result.rowcount``.

        Raises:
            MlflowException: If ``self.db_type`` is not a supported dialect.
        """

        now = get_current_time_millis_expression(self.db_type)

        job_has_timed_out = and_(
            SqlJob.timeout.is_not(None),
            SqlJobLock.acquired_at + (SqlJob.timeout * 1000 * 1.15) < now,
        )
        eligible_status = [
            JobStatus.PENDING.to_int(),
            JobStatus.SUCCEEDED.to_int(),
            JobStatus.FAILED.to_int(),
            JobStatus.TIMEOUT.to_int(),
        ]
        job_has_timed_out_or_status_is_eligible = or_(
            job_has_timed_out, SqlJob.status.in_(eligible_status)
        )

        filter_args = (
            SqlJobLock.lock_key == lock_key,
            SqlJob.claim_id.is_(None),
            job_has_timed_out_or_status_is_eligible,
        )

        update_values = {
            SqlJobLock.acquired_at: now,
            SqlJobLock.job_id: job_id,
        }

        if self.db_type in {POSTGRES, MSSQL}:
            return (
                update(SqlJobLock)
                .where(SqlJobLock.job_id == SqlJob.id)
                .filter(*filter_args)
                .values(update_values)
            )

        if self.db_type == MYSQL:
            return (
                update(join(SqlJobLock, SqlJob, SqlJobLock.job_id == SqlJob.id))
                .filter(*filter_args)
                .values(update_values)
            )

        if self.db_type == SQLITE:
            # Use subquery for sqlite even though it is not atomic.
            # This branch is used for unit tests and does not need to support
            # atomic updates
            eligible_lock_subquery = (
                select(SqlJobLock.lock_key)
                .join(SqlJob, SqlJobLock.job_id == SqlJob.id)
                .filter(*filter_args)
            ).scalar_subquery()

            lock_key_matches_and_is_eligible = and_(
                SqlJobLock.lock_key == lock_key, SqlJobLock.lock_key.in_(eligible_lock_subquery)
            )

            return update(SqlJobLock).filter(lock_key_matches_and_is_eligible).values(update_values)

        raise MlflowException.invalid_parameter_value(f"Unsupported db type: {self.db_type}")

    def _acquire_exclusive_lock(
        self, lock_key: str, job_id: str, claim_id: str | None = None
    ) -> JobLock | None:
        app_now_millis = get_current_time_millis()

        with self._session_maker(read_only=False) as session:
            if claim_id is not None:
                # Serialize acquisition with recovery and finalization of this claim.
                self._job_store._lock_job_before_clock_check(session, job_id)
                guarded = session.execute(
                    update(SqlJob)
                    .where(
                        SqlJob.id == job_id,
                        SqlJob.claim_id == claim_id,
                        SqlJob.status == JobStatus.RUNNING.to_int(),
                        SqlJob.lease_expires_at
                        > get_current_time_millis_expression(self.db_type, wall_clock=True),
                    )
                    .values(claim_id=claim_id)
                )
                if guarded.rowcount == 0:
                    return None
            calling_job: SqlJob = session.query(SqlJob).filter(SqlJob.id == job_id).one()
            if calling_job.claim_id != claim_id:
                return None
            if calling_job.timeout is None and claim_id is None:
                raise MlflowException.invalid_parameter_value(
                    "Exclusive job locks require non-null timeout."
                )

            statement = self._stale_lock_update_statement(lock_key, job_id)
            result = session.execute(statement)

            if result.rowcount > 0:
                reacquired_lock = (
                    session.query(SqlJobLock).filter(SqlJobLock.lock_key == lock_key).one()
                )
                _check_time_drift_and_log(app_now_millis, reacquired_lock.acquired_at)

                return JobLock(
                    lock_key=reacquired_lock.lock_key,
                    job_id=reacquired_lock.job_id,
                    acquired_at=reacquired_lock.acquired_at,
                )

            existing_lock = (
                session.query(SqlJobLock).filter(SqlJobLock.lock_key == lock_key).one_or_none()
            )
            if existing_lock is None:
                insert_values = {
                    SqlJobLock.lock_key: lock_key,
                    SqlJobLock.acquired_at: get_current_time_millis_expression(self.db_type),
                    SqlJobLock.job_id: job_id,
                }
                session.execute(insert(SqlJobLock).values(insert_values))

                new_lock = session.query(SqlJobLock).filter(SqlJobLock.lock_key == lock_key).one()
                _check_time_drift_and_log(app_now_millis, new_lock.acquired_at)

                return JobLock(
                    lock_key=new_lock.lock_key,
                    job_id=new_lock.job_id,
                    acquired_at=new_lock.acquired_at,
                )

            # Refresh a same-job lock, including one retained by a legacy requeue. Managed
            # recovery keeps the lock during reattachment and releases it before requeuing.
            if existing_lock.job_id == job_id:
                session.execute(
                    update(SqlJobLock)
                    .where(SqlJobLock.lock_key == lock_key)
                    .values(acquired_at=get_current_time_millis_expression(self.db_type))
                )
                refreshed_lock = (
                    session.query(SqlJobLock).filter(SqlJobLock.lock_key == lock_key).one()
                )
                _check_time_drift_and_log(app_now_millis, refreshed_lock.acquired_at)
                return JobLock(
                    lock_key=refreshed_lock.lock_key,
                    job_id=refreshed_lock.job_id,
                    acquired_at=refreshed_lock.acquired_at,
                )

            _logger.debug("Job lock acquisition denied. A valid lock exists.")
            return None

    def acquire_exclusive_lock(
        self, lock_key: str, job_id: str, *, claim_id: str | None = None
    ) -> JobLock | None:
        """
        Creates an exclusive job lock from ``lock_key`` and ``job_id``.

        Returns ``JobLock`` if no lock exists, the existing legacy lock is stale, or the same
        ``job_id`` is reacquiring its own lock.

        Returns ``None`` if another job holds the lock or the caller no longer owns its claim.

        NOTE:
            This method cleans up stale locks only when a new acquisition
            targets the same lock_key. It does not remove stale rows for
            other keys. Each lock_key persists as a unique row in the
            ``job_locks`` table until it is manually deleted.

        Args:
            lock_key: Framework-computed key
            job_id: The job ID trying to acquire this lock. Must belong
                to an existing ``SqlJob``
            claim_id: The active executor claim, or None for a legacy job.

        Raises:
            MlflowException: A legacy calling job has no timeout.
        """

        return self._guard_insert_race(
            fn=self._acquire_exclusive_lock,
            lock_key=lock_key,
            job_id=job_id,
            **({"claim_id": claim_id} if claim_id is not None else {}),
        )

    def release_exclusive_lock(self, job_lock: JobLock) -> None:
        """
        Delete the lock row that matches all fields of ``job_lock``.

        The method matches ``lock_key``, ``job_id``, and ``acquired_at`` against the database row.
        If all three fields match, the row is deleted. If any field does not match, or the row
        does not exist, the method does nothing.

        This makes the operation safe against concurrent re-acquisition: if another job acquired
        the lock before this call, the DELETE does not affect the new lock.

        Args:
            job_lock: The lock to release. Must be a ``JobLock`` that was returned by
            ``acquire_exclusive_lock``.
        """

        with self._session_maker(read_only=False) as session:
            filter_args = (
                SqlJobLock.lock_key == job_lock.lock_key,
                SqlJobLock.job_id == job_lock.job_id,
                SqlJobLock.acquired_at == job_lock.acquired_at,
                ~select(SqlJob.id)
                .where(SqlJob.id == job_lock.job_id, SqlJob.claim_id.is_not(None))
                .exists(),
            )

            statement = delete(SqlJobLock).filter(*filter_args)
            result = session.execute(statement)

            if result.rowcount == 0:
                _logger.debug(
                    "Lock release was a no-op. The lock may have been released "
                    "or acquired by another job."
                )
