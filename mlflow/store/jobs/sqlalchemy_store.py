import json
import logging
import math
import threading
import uuid
from contextlib import contextmanager
from typing import Any, Iterator, NoReturn

import sqlalchemy

from mlflow.entities._job import Job, JobProgress
from mlflow.entities._job_status import JobStatus
from mlflow.environment_variables import (
    MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES,
    MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY,
    MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY,
)
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, TEMPORARILY_UNAVAILABLE
from mlflow.store.db.db_types import MSSQL, SQLITE
from mlflow.store.db.utils import (
    _get_managed_session_maker,
    _safe_initialize_tables,
    create_sqlalchemy_engine_with_retry,
    get_current_time_millis_expression,
)
from mlflow.store.jobs._scheduler_lease import holds_scheduler_lease
from mlflow.store.jobs.abstract_store import (
    AbstractJobStore,
    JobTerminalStateUpdateException,
    JobUpdateStatus,
    SchedulerLeaseOwner,
)
from mlflow.store.tracking.dbmodels.models import SqlJob, SqlJobLock
from mlflow.utils.time import get_current_time_millis
from mlflow.utils.uri import extract_db_type_from_uri
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

sqlalchemy.orm.configure_mappers()

_LIST_JOB_PAGE_SIZE = 100
_logger = logging.getLogger(__name__)


def _transient_retry_backoff_seconds(retry_count: int) -> int:
    """Exponential backoff (in seconds) before a transiently failed job may be re-claimed.

    ``retry_count`` is the attempt number the job is being re-pended for (1 for the first
    retry). The delay doubles with each attempt starting from the configured base delay and is
    capped at the configured maximum delay.
    """
    base = MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY.get()
    max_delay = MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY.get()
    return min(base * (2 ** (retry_count - 1)), max_delay)


class SqlAlchemyJobStore(AbstractJobStore):
    """
    SQLAlchemy compliant backend store for storing Job metadata.
    This store interacts with SQL store using SQLAlchemy abstractions defined
    for MLflow Job entities.
    """

    # Class-level cache for SQLAlchemy engines to prevent connection pool leaks
    # when multiple store instances are created with the same database URI.
    _engine_map: dict[str, sqlalchemy.engine.Engine] = {}
    _engine_map_lock = threading.Lock()

    @classmethod
    def _get_or_create_engine(cls, db_uri: str) -> sqlalchemy.engine.Engine:
        """Get a cached engine or create a new one for the given database URI."""
        if db_uri not in cls._engine_map:
            with cls._engine_map_lock:
                if db_uri not in cls._engine_map:
                    cls._engine_map[db_uri] = create_sqlalchemy_engine_with_retry(db_uri)
        return cls._engine_map[db_uri]

    def __init__(self, db_uri):
        """
        Create a database backed store.

        Args:
            db_uri: The SQLAlchemy database URI string to connect to the database.
        """
        super().__init__()
        self.db_uri = db_uri
        self.db_type = extract_db_type_from_uri(db_uri)
        self.engine = self._get_or_create_engine(db_uri)
        _safe_initialize_tables(self.engine)

        SessionMaker = sqlalchemy.orm.sessionmaker(bind=self.engine)
        self.ManagedSessionMaker = _get_managed_session_maker(SessionMaker, self.db_type)

    def _get_active_workspace(self) -> str:
        """
        Get the active workspace name.

        In single-tenant mode, always returns DEFAULT_WORKSPACE_NAME.
        Workspace-aware subclasses override this to enforce isolation.
        """
        return DEFAULT_WORKSPACE_NAME

    def _get_query(self, session, model):
        """
        Return a query for ``model``.
        Workspace-aware subclasses override this to enforce scoping.
        """
        return session.query(model)

    def _with_workspace_field(self, instance):
        """
        Allow subclasses to populate model fields (e.g., workspace metadata) on ORM instances.
        """
        if hasattr(instance, "workspace") and getattr(instance, "workspace", None) is None:
            instance.workspace = DEFAULT_WORKSPACE_NAME
        return instance

    def _lease_expiration_time(
        self, lease_duration: float | None
    ) -> sqlalchemy.sql.ColumnElement | None:
        if lease_duration is None:
            return None
        if not math.isfinite(lease_duration) or lease_duration <= 0:
            raise MlflowException.invalid_parameter_value(
                "`lease_duration` must be a finite positive number."
            )
        return get_current_time_millis_expression(self.db_type, wall_clock=True) + int(
            lease_duration * 1000
        )

    @staticmethod
    def _transient_field_update_values() -> dict[Any, Any]:
        # Runtime-only fields (lease, progress, auth tokens, retry deadline) cleared when a
        # job reaches a terminal or re-queued state to avoid retaining stale metadata and
        # reduce stored row size.
        return {
            SqlJob.lease_expires_at: None,
            SqlJob.status_message: None,
            SqlJob.progress: None,
            SqlJob.progress_updated_at: None,
            SqlJob.token_hash: None,
            SqlJob.scoped_permissions: None,
            SqlJob.next_attempt_at: None,
        }

    @classmethod
    def _terminal_update_values(
        cls, status: JobStatus, payload: str | None, update_time: int
    ) -> dict[Any, Any]:
        return {
            SqlJob.status: status.to_int(),
            SqlJob.result: payload,
            SqlJob.last_update_time: update_time,
            **cls._transient_field_update_values(),
        }

    @classmethod
    def _pending_update_values(
        cls, update_time: int, *, increment_retry: bool = False
    ) -> dict[Any, Any]:
        values: dict[Any, Any] = {
            SqlJob.status: JobStatus.PENDING.to_int(),
            SqlJob.result: None,
            SqlJob.last_update_time: update_time,
            **cls._transient_field_update_values(),
        }
        if increment_retry:
            values[SqlJob.retry_count] = SqlJob.retry_count + 1
        return values

    def _transient_retry_update_values(self, update_time: int, retry_count: int) -> dict[Any, Any]:
        return {
            **self._pending_update_values(update_time),
            SqlJob.retry_count: retry_count,
            # Compare backoff against the database clock, not the runner's clock.
            SqlJob.next_attempt_at: get_current_time_millis_expression(self.db_type)
            + 1000 * _transient_retry_backoff_seconds(retry_count),
        }

    def _conditional_status_update(
        self,
        session,
        job_id: str,
        current_statuses: tuple[JobStatus, ...],
        values: dict[Any, Any],
        additional_filters: tuple[Any, ...] = (),
    ) -> JobUpdateStatus:
        rows_updated = (
            self
            ._get_query(session, SqlJob)
            .filter(
                SqlJob.id == job_id,
                SqlJob.status.in_([status.to_int() for status in current_statuses]),
                *additional_filters,
            )
            .update(values, synchronize_session=False)
        )
        if rows_updated > 0:
            return JobUpdateStatus.APPLIED

        # Distinguish "job not found" from "job exists but not in the
        # required status". Raises MlflowException if the job does not exist.
        exists = (
            self
            ._get_query(session, SqlJob)
            .filter(SqlJob.id == job_id)
            .with_entities(SqlJob.id)
            .first()
        )
        if exists is None:
            raise MlflowException(
                f"Job with ID {job_id} not found", error_code=RESOURCE_DOES_NOT_EXIST
            )
        return JobUpdateStatus.WRONG_STATE

    def _raise_invalid_transition(
        self,
        session,
        job_id: str,
        action: str,
        current_statuses: tuple[JobStatus, ...],
    ) -> NoReturn:
        job = self._get_sql_job(session, job_id, populate_existing=True)
        current_status = JobStatus.from_int(job.status)
        if JobStatus.is_finalized(current_status):
            raise MlflowException.invalid_parameter_value(
                "The Job "
                f"{job_id} is already finalized with status: {current_status}, "
                "it can't be updated."
            )
        expected_statuses = ", ".join(status.name for status in current_statuses)
        raise MlflowException.invalid_parameter_value(
            f"Job {job_id} is in {current_status} state, cannot {action} "
            f"(must be {expected_statuses})"
        )

    def create_job(
        self,
        job_name: str,
        params: str,
        timeout: float | None = None,
        creator: str | None = None,
        executor_backend: str | None = None,
        *,
        scheduler_owner: SchedulerLeaseOwner | None = None,
    ) -> Job:
        """
        Create a new job with the specified function and parameters.

        Args:
            job_name: The static job name that identifies the decorated job function
            params: The job parameters that are serialized as a JSON string
            timeout: The job execution timeout in seconds
            creator: Username of the authenticated user creating the job, or ``None``
            executor_backend: Name of the executor backend selected for this job, or ``None``
                when no backend was selected (e.g. the default engine)
            scheduler_owner: If provided, create the job only while this scheduler owns the lease.

        Returns:
            Job entity instance
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            if scheduler_owner is not None:
                self._validate_scheduler_owner(session, scheduler_owner)
            job_id = str(uuid.uuid4())
            creation_time = get_current_time_millis()

            job = self._with_workspace_field(
                SqlJob(
                    id=job_id,
                    creation_time=creation_time,
                    job_name=job_name,
                    params=params,
                    timeout=timeout,
                    status=JobStatus.PENDING.to_int(),
                    result=None,
                    last_update_time=creation_time,
                    creator=creator,
                    executor_backend=executor_backend,
                )
            )

            session.add(job)
            session.flush()
            return job.to_mlflow_entity()

    def _validate_scheduler_owner(self, session, owner: SchedulerLeaseOwner) -> None:
        if not holds_scheduler_lease(session, self.db_type, owner):
            raise MlflowException(
                "Cannot perform periodic job operations without an active scheduler lease.",
                error_code=TEMPORARILY_UNAVAILABLE,
            )

    def _try_claim_job(
        self, session, job_id: str, lease_duration: float | None = None, *, claim_values=None
    ) -> JobUpdateStatus:
        update_time = get_current_time_millis()
        return self._conditional_status_update(
            session,
            job_id,
            (JobStatus.PENDING,),
            {
                SqlJob.status: JobStatus.RUNNING.to_int(),
                SqlJob.lease_expires_at: self._lease_expiration_time(lease_duration),
                SqlJob.last_update_time: update_time,
                **(claim_values or {}),
            },
            # A job scheduled for a future retry is not claimable until its backoff elapses. The
            # deadline is compared against the database clock so it is skew-free across replicas.
            additional_filters=(
                SqlJob.claim_id.is_(None),
                sqlalchemy.or_(
                    SqlJob.next_attempt_at.is_(None),
                    SqlJob.next_attempt_at <= get_current_time_millis_expression(self.db_type),
                ),
            ),
        )

    def claim_job(self, job_id: str, lease_duration: float | None = None) -> JobUpdateStatus:
        with self.ManagedSessionMaker(read_only=False) as session:
            return self._try_claim_job(session, job_id, lease_duration)

    def claim_executor_job(
        self,
        job_id: str,
        claim_id: str,
        lease_duration: float,
        timeout: float,
        *,
        executor_backend: str | None = None,
    ) -> JobUpdateStatus:
        claim_values = {
            SqlJob.claim_id: claim_id,
            SqlJob.hard_timeout_at: self._lease_expiration_time(timeout * 1.15),
            SqlJob.execution_attempt_id: claim_id,
        }
        if executor_backend is not None:
            claim_values[SqlJob.executor_backend] = sqlalchemy.func.coalesce(
                SqlJob.executor_backend, executor_backend
            )
        with self.ManagedSessionMaker(read_only=False) as session:
            self._lock_job_before_clock_check(session, job_id)
            return self._try_claim_job(
                session,
                job_id,
                lease_duration,
                claim_values=claim_values,
            )

    def mark_stale_executor_jobs(
        self, scheduler_owner: SchedulerLeaseOwner | None, *, limit: int = _LIST_JOB_PAGE_SIZE
    ) -> int:
        now = get_current_time_millis_expression(self.db_type, wall_clock=True)
        with self.ManagedSessionMaker(read_only=False) as session:
            if scheduler_owner is not None:
                self._validate_scheduler_owner(session, scheduler_owner)
            elif self.db_type != "sqlite":
                raise MlflowException.invalid_parameter_value(
                    "Recovery requires scheduler ownership"
                )
            running = self._get_query(session, SqlJob).filter(
                SqlJob.status == JobStatus.RUNNING.to_int(),
                SqlJob.claim_id.is_not(None),
                sqlalchemy.or_(SqlJob.lease_expires_at <= now, SqlJob.hard_timeout_at <= now),
            )
            ids = [
                row.id for row in running.with_entities(SqlJob.id).order_by(SqlJob.id).limit(limit)
            ]
            if not ids:
                return 0
            return running.filter(SqlJob.id.in_(ids)).update(
                {
                    SqlJob.status: JobStatus.NEEDS_RECOVERY.to_int(),
                    SqlJob.lease_expires_at: None,
                    SqlJob.last_update_time: now,
                },
                synchronize_session=False,
            )

    def _recoverable_executor_job(self):
        now = get_current_time_millis_expression(self.db_type, wall_clock=True)
        return (
            SqlJob.claim_id.is_not(None),
            sqlalchemy.or_(SqlJob.lease_expires_at.is_(None), SqlJob.lease_expires_at <= now),
        )

    def list_executor_jobs_for_recovery(
        self, *, limit: int = _LIST_JOB_PAGE_SIZE
    ) -> list[tuple[Job, str]]:
        with self.ManagedSessionMaker() as session:
            rows = (
                self
                ._get_query(session, SqlJob)
                .filter(
                    SqlJob.status.in_([
                        JobStatus.NEEDS_RECOVERY.to_int(),
                        JobStatus.CANCELED.to_int(),
                    ]),
                    *self._recoverable_executor_job(),
                )
                .order_by(SqlJob.last_update_time, SqlJob.id)
                .limit(limit)
            )
            return [(row.to_mlflow_entity(), row.claim_id) for row in rows]

    def claim_executor_recovery(
        self, job_id: str, previous_claim: str, claim_id: str, lease_duration: float
    ) -> JobUpdateStatus:
        with self.ManagedSessionMaker(read_only=False) as session:
            self._lock_job_before_clock_check(session, job_id)
            return self._conditional_status_update(
                session,
                job_id,
                (JobStatus.NEEDS_RECOVERY, JobStatus.CANCELED),
                {
                    SqlJob.claim_id: claim_id,
                    SqlJob.lease_expires_at: self._lease_expiration_time(lease_duration),
                    SqlJob.last_update_time: get_current_time_millis(),
                },
                (SqlJob.claim_id == previous_claim, *self._recoverable_executor_job()),
            )

    def _executor_owner(self, claim_id: str):
        return (
            SqlJob.claim_id == claim_id,
            SqlJob.lease_expires_at
            > get_current_time_millis_expression(self.db_type, wall_clock=True),
        )

    def _lock_job_before_clock_check(self, session, job_id: str) -> None:
        # SQLite takes its writer lock before evaluating the UPDATE. On shared SQL stores,
        # the lease predicate or clock expression can be evaluated before the row lock wait.
        if self.db_type == SQLITE:
            return
        query = self._get_query(session, SqlJob).with_entities(SqlJob.id)
        query = query.filter(SqlJob.id == job_id)
        if self.db_type == MSSQL:
            query = query.with_hint(SqlJob, "WITH (UPDLOCK)", "mssql")
        else:
            query = query.with_for_update()
        query.one_or_none()

    @contextmanager
    def guard_executor_launch(self, job_id: str, claim_id: str) -> Iterator[bool]:
        # Serialize just the launch request, not preparation or monitoring, with takeover.
        with self.ManagedSessionMaker(read_only=False) as session:
            self._lock_job_before_clock_check(session, job_id)
            now = get_current_time_millis_expression(self.db_type, wall_clock=True)
            yield (
                self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.RUNNING,),
                    {SqlJob.claim_id: claim_id},
                    (*self._executor_owner(claim_id), SqlJob.hard_timeout_at > now),
                )
                == JobUpdateStatus.APPLIED
            )

    @contextmanager
    def guard_executor_recovery(
        self, job_id: str, claim_id: str, lease_duration: float
    ) -> Iterator[bool]:
        statuses = (JobStatus.NEEDS_RECOVERY, JobStatus.CANCELED)
        if self.db_type == "sqlite":
            # There is only one supported runner and one recovery thread on SQLite.
            owned = any(self.owns_executor_job(job_id, claim_id, status) for status in statuses)
            yield owned
            if owned:
                with self.ManagedSessionMaker(read_only=False) as session:
                    self._conditional_status_update(
                        session,
                        job_id,
                        statuses,
                        {SqlJob.lease_expires_at: self._lease_expiration_time(lease_duration)},
                        (SqlJob.claim_id == claim_id,),
                    )
            return
        # A lease alone cannot fence a delayed ID-only backend lookup. Block takeover while
        # recover_jobs resolves/stops the workload, but never hold this guard across wait_for_job.
        with self.ManagedSessionMaker(read_only=False) as session:
            self._lock_job_before_clock_check(session, job_id)
            locked = (
                self._conditional_status_update(
                    session,
                    job_id,
                    statuses,
                    {SqlJob.claim_id: claim_id},
                    self._executor_owner(claim_id),
                )
                == JobUpdateStatus.APPLIED
            )
            yield locked
            if locked:
                self._conditional_status_update(
                    session,
                    job_id,
                    statuses,
                    {SqlJob.lease_expires_at: self._lease_expiration_time(lease_duration)},
                    (SqlJob.claim_id == claim_id,),
                )

    def owns_executor_job(self, job_id: str, claim_id: str, status: JobStatus) -> bool:
        with self.ManagedSessionMaker() as session:
            return (
                self
                ._get_query(session, SqlJob)
                .filter(
                    SqlJob.id == job_id,
                    SqlJob.status == status.to_int(),
                    *self._executor_owner(claim_id),
                )
                .with_entities(SqlJob.id)
                .first()
                is not None
            )

    def get_executor_job_attempt_id(self, job_id: str, claim_id: str) -> str | None:
        with self.ManagedSessionMaker() as session:
            return (
                self
                ._get_query(session, SqlJob)
                .filter(SqlJob.id == job_id, *self._executor_owner(claim_id))
                .with_entities(SqlJob.execution_attempt_id)
                .scalar()
            )

    def executor_job_claim_cleared(self, job_id: str) -> bool:
        with self.ManagedSessionMaker() as session:
            return (
                self
                ._get_query(session, SqlJob)
                .filter(SqlJob.id == job_id, SqlJob.claim_id.is_(None))
                .with_entities(SqlJob.id)
                .first()
                is not None
            )

    def executor_job_timed_out(self, job_id: str, claim_id: str) -> bool:
        now = get_current_time_millis_expression(self.db_type, wall_clock=True)
        with self.ManagedSessionMaker() as session:
            return (
                self
                ._get_query(session, SqlJob)
                .filter(
                    SqlJob.id == job_id, SqlJob.claim_id == claim_id, SqlJob.hard_timeout_at <= now
                )
                .with_entities(SqlJob.id)
                .first()
                is not None
            )

    def finish_executor_job(
        self,
        job_id: str,
        claim_id: str,
        status: JobStatus,
        payload: str | None = None,
        *,
        stopped: bool,
        transient: bool = False,
    ) -> JobUpdateStatus:
        with self.ManagedSessionMaker(read_only=False) as session:
            self._lock_job_before_clock_check(session, job_id)
            current = self._get_sql_job(session, job_id)
            current_status = JobStatus.from_int(current.status)
            if current_status not in {
                JobStatus.RUNNING,
                JobStatus.NEEDS_RECOVERY,
                JobStatus.CANCELED,
            }:
                return JobUpdateStatus.WRONG_STATE
            now = get_current_time_millis()
            retry_count = current.retry_count + 1
            if current_status == JobStatus.CANCELED:
                if not stopped:
                    return JobUpdateStatus.WRONG_STATE
                status = JobStatus.CANCELED
                payload = None
            elif transient and retry_count <= MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES.get():
                status = JobStatus.PENDING

            if status == JobStatus.PENDING:
                if not stopped:
                    raise ValueError("Cannot requeue an executor job before backend stop")
                values = (
                    self._transient_retry_update_values(now, retry_count)
                    if transient
                    else self._pending_update_values(now)
                )
            else:
                values = self._terminal_update_values(status, payload, now)
            if stopped:
                values.update({
                    SqlJob.claim_id: None,
                    SqlJob.hard_timeout_at: None,
                    SqlJob.execution_attempt_id: None,
                })
            outcome = self._conditional_status_update(
                session, job_id, (current_status,), values, self._executor_owner(claim_id)
            )
            if (
                stopped
                and outcome == JobUpdateStatus.WRONG_STATE
                and current_status != JobStatus.CANCELED
            ):
                # Cancellation may have won since the read, without changing the owner.
                outcome = self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.CANCELED,),
                    {
                        **self._terminal_update_values(JobStatus.CANCELED, None, now),
                        SqlJob.claim_id: None,
                        SqlJob.hard_timeout_at: None,
                        SqlJob.execution_attempt_id: None,
                    },
                    self._executor_owner(claim_id),
                )
            if outcome == JobUpdateStatus.APPLIED and stopped:
                session.execute(sqlalchemy.delete(SqlJobLock).where(SqlJobLock.job_id == job_id))
            return outcome

    def renew_job_lease(
        self,
        job_id: str,
        lease_duration: float,
        *,
        claim_id: str | None = None,
        recovering: bool = False,
    ) -> JobUpdateStatus:
        if lease_duration is None:
            raise MlflowException.invalid_parameter_value(
                "`lease_duration` must be provided when renewing a job lease."
            )
        with self.ManagedSessionMaker(read_only=False) as session:
            expires_at = self._lease_expiration_time(lease_duration)
            update_time = get_current_time_millis()
            statuses = (JobStatus.RUNNING,)
            filters = (SqlJob.claim_id.is_(None),)
            if claim_id is not None:
                self._lock_job_before_clock_check(session, job_id)
                filters = self._executor_owner(claim_id)
                if recovering:
                    statuses = (JobStatus.NEEDS_RECOVERY, JobStatus.CANCELED)
                else:
                    statuses = (JobStatus.RUNNING, JobStatus.CANCELED)
                    canceled = SqlJob.status == JobStatus.CANCELED.to_int()
                    # Preserve the cancellation timestamp so renewal cannot reset the stop window.
                    stop_deadline = SqlJob.last_update_time + int(lease_duration * 1000)
                    now = get_current_time_millis_expression(self.db_type, wall_clock=True)
                    filters += (sqlalchemy.or_(~canceled, stop_deadline > now),)
                    expires_at = sqlalchemy.case(
                        (canceled & (stop_deadline < expires_at), stop_deadline), else_=expires_at
                    )
                    update_time = sqlalchemy.case(
                        (canceled, SqlJob.last_update_time), else_=update_time
                    )
            return self._conditional_status_update(
                session,
                job_id,
                statuses,
                {SqlJob.lease_expires_at: expires_at, SqlJob.last_update_time: update_time},
                filters,
            )

    def retry_job(self, job_id: str) -> int:
        with self.ManagedSessionMaker(read_only=False) as session:
            update_time = get_current_time_millis()
            if (
                self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.RUNNING,),
                    self._pending_update_values(update_time, increment_retry=True),
                    (SqlJob.claim_id.is_(None),),
                )
                != JobUpdateStatus.APPLIED
            ):
                self._raise_invalid_transition(session, job_id, "retry", (JobStatus.RUNNING,))

            updated_job = self._get_sql_job(session, job_id, populate_existing=True)
            return updated_job.retry_count

    def mark_job_needs_recovery(
        self, job_id: str, *, claim_id: str | None = None
    ) -> JobUpdateStatus:
        with self.ManagedSessionMaker(read_only=False) as session:
            if claim_id:
                self._lock_job_before_clock_check(session, job_id)
            update_time = get_current_time_millis()
            return self._conditional_status_update(
                session,
                job_id,
                (JobStatus.RUNNING,),
                {
                    SqlJob.status: JobStatus.NEEDS_RECOVERY.to_int(),
                    SqlJob.lease_expires_at: None,
                    SqlJob.last_update_time: update_time,
                },
                self._executor_owner(claim_id) if claim_id else (SqlJob.claim_id.is_(None),),
            )

    def reattach_job(
        self, job_id: str, lease_duration: float | None = None, *, claim_id: str | None = None
    ) -> JobUpdateStatus:
        with self.ManagedSessionMaker(read_only=False) as session:
            if claim_id:
                self._lock_job_before_clock_check(session, job_id)
            update_time = get_current_time_millis()
            return self._conditional_status_update(
                session,
                job_id,
                (JobStatus.NEEDS_RECOVERY,),
                {
                    SqlJob.status: JobStatus.RUNNING.to_int(),
                    SqlJob.lease_expires_at: self._lease_expiration_time(lease_duration),
                    SqlJob.last_update_time: update_time,
                },
                self._executor_owner(claim_id) if claim_id else (SqlJob.claim_id.is_(None),),
            )

    def requeue_job(self, job_id: str) -> JobUpdateStatus:
        with self.ManagedSessionMaker(read_only=False) as session:
            update_time = get_current_time_millis()
            return self._conditional_status_update(
                session,
                job_id,
                (JobStatus.NEEDS_RECOVERY,),
                self._pending_update_values(update_time),
                (SqlJob.claim_id.is_(None),),
            )

    def _try_report_job_result(
        self,
        session,
        job_id: str,
        status: JobStatus,
        payload: str | None,
    ) -> JobUpdateStatus:
        update_time = get_current_time_millis()
        return self._conditional_status_update(
            session,
            job_id,
            (JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
            self._terminal_update_values(status, payload, update_time),
            (SqlJob.claim_id.is_(None),),
        )

    def report_job_result(
        self,
        job_id: str,
        status: JobStatus,
        result: str | None = None,
        error_message: str | None = None,
        is_transient_error: bool = False,
    ) -> None:
        # Keep this parameter to match the job-result/API contract. Remote
        # executors send transient-error classification through the API layer,
        # but the SQL store does not persist it; higher layers use it to decide
        # whether the job should be retried.
        del is_transient_error

        if not JobStatus.is_finalized(status):
            raise MlflowException.invalid_parameter_value(
                "`report_job_result()` requires a terminal JobStatus."
            )

        if status == JobStatus.SUCCEEDED:
            if error_message is not None:
                raise MlflowException.invalid_parameter_value(
                    "Succeeded job results must leave `error_message` unset."
                )
            payload = result
        elif status == JobStatus.FAILED:
            if error_message is None or result is not None:
                raise MlflowException.invalid_parameter_value(
                    "Failed job results must set `error_message` and leave `result` unset."
                )
            payload = error_message
        elif status == JobStatus.TIMEOUT:
            if result is not None:
                raise MlflowException.invalid_parameter_value(
                    "Timed-out job results must leave `result` unset; `error_message` is optional."
                )
            payload = error_message
        elif status == JobStatus.CANCELED:
            if result is not None or error_message is not None:
                _logger.warning(
                    "Ignoring payload for canceled job result update for job_id=%s.",
                    job_id,
                )
            payload = None
        else:
            raise MlflowException.invalid_parameter_value(
                f"Unsupported terminal JobStatus for result reporting: {status}"
            )

        with self.ManagedSessionMaker(read_only=False) as session:
            if (
                self._try_report_job_result(session, job_id, status, payload)
                != JobUpdateStatus.APPLIED
            ):
                self._raise_invalid_transition(
                    session,
                    job_id,
                    "report result",
                    (JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                )

    def start_job(self, job_id: str) -> None:
        """
        Start a job by setting its status to RUNNING.
        Only succeeds if the job is currently in PENDING state.

        Args:
            job_id: The ID of the job to start

        Raises:
            MlflowException: If job is not in PENDING state or doesn't exist
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            if self._try_claim_job(session, job_id) == JobUpdateStatus.APPLIED:
                return
            self._raise_invalid_transition(session, job_id, "start", (JobStatus.PENDING,))

    def reset_job(self, job_id: str) -> None:
        """
        Reset a job by setting its status to PENDING.

        Args:
            job_id: The ID of the job to re-enqueue.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            update_time = get_current_time_millis()
            if (
                self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                    self._pending_update_values(update_time),
                    (SqlJob.claim_id.is_(None),),
                )
                != JobUpdateStatus.APPLIED
            ):
                self._raise_invalid_transition(
                    session,
                    job_id,
                    "reset",
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                )

    def finish_job(self, job_id: str, result: str) -> None:
        """
        Finish a job by setting its status to DONE and setting the result.

        Args:
            job_id: The ID of the job to finish
            result: The job result as a string
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            update_time = get_current_time_millis()
            if (
                self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                    self._terminal_update_values(JobStatus.SUCCEEDED, result, update_time),
                    (SqlJob.claim_id.is_(None),),
                )
                != JobUpdateStatus.APPLIED
            ):
                self._raise_invalid_transition(
                    session,
                    job_id,
                    "finish",
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                )

    def fail_job(self, job_id: str, error: str) -> None:
        """
        Fail a job by setting its status to FAILED and setting the error message.

        Args:
            job_id: The ID of the job to fail
            error: The error message as a string
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            update_time = get_current_time_millis()
            if (
                self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                    self._terminal_update_values(JobStatus.FAILED, error, update_time),
                    (SqlJob.claim_id.is_(None),),
                )
                != JobUpdateStatus.APPLIED
            ):
                self._raise_invalid_transition(
                    session,
                    job_id,
                    "fail",
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                )

    def mark_job_timed_out(self, job_id: str) -> None:
        """
        Set a job status to Timeout.

        Args:
            job_id: The ID of the job
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            update_time = get_current_time_millis()
            if (
                self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                    self._terminal_update_values(JobStatus.TIMEOUT, None, update_time),
                    (SqlJob.claim_id.is_(None),),
                )
                != JobUpdateStatus.APPLIED
            ):
                self._raise_invalid_transition(
                    session,
                    job_id,
                    "time out",
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                )

    def retry_or_fail_job(self, job_id: str, error: str) -> int | None:
        """
        Retry or fail a running job based on the configured retry budget.

        If the running job retry_count is less than the maximum allowed retry
        count, increment the retry_count and reset the job to PENDING status.
        Otherwise set the running job to FAILED status and fill the job's error
        field.

        Args:
            job_id: The ID of the job to fail
            error: The error message as a string

        Returns:
            If the job is allowed to retry, returns the retry count,
            otherwise returns None.

        Raises:
            MlflowException: If the job is not in RUNNING state, is already
                finalized, or does not exist.
        """
        max_retries = MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES.get()

        with self.ManagedSessionMaker(read_only=False) as session:
            update_time = get_current_time_millis()
            # The worker owns this RUNNING job, so no other writer changes retry_count between this
            # read and the conditional update below; use it to size the backoff for the new attempt.
            current_job = self._get_sql_job(session, job_id)
            retry_values = self._transient_retry_update_values(
                update_time, current_job.retry_count + 1
            )
            if (
                self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.RUNNING,),
                    retry_values,
                    additional_filters=(
                        SqlJob.retry_count < max_retries,
                        SqlJob.claim_id.is_(None),
                    ),
                )
                == JobUpdateStatus.APPLIED
            ):
                updated_job = self._get_sql_job(session, job_id, populate_existing=True)
                return updated_job.retry_count

            update_time = get_current_time_millis()
            if (
                self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.RUNNING,),
                    self._terminal_update_values(JobStatus.FAILED, error, update_time),
                    additional_filters=(
                        SqlJob.retry_count >= max_retries,
                        SqlJob.claim_id.is_(None),
                    ),
                )
                == JobUpdateStatus.APPLIED
            ):
                return None

            self._raise_invalid_transition(session, job_id, "fail", (JobStatus.RUNNING,))

    def list_jobs(
        self,
        job_name: str | None = None,
        statuses: list[JobStatus] | None = None,
        begin_timestamp: int | None = None,
        end_timestamp: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> Iterator[Job]:
        """
        List jobs based on the provided filters.

        Args:
            job_name: Filter by job name (exact match)
            statuses: Filter by a list of job status (PENDING, RUNNING, DONE, FAILED, TIMEOUT)
            begin_timestamp: Filter jobs created after this timestamp (inclusive)
            end_timestamp: Filter jobs created before this timestamp (inclusive)
            params: Filter jobs by matching job params dict with the provided params dict.
                e.g., if `params` is ``{'a': 3, 'b': 4}``, it can match the following job params:
                ``{'a': 3, 'b': 4}``, ``{'a': 3, 'b': 4, 'c': 5}``, but it does not match the
                following job params: ``{'a': 3, 'b': 6}``, ``{'a': 3, 'c': 5}``.

        Returns:
            Iterator of Job entities that match the filters, ordered by creation time (oldest first)
        """
        offset = 0

        def filter_by_params(job_params: dict[str, Any]) -> bool:
            for key in params:
                if key in job_params:
                    if job_params[key] != params[key]:
                        return False
                else:
                    return False
            return True

        while True:
            with self.ManagedSessionMaker() as session:
                # Select all columns needed for Job entity
                query = self._get_query(session, SqlJob)

                # Apply filters
                if job_name is not None:
                    query = query.filter(SqlJob.job_name == job_name)

                if statuses:
                    query = query.filter(
                        SqlJob.status.in_([status.to_int() for status in statuses])
                    )

                if begin_timestamp is not None:
                    query = query.filter(SqlJob.creation_time >= begin_timestamp)

                if end_timestamp is not None:
                    query = query.filter(SqlJob.creation_time <= end_timestamp)

                # Order by creation time (oldest first) and apply pagination
                jobs = (
                    query
                    .order_by(SqlJob.creation_time)
                    .offset(offset)
                    .limit(_LIST_JOB_PAGE_SIZE)
                    .all()
                )

                # If no jobs returned, we've reached the end
                if not jobs:
                    break

                # Yield each job
                if params:
                    for job in jobs:
                        if filter_by_params(json.loads(job.params)):
                            yield job.to_mlflow_entity()
                else:
                    for job in jobs:
                        yield job.to_mlflow_entity()

                # If we got fewer jobs than page_size, we've reached the end
                if len(jobs) < _LIST_JOB_PAGE_SIZE:
                    break

                # Move to next page
                offset += _LIST_JOB_PAGE_SIZE

    def _get_sql_job(self, session, job_id, *, populate_existing: bool = False) -> SqlJob:
        query = self._get_query(session, SqlJob).filter(SqlJob.id == job_id)
        if populate_existing:
            query = query.populate_existing()
        job = query.one_or_none()
        if job is None:
            raise MlflowException(
                f"Job with ID {job_id} not found", error_code=RESOURCE_DOES_NOT_EXIST
            )
        return job

    def get_job(self, job_id: str) -> Job:
        """
        Get a job by its ID.

        Args:
            job_id: The ID of the job to retrieve

        Returns:
            Job entity

        Raises:
            MlflowException: If job with the given ID is not found
        """
        with self.ManagedSessionMaker() as session:
            job = self._get_sql_job(session, job_id)
            return job.to_mlflow_entity()

    def delete_jobs(self, older_than: int = 0, job_ids: list[str] | None = None) -> list[str]:
        """
        Delete finalized jobs based on the provided filters. Used by ``mlflow gc``.

        Only jobs with finalized status (SUCCEEDED, FAILED, TIMEOUT, CANCELED) are
        eligible for deletion.

        Behavior:
            - No filters: Deletes all finalized jobs.
            - Only ``older_than``: Deletes finalized jobs older than the threshold.
            - Only ``job_ids``: Deletes only the specified finalized jobs.
            - Both filters: Deletes finalized jobs matching both conditions.

        Args:
            older_than: Time threshold in milliseconds. Jobs with creation_time
                older than (current_time - older_than) are eligible for deletion.
                A value of 0 disables this filter.
            job_ids: List of specific job IDs to delete. If None, all finalized jobs
                (subject to older_than filter) are eligible for deletion.

        Returns:
            List of job IDs that were deleted.
        """
        current_time = get_current_time_millis()
        time_threshold = current_time - older_than

        finalized_statuses = [
            JobStatus.SUCCEEDED.to_int(),
            JobStatus.FAILED.to_int(),
            JobStatus.TIMEOUT.to_int(),
            JobStatus.CANCELED.to_int(),
        ]

        with self.ManagedSessionMaker(read_only=False) as session:
            query = self._get_query(session, SqlJob).filter(
                SqlJob.status.in_(finalized_statuses), SqlJob.claim_id.is_(None)
            )

            if job_ids:
                query = query.filter(SqlJob.id.in_(job_ids))

            if older_than > 0:
                query = query.filter(SqlJob.creation_time < time_threshold)

            ids_to_delete = [job.id for job in query.all()]

            if ids_to_delete:
                self._get_query(session, SqlJob).filter(SqlJob.id.in_(ids_to_delete)).delete(
                    synchronize_session=False
                )

            return ids_to_delete

    def cancel_job(self, job_id: str) -> Job:
        """
        Cancel a job by its ID.

        Args:
            job_id: The ID of the job to cancel

        Returns:
            Job entity

        Raises:
            MlflowException: If job with the given ID is not found
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            self._lock_job_before_clock_check(session, job_id)
            update_time = get_current_time_millis()
            values = self._terminal_update_values(JobStatus.CANCELED, None, update_time)
            values[SqlJob.last_update_time] = sqlalchemy.case(
                (
                    SqlJob.claim_id.is_not(None),
                    get_current_time_millis_expression(self.db_type, wall_clock=True),
                ),
                else_=update_time,
            )
            values[SqlJob.lease_expires_at] = sqlalchemy.case(
                (SqlJob.claim_id.is_not(None), SqlJob.lease_expires_at), else_=None
            )
            if (
                self._conditional_status_update(
                    session,
                    job_id,
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                    values,
                )
                != JobUpdateStatus.APPLIED
            ):
                self._raise_invalid_transition(
                    session,
                    job_id,
                    "cancel",
                    (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                )
            return self._get_sql_job(session, job_id).to_mlflow_entity()

    def update_status_details(self, job_id: str, status_details: dict[str, Any]) -> None:
        """
        Update job status details.

        Merges the provided status details with existing job status details. For the same
        key, the new value will overwrite the existing value.

        Args:
            job_id: The ID of the job to update
            status_details: Status details to merge into existing job status details
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            job = self._get_sql_job(session, job_id)
            current_details = dict(job.status_details or {})
            current_details.update(status_details)
            status = self._conditional_status_update(
                session,
                job_id,
                (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                {
                    SqlJob.status_details: current_details,
                    SqlJob.last_update_time: get_current_time_millis(),
                },
            )
            if status != JobUpdateStatus.APPLIED:
                job = self._get_sql_job(session, job_id, populate_existing=True)
                raise JobTerminalStateUpdateException(job_id, JobStatus.from_int(job.status))

    def update_job_progress(
        self,
        job_id: str,
        message: str | None = None,
        progress: JobProgress | None = None,
    ) -> None:
        """
        Update structured progress fields for an in-flight job.

        Args:
            job_id: The ID of the job to update
            message: Human-readable plain-text progress message. ``None`` leaves
                the existing value unchanged.
            progress: Structured machine-readable progress payload. ``None``
                leaves the existing value unchanged.
        """
        if message is None and progress is None:
            return

        with self.ManagedSessionMaker(read_only=False) as session:
            update_time = get_current_time_millis()
            values = {
                SqlJob.progress_updated_at: update_time,
                SqlJob.last_update_time: update_time,
            }
            if message is not None:
                values[SqlJob.status_message] = message
            if progress is not None:
                values[SqlJob.progress] = progress.to_dict()

            status = self._conditional_status_update(
                session,
                job_id,
                (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY),
                values,
            )
            if status != JobUpdateStatus.APPLIED:
                job = self._get_sql_job(session, job_id, populate_existing=True)
                raise JobTerminalStateUpdateException(job_id, JobStatus.from_int(job.status))
