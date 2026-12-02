import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import delete, update

from mlflow.entities._job_status import JobStatus
from mlflow.environment_variables import MLFLOW_TRACKING_URI
from mlflow.exceptions import MlflowException
from mlflow.server.jobs.lock_manager import JobLockManager
from mlflow.store.db.db_types import POSTGRES
from mlflow.store.jobs.abstract_store import SchedulerLeaseOwner
from mlflow.store.jobs.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyJobStore
from mlflow.store.tracking.dbmodels.models import SqlJob, SqlSchedulerLease
from mlflow.utils.uri import get_uri_scheme
from mlflow.utils.workspace_context import WorkspaceContext

pytestmark = pytest.mark.notrackingurimock


def test_stale_scheduler_cannot_queue_job_after_postgresql_takeover(monkeypatch):
    uri = MLFLOW_TRACKING_URI.get()
    if get_uri_scheme(uri) != POSTGRES:
        pytest.skip("Requires shared PostgreSQL")
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")
    leader_store = WorkspaceAwareSqlAlchemyJobStore(uri)
    follower_store = WorkspaceAwareSqlAlchemyJobStore(uri)
    leader = JobLockManager(leader_store)
    follower = JobLockManager(follower_store)
    lease_key = job_name = f"scheduler-takeover-{uuid.uuid4().hex}"
    ready = threading.Event()
    resume = threading.Event()

    def enqueue(store, lease):
        assert lease.owner_token is not None
        with WorkspaceContext("scheduler-workspace"):
            return store.create_job(
                job_name, "{}", scheduler_owner=SchedulerLeaseOwner(lease_key, lease.owner_token)
            )

    def enqueue_from_old_leader(lease):
        ready.set()
        assert resume.wait(timeout=10)
        return enqueue(leader_store, lease)

    try:
        old_lease = leader.acquire_scheduler_lease(lease_key, ttl_seconds=30)
        assert old_lease is not None
        with ThreadPoolExecutor(max_workers=1) as pool:
            stale_submission = pool.submit(enqueue_from_old_leader, old_lease)
            try:
                assert ready.wait(timeout=10)
                # Age the persisted lease without a sleep or a mocked database clock.
                with follower_store.ManagedSessionMaker(read_only=False) as session:
                    session.execute(
                        update(SqlSchedulerLease)
                        .where(SqlSchedulerLease.lease_key == lease_key)
                        .values(acquired_at=0)
                    )
                new_lease = follower.acquire_scheduler_lease(lease_key, ttl_seconds=30)
                assert new_lease is not None
                assert new_lease.owner_token != old_lease.owner_token
                replacement = enqueue(follower_store, new_lease)
            finally:
                resume.set()

            with pytest.raises(MlflowException, match="without an active scheduler lease") as exc:
                stale_submission.result(timeout=10)
            assert exc.value.error_code == "TEMPORARILY_UNAVAILABLE"

        with WorkspaceContext("scheduler-workspace"):
            jobs = list(leader_store.list_jobs(job_name=job_name))
        assert [(j.job_id, j.workspace, j.status) for j in jobs] == [
            (replacement.job_id, "scheduler-workspace", JobStatus.PENDING)
        ]
        with WorkspaceContext("other-workspace"):
            assert list(leader_store.list_jobs(job_name=job_name)) == []
    finally:
        with follower_store.ManagedSessionMaker(read_only=False) as session:
            session.execute(delete(SqlJob).where(SqlJob.job_name == job_name))
            session.execute(
                delete(SqlSchedulerLease).where(SqlSchedulerLease.lease_key == lease_key)
            )
