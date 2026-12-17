from sqlalchemy import select, update
from sqlalchemy.orm import Session

from mlflow.store.db.db_types import MSSQL, SQLITE
from mlflow.store.db.utils import get_current_time_millis_expression
from mlflow.store.jobs.abstract_store import SchedulerLeaseOwner
from mlflow.store.tracking.dbmodels.models import SqlSchedulerLease


def lock_scheduler_lease(
    session: Session, db_type: str, lease_key: str
) -> SqlSchedulerLease | None:
    query = select(SqlSchedulerLease).where(SqlSchedulerLease.lease_key == lease_key)
    if db_type == SQLITE:
        # SQLite ignores FOR UPDATE. Acquire its writer lock before reading the lease.
        session.execute(
            update(SqlSchedulerLease)
            .where(SqlSchedulerLease.lease_key == lease_key)
            .values(ttl_seconds=SqlSchedulerLease.ttl_seconds)
        )
    elif db_type == MSSQL:
        query = query.with_hint(SqlSchedulerLease, "WITH (UPDLOCK)", "mssql")
    else:
        query = query.with_for_update()
    return session.execute(query).scalar_one_or_none()


def holds_scheduler_lease(session: Session, db_type: str, owner: SchedulerLeaseOwner) -> bool:
    lease = lock_scheduler_lease(session, db_type, owner.lease_key)
    if lease is None or not owner.token or lease.owner_token != owner.token:
        return False
    # Sample the database clock after any wait for the lease row.
    db_now = session.execute(
        select(get_current_time_millis_expression(db_type, wall_clock=True))
    ).scalar_one()
    return db_now < lease.acquired_at + lease.ttl_seconds * 1000
