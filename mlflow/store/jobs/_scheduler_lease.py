from sqlalchemy import select, update
from sqlalchemy.orm import Session

from mlflow.store.db.db_types import MSSQL, SQLITE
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
