"""Serialize package reference changes with reclamation of the last stored reference."""

from sqlalchemy.orm import Session

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_CONFLICT
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPluginUpload,
    SqlAgentPluginVersion,
    SqlSkillVersion,
)
from mlflow.store.tracking.skill_registry.artifact_paths import (
    MLFLOW_ARTIFACTS_URI_PREFIX,
    plugin_package_root,
)


def lock_upload(session: Session, workspace: str, path: str) -> SqlAgentPluginUpload | None:
    """Return the owned upload with its write lock held until commit; external trees have no row."""
    query = session.query(SqlAgentPluginUpload).filter_by(workspace=workspace, path=path)
    # An UPDATE also takes the write lock on SQLite and SQL Server, which omit FOR UPDATE.
    if not query.update(
        {SqlAgentPluginUpload.retired: SqlAgentPluginUpload.retired}, synchronize_session=False
    ):
        return None
    return query.with_for_update().populate_existing().one()


def check_package_reference(
    session: Session, workspace: str, source_type: str | None, source: str | None
) -> None:
    if path := plugin_package_root(source_type, source):
        upload = lock_upload(session, workspace, path)
        if upload is not None and upload.retired:
            raise MlflowException(f"Package upload '{path}' has been retired.", RESOURCE_CONFLICT)


def release_unreferenced_uploads(
    session: Session, uploads: list[SqlAgentPluginUpload]
) -> list[str]:
    if not uploads:
        return []
    unreferenced = {upload.path: upload for upload in uploads}
    # Inspect stored package URIs once for the batch, including soft-deleted versions.
    # Nested and percent-encoded URIs can refer to the same tree as the original upload.
    for model in (SqlAgentPluginVersion, SqlSkillVersion):
        sources = session.query(model.source).filter(
            model.workspace == uploads[0].workspace,
            model.source_type == "mlflow",
            model.source.startswith(MLFLOW_ARTIFACTS_URI_PREFIX),
            ~model.source.startswith(f"{MLFLOW_ARTIFACTS_URI_PREFIX}skills/"),
        )
        for (source,) in sources:
            unreferenced.pop(plugin_package_root("mlflow", source), None)
            if not unreferenced:
                return []
    # Reject future registrations racing with post-commit cleanup.
    for upload in unreferenced.values():
        upload.retired = True
    return list(unreferenced)
