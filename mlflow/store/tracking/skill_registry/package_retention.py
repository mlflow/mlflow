"""Serialize package reference changes with reclamation of the last stored reference."""

from sqlalchemy.orm import Session

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_CONFLICT
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPluginUpload,
    SqlAgentPluginVersion,
    SqlSkill,
    SqlSkillVersion,
)
from mlflow.store.tracking.skill_registry.artifact_paths import (
    MLFLOW_ARTIFACTS_URI_PREFIX,
    parse_skill_upload_path,
    registry_upload_root,
)


def lock_upload(
    session: Session, workspace: str, path: str, *, deleting_skill_owner: bool = False
) -> SqlAgentPluginUpload | None:
    """Serialize deletion with new references, including those to legacy Skill uploads."""
    if identity := parse_skill_upload_path(path):
        # The Skill parent serializes borrowers with its first deletion. After the owner is
        # gone the upload row continues to serialize them until the last borrower is deleted.
        session.query(SqlSkill).filter_by(
            workspace=workspace, organization=identity.organization, name=identity.name
        ).update({SqlSkill.last_updated_at: SqlSkill.last_updated_at}, synchronize_session=False)
    query = session.query(SqlAgentPluginUpload).filter_by(workspace=workspace, path=path)
    # An UPDATE also takes the write lock on SQLite and SQL Server, which omit FOR UPDATE.
    if not query.update(
        {SqlAgentPluginUpload.retired: SqlAgentPluginUpload.retired}, synchronize_session=False
    ):
        if deleting_skill_owner:
            upload = SqlAgentPluginUpload(workspace=workspace, path=path, retired=False)
            session.add(upload)
            session.flush()
            return upload
        return None
    return query.with_for_update().populate_existing().one()


def check_package_reference(
    session: Session,
    workspace: str,
    source_type: str | None,
    source: str | None,
    subpath: str | None,
) -> None:
    if path := registry_upload_root(source_type, source, subpath, workspace=workspace):
        upload = lock_upload(session, workspace, path)
        if upload is not None and upload.retired:
            raise MlflowException(f"Package upload '{path}' has been retired.", RESOURCE_CONFLICT)


def release_unreferenced_uploads(
    session: Session, uploads: list[SqlAgentPluginUpload]
) -> list[str]:
    if not uploads:
        return []
    workspace = uploads[0].workspace
    unreferenced = {upload.path: upload for upload in uploads}
    # Inspect stored package URIs once for the batch, including soft-deleted versions.
    # Nested and percent-encoded URIs can refer to the same tree as the original upload.
    for model in (SqlAgentPluginVersion, SqlSkillVersion):
        sources = session.query(model.source, model.subpath).filter(
            model.workspace == workspace,
            model.source_type == "mlflow",
            model.source.startswith(MLFLOW_ARTIFACTS_URI_PREFIX),
        )
        for source, subpath in sources:
            path = registry_upload_root("mlflow", source, subpath, workspace=workspace)
            unreferenced.pop(path, None)
            if not unreferenced:
                return []
    # Reject future registrations racing with post-commit cleanup.
    for upload in unreferenced.values():
        upload.retired = True
    return list(unreferenced)
