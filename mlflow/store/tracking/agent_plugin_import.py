"""Transactional persistence for client-prepared packaged Agent Plugin imports."""

from dataclasses import replace

from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from mlflow.entities.skill_source import SkillSourceType
from mlflow.exceptions import MlflowException
from mlflow.genai.skill_content.paths import normalize_subpath
from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS, RESOURCE_CONFLICT, ErrorCode
from mlflow.store.tracking.agent_plugin_validation import prepare_agent_plugin_version
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPlugin,
    SqlAgentPluginVersion,
    SqlAgentPluginVersionMember,
    SqlSkill,
    SqlSkillVersion,
)
from mlflow.store.tracking.skill_registry.artifact_paths import artifact_path_from_uri
from mlflow.store.tracking.skill_registry.constants import (
    SKILL_VERSION_DIGEST_LENGTH,
    SKILL_VERSION_SOURCE_MAX_LENGTH,
)
from mlflow.store.tracking.skill_registry_search_text import build_skill_search_text
from mlflow.utils.skill_uris import ParsedSkillUri, format_skill_uri
from mlflow.utils.time import get_current_time_millis
from mlflow.utils.validation import _validate_skill_name


def validate_member_skills(member_skills):
    if member_skills is None:
        return []
    if not isinstance(member_skills, list):
        raise MlflowException.invalid_parameter_value("member_skills must be a list.")
    result = []
    names = set()
    for member in member_skills:
        if not isinstance(member, dict) or member.keys() - {
            "name",
            "subpath",
            "description",
            "digest",
        }:
            raise MlflowException.invalid_parameter_value("Invalid member Skill definition.")
        name = member.get("name")
        if not isinstance(name, str):
            raise MlflowException.invalid_parameter_value("Member Skill name must be a string.")
        _validate_skill_name(name)
        if name in names:
            raise MlflowException.invalid_parameter_value("Duplicate member Skill name.")
        names.add(name)
        subpath = normalize_subpath(member.get("subpath"))
        if subpath is None:
            raise MlflowException.invalid_parameter_value("Member Skill subpath is required.")
        description = member.get("description")
        if description is not None and not isinstance(description, str):
            raise MlflowException.invalid_parameter_value("Member description must be a string.")
        if len(subpath) > SKILL_VERSION_SOURCE_MAX_LENGTH:
            raise MlflowException.invalid_parameter_value(
                "Skill version subpath must be a string of at most "
                f"{SKILL_VERSION_SOURCE_MAX_LENGTH} characters."
            )
        digest = member.get("digest")
        if digest is not None and (
            not isinstance(digest, str)
            or len(digest) != SKILL_VERSION_DIGEST_LENGTH
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise MlflowException.invalid_parameter_value(
                "Skill version digest must be a "
                f"{SKILL_VERSION_DIGEST_LENGTH}-character lowercase hexadecimal string."
            )
        result.append({
            "name": name,
            "subpath": subpath,
            "description": description,
            "digest": digest,
        })
    return result


def import_agent_plugin(
    store,
    *,
    name,
    organization="",
    version=None,
    plugin_json=None,
    member_skills=None,
    mcp_servers=None,
    source_type=None,
    source=None,
    ref=None,
    subpath=None,
    status="active",
    status_reason=None,
    created_by=None,
    record_upload=False,
):
    definitions = validate_member_skills(member_skills)
    status = store._validate_skill_version_status(status)
    store._validate_agent_plugin_status_reason(status_reason)
    if status == "active" and status_reason is not None:
        raise MlflowException.invalid_parameter_value(
            "Active versions cannot have a status_reason."
        )
    if not isinstance(name, str) or not isinstance(organization, str):
        raise MlflowException.invalid_parameter_value(
            "Plugin name and organization must be strings."
        )
    store._validate_agent_plugin_identity(name, organization)
    for attempt in range(store.CREATE_SKILL_VERSION_RETRIES):
        try:
            return store._run_with_deadlock_retry(
                _import_once,
                store,
                definitions,
                status,
                status_reason,
                name=name,
                organization=organization,
                version=version,
                plugin_json=plugin_json,
                mcp_servers=mcp_servers,
                source_type=source_type,
                source=source,
                ref=ref,
                subpath=subpath,
                created_by=created_by,
                record_upload=record_upload,
            )
        except MlflowException as e:
            if not isinstance(e.__cause__, IntegrityError):
                # SQL parameters may contain endpoint credentials. Redact only after
                # deadlock retries have inspected the original database error.
                if isinstance(e.__cause__, SQLAlchemyError):
                    raise MlflowException(
                        "Database operation failed during plugin import.",
                        ErrorCode.Value(e.error_code),
                    ) from None
                raise
            # A missing parent may have been created concurrently. Retry the entire unit
            # of work so ownership is checked against the winner, never just the insert.
            if attempt == store.CREATE_SKILL_VERSION_RETRIES - 1:
                raise MlflowException(
                    "A dependency changed during plugin import; retry the import.",
                    RESOURCE_CONFLICT,
                ) from None


def _import_once(
    store, definitions, status, status_reason, *, created_by=None, record_upload=False, **kwargs
):
    name = kwargs["name"]
    organization = kwargs["organization"]
    workspace = store._get_active_workspace()
    with store.ManagedSessionMaker(read_only=False, log_sql_errors=False) as session:
        # Follow standalone/bulk registration's write-before-read protocol on SQLite and
        # SQL Server, and lock parents in the same sorted order on row-locking databases.
        store._get_query(session, SqlAgentPlugin).filter_by(
            name=name, organization=organization
        ).update(
            {SqlAgentPlugin.last_updated_at: SqlAgentPlugin.last_updated_at},
            synchronize_session=False,
        )
        for member in sorted(definitions, key=lambda m: m["name"]):
            store._get_query(session, SqlSkill).filter_by(
                name=member["name"], organization=organization
            ).update(
                {SqlSkill.last_updated_at: SqlSkill.last_updated_at}, synchronize_session=False
            )
        prepared = prepare_agent_plugin_version(store, session, workspace=workspace, **kwargs)
        if prepared.source is None:
            raise MlflowException.invalid_parameter_value(
                "Plugin import requires a package source."
            )
        if record_upload:
            store._record_agent_plugin_upload(
                session, artifact_path_from_uri(prepared.source.source)
            )
        existing = (
            store
            ._get_query(session, SqlAgentPluginVersion)
            .filter_by(name=name, organization=organization, version=prepared.version)
            .with_for_update()
            .first()
        )
        if existing is not None:
            raise MlflowException("Agent Plugin version already exists.", RESOURCE_ALREADY_EXISTS)
        parents = {}
        for member in sorted(definitions, key=lambda m: m["name"]):
            parent = (
                store
                ._get_query(session, SqlSkill)
                .filter_by(name=member["name"], organization=organization)
                .with_for_update()
                .one_or_none()
            )
            if parent is not None:
                history = (
                    session
                    .query(SqlAgentPluginVersionMember)
                    .join(SqlAgentPluginVersionMember.plugin_version_rel)
                    .filter(
                        SqlAgentPluginVersionMember.plugin_workspace == workspace,
                        SqlAgentPluginVersionMember.plugin_organization == organization,
                        SqlAgentPluginVersionMember.plugin_name == name,
                        SqlAgentPluginVersionMember.member_organization == organization,
                        SqlAgentPluginVersionMember.member_name == member["name"],
                        SqlAgentPluginVersion.source_type != SkillSourceType.ASSEMBLED.value,
                    )
                    .first()
                )
                if history is None:
                    raise MlflowException(
                        "A member Skill name is already owned outside this plugin's history.",
                        RESOURCE_ALREADY_EXISTS,
                    )
            parents[member["name"]] = parent

        now = get_current_time_millis()
        plugin = (
            store
            ._get_query(session, SqlAgentPlugin)
            .filter_by(name=name, organization=organization)
            .with_for_update()
            .one_or_none()
        )
        if plugin is None:
            plugin = SqlAgentPlugin(
                workspace=workspace,
                organization=organization,
                name=name,
                description=prepared.plugin_json.get("description"),
                created_by=created_by,
                last_updated_by=created_by,
                created_at=now,
                last_updated_at=now,
            )
            session.add(plugin)
        rows = []
        pins = []
        for member in definitions:
            member_name = member["name"]
            parent = parents[member_name]
            if parent is None:
                parent = SqlSkill(
                    workspace=workspace,
                    organization=organization,
                    name=member_name,
                    created_by=created_by,
                    created_at=now,
                )
                session.add(parent)
            parent.description = member["description"]
            parent.search_text = build_skill_search_text(
                name=member_name, description=member["description"]
            )
            parent.last_updated_by = created_by
            parent.last_updated_at = now
            session.flush()
            latest = (
                store
                ._get_query(session, SqlSkillVersion)
                .filter_by(name=member_name, organization=organization)
                .order_by(SqlSkillVersion.version.desc())
                .with_for_update()
                .first()
            )
            member_subpath = "/".join(filter(None, [prepared.source.subpath, member["subpath"]]))
            store._validate_skill_version_source(
                prepared.source.source_type,
                prepared.source.source,
                prepared.source.ref,
                member_subpath,
                member["digest"],
            )
            row = SqlSkillVersion(
                workspace=workspace,
                organization=organization,
                name=member_name,
                version=latest.version + 1 if latest else 1,
                source_type=prepared.source.source_type.value,
                source=prepared.source.source,
                ref=prepared.source.ref,
                subpath=member_subpath,
                digest=member["digest"],
                status=status,
                status_reason=status_reason,
                created_by=created_by,
                last_updated_by=created_by,
                created_at=now,
                last_updated_at=now,
            )
            session.add(row)
            rows.append(row)
            pins.append(
                format_skill_uri(
                    ParsedSkillUri(name=member_name, organization=organization, version=row.version)
                )
            )
        session.flush()
        prepared = replace(prepared, skills=tuple(pins))
        plugin_version = store._persist_agent_plugin_version(
            session,
            plugin,
            prepared,
            status,
            status_reason,
            created_by,
            now,
            parent_description=plugin.description,
        )
        session.flush()
        return plugin_version.to_mlflow_entity(), [row.to_mlflow_entity() for row in rows]
