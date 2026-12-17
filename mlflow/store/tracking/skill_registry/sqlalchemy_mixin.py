from __future__ import annotations

import json
import logging
import uuid
from typing import Any

import sqlalchemy as sa
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import joinedload, load_only, subqueryload

from mlflow.entities.agent_plugin import AgentPlugin
from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.entities.skill import VALID_SKILL_STATUS_TRANSITIONS, RegistryIcon, Skill, SkillStatus
from mlflow.entities.skill_source import SkillSourceType
from mlflow.entities.skill_version import SkillVersion
from mlflow.exceptions import MlflowException
from mlflow.genai.skill_content.paths import normalize_subpath
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_CONFLICT,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
)
from mlflow.store.db.db_types import MYSQL
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.tracking import NOT_SET, SEARCH_MAX_RESULTS_DEFAULT
from mlflow.store.tracking.agent_plugin_import import import_agent_plugin
from mlflow.store.tracking.agent_plugin_validation import prepare_agent_plugin_version
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPlugin,
    SqlAgentPluginAlias,
    SqlAgentPluginTag,
    SqlAgentPluginUpload,
    SqlAgentPluginVersion,
    SqlAgentPluginVersionMCPMember,
    SqlAgentPluginVersionMember,
    SqlAgentPluginVersionTag,
    SqlMCPAccessEndpoint,
    SqlSkill,
    SqlSkillAlias,
    SqlSkillTag,
    SqlSkillVersion,
    SqlSkillVersionTag,
    _agent_plugin_version_has_deleted_member,
)
from mlflow.store.tracking.skill_registry.artifact_paths import (
    AGENT_PLUGIN_UPLOAD_ROOT,
    artifact_path_from_uri,
    owned_skill_upload_path,
    registry_upload_root,
    to_artifact_uri,
)
from mlflow.store.tracking.skill_registry.constants import (
    SKILL_VERSION_DIGEST_LENGTH,
    SKILL_VERSION_SOURCE_MAX_LENGTH,
)
from mlflow.store.tracking.skill_registry.package_retention import (
    check_package_reference,
    lock_upload,
    release_unreferenced_uploads,
)
from mlflow.store.tracking.skill_registry_filter import (
    apply_member_name_filter,
    apply_skill_registry_filters,
    build_agent_plugin_mcp_member_query,
    paginate_results,
    parse_skill_registry_order_by,
)
from mlflow.store.tracking.skill_registry_pagination import (
    SkillRegistryPaginationToken,
    validate_max_results,
)
from mlflow.store.tracking.skill_registry_search_text import (
    build_agent_plugin_version_search_text,
    build_skill_search_text,
)
from mlflow.telemetry.events import (
    SkillRegistryBulkRegisterSkillsEvent,
    SkillRegistryCreateSkillVersionEvent,
)
from mlflow.telemetry.track import record_usage_event
from mlflow.utils import chunk_list
from mlflow.utils.search_utils import (
    SearchAgentPluginUtils,
    SearchAgentPluginVersionUtils,
    SearchSkillUtils,
    SearchSkillVersionUtils,
)
from mlflow.utils.skill_uris import parse_skill_uri
from mlflow.utils.time import get_current_time_millis
from mlflow.utils.validation import (
    _validate_agent_plugin_name,
    _validate_alias_name,
    _validate_alias_name_reserved,
    _validate_icon_payloads,
    _validate_organization_name,
    _validate_skill_name,
    _validate_skill_tag,
    _validate_skill_version,
)

_logger = logging.getLogger(__name__)


class _PackagedSkillOwnershipConflict(MlflowException):
    """A permanent ownership conflict that must not be treated as a version collision."""


def _skill_identity_predicate(identities: list[tuple[str, str]], dialect: str):
    if dialect == "mssql" and len(identities) > 300:
        # SQL Server limits a statement to 2,100 parameters. Pass large ACL sets
        # as one JSON parameter and join them before pagination instead of
        # expanding each identity into bound parameters. The caller selector,
        # scope, and exclusion sets each contribute at most 600 parameters,
        # leaving room for filters and pagination.
        rows = sa.func.OPENJSON(
            sa.literal(
                json.dumps([{"organization": org, "name": name} for org, name in identities]),
                type_=sa.UnicodeText(),
            )
        ).table_valued("key", "value", "type")
        return sa.exists(
            sa
            .select(1)
            .select_from(rows)
            .where(
                sa.func.JSON_VALUE(rows.c.value, "$.organization") == SqlSkill.organization,
                sa.func.JSON_VALUE(rows.c.value, "$.name") == SqlSkill.name,
            )
        )
    if dialect != "mssql":
        # Row-value IN keeps large, multi-organization filters as one predicate.
        return sa.tuple_(SqlSkill.organization, SqlSkill.name).in_(identities)
    names_by_organization: dict[str, set[str]] = {}
    for organization, name in identities:
        names_by_organization.setdefault(organization, set()).add(name)
    # SQL Server has no row-value IN. Group its smaller sets by organization.
    return sa.or_(
        sa.false(),
        *(
            sa.and_(SqlSkill.organization == organization, SqlSkill.name.in_(sorted(names)))
            for organization, names in names_by_organization.items()
        ),
    )


class SqlAlchemySkillRegistryMixin:
    """SQLAlchemy implementation of the Skill Registry store interface."""

    CREATE_SKILL_VERSION_RETRIES = 3
    MAX_REPORTED_BLOCKING_REFERENCES = 10
    SKILL_SEARCH_TOKEN_SCOPE = "skills"
    SKILL_VERSION_SEARCH_TOKEN_SCOPE_PREFIX = "skill_versions"
    AGENT_PLUGIN_SEARCH_TOKEN_SCOPE = "agent_plugins"
    AGENT_PLUGIN_VERSION_SEARCH_TOKEN_SCOPE_PREFIX = "agent_plugin_versions"

    def _skill_query(self, session):
        query = self._get_query(session, SqlSkill).options(
            subqueryload(SqlSkill.tags),
            subqueryload(SqlSkill.skill_aliases),
        )
        return SqlSkill.with_resolved_latest_columns(query)

    def _agent_plugin_query(self, session):
        query, _ = self._agent_plugin_query_with_latest_columns(session)
        return query

    def _agent_plugin_query_with_latest_columns(self, session):
        query = self._get_query(session, SqlAgentPlugin).options(
            subqueryload(SqlAgentPlugin.tags),
            subqueryload(SqlAgentPlugin.plugin_aliases),
        )
        return SqlAgentPlugin.with_resolved_latest_columns(query)

    def _agent_plugin_version_query(
        self, session, *, include_deleted=False, include_withdrawn=False
    ):
        query = self._get_query(session, SqlAgentPluginVersion).options(
            # All versions share one parent. Load its aliases once by identity
            # when converting to entities, without multiplying the version rows.
            joinedload(SqlAgentPluginVersion.plugin).load_only(SqlAgentPlugin.name),
        )
        if not include_deleted:
            query = query.filter(SqlAgentPluginVersion.status != SkillStatus.DELETED.value)
        if not include_withdrawn:
            query = query.filter(~_agent_plugin_version_has_deleted_member())
        return query

    def _get_agent_plugin_or_raise(self, session, name: str, organization: str):
        plugin = (
            self
            ._agent_plugin_query(session)
            .filter(
                SqlAgentPlugin.name == name,
                SqlAgentPlugin.organization == organization,
            )
            .one_or_none()
        )
        if plugin is None:
            raise MlflowException(
                f"Agent plugin '{name}' not found in organization '{organization}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return plugin

    def _get_agent_plugin_version_or_raise(
        self,
        session,
        name: str,
        version: str,
        organization: str,
        *,
        include_deleted: bool = False,
        include_withdrawn: bool = False,
    ):
        plugin_version = (
            self
            ._agent_plugin_version_query(
                session,
                include_deleted=include_deleted,
                include_withdrawn=include_withdrawn,
            )
            .filter(
                SqlAgentPluginVersion.name == name,
                SqlAgentPluginVersion.organization == organization,
                SqlAgentPluginVersion.version == version,
            )
            .one_or_none()
        )
        if plugin_version is None:
            raise MlflowException(
                f"Agent plugin version '{name}' version '{version}' not found",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return plugin_version

    @staticmethod
    def _validate_agent_plugin_identity(name: str, organization: str) -> None:
        _validate_agent_plugin_name(name)
        _validate_organization_name(organization)

    def create_agent_plugin(
        self,
        name: str,
        organization: str = "",
        description: str | None = None,
        icons: list[RegistryIcon] | None = None,
        created_by: str | None = None,
    ):
        self._validate_agent_plugin_identity(name, organization)
        _validate_icon_payloads(icons, "icons")
        now = get_current_time_millis()
        with self.ManagedSessionMaker(read_only=False) as session:
            plugin = self._with_workspace_field(
                SqlAgentPlugin(
                    name=name,
                    organization=organization,
                    description=description,
                    icons=icons,
                    created_by=created_by,
                    last_updated_by=created_by,
                    created_at=now,
                    last_updated_at=now,
                )
            )
            session.add(plugin)
            try:
                session.flush()
            except IntegrityError as e:
                raise MlflowException(
                    f"Agent plugin '{name}' already exists in organization '{organization}'",
                    error_code=RESOURCE_ALREADY_EXISTS,
                ) from e
            return plugin.to_mlflow_entity()

    def get_agent_plugin(self, name: str, organization: str = ""):
        self._validate_agent_plugin_identity(name, organization)
        with self.ManagedSessionMaker() as session:
            return self._get_agent_plugin_or_raise(session, name, organization).to_mlflow_entity()

    def search_agent_plugins(
        self,
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> PagedList[AgentPlugin]:
        validate_max_results(max_results)
        token_scope = (
            f"workspace:{self._get_active_workspace()}:{self.AGENT_PLUGIN_SEARCH_TOKEN_SCOPE}"
        )
        offset = self._page_token_offset(page_token, filter_string, order_by, token_scope)
        parsed_filters = SearchAgentPluginUtils.parse_search_filter(filter_string)

        def is_attribute(f, keys):
            return f["type"] == "attribute" and f["key"] in keys

        mcp_keys = {"mcp_member_name", "mcp_server_name"}
        member_names = [f["value"] for f in parsed_filters if is_attribute(f, {"member_name"})]
        mcp_filters = [f for f in parsed_filters if is_attribute(f, mcp_keys)]
        attribute_filters = [
            f for f in parsed_filters if not is_attribute(f, mcp_keys | {"member_name"})
        ]

        with self.ManagedSessionMaker() as session:
            query, latest_columns = self._agent_plugin_query_with_latest_columns(session)
            # search_text, status and source_type come from the latest version; the
            # parent table stores none of them.
            column_map = {
                "name": SqlAgentPlugin.name,
                "organization": SqlAgentPlugin.organization,
                "description": SqlAgentPlugin.description,
                "search_text": latest_columns["search_text"],
                "status": latest_columns["status"],
                "source_type": latest_columns["source_type"],
                "created_at": SqlAgentPlugin.created_at,
                "last_updated_at": SqlAgentPlugin.last_updated_at,
            }
            order_clauses = parse_skill_registry_order_by(
                order_by,
                valid_keys=set(column_map),
                column_map=column_map,
                default_tiebreakers=[SqlAgentPlugin.organization.asc(), SqlAgentPlugin.name.asc()],
            )
            query = apply_skill_registry_filters(
                query,
                attribute_filters,
                column_map,
                SqlAgentPlugin,
                SqlAgentPluginTag,
                tag_join_keys=["workspace", "organization", "name"],
                dialect=self._get_dialect(),
            )
            # Membership filters match any version that is neither deleted nor
            # withdrawn, not only the latest one.
            for member_name in member_names:
                query = apply_member_name_filter(query, member_name, self._get_dialect())
            if mcp_filters:
                readable_endpoint_ids = self._get_query(
                    session, SqlMCPAccessEndpoint
                ).with_entities(SqlMCPAccessEndpoint.id)
                matching_versions = build_agent_plugin_mcp_member_query(
                    mcp_filters,
                    workspace=self._get_active_workspace(),
                    dialect=self._get_dialect(),
                    readable_endpoint_ids=readable_endpoint_ids,
                ).subquery()
                query = query.filter(
                    sa.exists().where(
                        matching_versions.c.workspace == SqlAgentPlugin.workspace,
                        matching_versions.c.organization == SqlAgentPlugin.organization,
                        matching_versions.c.name == SqlAgentPlugin.name,
                    )
                )
            rows = query.order_by(*order_clauses).offset(offset).limit(max_results + 1).all()
            plugins = [plugin.to_mlflow_entity() for plugin in rows]
            return paginate_results(
                plugins,
                max_results=max_results,
                offset=offset,
                filter_string=filter_string,
                order_by=order_by,
                query_scope=token_scope,
            )

    def update_agent_plugin(
        self,
        name: str,
        organization: str = "",
        description: str | None = NOT_SET,
        icons: list[RegistryIcon] | None = NOT_SET,
        last_updated_by: str | None = None,
    ):
        self._validate_agent_plugin_identity(name, organization)
        if icons is not NOT_SET:
            _validate_icon_payloads(icons, "icons")
        with self.ManagedSessionMaker(read_only=False) as session:
            plugin = self._get_agent_plugin_or_raise(session, name, organization)
            if description is not NOT_SET:
                plugin.description = description
            if icons is not NOT_SET:
                plugin.icons = icons
            plugin.last_updated_by = last_updated_by
            plugin.last_updated_at = get_current_time_millis()
            # Flushing writes the parent row, which locks it until this `with` block ends.
            session.flush()
            if description is not NOT_SET:
                # Every version's search_text includes the parent description, so
                # rebuild it on all of them. The parent row lock keeps new versions
                # from being created meanwhile, and the locking read makes MySQL
                # return versions committed before that lock.
                versions = (
                    self
                    ._get_query(session, SqlAgentPluginVersion)
                    .filter(
                        SqlAgentPluginVersion.name == name,
                        SqlAgentPluginVersion.organization == organization,
                    )
                    .with_for_update()
                    .all()
                )
                for plugin_version in versions:
                    plugin_version.search_text = build_agent_plugin_version_search_text(
                        name=name,
                        organization=organization,
                        parent_description=description,
                        plugin_json=plugin_version.plugin_json,
                    )
                session.flush()
            return (
                self
                ._agent_plugin_query(session)
                .filter(
                    SqlAgentPlugin.name == name,
                    SqlAgentPlugin.organization == organization,
                )
                .one()
                .to_mlflow_entity()
            )

    def import_agent_plugin(
        self,
        name: str,
        organization: str = "",
        version: str | None = None,
        plugin_json: dict[str, Any] | None = None,
        member_skills: list[dict[str, Any]] | None = None,
        mcp_servers: dict[str, MCPAccessEndpoint] | None = None,
        source_type: str | None = None,
        source: str | None = None,
        ref: str | None = None,
        subpath: str | None = None,
        status: SkillStatus | str = SkillStatus.ACTIVE,
        status_reason: str | None = None,
        created_by: str | None = None,
    ):
        return import_agent_plugin(
            self,
            name=name,
            organization=organization,
            version=version,
            plugin_json=plugin_json,
            member_skills=member_skills,
            mcp_servers=mcp_servers,
            source_type=source_type,
            source=source,
            ref=ref,
            subpath=subpath,
            status=status,
            status_reason=status_reason,
            created_by=created_by,
        )

    def import_uploaded_agent_plugin(self, **fields):
        """Record ownership of a server-generated upload in the same transaction as its import."""
        return import_agent_plugin(self, record_upload=True, **fields)

    def _validate_agent_plugin_version_request(self, status, status_reason):
        self._validate_agent_plugin_status_reason(status_reason)
        try:
            parsed_status = SkillStatus(status)
        except (TypeError, ValueError) as e:
            raise MlflowException.invalid_parameter_value(
                f"Invalid Agent Plugin status: {status!r}"
            ) from e
        if parsed_status not in (SkillStatus.ACTIVE, SkillStatus.DRAFT):
            raise MlflowException.invalid_parameter_value(
                "A newly created Agent Plugin version must have status 'active' or 'draft'."
            )
        if parsed_status is SkillStatus.ACTIVE and status_reason is not None:
            raise MlflowException.invalid_parameter_value(
                "Active Agent Plugin versions cannot have a status_reason"
            )
        return parsed_status

    def _create_agent_plugin_version_in_session(
        self,
        session,
        plugin,
        *,
        workspace,
        name,
        organization,
        version,
        plugin_json,
        skills,
        mcp_servers,
        source_type,
        source,
        ref,
        subpath,
        parsed_status,
        status_reason,
        created_by,
        now,
    ):
        prepared = prepare_agent_plugin_version(
            self,
            session,
            workspace=workspace,
            name=name,
            organization=organization,
            version=version,
            plugin_json=plugin_json,
            source=source,
            source_type=source_type,
            ref=ref,
            subpath=subpath,
            skills=skills,
            mcp_servers=mcp_servers,
        )
        plugin_version = self._persist_agent_plugin_version(
            session,
            plugin,
            prepared,
            parsed_status.value,
            status_reason,
            created_by,
            now,
            parent_description=plugin.description,
        )
        try:
            session.flush()
        except IntegrityError as e:
            # Flush can fail after the plugin version row is inserted, for
            # example when a concurrently deleted Skill or MCP server makes
            # a member foreign key invalid. Roll back before checking whether
            # the requested plugin-version identity actually exists.
            session.rollback()
            version_exists = (
                self
                ._get_query(session, SqlAgentPluginVersion)
                .filter(
                    SqlAgentPluginVersion.organization == organization,
                    SqlAgentPluginVersion.name == name,
                    SqlAgentPluginVersion.version == prepared.version,
                )
                .one_or_none()
                is not None
            )
            if version_exists:
                raise MlflowException(
                    f"Agent plugin version '{name}' version '{prepared.version}' already exists",
                    error_code=RESOURCE_ALREADY_EXISTS,
                ) from e
            raise MlflowException(
                f"Agent plugin version '{name}' version '{prepared.version}' could not be "
                "created because a dependency changed during registration; retry the "
                "same version after resolving the dependency.",
                error_code=RESOURCE_CONFLICT,
            ) from e
        return plugin_version.to_mlflow_entity()

    def create_agent_plugin_version(
        self,
        name: str,
        organization: str = "",
        version: str | None = None,
        plugin_json: dict[str, Any] | None = None,
        skills: list[str] | None = None,
        mcp_servers: dict[str, MCPAccessEndpoint] | None = None,
        source_type: str | None = None,
        source: str | None = None,
        ref: str | None = None,
        subpath: str | None = None,
        status: SkillStatus | str = SkillStatus.ACTIVE,
        status_reason: str | None = None,
        created_by: str | None = None,
    ):
        self._validate_agent_plugin_identity(name, organization)
        parsed_status = self._validate_agent_plugin_version_request(status, status_reason)

        workspace = self._get_active_workspace()
        now = get_current_time_millis()
        try:
            with self.ManagedSessionMaker(read_only=False, log_sql_errors=False) as session:
                plugin = self._lock_registry_parent(session, SqlAgentPlugin, name, organization)
                return self._create_agent_plugin_version_in_session(
                    session,
                    plugin,
                    workspace=workspace,
                    name=name,
                    organization=organization,
                    version=version,
                    plugin_json=plugin_json,
                    skills=skills,
                    mcp_servers=mcp_servers,
                    source_type=source_type,
                    source=source,
                    ref=ref,
                    subpath=subpath,
                    parsed_status=parsed_status,
                    status_reason=status_reason,
                    created_by=created_by,
                    now=now,
                )
        except MlflowException as e:
            if not isinstance(e.__cause__, IntegrityError) and isinstance(
                e.__cause__, SQLAlchemyError
            ):
                raise MlflowException(
                    "Database operation failed during Agent Plugin version creation.",
                    ErrorCode.Value(e.error_code),
                ) from None
            raise

    def _get_or_create_agent_plugin_in_session(self, session, name, organization, created_by, now):
        plugin = self._lock_registry_parent(
            session, SqlAgentPlugin, name, organization, allow_missing=True
        )
        if plugin is not None:
            return plugin

        plugin = self._with_workspace_field(
            SqlAgentPlugin(
                name=name,
                organization=organization,
                description=None,
                icons=None,
                created_by=created_by,
                last_updated_by=created_by,
                created_at=now,
                last_updated_at=now,
            )
        )
        # Keep the parent insert in the outer registration transaction. If version
        # validation or persistence fails, the managed session rolls it back with
        # the parent rather than leaving an empty plugin behind.
        session.add(plugin)
        session.flush()
        return plugin

    def register_agent_plugin(
        self,
        name: str,
        organization: str = "",
        version: str | None = None,
        plugin_json: dict[str, Any] | None = None,
        skills: list[str] | None = None,
        mcp_servers: dict[str, MCPAccessEndpoint] | None = None,
        source_type: str | None = None,
        source: str | None = None,
        ref: str | None = None,
        subpath: str | None = None,
        status: SkillStatus | str = SkillStatus.ACTIVE,
        status_reason: str | None = None,
        created_by: str | None = None,
    ):
        self._validate_agent_plugin_identity(name, organization)
        parsed_status = self._validate_agent_plugin_version_request(status, status_reason)

        workspace = self._get_active_workspace()
        now = get_current_time_millis()
        try:
            with self.ManagedSessionMaker(read_only=False, log_sql_errors=False) as session:
                plugin = self._get_or_create_agent_plugin_in_session(
                    session, name, organization, created_by, now
                )
                return self._create_agent_plugin_version_in_session(
                    session,
                    plugin,
                    workspace=workspace,
                    name=name,
                    organization=organization,
                    version=version,
                    plugin_json=plugin_json,
                    skills=skills,
                    mcp_servers=mcp_servers,
                    source_type=source_type,
                    source=source,
                    ref=ref,
                    subpath=subpath,
                    parsed_status=parsed_status,
                    status_reason=status_reason,
                    created_by=created_by,
                    now=now,
                )
        except MlflowException as e:
            if not isinstance(e.__cause__, IntegrityError) and isinstance(
                e.__cause__, SQLAlchemyError
            ):
                raise MlflowException(
                    "Database operation failed during Agent Plugin version creation.",
                    ErrorCode.Value(e.error_code),
                ) from None
            raise

    def _persist_agent_plugin_version(
        self,
        session,
        plugin,
        prepared,
        status,
        status_reason,
        created_by,
        now,
        *,
        parent_description,
    ):
        workspace = plugin.workspace
        if prepared.source is not None:
            check_package_reference(
                session,
                workspace,
                prepared.source.source_type.value,
                prepared.source.source,
                prepared.source.subpath,
            )
        name = plugin.name
        organization = plugin.organization
        source_fields = (
            {
                "source_type": prepared.source.source_type.value,
                "source": prepared.source.source,
                "ref": prepared.source.ref,
                "subpath": prepared.source.subpath,
            }
            if prepared.source is not None
            else {"source_type": SkillSourceType.ASSEMBLED.value}
        )
        plugin_version = self._with_workspace_field(
            SqlAgentPluginVersion(
                workspace=workspace,
                organization=organization,
                name=name,
                version=prepared.version,
                plugin_json=prepared.plugin_json,
                search_text=build_agent_plugin_version_search_text(
                    name=name,
                    organization=organization,
                    parent_description=parent_description,
                    plugin_json=prepared.plugin_json,
                ),
                status=status,
                status_reason=status_reason,
                created_by=created_by,
                last_updated_by=created_by,
                created_at=now,
                last_updated_at=now,
                plugin=plugin,
                **source_fields,
            )
        )
        session.add(plugin_version)
        for skill_uri in prepared.skills:
            parsed_skill = parse_skill_uri(skill_uri)
            session.add(
                SqlAgentPluginVersionMember(
                    plugin_workspace=workspace,
                    plugin_organization=organization,
                    plugin_name=name,
                    plugin_version=prepared.version,
                    member_name=parsed_skill.name,
                    member_organization=parsed_skill.organization,
                    member_version=parsed_skill.version,
                    plugin_version_rel=plugin_version,
                )
            )
        for member_name, endpoint in prepared.mcp_servers.items():
            endpoint_id = endpoint.id or f"ae-{uuid.uuid4().hex}"
            if endpoint.id is None:
                session.add(
                    SqlMCPAccessEndpoint(
                        id=endpoint_id,
                        workspace=workspace,
                        server_name=endpoint.server_name,
                        server_version=endpoint.server_version,
                        server_alias=endpoint.server_alias,
                        url=endpoint.url,
                        transport_type=(
                            endpoint.transport_type.value
                            if endpoint.transport_type is not None
                            else None
                        ),
                        created_by=created_by,
                        last_updated_by=created_by,
                        created_at=now,
                        last_updated_at=now,
                        client_config=endpoint.client_config,
                    )
                )
            session.add(
                SqlAgentPluginVersionMCPMember(
                    plugin_workspace=workspace,
                    plugin_organization=organization,
                    plugin_name=name,
                    plugin_version=prepared.version,
                    member_name=member_name,
                    access_endpoint_id=endpoint_id,
                    plugin_version_rel=plugin_version,
                )
            )
        return plugin_version

    def get_agent_plugin_version(self, name: str, version: str, organization: str = ""):
        self._validate_agent_plugin_identity(name, organization)
        with self.ManagedSessionMaker() as session:
            return self._get_agent_plugin_version_or_raise(
                session, name, version, organization
            ).to_mlflow_entity()

    def get_latest_agent_plugin_version(self, name: str, organization: str = ""):
        self._validate_agent_plugin_identity(name, organization)
        with self.ManagedSessionMaker() as session:
            self._get_agent_plugin_or_raise(session, name, organization)
            status_priority = sa.case(
                (SqlAgentPluginVersion.status == SkillStatus.ACTIVE.value, 0),
                else_=1,
            )
            plugin_version = (
                self
                ._agent_plugin_version_query(session)
                .filter(
                    SqlAgentPluginVersion.name == name,
                    SqlAgentPluginVersion.organization == organization,
                )
                .order_by(status_priority.asc(), *SqlAgentPlugin._version_order_by())
                .first()
            )
            if plugin_version is None:
                raise MlflowException(
                    f"No resolved latest version found for agent plugin '{name}'",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            return plugin_version.to_mlflow_entity()

    def search_agent_plugin_versions(
        self,
        name: str,
        organization: str = "",
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ):
        self._validate_agent_plugin_identity(name, organization)
        validate_max_results(max_results)
        token_scope = (
            f"workspace:{self._get_active_workspace()}:"
            f"{self.AGENT_PLUGIN_VERSION_SEARCH_TOKEN_SCOPE_PREFIX}:{organization}/{name}"
        )
        offset = self._page_token_offset(page_token, filter_string, order_by, token_scope)
        parsed_filters = SearchAgentPluginVersionUtils.parse_search_filter(filter_string)
        mcp_filters = [
            f
            for f in parsed_filters
            if f["type"] == "attribute" and f["key"] in {"mcp_member_name", "mcp_server_name"}
        ]
        special_filter_keys = {"mcp_member_name", "mcp_server_name"}
        attribute_filters = [
            f
            for f in parsed_filters
            if not (f["type"] == "attribute" and f["key"] in special_filter_keys)
        ]
        version_order_columns = (
            SqlAgentPluginVersion.version_major,
            SqlAgentPluginVersion.version_minor,
            SqlAgentPluginVersion.version_patch,
            SqlAgentPluginVersion.version_prerelease_sort_key,
            SqlAgentPluginVersion.created_at,
            SqlAgentPluginVersion.version,
        )
        column_map = {
            "organization": SqlAgentPluginVersion.organization,
            "source_type": SqlAgentPluginVersion.source_type,
            "status": SqlAgentPluginVersion.status,
            "version": version_order_columns,
            "created_at": SqlAgentPluginVersion.created_at,
            "last_updated_at": SqlAgentPluginVersion.last_updated_at,
        }
        order_clauses = parse_skill_registry_order_by(
            order_by,
            valid_keys=set(column_map),
            column_map=column_map,
            default_tiebreakers=[column.asc() for column in version_order_columns],
        )
        with self.ManagedSessionMaker() as session:
            query = self._agent_plugin_version_query(session).filter(
                SqlAgentPluginVersion.name == name,
                SqlAgentPluginVersion.organization == organization,
            )
            query = apply_skill_registry_filters(
                query,
                attribute_filters,
                column_map,
                SqlAgentPluginVersion,
                SqlAgentPluginVersionTag,
                tag_join_keys=["workspace", "organization", "name", "version"],
                dialect=self._get_dialect(),
            )
            if mcp_filters:
                readable_endpoint_ids = self._get_query(
                    session, SqlMCPAccessEndpoint
                ).with_entities(SqlMCPAccessEndpoint.id)
                mcp_matches = build_agent_plugin_mcp_member_query(
                    mcp_filters,
                    workspace=self._get_active_workspace(),
                    dialect=self._get_dialect(),
                    readable_endpoint_ids=readable_endpoint_ids,
                ).subquery()
                query = query.join(
                    mcp_matches,
                    sa.and_(
                        SqlAgentPluginVersion.workspace == mcp_matches.c.workspace,
                        SqlAgentPluginVersion.organization == mcp_matches.c.organization,
                        SqlAgentPluginVersion.name == mcp_matches.c.name,
                        SqlAgentPluginVersion.version == mcp_matches.c.version,
                    ),
                )
            rows = query.order_by(*order_clauses).offset(offset).limit(max_results + 1).all()
            page = paginate_results(
                rows,
                max_results=max_results,
                offset=offset,
                filter_string=filter_string,
                order_by=order_by,
                query_scope=token_scope,
            )
            # Populate the selected objects in this session without rechecking eligibility
            # after a concurrent Skill withdrawal. A scalar IN also works on SQL Server.
            for batch in chunk_list(page, self._ID_CHUNK_SIZE):
                (
                    self
                    ._get_query(session, SqlAgentPluginVersion)
                    .filter(
                        SqlAgentPluginVersion.name == name,
                        SqlAgentPluginVersion.organization == organization,
                        SqlAgentPluginVersion.version.in_([row.version for row in batch]),
                    )
                    .options(
                        load_only(SqlAgentPluginVersion.version),
                        subqueryload(SqlAgentPluginVersion.version_tags),
                        subqueryload(SqlAgentPluginVersion.members),
                        subqueryload(SqlAgentPluginVersion.mcp_members),
                    )
                    .all()
                )
            return PagedList([row.to_mlflow_entity() for row in page], page.token)

    @staticmethod
    def _validate_agent_plugin_status_reason(status_reason) -> None:
        if (
            status_reason is not NOT_SET
            and status_reason is not None
            and not isinstance(status_reason, str)
        ):
            raise MlflowException.invalid_parameter_value(
                "Agent Plugin status_reason must be a string or null"
            )

    def update_agent_plugin_version(
        self,
        name: str,
        version: str,
        organization: str = "",
        status: SkillStatus | str | None = NOT_SET,
        status_reason: str | None = NOT_SET,
        last_updated_by: str | None = None,
    ):
        self._validate_agent_plugin_identity(name, organization)
        self._validate_agent_plugin_status_reason(status_reason)
        if status is None:
            raise MlflowException.invalid_parameter_value(
                "status cannot be null; omit the field to leave it unchanged"
            )

        with self.ManagedSessionMaker(read_only=False) as session:
            plugin_version = self._get_agent_plugin_version_or_raise(
                session,
                name,
                version,
                organization,
                include_withdrawn=True,
            )
            current_status = SkillStatus(plugin_version.status)
            if status is NOT_SET and status_reason is NOT_SET:
                return plugin_version.to_mlflow_entity()

            if status is NOT_SET:
                if current_status in (SkillStatus.DRAFT, SkillStatus.DEPRECATED):
                    new_status = current_status
                    new_status_reason = status_reason
                elif status_reason not in (NOT_SET, None):
                    raise MlflowException.invalid_parameter_value(
                        "Active Agent Plugin versions cannot have a status_reason"
                    )
                else:
                    new_status = current_status
                    new_status_reason = None
            else:
                try:
                    new_status = SkillStatus(status)
                except (TypeError, ValueError) as e:
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid Agent Plugin status: {status!r}"
                    ) from e
                self._validate_skill_status_transition(current_status, new_status)
                new_status_reason = (
                    None
                    if new_status is SkillStatus.ACTIVE or status_reason is NOT_SET
                    else status_reason
                )

            now = max(get_current_time_millis(), plugin_version.last_updated_at + 1)
            updated = (
                self
                ._get_query(session, SqlAgentPluginVersion)
                .filter(
                    SqlAgentPluginVersion.name == name,
                    SqlAgentPluginVersion.organization == organization,
                    SqlAgentPluginVersion.version == version,
                    SqlAgentPluginVersion.status == current_status.value,
                    SqlAgentPluginVersion.last_updated_at == plugin_version.last_updated_at,
                )
                .update(
                    {
                        SqlAgentPluginVersion.status: new_status.value,
                        SqlAgentPluginVersion.status_reason: new_status_reason,
                        SqlAgentPluginVersion.last_updated_by: last_updated_by,
                        SqlAgentPluginVersion.last_updated_at: now,
                    },
                    synchronize_session=False,
                )
            )
            if updated != 1:
                raise MlflowException(
                    "Agent Plugin version changed while being updated; retry the operation",
                    error_code=RESOURCE_CONFLICT,
                )

            session.expire(
                plugin_version,
                attribute_names=[
                    "status",
                    "status_reason",
                    "last_updated_by",
                    "last_updated_at",
                ],
            )
            if new_status is SkillStatus.DELETED:
                self._delete_agent_plugin_aliases_for_version(session, plugin_version)
                return plugin_version.to_mlflow_entity(alias_names=[])
            return plugin_version.to_mlflow_entity()

    def delete_agent_plugin_version(
        self,
        name: str,
        version: str,
        organization: str = "",
        status_reason: str | None = None,
        last_updated_by: str | None = None,
    ) -> None:
        self._validate_agent_plugin_identity(name, organization)
        self._validate_agent_plugin_status_reason(status_reason)
        with self.ManagedSessionMaker(read_only=False) as session:
            plugin_version = self._get_agent_plugin_version_or_raise(
                session,
                name,
                version,
                organization,
                include_deleted=True,
                include_withdrawn=True,
            )
            current_status = SkillStatus(plugin_version.status)
            if current_status is SkillStatus.DELETED:
                raise MlflowException(
                    f"Agent Plugin version '{name}' version '{version}' not found",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            self._validate_skill_status_transition(current_status, SkillStatus.DELETED)

            now = max(get_current_time_millis(), plugin_version.last_updated_at + 1)
            updated = (
                self
                ._get_query(session, SqlAgentPluginVersion)
                .filter(
                    SqlAgentPluginVersion.name == name,
                    SqlAgentPluginVersion.organization == organization,
                    SqlAgentPluginVersion.version == version,
                    SqlAgentPluginVersion.status == current_status.value,
                    SqlAgentPluginVersion.last_updated_at == plugin_version.last_updated_at,
                )
                .update(
                    {
                        SqlAgentPluginVersion.status: SkillStatus.DELETED.value,
                        SqlAgentPluginVersion.status_reason: status_reason,
                        SqlAgentPluginVersion.last_updated_by: last_updated_by,
                        SqlAgentPluginVersion.last_updated_at: now,
                    },
                    synchronize_session=False,
                )
            )
            if updated != 1:
                raise MlflowException(
                    "Agent Plugin version changed while being deleted; retry the operation",
                    error_code=RESOURCE_CONFLICT,
                )

            self._delete_agent_plugin_aliases_for_version(session, plugin_version)

    # --- AgentPlugin tag operations ---

    def set_agent_plugin_tag(
        self,
        name: str,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        self._validate_agent_plugin_identity(name, organization)
        tag = _validate_skill_tag(key, value)
        with self.ManagedSessionMaker(read_only=False) as session:
            self._get_entity_or_raise(
                session,
                SqlAgentPlugin,
                {"name": name, "organization": organization},
                "Agent plugin",
            )
            existing_tag = (
                self
                ._get_query(session, SqlAgentPluginTag)
                .filter(
                    SqlAgentPluginTag.name == name,
                    SqlAgentPluginTag.organization == organization,
                    SqlAgentPluginTag.key == tag.key,
                )
                .one_or_none()
            )
            if existing_tag is not None:
                existing_tag.value = tag.value
            else:
                session.add(
                    self._with_workspace_field(
                        SqlAgentPluginTag(
                            name=name,
                            organization=organization,
                            key=tag.key,
                            value=tag.value,
                        )
                    )
                )

    def delete_agent_plugin_tag(
        self,
        name: str,
        key: str,
        organization: str = "",
    ) -> None:
        self._validate_agent_plugin_identity(name, organization)
        key = _validate_skill_tag(key, "").key
        with self.ManagedSessionMaker(read_only=False) as session:
            deleted = (
                self
                ._get_query(session, SqlAgentPluginTag)
                .filter(
                    SqlAgentPluginTag.name == name,
                    SqlAgentPluginTag.organization == organization,
                    SqlAgentPluginTag.key == key,
                )
                .delete(synchronize_session=False)
            )
            if deleted == 0:
                raise MlflowException(
                    f"Tag '{key}' not found on Agent plugin '{name}'",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

    def set_agent_plugin_version_tag(
        self,
        name: str,
        version: str,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        self._validate_agent_plugin_identity(name, organization)
        tag = _validate_skill_tag(key, value)
        with self.ManagedSessionMaker(read_only=False) as session:
            # A deleted or withdrawn version is not found here, as on a normal read.
            self._get_agent_plugin_version_or_raise(session, name, version, organization)
            existing_tag = (
                self
                ._get_query(session, SqlAgentPluginVersionTag)
                .filter(
                    SqlAgentPluginVersionTag.name == name,
                    SqlAgentPluginVersionTag.organization == organization,
                    SqlAgentPluginVersionTag.version == version,
                    SqlAgentPluginVersionTag.key == tag.key,
                )
                .one_or_none()
            )
            if existing_tag is not None:
                existing_tag.value = tag.value
            else:
                session.add(
                    self._with_workspace_field(
                        SqlAgentPluginVersionTag(
                            name=name,
                            organization=organization,
                            version=version,
                            key=tag.key,
                            value=tag.value,
                        )
                    )
                )

    def delete_agent_plugin_version_tag(
        self,
        name: str,
        version: str,
        key: str,
        organization: str = "",
    ) -> None:
        self._validate_agent_plugin_identity(name, organization)
        key = _validate_skill_tag(key, "").key
        with self.ManagedSessionMaker(read_only=False) as session:
            deleted = (
                self
                ._get_query(session, SqlAgentPluginVersionTag)
                .filter(
                    SqlAgentPluginVersionTag.name == name,
                    SqlAgentPluginVersionTag.organization == organization,
                    SqlAgentPluginVersionTag.version == version,
                    SqlAgentPluginVersionTag.key == key,
                )
                .delete(synchronize_session=False)
            )
            if deleted == 0:
                raise MlflowException(
                    f"Tag '{key}' not found on Agent plugin version '{name}' version '{version}'",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

    # --- AgentPlugin alias operations ---

    def get_agent_plugin_version_by_alias(self, name: str, alias: str, organization: str = ""):
        self._validate_agent_plugin_identity(name, organization)
        if isinstance(alias, str) and alias.lower() == "latest":
            return self.get_latest_agent_plugin_version(name, organization)
        _validate_alias_name(alias, resource_type="Agent plugin")
        _validate_alias_name_reserved(alias)
        with self.ManagedSessionMaker() as session:
            alias_row = (
                self
                ._get_query(session, SqlAgentPluginAlias)
                .filter(
                    SqlAgentPluginAlias.name == name,
                    SqlAgentPluginAlias.organization == organization,
                    SqlAgentPluginAlias.alias == alias,
                )
                .one_or_none()
            )
            if alias_row is None:
                raise MlflowException(
                    f"Alias '{alias}' not found for Agent plugin '{name}'",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

            plugin_version = (
                self
                ._agent_plugin_version_query(session)
                .filter(
                    SqlAgentPluginVersion.name == name,
                    SqlAgentPluginVersion.organization == organization,
                    SqlAgentPluginVersion.version == alias_row.version,
                )
                .one_or_none()
            )
            if plugin_version is None:
                raise MlflowException(
                    f"Alias '{alias}' for Agent plugin '{name}' points to a missing, deleted, "
                    "or withdrawn version",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            return plugin_version.to_mlflow_entity()

    def set_agent_plugin_alias(
        self, name: str, alias: str, version: str, organization: str = ""
    ) -> None:
        self._validate_agent_plugin_identity(name, organization)
        _validate_alias_name(alias, resource_type="Agent plugin")
        _validate_alias_name_reserved(alias)
        for attempt in range(self.SET_SKILL_ALIAS_RETRIES):
            try:
                with self.ManagedSessionMaker(read_only=False) as session:
                    self._get_agent_plugin_version_or_raise(session, name, version, organization)

                    # This no-op update locks the plugin version row the alias points to,
                    # until this `with` block ends. A concurrent soft delete of the same
                    # version therefore cannot interleave with the alias write.
                    locked = (
                        self
                        ._get_query(session, SqlAgentPluginVersion)
                        .filter(
                            SqlAgentPluginVersion.name == name,
                            SqlAgentPluginVersion.organization == organization,
                            SqlAgentPluginVersion.version == version,
                            SqlAgentPluginVersion.status != SkillStatus.DELETED.value,
                        )
                        .update(
                            {SqlAgentPluginVersion.status: SqlAgentPluginVersion.status},
                            synchronize_session=False,
                        )
                    )
                    if locked != 1:
                        raise MlflowException(
                            f"Agent plugin version '{name}' version '{version}' not found",
                            error_code=RESOURCE_DOES_NOT_EXIST,
                        )

                    alias_row = (
                        self
                        ._get_query(session, SqlAgentPluginAlias)
                        .filter(
                            SqlAgentPluginAlias.name == name,
                            SqlAgentPluginAlias.organization == organization,
                            SqlAgentPluginAlias.alias == alias,
                        )
                        .one_or_none()
                    )
                    if alias_row is None:
                        session.add(
                            self._with_workspace_field(
                                SqlAgentPluginAlias(
                                    name=name,
                                    organization=organization,
                                    alias=alias,
                                    version=version,
                                )
                            )
                        )
                    else:
                        alias_row.version = version
                    session.flush()
                    return
            except MlflowException as e:
                if not isinstance(e.__cause__, IntegrityError):
                    raise
                if attempt == self.SET_SKILL_ALIAS_RETRIES - 1:
                    raise

    def delete_agent_plugin_alias(self, name: str, alias: str, organization: str = "") -> None:
        self._validate_agent_plugin_identity(name, organization)
        if isinstance(alias, str) and alias.lower() == "latest":
            raise MlflowException(
                "The 'latest' alias is resolved automatically and cannot be deleted",
                error_code=INVALID_PARAMETER_VALUE,
            )
        _validate_alias_name(alias, resource_type="Agent plugin")
        _validate_alias_name_reserved(alias)
        with self.ManagedSessionMaker(read_only=False) as session:
            deleted = (
                self
                ._get_query(session, SqlAgentPluginAlias)
                .filter(
                    SqlAgentPluginAlias.name == name,
                    SqlAgentPluginAlias.organization == organization,
                    SqlAgentPluginAlias.alias == alias,
                )
                .delete(synchronize_session=False)
            )
            if deleted == 0:
                raise MlflowException(
                    f"Alias '{alias}' not found on Agent plugin '{name}'",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

    @staticmethod
    def _delete_agent_plugin_aliases_for_version(
        session, plugin_version: SqlAgentPluginVersion
    ) -> None:
        session.query(SqlAgentPluginAlias).filter(
            SqlAgentPluginAlias.workspace == plugin_version.workspace,
            SqlAgentPluginAlias.organization == plugin_version.organization,
            SqlAgentPluginAlias.name == plugin_version.name,
            SqlAgentPluginAlias.version == plugin_version.version,
        ).delete(synchronize_session=False)

    @staticmethod
    def _page_token_offset(
        page_token: str | None,
        filter_string: str | None,
        order_by: list[str] | None,
        token_scope: str,
    ) -> int:
        if not page_token:
            return 0
        token = SkillRegistryPaginationToken.decode(page_token)
        token.validate(filter_string, order_by, token_scope)
        return token.offset

    @staticmethod
    def _validate_skill_identity(name: str, organization: str) -> None:
        _validate_skill_name(name)
        _validate_organization_name(organization)

    @staticmethod
    def _validate_skill_version_source(
        source_type: str | None,
        source: str | None,
        ref: str | None,
        subpath: str | None,
        digest: str | None,
    ) -> None:
        try:
            parsed_source_type = SkillSourceType(source_type) if source_type is not None else None
        except (TypeError, ValueError) as e:
            raise MlflowException.invalid_parameter_value(
                f"Invalid Skill source type: {source_type!r}"
            ) from e

        for field_name, value in (
            ("source", source),
            ("ref", ref),
            ("subpath", subpath),
        ):
            if value is not None and (
                not isinstance(value, str) or len(value) > SKILL_VERSION_SOURCE_MAX_LENGTH
            ):
                raise MlflowException.invalid_parameter_value(
                    f"Skill version {field_name} must be a string of at most "
                    f"{SKILL_VERSION_SOURCE_MAX_LENGTH} characters."
                )

        if (
            parsed_source_type == SkillSourceType.MLFLOW
            and source is not None
            and artifact_path_from_uri(source) is None
        ):
            raise MlflowException.invalid_parameter_value(
                "Stored MLflow Skill sources require a direct mlflow-artifacts:/ URI."
            )

        if digest is not None and (
            not isinstance(digest, str)
            or len(digest) != SKILL_VERSION_DIGEST_LENGTH
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise MlflowException.invalid_parameter_value(
                "Skill version digest must be a "
                f"{SKILL_VERSION_DIGEST_LENGTH}-character lowercase hexadecimal string."
            )

        if ref is not None and parsed_source_type not in (None, SkillSourceType.GIT):
            raise MlflowException.invalid_parameter_value(
                "Skill version ref is only supported for Git sources."
            )

    @staticmethod
    def _validate_skill_version_status(status: str) -> str:
        try:
            parsed_status = SkillStatus(status)
        except (TypeError, ValueError) as e:
            raise MlflowException.invalid_parameter_value(
                f"Invalid SkillVersion status: {status!r}"
            ) from e

        if parsed_status not in (SkillStatus.ACTIVE, SkillStatus.DRAFT):
            raise MlflowException.invalid_parameter_value(
                "A newly created SkillVersion must have status 'active' or 'draft'."
            )
        return parsed_status.value

    def _assert_name_not_a_packaged_member(self, session, name: str, organization: str) -> None:
        """
        Refuse standalone creation for a name held by a packaged agent plugin member.

        Members of assembled plugins are ordinary standalone skills pinned by reference, so they
        do not reserve the name. Packaged members remain owned by the plugin and must be updated
        by re-importing the plugin instead.

        This is the shared ownership protocol for standalone and packaged registration paths:
        perform the check in the same write transaction as parent/version persistence, before
        parent creation or exact-match reuse. A caller may retry the transaction for version
        allocation collisions or deadlocks, but must propagate this permanent ownership conflict
        instead of treating it as an allocation collision.
        """
        workspace = self._with_workspace_field(SqlSkill(name=name, organization=organization))
        member = SqlAgentPluginVersionMember
        plugin_version = SqlAgentPluginVersion
        held_by = (
            session
            .query(plugin_version.organization, plugin_version.name, plugin_version.version)
            .join(
                member,
                (plugin_version.workspace == member.plugin_workspace)
                & (plugin_version.organization == member.plugin_organization)
                & (plugin_version.name == member.plugin_name)
                & (plugin_version.version == member.plugin_version),
            )
            .filter(
                member.plugin_workspace == workspace.workspace,
                member.member_organization == organization,
                member.member_name == name,
                plugin_version.source_type.isnot(None),
                plugin_version.source_type != SkillSourceType.ASSEMBLED.value,
            )
            .order_by(plugin_version.organization, plugin_version.name, plugin_version.version)
            .first()
        )
        if held_by is not None:
            plugin_organization, plugin_name, version = held_by
            plugin = (f"@{plugin_organization}/" if plugin_organization else "") + plugin_name
            raise _PackagedSkillOwnershipConflict(
                f"Skill '{name}' in organization '{organization}' is a member of the packaged "
                f"agent plugin '{plugin}' (version {version}) and cannot receive standalone "
                "versions; re-import the plugin to update it, or register under a different "
                "name or organization.",
                error_code=RESOURCE_ALREADY_EXISTS,
            )

    def _get_skill_or_raise(self, session, name: str, organization: str) -> SqlSkill:
        query, _ = self._skill_query(session)
        skill = query.filter(
            SqlSkill.name == name, SqlSkill.organization == organization
        ).one_or_none()
        if skill is None:
            raise MlflowException(
                f"Skill '{name}' not found in organization '{organization}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return skill

    def create_skill(
        self,
        name: str,
        organization: str = "",
        description: str | None = None,
        icons: list[RegistryIcon] | None = None,
        created_by: str | None = None,
    ) -> Skill:
        self._validate_skill_identity(name, organization)
        _validate_icon_payloads(icons, "icons")
        now = get_current_time_millis()
        with self.ManagedSessionMaker(read_only=False) as session:
            self._assert_name_not_a_packaged_member(session, name, organization)
            skill = self._with_workspace_field(
                SqlSkill(
                    name=name,
                    organization=organization,
                    description=description,
                    icons=icons,
                    search_text=build_skill_search_text(name=name, description=description),
                    created_by=created_by,
                    last_updated_by=created_by,
                    created_at=now,
                    last_updated_at=now,
                )
            )
            session.add(skill)
            try:
                session.flush()
            except IntegrityError as e:
                raise MlflowException(
                    f"Skill '{name}' already exists in organization '{organization}'",
                    error_code=RESOURCE_ALREADY_EXISTS,
                ) from e
            return skill.to_mlflow_entity()

    def get_skill(self, name: str, organization: str = "") -> Skill:
        self._validate_skill_identity(name, organization)
        with self.ManagedSessionMaker() as session:
            return self._get_skill_or_raise(session, name, organization).to_mlflow_entity()

    def update_skill(
        self,
        name: str,
        organization: str = "",
        description: str | None = NOT_SET,
        icons: list[RegistryIcon] | None = NOT_SET,
        last_updated_by: str | None = None,
    ) -> Skill:
        self._validate_skill_identity(name, organization)
        if icons is not NOT_SET:
            _validate_icon_payloads(icons, "icons")
        with self.ManagedSessionMaker(read_only=False) as session:
            skill = self._get_skill_or_raise(session, name, organization)
            if description is not NOT_SET:
                skill.description = description
                skill.search_text = build_skill_search_text(
                    name=skill.name,
                    description=skill.description,
                )
            if icons is not NOT_SET:
                skill.icons = icons
            skill.last_updated_by = last_updated_by
            skill.last_updated_at = get_current_time_millis()
            session.flush()
            query, _ = self._skill_query(session)
            skill = query.filter(SqlSkill.name == name, SqlSkill.organization == organization).one()
            return skill.to_mlflow_entity()

    def delete_skill(self, name: str, organization: str = "") -> None:
        self.delete_skill_and_collect_artifacts(name, organization)

    def record_agent_plugin_upload(self, path: str) -> None:
        with self.ManagedSessionMaker(read_only=False) as session:
            self._record_agent_plugin_upload(session, path)

    def _record_agent_plugin_upload(self, session, path: str | None) -> None:
        if (
            not path
            or not path.startswith(f"{AGENT_PLUGIN_UPLOAD_ROOT}/")
            or registry_upload_root("mlflow", to_artifact_uri(path)) != path
        ):
            raise MlflowException.invalid_parameter_value(
                "Expected a generated plugin upload path."
            )
        session.add(
            SqlAgentPluginUpload(workspace=self._get_active_workspace(), path=path, retired=False)
        )

    def delete_agent_plugin_and_collect_artifacts(
        self, name: str, organization: str = "", *, cascade: bool = False
    ) -> list[str]:
        self._validate_agent_plugin_identity(name, organization)
        if not isinstance(cascade, bool):
            raise MlflowException.invalid_parameter_value("cascade must be a boolean")
        return self._run_with_deadlock_retry(
            self._hard_delete_registry_parent, SqlAgentPlugin, name, organization, cascade
        )

    def delete_skill_and_collect_artifacts(self, name: str, organization: str = "") -> list[str]:
        self._validate_skill_identity(name, organization)
        return self._run_with_deadlock_retry(
            self._hard_delete_registry_parent, SqlSkill, name, organization, False
        )

    def _lock_registry_parent(self, session, model, name, organization, *, allow_missing=False):
        query = session.query(model).filter_by(
            workspace=self._get_active_workspace(), name=name, organization=organization
        )
        # Start with a write for SQLite and SQL Server. FOR UPDATE also conflicts with
        # concurrent version inserts' foreign-key locks on PostgreSQL.
        if not query.update(
            {model.last_updated_at: model.last_updated_at}, synchronize_session=False
        ):
            if allow_missing:
                return None
            kind = "Skill" if model is SqlSkill else "Agent plugin"
            raise MlflowException(
                f"{kind} '{name}' not found in organization '{organization}'",
                RESOURCE_DOES_NOT_EXIST,
            )
        return query.with_for_update().one()

    def _hard_delete_registry_parent(self, model, name, organization, cascade):
        with self.ManagedSessionMaker(read_only=False) as session:
            # Inspect surviving references after acquiring the upload lock. MySQL normally
            # uses a repeatable-read snapshot that can predate a concurrent holder's commit.
            if self._get_dialect() == MYSQL:
                session.connection(execution_options={"isolation_level": "READ COMMITTED"})
            parent = self._lock_registry_parent(session, model, name, organization)
            plugin = parent if model is SqlAgentPlugin else None
            skills = [parent] if model is SqlSkill else []
            if cascade:
                member = SqlAgentPluginVersionMember
                member_query = session.query(
                    member.member_organization, member.member_name
                ).filter_by(
                    plugin_workspace=plugin.workspace,
                    plugin_organization=organization,
                    plugin_name=name,
                )
                members = set(member_query.all())
                skills = [
                    self._lock_registry_parent(session, SqlSkill, member_name, member_org)
                    for member_org, member_name in sorted(members)
                ]
                # A Skill can be deleted and its name reused while we wait for the locks.
                if set(member_query.all()) != members:
                    raise MlflowException(
                        f"Skill membership changed while deleting agent plugin '{name}'. "
                        "Retry the deletion.",
                        RESOURCE_CONFLICT,
                    )

            # Check all incoming references before removing any memberships.
            stale = self._preflight_skill_deletions(session, skills, plugin)
            skill_versions = [version for skill in skills for version in skill.skill_versions]
            owned_skill_paths = {
                path
                for version in skill_versions
                if (
                    path := owned_skill_upload_path(
                        name=version.name,
                        organization=version.organization,
                        source_type=version.source_type,
                        source=version.source,
                        subpath=version.subpath,
                    )
                )
            }
            versions = skill_versions + (plugin.plugin_versions if plugin is not None else [])
            roots = {
                path
                for version in versions
                if (
                    path := registry_upload_root(
                        version.source_type,
                        version.source,
                        version.subpath,
                        workspace=parent.workspace,
                    )
                )
            }
            uploads = []
            for path in sorted(roots):
                upload = lock_upload(
                    session, parent.workspace, path, deleting_skill_owner=path in owned_skill_paths
                )
                if upload is not None and not upload.retired:
                    uploads.append(upload)

            try:
                for row in stale:
                    session.delete(row)
                if plugin is not None:
                    session.delete(plugin)
                session.flush()  # Release incoming memberships before deleting their Skills.
                for skill in skills:
                    session.delete(skill)
                session.flush()
            except IntegrityError as e:
                raise MlflowException(
                    f"'{name}' became referenced while it was being deleted; retry the delete.",
                    RESOURCE_CONFLICT,
                ) from e
            return release_unreferenced_uploads(session, uploads)

    def _preflight_skill_deletions(self, session, skills, plugin):
        member = SqlAgentPluginVersionMember
        version = SqlAgentPluginVersion
        stale = []
        conflicts = []
        for skill in skills:
            query = (
                session
                .query(member, version.status)
                .join(member.plugin_version_rel)
                .filter(
                    member.plugin_workspace == skill.workspace,
                    member.member_organization == skill.organization,
                    member.member_name == skill.name,
                )
            )
            if plugin is not None:
                query = query.filter(
                    sa.or_(
                        member.plugin_organization != plugin.organization,
                        member.plugin_name != plugin.name,
                    )
                )
            rows = (
                query
                .order_by(
                    member.plugin_organization,
                    member.plugin_name,
                    member.plugin_version,
                    member.member_version,
                )
                .with_for_update()
                .all()
            )
            if live := [row for row, status in rows if status != SkillStatus.DELETED.value]:
                shown = ", ".join(
                    (f"@{row.plugin_organization}/" if row.plugin_organization else "")
                    + f"{row.plugin_name}/{row.plugin_version} (skill version {row.member_version})"
                    for row in live[: self.MAX_REPORTED_BLOCKING_REFERENCES]
                )
                remaining = len(live) - self.MAX_REPORTED_BLOCKING_REFERENCES
                more = f", and {remaining} more" if remaining > 0 else ""
                conflicts.append(
                    f"Skill '{skill.name}' is referenced by live agent plugin versions: "
                    f"{shown}{more}."
                )
            stale.extend(row for row, status in rows if status == SkillStatus.DELETED.value)
        if conflicts:
            raise MlflowException(
                " ".join(conflicts) + " Delete or re-version those plugins first.",
                RESOURCE_CONFLICT,
            )
        return stale

    def search_skills(
        self,
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
        include_skill_identities: list[tuple[str, str]] | None = None,
        exclude_skill_identities: list[tuple[str, str]] | None = None,
    ) -> PagedList[Skill]:
        validate_max_results(max_results)
        token_scope = f"workspace:{self._get_active_workspace()}:{self.SKILL_SEARCH_TOKEN_SCOPE}"
        offset = self._page_token_offset(page_token, filter_string, order_by, token_scope)
        parsed_filters = SearchSkillUtils.parse_search_filter(filter_string)
        with self.ManagedSessionMaker() as session:
            query, resolved_latest_columns = self._skill_query(session)
            column_map = {
                "name": SqlSkill.name,
                "organization": SqlSkill.organization,
                "description": SqlSkill.description,
                "search_text": SqlSkill.search_text,
                "status": resolved_latest_columns["status"],
                "source_type": resolved_latest_columns["source_type"],
                "created_at": SqlSkill.created_at,
                "last_updated_at": SqlSkill.last_updated_at,
            }
            order_clauses = parse_skill_registry_order_by(
                order_by,
                valid_keys=set(SearchSkillUtils.VALID_SEARCH_ATTRIBUTE_KEYS),
                column_map=column_map,
                default_tiebreakers=[SqlSkill.organization.asc(), SqlSkill.name.asc()],
            )
            query = apply_skill_registry_filters(
                query,
                parsed_filters,
                column_map,
                SqlSkill,
                SqlSkillTag,
                tag_join_keys=["workspace", "organization", "name"],
                dialect=self._get_dialect(),
            )
            if include_skill_identities is not None:
                query = query.filter(
                    _skill_identity_predicate(include_skill_identities, self._get_dialect())
                )
            if exclude_skill_identities:
                query = query.filter(
                    ~_skill_identity_predicate(exclude_skill_identities, self._get_dialect())
                )
            rows = query.order_by(*order_clauses).offset(offset).limit(max_results + 1).all()
            skills = [skill.to_mlflow_entity() for skill in rows]
            return paginate_results(
                skills,
                max_results=max_results,
                offset=offset,
                filter_string=filter_string,
                order_by=order_by,
                query_scope=token_scope,
            )

    def _get_or_create_skill_for_version(
        self,
        session,
        name: str,
        organization: str,
        created_by: str | None = None,
        expected_parent_exists: bool | None = None,
    ) -> SqlSkill:
        skill = (
            self
            ._get_query(session, SqlSkill)
            .filter(SqlSkill.name == name, SqlSkill.organization == organization)
            .one_or_none()
        )
        if expected_parent_exists is not None and (skill is not None) != expected_parent_exists:
            raise MlflowException(
                (
                    f"Skill '{name}' no longer exists; this registration expected to update it."
                    if expected_parent_exists
                    else f"Skill '{name}' already exists; this registration expected to create it."
                ),
                RESOURCE_CONFLICT,
            )
        if skill is not None:
            return skill
        skill = self._with_workspace_field(
            SqlSkill(
                name=name,
                organization=organization,
                created_by=created_by,
                last_updated_by=created_by,
                search_text=build_skill_search_text(name=name),
            )
        )
        try:
            session.add(skill)
            session.flush()
        except IntegrityError as e:
            raise MlflowException(
                f"Skill '{name}' already exists in organization '{organization}'",
                error_code=RESOURCE_ALREADY_EXISTS,
            ) from e
        return skill

    def _persist_skill_version(
        self,
        session,
        name: str,
        organization: str,
        version: int,
        source_type: str | None = None,
        source: str | None = None,
        ref: str | None = None,
        subpath: str | None = None,
        digest: str | None = None,
        status: str = SkillStatus.ACTIVE.value,
        created_by: str | None = None,
        expected_parent_exists: bool | None = None,
    ) -> SkillVersion:
        self._validate_skill_identity(name, organization)
        self._validate_skill_version_source(source_type, source, ref, subpath, digest)
        _validate_skill_version(version)
        status = self._validate_skill_version_status(status)
        self._assert_name_not_a_packaged_member(session, name, organization)

        skill = self._get_or_create_skill_for_version(
            session,
            name,
            organization,
            created_by=created_by,
            expected_parent_exists=expected_parent_exists,
        )
        now = get_current_time_millis()
        check_package_reference(session, skill.workspace, source_type, source, subpath)
        skill_version = SqlSkillVersion(
            workspace=skill.workspace,
            organization=organization,
            name=name,
            version=version,
            source_type=source_type,
            source=source,
            ref=ref,
            subpath=subpath,
            digest=digest,
            status=status,
            created_by=created_by,
            last_updated_by=created_by,
            created_at=now,
            last_updated_at=now,
        )
        session.add(skill_version)
        try:
            session.flush()
        except IntegrityError as e:
            raise MlflowException(
                f"Skill version '{name}' version '{version}' already exists",
                error_code=RESOURCE_ALREADY_EXISTS,
            ) from e
        return skill_version.to_mlflow_entity()

    @record_usage_event(SkillRegistryCreateSkillVersionEvent)
    def create_skill_version(
        self,
        name: str,
        organization: str = "",
        source_type: str | None = None,
        source: str | None = None,
        ref: str | None = None,
        subpath: str | None = None,
        digest: str | None = None,
        status: str = SkillStatus.ACTIVE.value,
        created_by: str | None = None,
        expected_parent_exists: bool | None = None,
    ) -> SkillVersion:
        self._validate_skill_identity(name, organization)
        self._validate_skill_version_source(source_type, source, ref, subpath, digest)
        self._validate_skill_version_status(status)
        for attempt in range(self.CREATE_SKILL_VERSION_RETRIES):
            try:
                return self._run_with_deadlock_retry(
                    self._create_skill_version_once,
                    name=name,
                    organization=organization,
                    source_type=source_type,
                    source=source,
                    ref=ref,
                    subpath=subpath,
                    digest=digest,
                    status=status,
                    created_by=created_by,
                    expected_parent_exists=expected_parent_exists,
                )
            except MlflowException as e:
                if e.error_code != ErrorCode.Name(RESOURCE_ALREADY_EXISTS) or isinstance(
                    e, _PackagedSkillOwnershipConflict
                ):
                    raise
                more_retries = self.CREATE_SKILL_VERSION_RETRIES - attempt - 1
                _logger.info(
                    "Skill version creation conflict (name=%s, organization=%s); "
                    "retrying %s more time%s.",
                    name,
                    organization,
                    more_retries,
                    "s" if more_retries != 1 else "",
                )

        raise MlflowException(
            f"Skill version creation error (name={name}, organization={organization}). "
            f"Giving up after {self.CREATE_SKILL_VERSION_RETRIES} attempts.",
            error_code=RESOURCE_ALREADY_EXISTS,
        )

    def _create_skill_version_once(self, name: str, organization: str, **kwargs) -> SkillVersion:
        # Retry allocation and persistence together in a fresh transaction after a deadlock.
        with self.ManagedSessionMaker(read_only=False) as session:
            max_version = (
                self
                ._get_query(session, SqlSkillVersion)
                .with_entities(func.max(SqlSkillVersion.version))
                .filter(SqlSkillVersion.name == name, SqlSkillVersion.organization == organization)
                .scalar()
            )
            return self._persist_skill_version(
                session=session,
                name=name,
                organization=organization,
                version=(max_version or 0) + 1,
                **kwargs,
            )

    @record_usage_event(SkillRegistryBulkRegisterSkillsEvent)
    def bulk_register_skills(
        self,
        skill_definitions: list[dict[str, Any]],
        organization: str = "",
        created_by: str | None = None,
        expected_parent_exists: dict[str, bool] | None = None,
    ) -> list[SkillVersion]:
        if not isinstance(skill_definitions, list) or not skill_definitions:
            raise MlflowException.invalid_parameter_value(
                "Skill definitions must be a nonempty list."
            )
        definitions = {}
        repository_ref = None
        status = None
        for definition in skill_definitions:
            if not isinstance(definition, dict) or not isinstance(definition.get("name"), str):
                raise MlflowException.invalid_parameter_value(
                    "Each Skill definition must supply a name."
                )
            name = definition["name"]
            self._validate_skill_identity(name, organization)
            definition_status = self._validate_skill_version_status(
                definition.get("status", SkillStatus.ACTIVE.value)
            )
            if status is not None and definition_status != status:
                raise MlflowException.invalid_parameter_value(
                    "Bulk registration requires the same status for every Skill."
                )
            status = definition_status
            fields = {
                field: definition.get(field) for field in ("source", "ref", "subpath", "digest")
            }
            fields["subpath"] = normalize_subpath(fields["subpath"])
            source_type = definition.get("source_type", SkillSourceType.GIT.value)
            self._validate_skill_version_source(source_type, **fields)
            if (
                source_type != SkillSourceType.GIT.value
                or not fields["source"]
                or not fields["digest"]
            ):
                raise MlflowException.invalid_parameter_value(
                    "Bulk registration requires a Git source and digest for every Skill."
                )
            if name in definitions:
                raise MlflowException.invalid_parameter_value(f"Duplicate Skill name: {name!r}.")
            identity = (fields["source"], fields["ref"])
            if repository_ref is not None and repository_ref != identity:
                raise MlflowException.invalid_parameter_value(
                    "Bulk registration requires the same Git repository and ref for every Skill."
                )
            repository_ref = identity
            definitions[name] = {"source_type": source_type, **fields}

        for attempt in range(self.CREATE_SKILL_VERSION_RETRIES):
            try:
                return self._run_with_deadlock_retry(
                    self._bulk_register_skills_once,
                    definitions,
                    organization,
                    created_by,
                    status,
                    expected_parent_exists,
                )
            except MlflowException as e:
                # Retry creation/allocation collisions raised by persistence helpers.
                if (
                    e.error_code != ErrorCode.Name(RESOURCE_ALREADY_EXISTS)
                    or not isinstance(e.__cause__, IntegrityError)
                    or attempt == self.CREATE_SKILL_VERSION_RETRIES - 1
                ):
                    raise

    def _bulk_register_skills_once(
        self, definitions, organization, created_by, status, expected_parent_exists
    ):
        results = {}
        with self.ManagedSessionMaker(read_only=False) as session:
            names = sorted(definitions)
            # Start with writes before any snapshot reads. SQLite serializes writers here;
            # SQL Server takes an exclusive lock even though FOR UPDATE is omitted there.
            # Sorting every batch identically also reduces deadlocks on row-locking backends.
            for name in names:
                self._get_query(session, SqlSkill).filter(
                    SqlSkill.name == name, SqlSkill.organization == organization
                ).update(
                    {SqlSkill.last_updated_at: SqlSkill.last_updated_at}, synchronize_session=False
                )
            for name in names:
                self._assert_name_not_a_packaged_member(session, name, organization)
                parent = (
                    self
                    ._get_query(session, SqlSkill)
                    .filter(SqlSkill.name == name, SqlSkill.organization == organization)
                    .with_for_update()
                    .one_or_none()
                )
                if parent is None:
                    self._get_or_create_skill_for_version(
                        session,
                        name,
                        organization,
                        created_by,
                        expected_parent_exists=(
                            expected_parent_exists.get(name) if expected_parent_exists else None
                        ),
                    )
                elif (
                    expected_parent_exists is not None and expected_parent_exists.get(name) is False
                ):
                    raise MlflowException(
                        f"Skill '{name}' already exists; this registration expected to create it.",
                        RESOURCE_CONFLICT,
                    )

            for name in names:
                fields = definitions[name]
                self._assert_name_not_a_packaged_member(session, name, organization)
                versions = self._get_query(session, SqlSkillVersion).filter(
                    SqlSkillVersion.name == name, SqlSkillVersion.organization == organization
                )
                # Locking reads see current committed rows on MySQL even if a prior parent
                # lookup established an older repeatable-read snapshot during a creation race.
                candidates = (
                    versions
                    .filter(
                        SqlSkillVersion.status != SkillStatus.DELETED.value,
                        *(
                            getattr(SqlSkillVersion, field) == value
                            for field, value in fields.items()
                        ),
                    )
                    .order_by(SqlSkillVersion.version.desc())
                    .with_for_update()
                    .all()
                )
                # SQL equality may ignore case under the database's collation. Check all
                # candidates so a newer false match cannot hide an older exact match.
                match = next(
                    (
                        candidate
                        for candidate in candidates
                        if all(
                            getattr(candidate, field) == value for field, value in fields.items()
                        )
                    ),
                    None,
                )
                if match is not None:
                    results[name] = match.to_mlflow_entity()
                    continue
                latest = versions.order_by(SqlSkillVersion.version.desc()).with_for_update().first()
                results[name] = self._persist_skill_version(
                    session=session,
                    name=name,
                    organization=organization,
                    version=latest.version + 1 if latest is not None else 1,
                    created_by=created_by,
                    status=status,
                    **fields,
                )
        return [results[name] for name in definitions]

    def get_skill_version(
        self,
        name: str,
        version: int,
        organization: str = "",
    ) -> SkillVersion:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)
        with self.ManagedSessionMaker() as session:
            skill_version = (
                self
                ._get_query(session, SqlSkillVersion)
                .filter(
                    SqlSkillVersion.name == name,
                    SqlSkillVersion.organization == organization,
                    SqlSkillVersion.version == version,
                    SqlSkillVersion.status != SkillStatus.DELETED.value,
                )
                .one_or_none()
            )
            if skill_version is None:
                raise MlflowException(
                    f"Skill version '{name}' version '{version}' not found",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            return skill_version.to_mlflow_entity()

    def search_skill_versions(
        self,
        name: str,
        organization: str = "",
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> PagedList[SkillVersion]:
        self._validate_skill_identity(name, organization)
        validate_max_results(max_results)
        token_scope = (
            f"workspace:{self._get_active_workspace()}:"
            f"{self.SKILL_VERSION_SEARCH_TOKEN_SCOPE_PREFIX}:{organization}/{name}"
        )
        offset = self._page_token_offset(page_token, filter_string, order_by, token_scope)
        parsed_filters = SearchSkillVersionUtils.parse_search_filter(filter_string)
        column_map = {
            "status": SqlSkillVersion.status,
            "organization": SqlSkillVersion.organization,
            "source_type": SqlSkillVersion.source_type,
            "digest": SqlSkillVersion.digest,
            "version": SqlSkillVersion.version,
            "created_at": SqlSkillVersion.created_at,
            "last_updated_at": SqlSkillVersion.last_updated_at,
        }
        order_clauses = parse_skill_registry_order_by(
            order_by,
            valid_keys=set(SearchSkillVersionUtils.VALID_SEARCH_ATTRIBUTE_KEYS),
            column_map=column_map,
            default_tiebreakers=[SqlSkillVersion.version.asc()],
        )
        with self.ManagedSessionMaker() as session:
            query = self._skill_version_query(session).filter(
                SqlSkillVersion.name == name,
                SqlSkillVersion.organization == organization,
            )
            query = apply_skill_registry_filters(
                query,
                parsed_filters,
                column_map,
                SqlSkillVersion,
                SqlSkillVersionTag,
                tag_join_keys=["workspace", "organization", "name", "version"],
                dialect=self._get_dialect(),
            )
            rows = query.order_by(*order_clauses).offset(offset).limit(max_results + 1).all()
            versions = [version.to_mlflow_entity() for version in rows]
            return paginate_results(
                versions,
                max_results=max_results,
                offset=offset,
                filter_string=filter_string,
                order_by=order_by,
                query_scope=token_scope,
            )

    # --- Skill version lifecycle operations ---

    SET_SKILL_ALIAS_RETRIES = 3

    def _skill_version_query(self, session, *, include_deleted=False, load_version_tags=True):
        query = self._get_query(session, SqlSkillVersion)
        if not include_deleted:
            query = query.filter(SqlSkillVersion.status != SkillStatus.DELETED.value)
        if load_version_tags:
            query = query.options(subqueryload(SqlSkillVersion.version_tags))
        return query

    def _get_skill_version_or_raise(
        self,
        session,
        name: str,
        version: int,
        organization: str,
        *,
        include_deleted: bool = False,
        load_version_tags: bool = True,
        columns_only: bool = False,
    ) -> SqlSkillVersion:
        query = self._skill_version_query(
            session,
            include_deleted=include_deleted,
            load_version_tags=load_version_tags and not columns_only,
        ).filter(
            SqlSkillVersion.name == name,
            SqlSkillVersion.organization == organization,
            SqlSkillVersion.version == version,
        )
        if columns_only:
            query = query.with_entities(
                SqlSkillVersion.workspace,
                SqlSkillVersion.organization,
                SqlSkillVersion.name,
                SqlSkillVersion.version,
                SqlSkillVersion.status,
            )
        skill_version = query.one_or_none()
        if skill_version is None:
            raise MlflowException(
                f"Skill version '{name}' version '{version}' not found",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return skill_version

    @staticmethod
    def _validate_skill_status_transition(current: SkillStatus, new: SkillStatus) -> None:
        allowed = VALID_SKILL_STATUS_TRANSITIONS.get(current, set())
        if new not in allowed:
            raise MlflowException(
                f"Invalid status transition from '{current}' to '{new}'. "
                f"Allowed transitions: {sorted(str(status) for status in allowed)}",
                error_code=INVALID_PARAMETER_VALUE,
            )

    def update_skill_version(
        self,
        name: str,
        version: int,
        organization: str = "",
        status: SkillStatus | str | None = NOT_SET,
        last_updated_by: str | None = None,
    ):
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)
        if status is None:
            raise MlflowException.invalid_parameter_value(
                "status cannot be null; omit the field to leave it unchanged"
            )

        with self.ManagedSessionMaker(read_only=False) as session:
            skill_version = self._get_skill_version_or_raise(session, name, version, organization)
            current_status = SkillStatus(skill_version.status)
            if status is NOT_SET:
                return skill_version.to_mlflow_entity()

            try:
                new_status = SkillStatus(status)
            except (TypeError, ValueError) as e:
                raise MlflowException.invalid_parameter_value(
                    f"Invalid SkillVersion status: {status!r}"
                ) from e
            self._validate_skill_status_transition(current_status, new_status)

            now = get_current_time_millis()
            updated = (
                self
                ._get_query(session, SqlSkillVersion)
                .filter(
                    SqlSkillVersion.name == name,
                    SqlSkillVersion.organization == organization,
                    SqlSkillVersion.version == version,
                    SqlSkillVersion.status == current_status.value,
                )
                .update(
                    {
                        SqlSkillVersion.status: new_status.value,
                        SqlSkillVersion.status_reason: None,
                        SqlSkillVersion.last_updated_by: last_updated_by,
                        SqlSkillVersion.last_updated_at: now,
                    },
                    synchronize_session=False,
                )
            )
            if updated != 1:
                raise MlflowException(
                    "Skill version changed while being updated; retry the operation",
                    error_code=RESOURCE_CONFLICT,
                )

            session.expire(
                skill_version,
                attribute_names=["status", "status_reason", "last_updated_by", "last_updated_at"],
            )
            if new_status is SkillStatus.DELETED:
                self._delete_skill_aliases_for_version(session, skill_version)
                return skill_version.to_mlflow_entity(alias_names=[])
            return skill_version.to_mlflow_entity()

    def delete_skill_version(
        self,
        name: str,
        version: int,
        organization: str = "",
        last_updated_by: str | None = None,
    ) -> None:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)
        with self.ManagedSessionMaker(read_only=False) as session:
            skill_version = self._get_skill_version_or_raise(
                session,
                name,
                version,
                organization,
                include_deleted=True,
                columns_only=True,
            )
            current_status = SkillStatus(skill_version.status)
            if current_status is SkillStatus.DELETED:
                raise MlflowException(
                    f"Skill version '{name}' version '{version}' not found",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            self._validate_skill_status_transition(current_status, SkillStatus.DELETED)

            now = get_current_time_millis()
            updated = (
                self
                ._get_query(session, SqlSkillVersion)
                .filter(
                    SqlSkillVersion.name == name,
                    SqlSkillVersion.organization == organization,
                    SqlSkillVersion.version == version,
                    SqlSkillVersion.status == current_status.value,
                )
                .update(
                    {
                        SqlSkillVersion.status: SkillStatus.DELETED.value,
                        SqlSkillVersion.status_reason: None,
                        SqlSkillVersion.last_updated_by: last_updated_by,
                        SqlSkillVersion.last_updated_at: now,
                    },
                    synchronize_session=False,
                )
            )
            if updated != 1:
                raise MlflowException(
                    "Skill version changed while being deleted; retry the operation",
                    error_code=RESOURCE_CONFLICT,
                )

            self._delete_skill_aliases_for_version(session, skill_version)

    def _resolve_latest_skill_version(self, session, name: str, organization: str):
        self._get_entity_or_raise(
            session,
            SqlSkill,
            {"name": name, "organization": organization},
            "Skill",
        )
        skill_version = self._latest_resolved_skill_version_query(
            session, name, organization
        ).first()
        if skill_version is None:
            raise MlflowException(
                f"No resolved latest version found for skill '{name}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return skill_version

    def _latest_resolved_skill_version_query(self, session, name: str, organization: str):
        status_priority = sa.case(
            (SqlSkillVersion.status == SkillStatus.ACTIVE.value, 0),
            else_=1,
        )
        return (
            self
            ._skill_version_query(session)
            .filter(
                SqlSkillVersion.name == name,
                SqlSkillVersion.organization == organization,
            )
            .order_by(status_priority.asc(), SqlSkillVersion.version.desc())
        )

    def get_latest_skill_version(self, name: str, organization: str = ""):
        self._validate_skill_identity(name, organization)
        with self.ManagedSessionMaker() as session:
            return self._resolve_latest_skill_version(
                session, name, organization
            ).to_mlflow_entity()

    # --- Skill alias operations ---

    def get_skill_version_by_alias(self, name: str, alias: str, organization: str = ""):
        self._validate_skill_identity(name, organization)
        if isinstance(alias, str) and alias.lower() == "latest":
            return self.get_latest_skill_version(name, organization)
        _validate_alias_name(alias, resource_type="Skill")
        _validate_alias_name_reserved(alias)

        with self.ManagedSessionMaker() as session:
            alias_row = (
                self
                ._get_query(session, SqlSkillAlias)
                .filter(
                    SqlSkillAlias.name == name,
                    SqlSkillAlias.organization == organization,
                    SqlSkillAlias.alias == alias,
                )
                .one_or_none()
            )
            if alias_row is None:
                raise MlflowException(
                    f"Alias '{alias}' not found for skill '{name}'",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            skill_version = (
                self
                ._skill_version_query(session)
                .filter(
                    SqlSkillVersion.name == name,
                    SqlSkillVersion.organization == organization,
                    SqlSkillVersion.version == alias_row.version,
                )
                .one_or_none()
            )
            if skill_version is None:
                raise MlflowException(
                    f"Alias '{alias}' for skill '{name}' points to a missing or deleted version",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            return skill_version.to_mlflow_entity()

    def set_skill_alias(self, name: str, alias: str, version: int, organization: str = "") -> None:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)
        _validate_alias_name(alias, resource_type="Skill")
        _validate_alias_name_reserved(alias)
        for attempt in range(self.SET_SKILL_ALIAS_RETRIES):
            try:
                with self.ManagedSessionMaker(read_only=False) as session:
                    skill_version = (
                        self
                        ._get_query(session, SqlSkillVersion)
                        .filter(
                            SqlSkillVersion.name == name,
                            SqlSkillVersion.organization == organization,
                            SqlSkillVersion.version == version,
                        )
                        .one_or_none()
                    )
                    if skill_version is None or skill_version.status == SkillStatus.DELETED.value:
                        raise MlflowException(
                            f"Skill version '{name}' version '{version}' not found or is deleted",
                            error_code=RESOURCE_DOES_NOT_EXIST,
                        )

                    # Acquire the version row's write lock before checking aliases. This
                    # serializes alias creation with a concurrent soft delete on databases
                    # that support row locks and starts a write transaction on SQLite.
                    locked = (
                        self
                        ._get_query(session, SqlSkillVersion)
                        .filter(
                            SqlSkillVersion.name == name,
                            SqlSkillVersion.organization == organization,
                            SqlSkillVersion.version == version,
                            SqlSkillVersion.status != SkillStatus.DELETED.value,
                        )
                        .update(
                            {SqlSkillVersion.status: SqlSkillVersion.status},
                            synchronize_session=False,
                        )
                    )
                    if locked != 1:
                        raise MlflowException(
                            f"Skill version '{name}' version '{version}' not found or is deleted",
                            error_code=RESOURCE_DOES_NOT_EXIST,
                        )

                    alias_row = (
                        self
                        ._get_query(session, SqlSkillAlias)
                        .filter(
                            SqlSkillAlias.name == name,
                            SqlSkillAlias.organization == organization,
                            SqlSkillAlias.alias == alias,
                        )
                        .one_or_none()
                    )
                    if alias_row is None:
                        alias_row = self._with_workspace_field(
                            SqlSkillAlias(
                                name=name,
                                organization=organization,
                                alias=alias,
                                version=version,
                            )
                        )
                        session.add(alias_row)
                    else:
                        alias_row.version = version
                    session.flush()
                    return
            except MlflowException as e:
                if not isinstance(e.__cause__, IntegrityError):
                    raise
                if attempt == self.SET_SKILL_ALIAS_RETRIES - 1:
                    raise

    def delete_skill_alias(self, name: str, alias: str, organization: str = "") -> None:
        self._validate_skill_identity(name, organization)
        if isinstance(alias, str) and alias.lower() == "latest":
            raise MlflowException(
                "The 'latest' alias is resolved automatically and cannot be deleted",
                error_code=INVALID_PARAMETER_VALUE,
            )
        _validate_alias_name(alias, resource_type="Skill")
        _validate_alias_name_reserved(alias)
        with self.ManagedSessionMaker(read_only=False) as session:
            alias_row = (
                self
                ._get_query(session, SqlSkillAlias)
                .filter(
                    SqlSkillAlias.name == name,
                    SqlSkillAlias.organization == organization,
                    SqlSkillAlias.alias == alias,
                )
                .one_or_none()
            )
            if alias_row is None:
                raise MlflowException(
                    f"Alias '{alias}' not found on skill '{name}'",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            session.delete(alias_row)

    @staticmethod
    def _delete_skill_aliases_for_version(session, skill_version: SqlSkillVersion) -> None:
        session.query(SqlSkillAlias).filter(
            SqlSkillAlias.workspace == skill_version.workspace,
            SqlSkillAlias.organization == skill_version.organization,
            SqlSkillAlias.name == skill_version.name,
            SqlSkillAlias.version == skill_version.version,
        ).delete(synchronize_session=False)

    def set_skill_tag(
        self,
        name: str,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        tag = _validate_skill_tag(key, value)
        key = tag.key
        value = tag.value
        with self.ManagedSessionMaker(read_only=False) as session:
            self._get_entity_or_raise(
                session,
                SqlSkill,
                {"name": name, "organization": organization},
                "Skill",
            )
            existing_tag = (
                self
                ._get_query(session, SqlSkillTag)
                .filter(
                    SqlSkillTag.name == name,
                    SqlSkillTag.organization == organization,
                    SqlSkillTag.key == key,
                )
                .one_or_none()
            )
            if existing_tag is not None:
                existing_tag.value = value
            else:
                session.add(
                    self._with_workspace_field(
                        SqlSkillTag(
                            name=name,
                            organization=organization,
                            key=key,
                            value=value,
                        )
                    )
                )

    def delete_skill_tag(
        self,
        name: str,
        key: str,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        key = _validate_skill_tag(key, "").key
        with self.ManagedSessionMaker(read_only=False) as session:
            deleted = (
                self
                ._get_query(session, SqlSkillTag)
                .filter(
                    SqlSkillTag.name == name,
                    SqlSkillTag.organization == organization,
                    SqlSkillTag.key == key,
                )
                .delete(synchronize_session=False)
            )
            if deleted == 0:
                raise MlflowException(
                    f"Tag '{key}' not found on Skill '{name}'",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

    def set_skill_version_tag(
        self,
        name: str,
        version: int,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)
        tag = _validate_skill_tag(key, value)
        key = tag.key
        value = tag.value
        with self.ManagedSessionMaker(read_only=False) as session:
            self._get_skill_version_or_raise(
                session,
                name,
                version,
                organization,
                columns_only=True,
            )
            existing_tag = (
                self
                ._get_query(session, SqlSkillVersionTag)
                .filter(
                    SqlSkillVersionTag.name == name,
                    SqlSkillVersionTag.organization == organization,
                    SqlSkillVersionTag.version == version,
                    SqlSkillVersionTag.key == key,
                )
                .one_or_none()
            )
            if existing_tag is not None:
                existing_tag.value = value
            else:
                session.add(
                    self._with_workspace_field(
                        SqlSkillVersionTag(
                            name=name,
                            organization=organization,
                            version=version,
                            key=key,
                            value=value,
                        )
                    )
                )

    def delete_skill_version_tag(
        self,
        name: str,
        version: int,
        key: str,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)
        key = _validate_skill_tag(key, "").key
        with self.ManagedSessionMaker(read_only=False) as session:
            deleted = (
                self
                ._get_query(session, SqlSkillVersionTag)
                .filter(
                    SqlSkillVersionTag.name == name,
                    SqlSkillVersionTag.organization == organization,
                    SqlSkillVersionTag.version == version,
                    SqlSkillVersionTag.key == key,
                )
                .delete(synchronize_session=False)
            )
            if deleted == 0:
                raise MlflowException(
                    f"Tag '{key}' not found on Skill version '{name}' version '{version}'",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
