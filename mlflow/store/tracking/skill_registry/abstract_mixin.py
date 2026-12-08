from __future__ import annotations

from typing import Any

from mlflow.entities.agent_plugin import AgentPlugin
from mlflow.entities.agent_plugin_version import AgentPluginVersion
from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.entities.skill import RegistryIcon, Skill, SkillStatus
from mlflow.entities.skill_version import SkillVersion
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.tracking import NOT_SET, SEARCH_MAX_RESULTS_DEFAULT


class SkillRegistryMixin:
    """Mixin providing the Skill Registry interface for tracking stores."""

    def create_skill(
        self,
        name: str,
        organization: str = "",
        description: str | None = None,
        icons: list[RegistryIcon] | None = None,
        created_by: str | None = None,
    ) -> Skill:
        raise NotImplementedError(self.__class__.__name__)

    def get_skill(self, name: str, organization: str = "") -> Skill:
        raise NotImplementedError(self.__class__.__name__)

    def update_skill(
        self,
        name: str,
        organization: str = "",
        description: str | None = NOT_SET,
        icons: list[RegistryIcon] | None = NOT_SET,
        last_updated_by: str | None = None,
    ) -> Skill:
        raise NotImplementedError(self.__class__.__name__)

    def delete_skill(self, name: str, organization: str = "") -> None:
        """Hard-delete a skill with its versions, tags, and aliases.

        The delete fails without removing anything while one of the Skill's versions is a member
        of a live, non-deleted Agent Plugin version.
        """
        raise NotImplementedError(self.__class__.__name__)

    def delete_skill_and_collect_artifacts(self, name: str, organization: str = "") -> list[str]:
        """
        Hard-delete a skill like ``delete_skill`` and return the artifact paths its versions owned.

        Artifact storage is not transactional with the registry database, so the paths are
        captured and the row deletion committed in one transaction, and the caller reclaims the
        returned paths afterwards, best-effort. This includes a registry-owned plugin package
        when the deleted Skill held its last stored reference.
        """
        raise NotImplementedError(self.__class__.__name__)

    def search_skills(
        self,
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
        include_skill_identities: list[tuple[str, str]] | None = None,
        exclude_skill_identities: list[tuple[str, str]] | None = None,
    ) -> PagedList[Skill]:
        """Search with exact ``(organization, name)`` filters before pagination.

        ``include_skill_identities`` is the effective selector: ``None`` selects all Skills,
        and an empty list selects none. The API handler intersects the caller's selector
        with the auth app's scope before calling this method. ``exclude_skill_identities``
        removes exact identities. Both filters apply before pagination and may change
        between pages; tokens bind to the workspace, query filter, and ordering only.
        The REST store can subtract exclusions from a finite include selector; it rejects
        exclusions from an unrestricted result set before fetching results.
        """
        raise NotImplementedError(self.__class__.__name__)

    def create_skill_version(
        self,
        name: str,
        organization: str = "",
        source_type: str | None = None,
        source: str | None = None,
        ref: str | None = None,
        subpath: str | None = None,
        digest: str | None = None,
        status: str = "active",
        created_by: str | None = None,
        expected_parent_exists: bool | None = None,
    ) -> SkillVersion:
        """Create a version, creating its parent Skill when necessary.

        ``expected_parent_exists`` guards the parent state observed by the caller:
        ``True`` requires an existing parent, ``False`` requires a missing parent,
        and ``None`` leaves either state valid. A mismatch raises ``RESOURCE_CONFLICT``
        before creating a parent or version. This is a storage consistency check;
        the caller must authorize the expected operation separately.
        Stores that cannot enforce the precondition atomically, including the REST store,
        must reject a non-``None`` expectation before writing.
        """
        raise NotImplementedError(self.__class__.__name__)

    def bulk_register_skills(
        self,
        skill_definitions: list[dict[str, Any]],
        organization: str = "",
        created_by: str | None = None,
        expected_parent_exists: dict[str, bool] | None = None,
    ) -> list[SkillVersion]:
        """Atomically register standalone skills from one Git repository and ref.

        Reuse the highest non-deleted version with matching source, ref, subpath, and digest,
        preserving its status even when it differs from the requested status. Otherwise create
        a version with the requested status using ordinary registration's allocation.
        Results follow input order; any failure rolls back the entire batch.

        Args:
            skill_definitions: Nonempty list of normalized definitions with unique names,
                Git sources, and digests from the same repository and ref. Each definition's
                ``status`` must be ``active`` (default) or ``draft`` and must be the same
                across the batch. Status is validated per definition and applies only to
                newly created versions.
            organization: Organization shared by all definitions.
            created_by: Authenticated creator for new records.
            expected_parent_exists: Optional map of Skill names to required parent states.
                ``True`` requires an existing parent and ``False`` requires a missing one;
                omitted names are unconstrained. A mismatch raises ``RESOURCE_CONFLICT``
                and rolls back the entire batch before any result is committed.
                Stores that cannot enforce these preconditions atomically, including the
                REST store, must reject a nonempty map before writing.

        Returns:
            Reused or created versions in input order, potentially with different statuses.

        Raises:
            MlflowException: If metadata, requested status, or batch constraints are invalid,
                or a Skill name conflicts with a packaged member.
        """
        raise NotImplementedError(self.__class__.__name__)

    def get_skill_version(
        self,
        name: str,
        version: int,
        organization: str = "",
    ) -> SkillVersion:
        raise NotImplementedError(self.__class__.__name__)

    def search_skill_versions(
        self,
        name: str,
        organization: str = "",
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> PagedList[SkillVersion]:
        raise NotImplementedError(self.__class__.__name__)

    def set_skill_tag(
        self,
        name: str,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    def delete_skill_tag(
        self,
        name: str,
        key: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    def set_skill_version_tag(
        self,
        name: str,
        version: int,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    def delete_skill_version_tag(
        self,
        name: str,
        version: int,
        key: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    def get_skill_version_by_alias(
        self,
        name: str,
        alias: str,
        organization: str = "",
    ) -> SkillVersion:
        raise NotImplementedError(self.__class__.__name__)

    def get_latest_skill_version(
        self,
        name: str,
        organization: str = "",
    ) -> SkillVersion:
        """Retrieve the version resolved as latest for a skill."""
        raise NotImplementedError(self.__class__.__name__)

    def update_skill_version(
        self,
        name: str,
        version: int,
        organization: str = "",
        status: SkillStatus | None = NOT_SET,
        last_updated_by: str | None = None,
    ) -> SkillVersion:
        raise NotImplementedError(self.__class__.__name__)

    def delete_skill_version(
        self,
        name: str,
        version: int,
        organization: str = "",
        last_updated_by: str | None = None,
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    def set_skill_alias(
        self,
        name: str,
        alias: str,
        version: int,
        organization: str = "",
    ) -> None:
        """Set an alias on a non-deleted skill version."""
        raise NotImplementedError(self.__class__.__name__)

    def delete_skill_alias(
        self,
        name: str,
        alias: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    # --- AgentPlugin operations ---

    def record_agent_plugin_upload(self, path: str) -> None:
        """Record a new, server-generated package path after the registry writes its bytes."""
        raise NotImplementedError(self.__class__.__name__)

    def delete_agent_plugin(
        self, name: str, organization: str = "", *, cascade: bool = False
    ) -> None:
        """Hard-delete a plugin, optionally including its independently deletable Skill members."""
        self.delete_agent_plugin_and_collect_artifacts(name, organization, cascade=cascade)

    def delete_agent_plugin_and_collect_artifacts(
        self, name: str, organization: str = "", *, cascade: bool = False
    ) -> list[str]:
        """Delete atomically and return newly unreferenced, registry-owned paths after commit."""
        raise NotImplementedError(self.__class__.__name__)

    def create_agent_plugin(
        self,
        name: str,
        organization: str = "",
        description: str | None = None,
        icons: list[RegistryIcon] | None = None,
        created_by: str | None = None,
    ) -> AgentPlugin:
        raise NotImplementedError(self.__class__.__name__)

    def get_agent_plugin(self, name: str, organization: str = "") -> AgentPlugin:
        raise NotImplementedError(self.__class__.__name__)

    def search_agent_plugins(
        self,
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> PagedList[AgentPlugin]:
        raise NotImplementedError(self.__class__.__name__)

    def update_agent_plugin(
        self,
        name: str,
        organization: str = "",
        description: str | None = NOT_SET,
        icons: list[RegistryIcon] | None = NOT_SET,
        last_updated_by: str | None = None,
    ) -> AgentPlugin:
        raise NotImplementedError(self.__class__.__name__)

    # --- AgentPluginVersion operations ---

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
    ) -> AgentPluginVersion:
        """Create or reuse the parent and atomically register one version."""
        raise NotImplementedError(self.__class__.__name__)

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
    ) -> tuple[AgentPluginVersion, list[SkillVersion]]:
        """Create a packaged plugin, fresh member versions, and endpoints in one transaction.

        Inputs are client-prepared metadata; this method never downloads packages. The
        server validates uploaded or existing artifact content before calling it. Stores
        without transactional import support must fail without partially registering members.
        """
        raise NotImplementedError(self.__class__.__name__)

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
    ) -> AgentPluginVersion:
        """Create a version after validating and resolving its member inputs.

        Implementations must validate the manifest and resolve Skill aliases to
        concrete versions in the same transaction as version and membership
        persistence. MCP endpoint objects may represent either a new inline
        endpoint or an existing endpoint ID.
        """
        raise NotImplementedError(self.__class__.__name__)

    def get_agent_plugin_version(
        self,
        name: str,
        version: str,
        organization: str = "",
    ) -> AgentPluginVersion:
        raise NotImplementedError(self.__class__.__name__)

    def get_latest_agent_plugin_version(
        self,
        name: str,
        organization: str = "",
    ) -> AgentPluginVersion:
        raise NotImplementedError(self.__class__.__name__)

    def search_agent_plugin_versions(
        self,
        name: str,
        organization: str = "",
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> PagedList[AgentPluginVersion]:
        raise NotImplementedError(self.__class__.__name__)

    def update_agent_plugin_version(
        self,
        name: str,
        version: str,
        organization: str = "",
        status: SkillStatus | str | None = NOT_SET,
        status_reason: str | None = NOT_SET,
        last_updated_by: str | None = None,
    ) -> AgentPluginVersion:
        raise NotImplementedError(self.__class__.__name__)

    def delete_agent_plugin_version(
        self,
        name: str,
        version: str,
        organization: str = "",
        status_reason: str | None = None,
        last_updated_by: str | None = None,
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    # --- AgentPlugin tag operations ---

    def set_agent_plugin_tag(
        self,
        name: str,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    def delete_agent_plugin_tag(
        self,
        name: str,
        key: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    def set_agent_plugin_version_tag(
        self,
        name: str,
        version: str,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    def delete_agent_plugin_version_tag(
        self,
        name: str,
        version: str,
        key: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    # --- AgentPlugin alias operations ---

    def get_agent_plugin_version_by_alias(
        self,
        name: str,
        alias: str,
        organization: str = "",
    ) -> AgentPluginVersion:
        raise NotImplementedError(self.__class__.__name__)

    def set_agent_plugin_alias(
        self,
        name: str,
        alias: str,
        version: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)

    def delete_agent_plugin_alias(
        self,
        name: str,
        alias: str,
        organization: str = "",
    ) -> None:
        raise NotImplementedError(self.__class__.__name__)
