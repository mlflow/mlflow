import pytest

from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.entities.skill import SkillStatus
from mlflow.entities.skill_source import SkillSourceType
from mlflow.exceptions import MlflowException
from mlflow.store.tracking.dbmodels.models import SqlMCPAccessEndpoint
from mlflow.utils.workspace_context import WorkspaceContext

pytestmark = pytest.mark.notrackingurimock

_PLUGIN_SCHEMA = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"


def _create_plugin_version(
    store,
    version="1.0.0",
    *,
    name="developer-tools",
    organization="acme",
    status=SkillStatus.ACTIVE,
    skills=None,
    mcp_servers=None,
    manifest=None,
    source=None,
):
    return store.create_agent_plugin_version(
        name,
        organization=organization,
        version=version,
        plugin_json={
            "$schema": _PLUGIN_SCHEMA,
            "name": name,
            "version": version,
            **(manifest or {}),
        },
        skills=skills,
        mcp_servers=mcp_servers,
        source=source,
        status=status,
    )


def _create_skill_version(store, name="linting", organization="acme"):
    return store.create_skill_version(
        name,
        organization=organization,
        source_type="git",
        source=f"https://example.com/{name}.git",
    )


def _delete_skill_version(store, version, name="linting", organization="acme"):
    # Active versions must be deprecated before they can be deleted.
    store.update_skill_version(
        name, version, organization=organization, status=SkillStatus.DEPRECATED
    )
    store.delete_skill_version(name, version, organization=organization)


def _delete_plugin_version(store, version, name="developer-tools", organization="acme"):
    store.update_agent_plugin_version(
        name, version, organization=organization, status=SkillStatus.DEPRECATED
    )
    store.delete_agent_plugin_version(name, version, organization=organization)


def _create_withdrawn_plugin_version(store, version="1.0.0"):
    """A plugin version is withdrawn once one of its Skill members is deleted."""
    skill_version = _create_skill_version(store)
    _create_plugin_version(
        store, version, skills=[f"skills:/@acme/linting/{skill_version.version}"]
    )
    _delete_skill_version(store, skill_version.version)


@pytest.fixture
def plugin(store):
    return store.create_agent_plugin("developer-tools", organization="acme")


# --- Tags ---


def test_agent_plugin_tag_can_be_set_overwritten_and_deleted(store, plugin):
    store.set_agent_plugin_tag("developer-tools", "team", "platform", organization="acme")
    store.set_agent_plugin_tag("developer-tools", "team", "security", organization="acme")
    store.set_agent_plugin_tag("developer-tools", "tier", "gold", organization="acme")

    assert store.get_agent_plugin("developer-tools", organization="acme").tags == {
        "team": "security",
        "tier": "gold",
    }

    store.delete_agent_plugin_tag("developer-tools", "team", organization="acme")

    assert store.get_agent_plugin("developer-tools", organization="acme").tags == {"tier": "gold"}
    with pytest.raises(MlflowException, match="Tag 'team' not found") as e:
        store.delete_agent_plugin_tag("developer-tools", "team", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_tag_requires_existing_plugin(store):
    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_tag("developer-tools", "team", "platform", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_tags_are_scoped_by_organization(store, plugin):
    store.create_agent_plugin("developer-tools", organization="other")
    store.set_agent_plugin_tag("developer-tools", "team", "platform", organization="acme")

    assert store.get_agent_plugin("developer-tools", organization="other").tags == {}
    with pytest.raises(MlflowException, match="Tag 'team' not found"):
        store.delete_agent_plugin_tag("developer-tools", "team", organization="other")


def test_agent_plugin_version_tag_can_be_set_overwritten_and_deleted(store, plugin):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")

    store.set_agent_plugin_version_tag(
        "developer-tools", "1.0.0", "approved", "false", organization="acme"
    )
    store.set_agent_plugin_version_tag(
        "developer-tools", "1.0.0", "approved", "true", organization="acme"
    )

    v1 = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    v2 = store.get_agent_plugin_version("developer-tools", "2.0.0", organization="acme")
    assert v1.tags == {"approved": "true"}
    assert v2.tags == {}

    store.delete_agent_plugin_version_tag(
        "developer-tools", "1.0.0", "approved", organization="acme"
    )

    v1 = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    assert v1.tags == {}
    with pytest.raises(MlflowException, match="Tag 'approved' not found") as e:
        store.delete_agent_plugin_version_tag(
            "developer-tools", "1.0.0", "approved", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_version_tag_rejects_missing_version(store, plugin):
    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_version_tag(
            "developer-tools", "9.9.9", "approved", "true", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_version_tag_rejects_deleted_version(store, plugin):
    _create_plugin_version(store)
    _delete_plugin_version(store, "1.0.0")

    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_version_tag(
            "developer-tools", "1.0.0", "approved", "true", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_version_tag_rejects_withdrawn_version(store, plugin):
    _create_withdrawn_plugin_version(store)

    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_version_tag(
            "developer-tools", "1.0.0", "approved", "true", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_tags_are_workspace_scoped(store, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("Workspace isolation is only applicable when workspaces are enabled")

    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            store.create_agent_plugin("developer-tools", organization="acme")
            _create_plugin_version(store)

    with WorkspaceContext("team-a"):
        store.set_agent_plugin_tag("developer-tools", "team", "a", organization="acme")
        store.set_agent_plugin_version_tag(
            "developer-tools", "1.0.0", "approved", "true", organization="acme"
        )

    with WorkspaceContext("team-b"):
        assert store.get_agent_plugin("developer-tools", organization="acme").tags == {}
        version = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
        assert version.tags == {}
        with pytest.raises(MlflowException, match="not found"):
            store.delete_agent_plugin_tag("developer-tools", "team", organization="acme")


# --- Aliases ---


@pytest.mark.parametrize("status", [SkillStatus.DRAFT, SkillStatus.ACTIVE, SkillStatus.DEPRECATED])
def test_agent_plugin_alias_resolves_regardless_of_target_status(store, plugin, status):
    _create_plugin_version(store)
    if status is not SkillStatus.ACTIVE:
        store.update_agent_plugin_version(
            "developer-tools", "1.0.0", organization="acme", status=status
        )

    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")

    resolved = store.get_agent_plugin_version_by_alias(
        "developer-tools", "production", organization="acme"
    )
    assert resolved.version == "1.0.0"
    assert resolved.status == status
    assert resolved.aliases == ["production"]
    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {
        "production": "1.0.0"
    }


def test_agent_plugin_alias_can_be_retargeted(store, plugin):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")

    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    store.set_agent_plugin_alias("developer-tools", "production", "2.0.0", organization="acme")

    resolved = store.get_agent_plugin_version_by_alias(
        "developer-tools", "production", organization="acme"
    )
    assert resolved.version == "2.0.0"
    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {
        "production": "2.0.0"
    }
    v1 = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    assert v1.aliases == []


@pytest.mark.parametrize("alias", ["latest", "LATEST"])
def test_agent_plugin_alias_latest_is_reserved(store, plugin, alias):
    _create_plugin_version(store)

    with pytest.raises(MlflowException, match="reserved") as e:
        store.set_agent_plugin_alias("developer-tools", alias, "1.0.0", organization="acme")
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"
    with pytest.raises(MlflowException, match="cannot be deleted") as e:
        store.delete_agent_plugin_alias("developer-tools", alias, organization="acme")
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"


def test_agent_plugin_alias_latest_resolves_to_latest_version(store, plugin):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")
    _create_plugin_version(store, "3.0.0", status=SkillStatus.DRAFT)

    resolved = store.get_agent_plugin_version_by_alias(
        "developer-tools", "latest", organization="acme"
    )

    assert resolved.version == "2.0.0"


def test_agent_plugin_alias_rejects_missing_target(store, plugin):
    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"
    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {}


def test_agent_plugin_alias_rejects_deleted_target(store, plugin):
    _create_plugin_version(store)
    _delete_plugin_version(store, "1.0.0")

    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_alias_rejects_withdrawn_target(store, plugin):
    _create_withdrawn_plugin_version(store)

    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_alias_stops_resolving_when_target_is_withdrawn(store, plugin):
    skill_version = _create_skill_version(store)
    _create_plugin_version(store, skills=[f"skills:/@acme/linting/{skill_version.version}"])
    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")

    _delete_skill_version(store, skill_version.version)

    with pytest.raises(MlflowException, match="withdrawn") as e:
        store.get_agent_plugin_version_by_alias(
            "developer-tools", "production", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"
    # Withdrawal is derived from the deleted member, so the stored alias is kept.
    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {
        "production": "1.0.0"
    }


@pytest.mark.parametrize("delete_through_status_update", [False, True])
def test_soft_deleting_a_version_removes_its_aliases(store, plugin, delete_through_status_update):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")
    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    store.set_agent_plugin_alias("developer-tools", "staging", "1.0.0", organization="acme")
    store.set_agent_plugin_alias("developer-tools", "canary", "2.0.0", organization="acme")

    if delete_through_status_update:
        store.update_agent_plugin_version(
            "developer-tools", "1.0.0", organization="acme", status=SkillStatus.DEPRECATED
        )
        deleted = store.update_agent_plugin_version(
            "developer-tools", "1.0.0", organization="acme", status=SkillStatus.DELETED
        )
        assert deleted.status == SkillStatus.DELETED
        assert deleted.aliases == []
    else:
        _delete_plugin_version(store, "1.0.0")

    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {
        "canary": "2.0.0"
    }
    with pytest.raises(MlflowException, match="Alias 'production' not found") as e:
        store.get_agent_plugin_version_by_alias(
            "developer-tools", "production", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_alias_can_be_deleted(store, plugin):
    _create_plugin_version(store)
    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")

    store.delete_agent_plugin_alias("developer-tools", "production", organization="acme")

    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {}
    with pytest.raises(MlflowException, match="Alias 'production' not found") as e:
        store.delete_agent_plugin_alias("developer-tools", "production", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_alias_lookup_of_unknown_alias_fails(store, plugin):
    with pytest.raises(MlflowException, match="Alias 'production' not found") as e:
        store.get_agent_plugin_version_by_alias(
            "developer-tools", "production", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_aliases_are_workspace_scoped(store, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("Workspace isolation is only applicable when workspaces are enabled")

    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            store.create_agent_plugin("developer-tools", organization="acme")
            _create_plugin_version(store)

    with WorkspaceContext("team-a"):
        store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")

    with WorkspaceContext("team-b"):
        assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {}
        with pytest.raises(MlflowException, match="Alias 'production' not found"):
            store.get_agent_plugin_version_by_alias(
                "developer-tools", "production", organization="acme"
            )


# --- Parent search ---


def _search(store, filter_string=None, **kwargs):
    return [p.name for p in store.search_agent_plugins(filter_string=filter_string, **kwargs)]


def _seed_endpoint(store, endpoint_id, server_name=None):
    # Seeded directly: nothing in the store API changes an existing endpoint's
    # server association yet, and these tests need to change it.
    if server_name is not None:
        try:
            store.create_mcp_server(server_name)
        except MlflowException as e:
            if e.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlMCPAccessEndpoint(
                id=endpoint_id,
                workspace=store._get_active_workspace(),
                server_name=server_name,
                url=f"https://{endpoint_id}.example/mcp",
                transport_type="streamable-http",
            )
        )


def _set_endpoint_server(store, endpoint_id, server_name):
    if server_name is not None:
        store.create_mcp_server(server_name)
    with store.ManagedSessionMaker(read_only=False) as session:
        session.get(SqlMCPAccessEndpoint, endpoint_id).server_name = server_name


def _delete_endpoint(store, endpoint_id):
    with store.ManagedSessionMaker(read_only=False) as session:
        session.delete(session.get(SqlMCPAccessEndpoint, endpoint_id))


@pytest.mark.parametrize(
    ("words", "matches"),
    [
        ("developer-tools", True),  # name
        ("platform engineers", True),  # parent description
        ("acme", True),  # organization
        ("lint and format", True),  # manifest description
        ("ruff", True),  # manifest keyword
        ("Farah Khan", True),  # manifest author name
        ("secret-host", False),  # endpoint configuration
        ("plugin-icon", False),  # parent icons
    ],
)
def test_search_text_covers_discovery_fields_only(store, words, matches):
    store.create_agent_plugin(
        "developer-tools",
        organization="acme",
        description="Tools for platform engineers",
        icons=[{"src": "https://example.com/plugin-icon.png"}],
    )
    _create_plugin_version(
        store,
        manifest={
            "description": "Lint and format Python",
            "keywords": ["python", "ruff"],
            "author": {"name": "Farah Khan", "email": "farah@example.com"},
        },
        mcp_servers={"search": MCPAccessEndpoint(url="https://secret-host.example/mcp")},
    )

    found = _search(store, f"search_text ILIKE '%{words}%'")

    assert found == (["developer-tools"] if matches else [])


def test_parent_description_update_recomputes_search_text_of_every_version(store, plugin):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")

    store.update_agent_plugin("developer-tools", organization="acme", description="Code review")

    assert _search(store, "search_text LIKE '%Code review%'") == ["developer-tools"]
    # Make 1.0.0 the latest: its search text must carry the new description too.
    store.update_agent_plugin_version(
        "developer-tools", "2.0.0", organization="acme", status=SkillStatus.DRAFT
    )
    assert store.get_agent_plugin("developer-tools", organization="acme").latest_version == (
        "1.0.0"
    )
    assert _search(store, "search_text LIKE '%Code review%'") == ["developer-tools"]


def test_icon_update_keeps_search_text(store, plugin):
    _create_plugin_version(store)

    store.update_agent_plugin(
        "developer-tools",
        organization="acme",
        icons=[{"src": "https://example.com/plugin-icon.png"}],
    )

    assert _search(store, "search_text LIKE '%plugin-icon%'") == []
    assert _search(store, "search_text LIKE '%developer-tools%'") == ["developer-tools"]


def test_new_version_uses_current_parent_description(store, plugin):
    store.update_agent_plugin("developer-tools", organization="acme", description="Code review")

    _create_plugin_version(store)

    assert _search(store, "search_text LIKE '%Code review%'") == ["developer-tools"]


def test_lifecycle_change_switches_free_text_match_without_changing_manifest(store, plugin):
    _create_plugin_version(store, "1.0.0", manifest={"keywords": ["alpha"]})
    _create_plugin_version(store, "2.0.0", manifest={"keywords": ["beta"]})

    assert _search(store, "search_text LIKE '%beta%'") == ["developer-tools"]
    assert _search(store, "search_text LIKE '%alpha%'") == []

    store.update_agent_plugin_version(
        "developer-tools", "2.0.0", organization="acme", status=SkillStatus.DRAFT
    )

    assert _search(store, "search_text LIKE '%alpha%'") == ["developer-tools"]
    assert _search(store, "search_text LIKE '%beta%'") == []
    v2 = store.get_agent_plugin_version("developer-tools", "2.0.0", organization="acme")
    assert v2.plugin_json["keywords"] == ["beta"]


def test_search_status_and_source_type_match_the_latest_version(store):
    store.create_agent_plugin("released", organization="acme")
    _create_plugin_version(store, "1.0.0", name="released")
    _create_plugin_version(store, "2.0.0", name="released", status=SkillStatus.DRAFT)
    store.create_agent_plugin("unreleased", organization="acme")
    _create_plugin_version(store, "1.0.0", name="unreleased", status=SkillStatus.DRAFT)
    store.create_agent_plugin("empty", organization="acme")

    assert _search(store, "status = 'active'") == ["released"]
    assert _search(store, "status = 'draft'") == ["unreleased"]
    assert _search(store, "status IN ('active', 'draft')") == ["released", "unreleased"]
    assert _search(store, "status NOT IN ('active')") == ["unreleased"]
    assert _search(store, "status != 'active'") == ["unreleased"]
    assert _search(store, "source_type = 'assembled'") == ["released", "unreleased"]
    assert _search(store, "source_type = 'git'") == []


def test_search_excludes_parent_without_eligible_version_from_derived_filters(store, plugin):
    _create_withdrawn_plugin_version(store)

    assert _search(store) == ["developer-tools"]
    assert _search(store, "status = 'active'") == []
    assert _search(store, "search_text LIKE '%developer%'") == []
    assert _search(store, "name = 'developer-tools'") == ["developer-tools"]
    [found] = store.search_agent_plugins()
    assert found.source_type is None
    assert found.asset_counts == {"skills": 0, "mcp_servers": 0}


def test_search_results_summarize_each_parent_like_get(store):
    skill_version = _create_skill_version(store)
    store.create_agent_plugin("assembled", organization="acme")
    _create_plugin_version(
        store,
        name="assembled",
        skills=[f"skills:/@acme/linting/{skill_version.version}"],
        mcp_servers={
            "search": MCPAccessEndpoint(url="https://search.example/mcp"),
            "code": MCPAccessEndpoint(url="https://code.example/mcp"),
        },
    )
    store.create_agent_plugin("packaged", organization="acme")
    _create_plugin_version(store, name="packaged", source="https://github.com/acme/packaged.git")
    store.create_agent_plugin("empty", organization="acme")

    plugins = store.search_agent_plugins()

    assert {p.name: (p.source_type, p.asset_counts) for p in plugins} == {
        "assembled": (SkillSourceType.ASSEMBLED, {"skills": 1, "mcp_servers": 2}),
        "empty": (None, {"skills": 0, "mcp_servers": 0}),
        "packaged": (SkillSourceType.GIT, {"skills": 0, "mcp_servers": 0}),
    }
    assert list(plugins) == [store.get_agent_plugin(p.name, organization="acme") for p in plugins]


@pytest.mark.parametrize(
    ("filter_string", "expected"),
    [
        ("name = 'alpha'", ["alpha"]),
        ("name != 'alpha'", ["beta"]),
        ("name LIKE 'al%'", ["alpha"]),
        ("name ILIKE 'AL%'", ["alpha"]),
        ("organization = 'acme'", ["alpha", "beta"]),
        ("description = 'First'", ["alpha"]),
        ("description LIKE '%econ%'", ["beta"]),
        ("created_at > 0", ["alpha", "beta"]),
        ("last_updated_at < 0", []),
        ("tags.team = 'platform'", ["alpha"]),
        ("tags.team != 'platform'", ["beta"]),
        ("tags.team LIKE 'plat%'", ["alpha"]),
        ("tags.team ILIKE 'PLAT%'", ["alpha"]),
        ("name LIKE '%a' AND tags.team = 'security'", ["beta"]),
    ],
)
def test_search_supports_parent_fields_and_operators(store, filter_string, expected):
    store.create_agent_plugin("alpha", organization="acme", description="First")
    store.create_agent_plugin("beta", organization="acme", description="Second")
    store.set_agent_plugin_tag("alpha", "team", "platform", organization="acme")
    store.set_agent_plugin_tag("beta", "team", "security", organization="acme")

    assert _search(store, filter_string) == expected


@pytest.mark.parametrize(
    "filter_string",
    [
        "version = '1.0.0'",
        "member_name LIKE 'lint%'",
        "mcp_member_name != 'search'",
        "mcp_server_name ILIKE 'git%'",
        "tags.team > 'a'",
        "name IN ('alpha')",
    ],
)
def test_search_rejects_unsupported_filters(store, filter_string):
    with pytest.raises(MlflowException, match="Invalid|Only 'status'") as e:
        store.search_agent_plugins(filter_string=filter_string)
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize("key", ["member_name", "mcp_member_name", "mcp_server_name", "version"])
def test_search_rejects_ordering_by_non_parent_fields(store, key):
    with pytest.raises(MlflowException, match=f"Invalid order_by key '{key}'"):
        store.search_agent_plugins(order_by=[f"{key} ASC"])


@pytest.mark.parametrize(
    ("order_key", "values_differ"),
    [
        ("name", True),
        ("description", True),
        ("search_text", True),
        ("organization", False),
        ("status", False),
        ("source_type", False),
        ("created_at", None),
        ("last_updated_at", None),
    ],
)
def test_search_orders_by_every_parent_field(store, order_key, values_differ):
    store.create_agent_plugin("alpha", organization="acme", description="a")
    store.create_agent_plugin("beta", organization="acme", description="b")
    _create_plugin_version(store, name="alpha")
    _create_plugin_version(store, name="beta")

    ascending = _search(store, order_by=[f"{order_key} ASC"])
    descending = _search(store, order_by=[f"{order_key} DESC"])

    assert sorted(ascending) == ["alpha", "beta"]
    if values_differ is True:
        assert ascending == ["alpha", "beta"]
        assert descending == ["beta", "alpha"]
    elif values_differ is False:
        # Equal values fall back to organization, then name.
        assert ascending == descending == ["alpha", "beta"]


def test_search_paginates_with_page_tokens(store):
    for name in ("alpha", "beta", "gamma"):
        store.create_agent_plugin(name, organization="acme")

    first = store.search_agent_plugins(max_results=2)
    second = store.search_agent_plugins(max_results=2, page_token=first.token)

    assert [p.name for p in first] == ["alpha", "beta"]
    assert [p.name for p in second] == ["gamma"]
    assert second.token is None
    with pytest.raises(MlflowException, match="[Pp]age token"):
        store.search_agent_plugins(
            filter_string="name != 'x'", max_results=2, page_token=first.token
        )


def test_search_page_token_is_bound_to_workspace(store, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("Workspace token binding is only applicable when workspaces are enabled")

    with WorkspaceContext("team-a"):
        for name in ("alpha", "beta"):
            store.create_agent_plugin(name, organization="acme")
        token = store.search_agent_plugins(max_results=1).token

    with WorkspaceContext("team-b"):
        with pytest.raises(MlflowException, match="[Pp]age token"):
            store.search_agent_plugins(max_results=1, page_token=token)


def test_search_is_workspace_scoped(store, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("Workspace isolation is only applicable when workspaces are enabled")

    with WorkspaceContext("team-a"):
        store.create_agent_plugin("alpha", organization="acme")
        _create_plugin_version(
            store,
            name="alpha",
            mcp_servers={"search": MCPAccessEndpoint(url="https://a.example/mcp")},
        )
    with WorkspaceContext("team-b"):
        store.create_agent_plugin("beta", organization="acme")

        assert _search(store) == ["beta"]
        assert _search(store, "mcp_member_name = 'search'") == []


def test_search_summary_is_workspace_scoped(store, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("Workspace isolation is only applicable when workspaces are enabled")

    with WorkspaceContext("team-a"):
        store.create_agent_plugin("developer-tools", organization="acme")
        _create_plugin_version(
            store, mcp_servers={"search": MCPAccessEndpoint(url="https://a.example/mcp")}
        )
    with WorkspaceContext("team-b"):
        store.create_agent_plugin("developer-tools", organization="acme")
        _create_plugin_version(store, source="https://github.com/acme/developer-tools.git")

        [found] = store.search_agent_plugins()

        assert found.source_type is SkillSourceType.GIT
        assert found.asset_counts == {"skills": 0, "mcp_servers": 0}


# --- Membership filters ---


def test_member_name_matches_an_older_eligible_version(store, plugin):
    skill_version = _create_skill_version(store)
    _create_plugin_version(
        store,
        "1.0.0",
        skills=[f"skills:/@acme/linting/{skill_version.version}"],
        manifest={"keywords": ["first"]},
    )
    _create_plugin_version(store, "2.0.0", manifest={"keywords": ["second"]})

    assert _search(store, "member_name = 'linting'") == ["developer-tools"]
    # Other parent filters still use the latest version, 2.0.0.
    assert _search(store, "member_name = 'linting' AND search_text LIKE '%second%'") == [
        "developer-tools"
    ]
    assert _search(store, "member_name = 'linting' AND search_text LIKE '%first%'") == []
    assert _search(store, "member_name = 'other'") == []


def test_member_name_ignores_a_deleted_version(store, plugin):
    skill_version = _create_skill_version(store)
    _create_plugin_version(
        store, "1.0.0", skills=[f"skills:/@acme/linting/{skill_version.version}"]
    )
    _create_plugin_version(store, "2.0.0")

    _delete_plugin_version(store, "1.0.0")

    assert _search(store, "member_name = 'linting'") == []


def test_member_name_ignores_a_withdrawn_version(store, plugin):
    _create_withdrawn_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")

    assert _search(store) == ["developer-tools"]
    assert _search(store, "member_name = 'linting'") == []


def test_member_name_returns_each_plugin_once(store, plugin):
    skill_version = _create_skill_version(store)
    for version in ("1.0.0", "2.0.0"):
        _create_plugin_version(
            store, version, skills=[f"skills:/@acme/linting/{skill_version.version}"]
        )

    assert _search(store, "member_name = 'linting'") == ["developer-tools"]


def test_member_name_match_returns_the_latest_version_summary(store, plugin):
    skill_version = _create_skill_version(store)
    _create_plugin_version(
        store, "1.0.0", skills=[f"skills:/@acme/linting/{skill_version.version}"]
    )
    _create_plugin_version(
        store,
        "2.0.0",
        source="https://github.com/acme/developer-tools.git",
        mcp_servers={"search": MCPAccessEndpoint(url="https://search.example/mcp")},
    )

    [found] = store.search_agent_plugins(filter_string="member_name = 'linting'")

    assert found.latest_version == "2.0.0"
    assert found.source_type is SkillSourceType.GIT
    assert found.asset_counts == {"skills": 0, "mcp_servers": 1}
    assert found == store.get_agent_plugin("developer-tools", organization="acme")


def test_mcp_filters_must_match_one_member_of_one_version(store, plugin):
    _seed_endpoint(store, "github-endpoint", server_name="com.github/github")
    _seed_endpoint(store, "confluence-endpoint", server_name="com.atlassian/confluence")
    _create_plugin_version(
        store,
        "1.0.0",
        mcp_servers={
            "search": MCPAccessEndpoint(id="github-endpoint"),
            "docs": MCPAccessEndpoint(id="confluence-endpoint"),
        },
    )
    _create_plugin_version(
        store, "2.0.0", mcp_servers={"wiki": MCPAccessEndpoint(id="confluence-endpoint")}
    )

    assert _search(store, "mcp_member_name = 'search'") == ["developer-tools"]
    assert _search(store, "mcp_server_name = 'com.github/github'") == ["developer-tools"]
    assert _search(
        store, "mcp_member_name = 'search' AND mcp_server_name = 'com.github/github'"
    ) == ["developer-tools"]
    # Each predicate matches a different member of 1.0.0.
    assert (
        _search(
            store, "mcp_member_name = 'search' AND mcp_server_name = 'com.atlassian/confluence'"
        )
        == []
    )
    # Each predicate matches a member of a different version.
    assert (
        _search(store, "mcp_member_name = 'wiki' AND mcp_server_name = 'com.github/github'") == []
    )


def test_mcp_server_name_follows_the_current_endpoint_association(store, plugin):
    _seed_endpoint(store, "shared-endpoint", server_name="com.github/github")
    _create_plugin_version(store, mcp_servers={"search": MCPAccessEndpoint(id="shared-endpoint")})

    _set_endpoint_server(store, "shared-endpoint", "com.gitlab/gitlab")

    assert _search(store, "mcp_server_name = 'com.gitlab/gitlab'") == ["developer-tools"]
    assert _search(store, "mcp_server_name = 'com.github/github'") == []
    version = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    assert version.mcp_servers["search"].id == "shared-endpoint"


def test_mcp_server_name_needs_an_associated_endpoint(store, plugin):
    _seed_endpoint(store, "unassociated-endpoint")
    _seed_endpoint(store, "deleted-endpoint", server_name="com.github/github")
    _create_plugin_version(
        store,
        mcp_servers={
            "local": MCPAccessEndpoint(id="unassociated-endpoint"),
            "search": MCPAccessEndpoint(id="deleted-endpoint"),
        },
    )
    _delete_endpoint(store, "deleted-endpoint")

    assert _search(store, "mcp_server_name = 'com.github/github'") == []
    # The stored local names still match.
    assert _search(store, "mcp_member_name = 'search'") == ["developer-tools"]
    assert _search(store, "mcp_member_name = 'local'") == ["developer-tools"]


def test_mcp_filters_ignore_deleted_and_withdrawn_versions(store, plugin):
    _seed_endpoint(store, "github-endpoint", server_name="com.github/github")
    skill_version = _create_skill_version(store)
    _create_plugin_version(
        store,
        "1.0.0",
        skills=[f"skills:/@acme/linting/{skill_version.version}"],
        mcp_servers={"search": MCPAccessEndpoint(id="github-endpoint")},
    )
    _create_plugin_version(
        store, "2.0.0", mcp_servers={"code": MCPAccessEndpoint(id="github-endpoint")}
    )
    _create_plugin_version(store, "3.0.0")

    assert _search(store, "mcp_member_name = 'search'") == ["developer-tools"]
    assert _search(store, "mcp_member_name = 'code'") == ["developer-tools"]

    _delete_skill_version(store, skill_version.version)
    _delete_plugin_version(store, "2.0.0")

    assert _search(store, "mcp_member_name = 'search'") == []
    assert _search(store, "mcp_member_name = 'code'") == []
    assert _search(store, "mcp_server_name = 'com.github/github'") == []
    assert _search(store) == ["developer-tools"]


def test_mcp_filters_return_each_plugin_once(store, plugin):
    _seed_endpoint(store, "github-endpoint", server_name="com.github/github")
    for version in ("1.0.0", "2.0.0"):
        _create_plugin_version(
            store,
            version,
            mcp_servers={
                "search": MCPAccessEndpoint(id="github-endpoint"),
                "code": MCPAccessEndpoint(id="github-endpoint"),
            },
        )

    assert _search(store, "mcp_server_name = 'com.github/github'") == ["developer-tools"]


# --- Version search ---


def _search_versions(store, filter_string=None, name="developer-tools", **kwargs):
    return [
        v.version
        for v in store.search_agent_plugin_versions(
            name, organization="acme", filter_string=filter_string, **kwargs
        )
    ]


@pytest.mark.parametrize(
    ("filter_string", "expected"),
    [
        ("status = 'active'", ["1.0.0"]),
        ("status != 'active'", ["2.0.0"]),
        ("status IN ('draft')", ["2.0.0"]),
        ("status NOT IN ('draft')", ["1.0.0"]),
        ("organization = 'acme'", ["1.0.0", "2.0.0"]),
        ("organization LIKE 'ac%'", ["1.0.0", "2.0.0"]),
        ("source_type = 'assembled'", ["1.0.0", "2.0.0"]),
        ("source_type != 'assembled'", []),
        ("created_at > 0", ["1.0.0", "2.0.0"]),
        ("last_updated_at < 0", []),
        ("tags.approved = 'true'", ["1.0.0"]),
        ("tags.approved != 'true'", ["2.0.0"]),
        ("tags.approved LIKE 'tr%'", ["1.0.0"]),
        ("tags.approved ILIKE 'TR%'", ["1.0.0"]),
    ],
)
def test_version_search_supports_version_fields_and_operators(
    store, plugin, filter_string, expected
):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0", status=SkillStatus.DRAFT)
    store.set_agent_plugin_version_tag(
        "developer-tools", "1.0.0", "approved", "true", organization="acme"
    )
    store.set_agent_plugin_version_tag(
        "developer-tools", "2.0.0", "approved", "false", organization="acme"
    )

    assert _search_versions(store, filter_string) == expected


@pytest.mark.parametrize(
    ("order_key", "ascending_order"),
    [
        ("version", ["1.0.0", "2.0.0"]),
        ("status", ["1.0.0", "2.0.0"]),  # active sorts before draft
        ("organization", None),
        ("source_type", None),
        ("created_at", None),
        ("last_updated_at", None),
    ],
)
def test_version_search_orders_by_every_version_field(store, plugin, order_key, ascending_order):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0", status=SkillStatus.DRAFT)

    ascending = _search_versions(store, order_by=[f"{order_key} ASC"])
    descending = _search_versions(store, order_by=[f"{order_key} DESC"])

    assert sorted(ascending) == ["1.0.0", "2.0.0"]
    if ascending_order is not None:
        assert ascending == ascending_order
        assert descending == ascending_order[::-1]


def test_version_search_paginates_with_page_tokens(store, plugin):
    for version in ("1.0.0", "2.0.0", "3.0.0"):
        _create_plugin_version(store, version)
    store.create_agent_plugin("data-tools", organization="acme")

    first = store.search_agent_plugin_versions(
        "developer-tools", organization="acme", max_results=2
    )
    second = store.search_agent_plugin_versions(
        "developer-tools", organization="acme", max_results=2, page_token=first.token
    )

    assert [v.version for v in first] == ["1.0.0", "2.0.0"]
    assert [v.version for v in second] == ["3.0.0"]
    assert second.token is None
    # A token is bound to the plugin it was issued for.
    with pytest.raises(MlflowException, match="[Pp]age token"):
        store.search_agent_plugin_versions(
            "data-tools", organization="acme", max_results=2, page_token=first.token
        )
