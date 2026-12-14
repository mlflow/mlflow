import logging
from unittest import mock

import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from starlette.testclient import TestClient

from mlflow.entities.agent_plugin import AgentPlugin
from mlflow.entities.agent_plugin_version import AgentPluginVersion
from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.entities.mcp_server import MCPRemoteTransportType
from mlflow.entities.skill import RegistryIcon, SkillStatus
from mlflow.entities.skill_source import GitSource, SkillSourceType
from mlflow.exceptions import MlflowException
from mlflow.server import ARTIFACTS_DESTINATION_ENV_VAR, SERVE_ARTIFACTS_ENV_VAR, handlers
from mlflow.server.agent_plugin_api import (
    AgentPluginResponse,
    AgentPluginVersionResponse,
    CreateAgentPluginRequest,
    CreateAgentPluginVersionRequest,
    RegisterAgentPluginRequest,
    SetAgentPluginAliasRequest,
    SetAgentPluginTagRequest,
    agent_plugin_router,
    get_agent_plugin_api_route_prefixes,
    is_agent_plugin_api_path,
)
from mlflow.server.fastapi_app import add_registry_exception_handlers
from mlflow.server.skill_registry.artifacts import store_agent_plugin_tree
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.tracking import NOT_SET
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPlugin,
    SqlAgentPluginAlias,
    SqlAgentPluginUpload,
    SqlAgentPluginVersion,
    SqlAgentPluginVersionMCPMember,
    SqlAgentPluginVersionMember,
    SqlMCPAccessEndpoint,
)
from mlflow.store.tracking.skill_registry.artifact_paths import (
    new_agent_plugin_upload_path,
    to_artifact_uri,
)
from mlflow.store.tracking.skill_registry_pagination import SkillRegistryPaginationToken
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore


def _create_agent_plugin_app() -> FastAPI:
    app = FastAPI()
    add_registry_exception_handlers(app)
    for prefix in get_agent_plugin_api_route_prefixes():
        app.include_router(agent_plugin_router, prefix=prefix)
    return app


@pytest.fixture
def sql_agent_plugin_store(tmp_path, db_uri, monkeypatch):
    store = SqlAlchemyStore(db_uri, (tmp_path / "artifacts").as_uri())
    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: store)
    return store


def test_agent_plugin_api_route_prefixes():
    assert get_agent_plugin_api_route_prefixes() == (
        "/ajax-api/3.0/mlflow/agent-plugins",
        "/api/3.0/mlflow/agent-plugins",
    )
    assert is_agent_plugin_api_path("/api/3.0/mlflow/agent-plugins")
    assert is_agent_plugin_api_path("/ajax-api/3.0/mlflow/agent-plugins/@acme/demo")
    assert not is_agent_plugin_api_path("/api/3.0/mlflow/skills/demo")


def test_create_agent_plugin_request_rejects_unknown_fields():
    with pytest.raises(ValidationError, match="unsupported"):
        CreateAgentPluginRequest(name="demo", unsupported=True)


def test_agent_plugin_parent_routes_are_registered_under_both_prefixes():
    client = TestClient(_create_agent_plugin_app())
    schema = client.get("/openapi.json").json()

    expected_routes = {
        "": {"get", "post"},
        "/register": {"post"},
        "/{name}": {"get", "patch", "delete"},
        "/@{organization}/{name}": {"get", "patch", "delete"},
        "/{name}/tags": {"post"},
        "/{name}/tags/{key}": {"delete"},
        "/@{organization}/{name}/tags": {"post"},
        "/@{organization}/{name}/tags/{key}": {"delete"},
        "/{name}/versions": {"get", "post"},
        "/@{organization}/{name}/versions": {"get", "post"},
        "/{name}/versions/{version}": {"get", "patch", "delete"},
        "/@{organization}/{name}/versions/{version}": {"get", "patch", "delete"},
        "/{name}/versions/{version}/tags": {"post"},
        "/{name}/versions/{version}/tags/{key}": {"delete"},
        "/@{organization}/{name}/versions/{version}/tags": {"post"},
        "/@{organization}/{name}/versions/{version}/tags/{key}": {"delete"},
        "/{name}/aliases": {"post"},
        "/{name}/aliases/{alias}": {"get", "delete"},
        "/@{organization}/{name}/aliases": {"post"},
        "/@{organization}/{name}/aliases/{alias}": {"get", "delete"},
    }
    for prefix in get_agent_plugin_api_route_prefixes():
        for suffix, methods in expected_routes.items():
            route = f"{prefix}{suffix}"
            assert route in schema["paths"], route
            assert methods <= set(schema["paths"][route]), route


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
def test_create_agent_plugin_parent_passes_identity_and_audit_user(prefix: str):
    plugin = AgentPlugin(name="demo", organization="acme")
    store = mock.Mock()
    store.create_agent_plugin.return_value = plugin
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post(
            prefix,
            json={"name": "demo", "organization": "acme", "description": "A plugin"},
        )

    assert response.status_code == 200
    assert response.json()["source_type"] is None
    assert response.json()["asset_counts"] == {"skills": 0, "mcp_servers": 0}
    store.create_agent_plugin.assert_called_once_with(
        name="demo",
        organization="acme",
        description="A plugin",
        icons=None,
        created_by=None,
    )


def test_search_agent_plugins_passes_pagination_and_filter_parameters():
    plugin = AgentPlugin(name="demo")
    store = mock.Mock()
    store.search_agent_plugins.return_value = PagedList([plugin], token="next-page")
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.get(
            "/api/3.0/mlflow/agent-plugins",
            params=[
                ("filter_string", "member_name = 'reviewer'"),
                ("max_results", "25"),
                ("order_by", "name ASC"),
                ("page_token", "previous-page"),
            ],
        )

    assert response.status_code == 200
    assert response.json()["agent_plugins"][0]["name"] == "demo"
    assert response.json()["next_page_token"] == "next-page"
    store.search_agent_plugins.assert_called_once_with(
        filter_string="member_name = 'reviewer'",
        max_results=25,
        order_by=["name ASC"],
        page_token="previous-page",
    )


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
def test_search_agent_plugins_rejects_out_of_range_page_token(sql_agent_plugin_store, prefix):
    page_token = SkillRegistryPaginationToken(
        filter_string=None,
        order_by=None,
        offset=2**63,
        query_scope="agent_plugins",
    ).encode()

    response = TestClient(_create_agent_plugin_app()).get(prefix, params={"page_token": page_token})

    assert response.status_code == 400, response.text


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
def test_search_agent_plugins_http_matches_historical_mcp_member_and_returns_latest_summary(
    sql_agent_plugin_store, prefix: str
):
    store = sql_agent_plugin_store
    name = "developer-tools"
    organization = "acme"
    skill = store.create_skill_version(
        "linting",
        organization=organization,
        source_type="git",
        source="https://example.com/linting.git",
    )
    store.create_agent_plugin(name, organization=organization)

    github_server = "com.github/github"
    confluence_server = "com.atlassian/confluence"
    store.create_mcp_server(github_server)
    store.create_mcp_server(confluence_server)
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add_all([
            SqlMCPAccessEndpoint(
                id="github-endpoint",
                workspace=store._get_active_workspace(),
                server_name=github_server,
                url="https://github.example/mcp",
                transport_type="streamable-http",
            ),
            SqlMCPAccessEndpoint(
                id="confluence-endpoint",
                workspace=store._get_active_workspace(),
                server_name=confluence_server,
                url="https://confluence.example/mcp",
                transport_type="streamable-http",
            ),
        ])

    store.create_agent_plugin_version(
        name,
        organization=organization,
        version="1.0.0",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": name,
            "version": "1.0.0",
        },
        skills=[f"skills:/@{organization}/linting/{skill.version}"],
        mcp_servers={
            "search": MCPAccessEndpoint(id="github-endpoint"),
            "docs": MCPAccessEndpoint(id="confluence-endpoint"),
        },
    )
    store.create_agent_plugin_version(
        name,
        organization=organization,
        version="2.0.0",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": name,
            "version": "2.0.0",
        },
        mcp_servers={
            "code": MCPAccessEndpoint(id="github-endpoint"),
            "local": MCPAccessEndpoint(id="github-endpoint"),
        },
        source="https://github.com/acme/developer-tools.git",
    )
    store.create_agent_plugin("zebra-tools", organization=organization)
    store.create_agent_plugin_version(
        "zebra-tools",
        organization=organization,
        version="1.0.0",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": "zebra-tools",
            "version": "1.0.0",
        },
        mcp_servers={"search": MCPAccessEndpoint(id="github-endpoint")},
    )
    client = TestClient(_create_agent_plugin_app())
    search_path = f"{prefix}"
    query = "mcp_member_name = 'search' AND mcp_server_name = 'com.github/github'"
    search_params = [
        ("filter_string", query),
        ("max_results", "1"),
        ("order_by", "name ASC"),
    ]

    response = client.get(search_path, params=search_params)

    assert response.status_code == 200, response.text
    results = response.json()["agent_plugins"]
    assert len(results) == 1
    assert results[0]["name"] == name
    assert results[0]["latest_version"] == "2.0.0"
    assert results[0]["source_type"] == "git"
    assert results[0]["asset_counts"] == {"skills": 0, "mcp_servers": 2}
    next_page_token = response.json()["next_page_token"]
    assert next_page_token

    parent_response = client.get(f"{prefix}/@{organization}/{name}")
    assert parent_response.status_code == 200, parent_response.text
    assert results[0]["source_type"] == parent_response.json()["source_type"]
    assert results[0]["asset_counts"] == parent_response.json()["asset_counts"]

    response = client.get(
        search_path,
        params=[*search_params, ("page_token", next_page_token)],
    )
    assert response.status_code == 200, response.text
    assert [plugin["name"] for plugin in response.json()["agent_plugins"]] == ["zebra-tools"]
    assert response.json()["next_page_token"] is None

    cross_member_query = (
        "mcp_member_name = 'search' AND mcp_server_name = 'com.atlassian/confluence'"
    )
    response = client.get(search_path, params={"filter_string": cross_member_query})
    assert response.status_code == 200, response.text
    assert response.json()["agent_plugins"] == []

    cross_version_query = (
        "mcp_member_name = 'code' AND mcp_server_name = 'com.atlassian/confluence'"
    )
    response = client.get(search_path, params={"filter_string": cross_version_query})
    assert response.status_code == 200, response.text
    assert response.json()["agent_plugins"] == []

    renamed_server = "com.github/github-v2"
    store.create_mcp_server(renamed_server)
    with store.ManagedSessionMaker(read_only=False) as session:
        endpoint = session.get(SqlMCPAccessEndpoint, "github-endpoint")
        endpoint.server_name = renamed_server

    response = client.get(search_path, params={"filter_string": query})
    assert response.status_code == 200, response.text
    assert response.json()["agent_plugins"] == []

    current_endpoint_query = (
        "mcp_member_name = 'search' AND mcp_server_name = 'com.github/github-v2'"
    )
    response = client.get(search_path, params={"filter_string": current_endpoint_query})
    assert response.status_code == 200, response.text
    assert {plugin["name"] for plugin in response.json()["agent_plugins"]} == {
        name,
        "zebra-tools",
    }


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(("organization", "path"), [("", "/demo"), ("acme", "/@acme/demo")])
@pytest.mark.parametrize("cascade", [False, True])
@pytest.mark.parametrize("delete_endpoint_first", [False, True])
@pytest.mark.parametrize("share_endpoint", [False, True])
def test_delete_agent_plugin_http_handles_mcp_endpoint_references(
    sql_agent_plugin_store,
    prefix: str,
    organization: str,
    path: str,
    cascade: bool,
    delete_endpoint_first: bool,
    share_endpoint: bool,
):
    store = sql_agent_plugin_store
    name = "demo"
    skill = store.create_skill_version(
        "linting",
        organization=organization,
        source_type="git",
        source="https://example.com/linting.git",
    )
    skill_uri = (
        f"skills:/@{organization}/linting/{skill.version}"
        if organization
        else f"skills:/linting/{skill.version}"
    )
    store.create_agent_plugin(name, organization=organization)
    version = store.create_agent_plugin_version(
        name,
        organization=organization,
        version="1.0.0",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": name,
            "version": "1.0.0",
        },
        skills=[skill_uri],
        mcp_servers={"search": MCPAccessEndpoint(url="https://mcp.example.com")},
    )
    endpoint_id = version.mcp_servers["search"].id
    if share_endpoint:
        store.create_agent_plugin("other", organization=organization)
        store.create_agent_plugin_version(
            "other",
            organization=organization,
            version="1.0.0",
            plugin_json={
                "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                "name": "other",
                "version": "1.0.0",
            },
            mcp_servers={"search": MCPAccessEndpoint(id=endpoint_id)},
        )
    if delete_endpoint_first:
        with store.ManagedSessionMaker(read_only=False) as session:
            session.delete(session.get(SqlMCPAccessEndpoint, endpoint_id))

    client = TestClient(_create_agent_plugin_app())
    params = {"cascade": "true"} if cascade else {}
    response = client.delete(f"{prefix}{path}", params=params)

    assert response.status_code == 200, response.text
    with store.ManagedSessionMaker() as session:
        endpoint = session.get(SqlMCPAccessEndpoint, endpoint_id)
        assert (endpoint is None) is delete_endpoint_first
        assert session.query(SqlAgentPluginVersionMCPMember).count() == int(share_endpoint)
        assert session.query(SqlAgentPluginVersionMember).count() == 0
        assert (
            session
            .query(SqlAgentPlugin)
            .filter(
                SqlAgentPlugin.organization == organization,
                SqlAgentPlugin.name == name,
            )
            .count()
            == 0
        )
        assert (
            session
            .query(SqlAgentPluginVersion)
            .filter(
                SqlAgentPluginVersion.organization == organization,
                SqlAgentPluginVersion.name == name,
            )
            .count()
            == 0
        )
    if share_endpoint:
        assert store.get_agent_plugin("other", organization=organization).name == "other"
    if cascade:
        with pytest.raises(MlflowException, match="not found"):
            store.get_skill("linting", organization=organization)
    else:
        assert store.get_skill("linting", organization=organization).name == "linting"


def test_delete_agent_plugin_http_succeeds_when_artifact_cleanup_fails(sql_agent_plugin_store):
    store = sql_agent_plugin_store
    name = "demo"
    organization = "acme"
    path = new_agent_plugin_upload_path(name, organization)
    store.record_agent_plugin_upload(path)
    store.create_agent_plugin(name, organization=organization)
    store.create_agent_plugin_version(
        name,
        organization=organization,
        version="1.0.0",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": name,
            "version": "1.0.0",
        },
        source=to_artifact_uri(path),
    )
    repo = mock.Mock()

    def fail_after_commit(artifact_path):
        with pytest.raises(MlflowException, match="not found"):
            store.get_agent_plugin(name, organization=organization)
        raise OSError("storage offline")

    repo.delete_artifacts.side_effect = fail_after_commit
    client = TestClient(_create_agent_plugin_app())

    with (
        mock.patch("mlflow.server.skill_registry.deletion.is_serving_artifacts", return_value=True),
        mock.patch(
            "mlflow.server.skill_registry.artifacts._repo_and_scoped_path",
            return_value=(repo, path),
        ),
        mock.patch("mlflow.server.skill_registry.artifacts._logger.warning") as warning_log,
    ):
        response = client.delete("/api/3.0/mlflow/agent-plugins/@acme/demo")

    assert response.status_code == 200, response.text
    repo.delete_artifacts.assert_called_once_with(path)
    warning_log.assert_called_once()
    assert "Failed to delete registry artifacts" in warning_log.call_args.args[0]
    assert "storage offline" in str(warning_log.call_args.args[2])


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(("organization", "path"), [("", "/demo"), ("acme", "/@acme/demo")])
@pytest.mark.parametrize("status_reason", [None, "Retired by maintainer"])
def test_delete_agent_plugin_version_http_records_reason_and_removes_alias(
    sql_agent_plugin_store,
    tmp_path,
    monkeypatch,
    prefix: str,
    organization: str,
    path: str,
    status_reason: str | None,
):
    store = sql_agent_plugin_store
    name = "demo"
    version = "1.0.0"
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, str(artifact_root))
    monkeypatch.setattr(handlers, "_artifact_repo", None)
    package = tmp_path / "package"
    package.mkdir()
    (package / "mcp.json").write_text("{}")
    package_uri = store_agent_plugin_tree(package, name, organization)
    package_path = package_uri.removeprefix("mlflow-artifacts:/")
    store.create_agent_plugin(name, organization=organization)
    store.create_agent_plugin_version(
        name,
        organization=organization,
        version=version,
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": name,
            "version": version,
        },
        source=package_uri,
    )
    store.update_agent_plugin_version(
        name,
        version,
        organization=organization,
        status=SkillStatus.DEPRECATED,
        status_reason="Superseded",
    )
    store.set_agent_plugin_alias(name, "stable", version, organization=organization)
    params = {} if status_reason is None else {"status_reason": status_reason}
    client = TestClient(_create_agent_plugin_app())

    response = client.delete(f"{prefix}{path}/versions/{version}", params=params)

    assert response.status_code == 200, response.text
    with store.ManagedSessionMaker() as session:
        row = session.get(
            SqlAgentPluginVersion,
            (store._get_active_workspace(), organization, name, version),
        )
        assert row.status == SkillStatus.DELETED.value
        assert row.status_reason == status_reason
        assert (
            session
            .query(SqlAgentPluginAlias)
            .filter(
                SqlAgentPluginAlias.organization == organization,
                SqlAgentPluginAlias.name == name,
                SqlAgentPluginAlias.alias == "stable",
            )
            .one_or_none()
            is None
        )
        upload = session.get(SqlAgentPluginUpload, (store._get_active_workspace(), package_path))
        assert upload is not None
        assert not upload.retired
    assert (artifact_root / package_path / "mcp.json").read_text() == "{}"


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(("organization", "plugin_path"), [("", "/demo"), ("acme", "/@acme/demo")])
def test_agent_plugin_tag_and_alias_routes_forward_identity(
    prefix: str, organization: str, plugin_path: str
):
    version = AgentPluginVersion(name="demo", version="1.0.0")
    store = mock.Mock()
    store.get_agent_plugin_version_by_alias.return_value = version
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        base = f"{prefix}{plugin_path}"
        operations = [
            (
                "post",
                f"{base}/tags",
                {"key": "team", "value": "platform"},
                "set_agent_plugin_tag",
                {"name": "demo", "key": "team", "value": "platform"},
            ),
            (
                "delete",
                f"{base}/tags/team",
                None,
                "delete_agent_plugin_tag",
                {"name": "demo", "key": "team"},
            ),
            (
                "post",
                f"{base}/versions/1.0.0/tags",
                {"key": "approved", "value": "true"},
                "set_agent_plugin_version_tag",
                {
                    "name": "demo",
                    "version": "1.0.0",
                    "key": "approved",
                    "value": "true",
                },
            ),
            (
                "delete",
                f"{base}/versions/1.0.0/tags/approved",
                None,
                "delete_agent_plugin_version_tag",
                {"name": "demo", "version": "1.0.0", "key": "approved"},
            ),
            (
                "post",
                f"{base}/aliases",
                {"alias": "stable", "version": "1.0.0"},
                "set_agent_plugin_alias",
                {"name": "demo", "alias": "stable", "version": "1.0.0"},
            ),
            (
                "get",
                f"{base}/aliases/stable",
                None,
                "get_agent_plugin_version_by_alias",
                {"name": "demo", "alias": "stable"},
            ),
            (
                "delete",
                f"{base}/aliases/stable",
                None,
                "delete_agent_plugin_alias",
                {"name": "demo", "alias": "stable"},
            ),
        ]
        for method, path, payload, store_method, expected_args in operations:
            request_kwargs = {"json": payload} if payload is not None else {}
            response = getattr(client, method)(path, **request_kwargs)

            assert response.status_code == 200, response.text
            if method == "get":
                assert response.json()["version"] == "1.0.0"
            else:
                assert response.json() == {}
            getattr(store, store_method).assert_called_once_with(
                **expected_args, organization=organization
            )
            store.reset_mock()


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(
    ("path", "store_method", "expected_args"),
    [
        (
            "/@acme/tags/aliases/stable",
            "delete_agent_plugin_alias",
            {"name": "tags", "alias": "stable", "organization": "acme"},
        ),
        (
            "/@acme/tags/versions/1.0.0",
            "delete_agent_plugin_version",
            {
                "name": "tags",
                "version": "1.0.0",
                "organization": "acme",
                "status_reason": None,
                "last_updated_by": None,
            },
        ),
    ],
)
def test_organization_delete_routes_allow_names_matching_unscoped_routes(
    prefix: str, path: str, store_method: str, expected_args: dict[str, str | None]
):
    store = mock.Mock()
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.delete(f"{prefix}{path}")

    assert response.status_code == 200, response.text
    getattr(store, store_method).assert_called_once_with(**expected_args)
    store.delete_agent_plugin_tag.assert_not_called()


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize("plugin_path", ["/demo", "/@acme/demo"])
def test_agent_plugin_version_routes_reject_invalid_semver(prefix: str, plugin_path: str):
    store = mock.Mock()
    client = TestClient(_create_agent_plugin_app())
    base = f"{prefix}{plugin_path}"
    requests = [
        (
            "post",
            f"{base}/versions/not-semver/tags",
            {"key": "team", "value": "platform"},
            "set_agent_plugin_version_tag",
        ),
        (
            "delete",
            f"{base}/versions/not-semver/tags/team",
            None,
            "delete_agent_plugin_version_tag",
        ),
        ("delete", f"{base}/versions/not-semver", None, "delete_agent_plugin_version"),
        (
            "post",
            f"{base}/aliases",
            {"alias": "stable", "version": "not-semver"},
            "set_agent_plugin_alias",
        ),
    ]

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        for method, path, payload, store_method in requests:
            request_kwargs = {"json": payload} if payload is not None else {}
            response = getattr(client, method)(path, **request_kwargs)

            assert response.status_code == 400, response.text
            getattr(store, store_method).assert_not_called()
            store.reset_mock()


def test_agent_plugin_tag_and_alias_requests_reject_unknown_fields():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        SetAgentPluginTagRequest(key="team", value="platform", unsupported=True)
    with pytest.raises(ValidationError, match="extra_forbidden"):
        SetAgentPluginAliasRequest(alias="stable", version="1.0.0", unsupported=True)


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(
    ("method", "path", "store_method", "payload", "expected_args"),
    [
        (
            "get",
            "/demo",
            "get_agent_plugin",
            None,
            {"name": "demo", "organization": ""},
        ),
        (
            "get",
            "/@acme/demo",
            "get_agent_plugin",
            None,
            {"name": "demo", "organization": "acme"},
        ),
        (
            "patch",
            "/demo",
            "update_agent_plugin",
            {},
            {
                "name": "demo",
                "organization": "",
                "description": NOT_SET,
                "icons": NOT_SET,
                "last_updated_by": None,
            },
        ),
        (
            "patch",
            "/@acme/demo",
            "update_agent_plugin",
            {"description": None, "icons": None},
            {
                "name": "demo",
                "organization": "acme",
                "description": None,
                "icons": None,
                "last_updated_by": None,
            },
        ),
    ],
)
def test_agent_plugin_parent_organization_routes(
    prefix: str,
    method: str,
    path: str,
    store_method: str,
    payload: dict[str, object] | None,
    expected_args: dict[str, object],
):
    plugin = AgentPlugin(name="demo", organization="acme")
    store = mock.Mock()
    getattr(store, store_method).return_value = plugin
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = getattr(client, method)(
            f"{prefix}{path}",
            **({"json": payload} if payload is not None else {}),
        )

    assert response.status_code == 200
    getattr(store, store_method).assert_called_once_with(**expected_args)


def test_register_agent_plugin_request_includes_parent_identity():
    request = RegisterAgentPluginRequest(
        name="demo",
        organization="acme",
        version="1.2.3",
        plugin_json={"name": "demo", "version": "1.2.3"},
        skills=["reviewer"],
        status=SkillStatus.DRAFT.value,
    )

    assert request.name == "demo"
    assert request.organization == "acme"
    assert request.version == "1.2.3"
    assert request.status == SkillStatus.DRAFT.value


def test_create_agent_plugin_version_request_accepts_inline_mcp_configuration():
    request = CreateAgentPluginVersionRequest(
        mcp_servers={
            "remote": {
                "client_config": {
                    "type": "streamable-http",
                    "url": "https://mcp.example.com",
                },
                "server_name": "acme/search",
                "server_alias": "stable",
            }
        }
    )

    assert request.mcp_servers["remote"].model_dump(exclude_none=True) == {
        "client_config": {
            "type": "streamable-http",
            "url": "https://mcp.example.com",
        },
        "server_name": "acme/search",
        "server_alias": "stable",
    }


def test_agent_plugin_response_from_entity():
    entity = AgentPlugin(
        name="demo",
        organization="acme",
        description="A plugin",
        icons=[RegistryIcon(src="https://example.com/icon.png")],
        status=SkillStatus.ACTIVE,
        aliases={"stable": "1.2.3"},
        latest_version="1.2.3",
        tags={"team": "agentdev"},
        created_by="alice",
    )
    entity.source_type = SkillSourceType.GIT
    entity.asset_counts = {"skills": 3, "mcp_servers": 2}

    response = AgentPluginResponse.from_entity(entity)

    assert response.model_dump() == {
        "name": "demo",
        "organization": "acme",
        "workspace": "default",
        "description": "A plugin",
        "icons": [{"src": "https://example.com/icon.png"}],
        "status": "active",
        "latest_version": "1.2.3",
        "source_type": "git",
        "asset_counts": {"skills": 3, "mcp_servers": 2},
        "aliases": [{"alias": "stable", "version": "1.2.3"}],
        "tags": {"team": "agentdev"},
        "created_by": "alice",
        "last_updated_by": None,
        "creation_timestamp": None,
        "last_updated_timestamp": None,
    }


def test_agent_plugin_response_preserves_zero_counts_for_resolved_version():
    entity = AgentPlugin(name="demo", latest_version="1.2.3")
    entity.source_type = SkillSourceType.MLFLOW
    entity.asset_counts = {"skills": 0, "mcp_servers": 0}

    response = AgentPluginResponse.from_entity(entity)

    assert response.source_type == "mlflow"
    assert response.asset_counts == {"skills": 0, "mcp_servers": 0}


def test_agent_plugin_response_uses_null_source_and_zero_counts_without_version():
    response = AgentPluginResponse.from_entity(AgentPlugin(name="demo"))

    assert response.source_type is None
    assert response.asset_counts == {"skills": 0, "mcp_servers": 0}


def test_agent_plugin_version_response_uses_id_only_mcp_references():
    response = AgentPluginVersionResponse.from_entity(
        AgentPluginVersion(
            name="demo",
            organization="acme",
            version="1.2.3",
            plugin_json={"name": "demo", "version": "1.2.3"},
            source=GitSource(
                url="https://github.com/example/demo.git",
                ref="main",
                subpath="plugins/demo",
            ),
            source_type=SkillSourceType.GIT,
            skills=["reviewer@1"],
            mcp_servers={
                "github": MCPAccessEndpoint(
                    id="endpoint-1",
                    url="https://mcp.example.com",
                )
            },
            status=SkillStatus.ACTIVE,
            status_reason=None,
        )
    )

    assert response.source_type == "git"
    assert response.source == "https://github.com/example/demo.git"
    assert response.ref == "main"
    assert response.subpath == "plugins/demo"
    assert response.skills == ["reviewer@1"]
    assert response.mcp_servers["github"].model_dump() == {"endpoint_id": "endpoint-1"}
    assert "url" not in response.mcp_servers["github"].model_dump()


def test_create_agent_plugin_version_request_preserves_status_reason_presence():
    omitted = CreateAgentPluginVersionRequest()
    explicit_null = CreateAgentPluginVersionRequest(status_reason=None)

    assert "status_reason" not in omitted.model_fields_set
    assert "status_reason" in explicit_null.model_fields_set


@pytest.mark.parametrize(
    "mcp_server",
    [
        {},
        {"endpoint_id": "endpoint-1", "client_config": {"type": "stdio"}},
        {"endpoint_id": "endpoint-1", "url": "https://mcp.example.com"},
        {"endpoint_id": "endpoint-1", "transport_type": "sse"},
        {"endpoint_id": "endpoint-1", "resolved_version": {}},
        {"endpoint_id": ""},
    ],
)
def test_create_agent_plugin_version_rejects_invalid_mcp_server_definitions(mcp_server):
    store = mock.Mock()
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post(
            "/api/3.0/mlflow/agent-plugins/demo/versions",
            json={"version": "1.2.3", "mcp_servers": {"remote": mcp_server}},
        )

    assert response.status_code == 400
    store.create_agent_plugin_version.assert_not_called()


def test_create_agent_plugin_version_rejects_invalid_transport_type():
    store = mock.Mock()
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post(
            "/api/3.0/mlflow/agent-plugins/demo/versions",
            json={
                "version": "1.2.3",
                "mcp_servers": {
                    "remote": {
                        "client_config": {
                            "type": "streamable-http",
                            "url": "https://mcp.example.com",
                        },
                        "transport_type": "invalid",
                    }
                },
            },
        )

    assert response.status_code == 400
    store.create_agent_plugin_version.assert_not_called()


def _agent_plugin_version_entity() -> AgentPluginVersion:
    return AgentPluginVersion(
        name="demo",
        organization="acme",
        version="1.2.3",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": "demo",
            "version": "1.2.3",
        },
        skills=["skills:/review/1"],
        mcp_servers={"remote": MCPAccessEndpoint(id="endpoint-1")},
        status=SkillStatus.DRAFT,
        status_reason="Needs review",
    )


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(
    ("path", "organization"),
    [
        ("/demo/versions", ""),
        ("/@acme/demo/versions", "acme"),
    ],
)
@pytest.mark.parametrize("skills", [["skills:/review/1"], None])
def test_create_agent_plugin_version_passes_members_and_source_to_store(
    prefix: str, path: str, organization: str, skills: list[str] | None
):
    version = _agent_plugin_version_entity()
    store = mock.Mock()
    store.create_agent_plugin_version.return_value = version
    client = TestClient(_create_agent_plugin_app())
    body = {
        "version": "1.2.3",
        "plugin_json": version.plugin_json,
        "skills": skills,
        "mcp_servers": {
            "remote": {
                "client_config": {"type": "streamable-http", "url": "https://mcp.example.com"},
                "server_name": "acme/search",
                "transport_type": "streamable-http",
            }
        },
        "status": "draft",
        "status_reason": "Needs review",
    }

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post(f"{prefix}{path}", json=body)

    assert response.status_code == 200
    store.create_agent_plugin_version.assert_called_once()
    call = store.create_agent_plugin_version.call_args.kwargs
    assert call["name"] == "demo"
    assert call["organization"] == organization
    assert call["skills"] == skills
    assert (
        call["mcp_servers"]["remote"].client_config
        == body["mcp_servers"]["remote"]["client_config"]
    )
    assert call["mcp_servers"]["remote"].transport_type is MCPRemoteTransportType.STREAMABLE_HTTP
    assert response.json()["mcp_servers"] == {"remote": {"endpoint_id": "endpoint-1"}}


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(
    ("method", "path", "store_method", "payload", "expected_args"),
    [
        (
            "get",
            "/demo/versions/1.2.3",
            "get_agent_plugin_version",
            None,
            {"name": "demo", "version": "1.2.3", "organization": ""},
        ),
        (
            "get",
            "/@acme/demo/versions/1.2.3",
            "get_agent_plugin_version",
            None,
            {"name": "demo", "version": "1.2.3", "organization": "acme"},
        ),
        (
            "patch",
            "/demo/versions/1.2.3",
            "update_agent_plugin_version",
            {},
            {
                "name": "demo",
                "version": "1.2.3",
                "organization": "",
                "status": NOT_SET,
                "status_reason": NOT_SET,
                "last_updated_by": None,
            },
        ),
        (
            "patch",
            "/@acme/demo/versions/1.2.3",
            "update_agent_plugin_version",
            {"status_reason": None},
            {
                "name": "demo",
                "version": "1.2.3",
                "organization": "acme",
                "status": NOT_SET,
                "status_reason": None,
                "last_updated_by": None,
            },
        ),
    ],
)
def test_agent_plugin_version_routes(
    prefix: str,
    method: str,
    path: str,
    store_method: str,
    payload: dict[str, object] | None,
    expected_args: dict[str, object],
):
    version = _agent_plugin_version_entity()
    store = mock.Mock()
    getattr(store, store_method).return_value = version
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = getattr(client, method)(
            f"{prefix}{path}",
            **({"json": payload} if payload is not None else {}),
        )

    assert response.status_code == 200
    getattr(store, store_method).assert_called_once_with(**expected_args)
    if store_method == "update_agent_plugin_version":
        assert response.json()["status_reason"] == version.status_reason


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(
    ("method", "store_method"),
    [
        ("get", "get_agent_plugin_version"),
        ("patch", "update_agent_plugin_version"),
    ],
)
@pytest.mark.parametrize(
    "version",
    [
        pytest.param("1.2.3%40bad", id="malformed"),
        pytest.param(f"1.2.3-{'a' * 123}", id="overlength"),
    ],
)
def test_agent_plugin_version_routes_reject_invalid_semver_before_lookup(
    prefix: str, method: str, store_method: str, version: str
):
    store = mock.Mock()
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = getattr(client, method)(
            f"{prefix}/demo/versions/{version}", **({"json": {}} if method == "patch" else {})
        )

    assert response.status_code == 400
    getattr(store, store_method).assert_not_called()


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize("method", ["get", "patch"])
def test_agent_plugin_version_routes_return_404_for_valid_missing_version(
    sql_agent_plugin_store, prefix: str, method: str
):
    client = TestClient(_create_agent_plugin_app())

    response = getattr(client, method)(
        f"{prefix}/demo/versions/1.2.3", **({"json": {}} if method == "patch" else {})
    )

    assert response.status_code == 404


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(
    ("path", "name", "organization", "filter_string"),
    [
        ("demo/versions", "demo", "", "mcp_member_name = 'remote'"),
        ("@acme/demo/versions", "demo", "acme", "mcp_server_name = 'acme/search'"),
        ("@acme/aliases/versions", "aliases", "acme", "mcp_server_name = 'acme/search'"),
        ("@acme/versions/versions", "versions", "acme", "mcp_server_name = 'acme/search'"),
    ],
)
def test_search_agent_plugin_versions_forwards_query_parameters(
    prefix: str, path: str, name: str, organization: str, filter_string: str
):
    version = _agent_plugin_version_entity()
    version.name = name
    version.organization = organization
    store = mock.Mock()
    store.search_agent_plugin_versions.return_value = PagedList([version], token="next-token")
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.get(
            f"{prefix}/{path}",
            params=[
                ("filter_string", filter_string),
                ("max_results", "20"),
                ("order_by", "version DESC"),
                ("page_token", "token-1"),
            ],
        )

    assert response.status_code == 200, response.text
    assert response.json()["agent_plugin_versions"][0]["version"] == "1.2.3"
    assert response.json()["agent_plugin_versions"][0]["organization"] == organization
    assert response.json()["next_page_token"] == "next-token"
    store.search_agent_plugin_versions.assert_called_once_with(
        name=name,
        organization=organization,
        filter_string=filter_string,
        max_results=20,
        order_by=["version DESC"],
        page_token="token-1",
    )


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
def test_register_agent_plugin_reuses_existing_parent(prefix: str):
    version = _agent_plugin_version_entity()
    store = mock.Mock()
    store.register_agent_plugin.return_value = version
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post(
            f"{prefix}/register",
            json={"name": "demo", "organization": "acme", "version": "1.2.3"},
        )

    assert response.status_code == 200
    store.register_agent_plugin.assert_called_once()


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
def test_register_agent_plugin_creates_missing_parent(prefix: str):
    version = _agent_plugin_version_entity()
    store = mock.Mock()
    store.register_agent_plugin.return_value = version
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post(
            f"{prefix}/register",
            json={
                "organization": "acme",
                "plugin_json": {
                    "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                    "name": "demo",
                    "version": "1.2.3",
                },
            },
        )

    assert response.status_code == 200
    store.register_agent_plugin.assert_called_once()


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
def test_register_agent_plugin_rejects_explicit_empty_name(prefix: str, sql_agent_plugin_store):
    client = TestClient(_create_agent_plugin_app())

    response = client.post(
        f"{prefix}/register",
        json={
            "name": "",
            "plugin_json": {
                "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                "name": "demo",
                "version": "1.2.3",
            },
        },
    )

    assert response.status_code == 400
    assert "Agent plugin name must not be empty" in response.text


def test_agent_plugin_routes_reflect_packaged_skill_withdrawal_and_latest_fallback(
    sql_agent_plugin_store,
):
    store = sql_agent_plugin_store
    for version in ("1.0.0", "2.0.0"):
        store.import_agent_plugin(
            "developer-tools",
            organization="acme",
            version=version,
            plugin_json={
                "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                "name": "developer-tools",
                "version": version,
            },
            member_skills=[
                {
                    "name": "reviewer",
                    "subpath": "skills/reviewer",
                    "description": "Reviews code",
                }
            ],
            source_type="git",
            source="https://github.com/acme/developer-tools.git",
            ref="main",
        )
    client = TestClient(_create_agent_plugin_app())
    versions_path = "/api/3.0/mlflow/agent-plugins/@acme/developer-tools/versions"
    search_path = versions_path
    parent_path = "/api/3.0/mlflow/agent-plugins/@acme/developer-tools"

    packaged_version_path = f"{versions_path}/2.0.0"
    remaining_version_path = f"{versions_path}/1.0.0"
    assert client.get(packaged_version_path).status_code == 200
    assert client.get(packaged_version_path).json()["source_type"] == "git"
    assert client.get(search_path).json()["agent_plugin_versions"]
    assert client.get(parent_path).json()["latest_version"] == "2.0.0"

    store.update_skill_version("reviewer", 2, organization="acme", status=SkillStatus.DEPRECATED)
    store.delete_skill_version("reviewer", 2, organization="acme")

    assert client.get(packaged_version_path).status_code == 404
    assert client.get(remaining_version_path).status_code == 200
    versions = client.get(search_path).json()["agent_plugin_versions"]
    assert [version["version"] for version in versions] == ["1.0.0"]
    parent_response = client.get(parent_path)
    assert parent_response.status_code == 200
    assert parent_response.json()["latest_version"] == "1.0.0"
    assert parent_response.json()["source_type"] == "git"
    assert parent_response.json()["asset_counts"] == {"skills": 1, "mcp_servers": 0}


def test_register_agent_plugin_failure_leaves_no_version_or_inline_endpoint(
    sql_agent_plugin_store,
):
    store = sql_agent_plugin_store
    client = TestClient(_create_agent_plugin_app())
    before_endpoints = 0
    with store.ManagedSessionMaker() as session:
        before_endpoints = session.query(SqlMCPAccessEndpoint).count()

    response = client.post(
        "/api/3.0/mlflow/agent-plugins/register",
        json={
            "name": "developer-tools",
            "organization": "acme",
            "version": "1.0.0",
            "plugin_json": {
                "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                "name": "developer-tools",
                "version": "1.0.0",
            },
            "skills": ["skills:/@acme/missing/1"],
            "mcp_servers": {
                "search": {
                    "client_config": {
                        "type": "streamable-http",
                        "url": "https://mcp.example.com",
                    }
                }
            },
        },
    )

    assert response.status_code == 404
    with pytest.raises(MlflowException, match="not found"):
        store.get_agent_plugin("developer-tools", organization="acme")
    assert store.search_agent_plugin_versions("developer-tools", organization="acme") == []
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlMCPAccessEndpoint).count() == before_endpoints


@pytest.mark.parametrize("route", ["register", "create_version"])
def test_agent_plugin_version_database_errors_redact_inline_mcp_headers(
    sql_agent_plugin_store, caplog, route
):
    store = sql_agent_plugin_store
    client = TestClient(_create_agent_plugin_app())
    name = f"redaction-{route.replace('_', '-')}"
    header_value = f"synthetic-secret-{route}"
    organization = "acme" if route == "register" else ""
    if route == "create_version":
        store.create_agent_plugin(name=name, organization=organization)

    injected = False

    def fail_endpoint_insert(conn, cursor, statement, parameters, context, executemany):
        nonlocal injected
        if "mcp_access_endpoints" in statement.lower() and header_value in repr(parameters):
            injected = True
            raise OperationalError(statement, parameters, Exception("simulated write failure"))

    body = {
        "version": "1.0.0",
        "plugin_json": {
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": name,
            "version": "1.0.0",
        },
        "skills": [],
        "mcp_servers": {
            "private": {
                "client_config": {
                    "type": "streamable-http",
                    "url": "https://mcp.example.com",
                    "headers": {"X-API-Key": header_value},
                }
            }
        },
    }
    path = "/api/3.0/mlflow/agent-plugins"
    if route == "register":
        path += "/register"
        body.update(name=name, organization=organization)
    else:
        path += f"/{name}/versions"

    event.listen(store.engine, "before_cursor_execute", fail_endpoint_insert)
    try:
        with caplog.at_level(logging.ERROR):
            response = client.post(path, json=body)
    finally:
        event.remove(store.engine, "before_cursor_execute", fail_endpoint_insert)

    assert injected
    assert response.status_code == 503
    assert "Database operation failed during Agent Plugin version creation." in response.text
    assert header_value not in response.text
    assert header_value not in caplog.text
