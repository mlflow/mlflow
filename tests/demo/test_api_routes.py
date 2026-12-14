from pathlib import Path

import pytest
import requests
from click.testing import CliRunner

import mlflow
from mlflow.cli.demo import demo
from mlflow.demo.generators.mcp_servers import DEMO_MCP_SERVER_NAME
from mlflow.demo.generators.skills import (
    DEMO_SETUP_SKILL_NAME,
    DEMO_SKILL_NAME,
    DEMO_SKILL_ORGANIZATION,
)
from mlflow.entities.mcp_server import MCPStatus
from mlflow.entities.skill import SkillStatus
from mlflow.entities.skill_source import GitSource, MlflowSource
from mlflow.server import handlers
from mlflow.server.constants import ARTIFACTS_DESTINATION_ENV_VAR, SERVE_ARTIFACTS_ENV_VAR
from mlflow.server.fastapi_app import app
from mlflow.server.handlers import initialize_backend_stores

from tests.helper_functions import get_safe_port
from tests.tracking.integration_test_utils import ServerThread


@pytest.fixture
def tracking_server(db_uri: str, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(handlers, "_tracking_store", None)
    monkeypatch.setattr(handlers, "_model_registry_store", None)
    monkeypatch.setattr(handlers, "_artifact_repo", None)
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "false")
    initialize_backend_stores(db_uri, default_artifact_root=tmp_path.as_uri())

    with ServerThread(app, get_safe_port()) as url:
        yield url
        mlflow.set_tracking_uri(None)


def test_generate_demo_route_creates_data(tracking_server):
    response = requests.post(f"{tracking_server}/ajax-api/3.0/mlflow/demo/generate")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "created"
    assert data["experiment_id"] is not None
    assert {"skills", "mcp_servers"} <= set(data["features_generated"])
    assert data["navigation_url"] is not None

    client = mlflow.MlflowClient(tracking_server)
    skills = client.search_skills()
    assert len(skills) == 3
    assert {skill.organization for skill in skills} == {"", DEMO_SKILL_ORGANIZATION}
    assert {skill.status for skill in skills} == {SkillStatus.ACTIVE}
    skill = client.get_skill(name=DEMO_SKILL_NAME, organization=DEMO_SKILL_ORGANIZATION)
    assert skill.latest_version == 1
    version = client.get_skill_version(name=skill.name, organization=skill.organization, version=1)
    assert isinstance(version.source, GitSource)
    assert version.digest
    stable_skill = client.get_skill_version_by_alias(
        name="python-style", organization=DEMO_SKILL_ORGANIZATION, alias="stable"
    )
    draft_skill = client.get_skill_version(
        name="python-style", organization=DEMO_SKILL_ORGANIZATION, version=2
    )
    assert stable_skill.version == 1
    assert stable_skill.status == SkillStatus.ACTIVE
    assert draft_skill.status == SkillStatus.DRAFT
    assert stable_skill.digest != draft_skill.digest

    servers = client.search_mcp_servers()
    expected = {
        DEMO_MCP_SERVER_NAME: ("1.1.0", "https://mcp.example.com/support-knowledge-base"),
        "org.mlflow.demo/appointment-booking": (
            "0.1.0",
            "https://mcp.example.com/appointment-booking",
        ),
    }
    assert {server.name for server in servers} == expected.keys()
    for server in servers:
        expected_version, expected_url = expected[server.name]
        assert server.status == MCPStatus.ACTIVE
        (endpoint,) = server.access_endpoints
        assert endpoint.url == expected_url
        assert endpoint.resolved_version.version == server.latest_version == expected_version
    server = client.get_mcp_server(DEMO_MCP_SERVER_NAME)
    assert server.latest_version == "1.1.0"
    latest = client.get_mcp_server_version_by_alias(server.name, "latest")
    stable = client.get_mcp_server_version_by_alias(server.name, "stable")
    assert latest.version == stable.version == "1.1.0"
    assert stable.status == MCPStatus.ACTIVE
    assert [tool.name for tool in stable.tools] == [
        "search_support_articles",
        "get_support_article",
    ]
    deprecated = client.get_mcp_server_version(server.name, "1.0.0")
    assert deprecated.status == MCPStatus.DEPRECATED
    assert [tool.name for tool in deprecated.tools] == ["search_support_articles"]
    draft = client.get_mcp_server_version(server.name, "1.2.0")
    assert draft.status == MCPStatus.DRAFT
    assert [tool.name for tool in draft.tools] == [
        "search_support_articles",
        "get_support_article",
        "list_support_categories",
    ]


def test_generate_demo_route_idempotent(tracking_server):
    response1 = requests.post(f"{tracking_server}/ajax-api/3.0/mlflow/demo/generate")
    assert response1.status_code == 200
    data1 = response1.json()
    assert data1["status"] == "created"

    response2 = requests.post(f"{tracking_server}/ajax-api/3.0/mlflow/demo/generate")
    assert response2.status_code == 200
    data2 = response2.json()
    assert data2["status"] == "exists"
    assert data2["features_generated"] == []


@pytest.mark.parametrize("entry_point", ["ui", "cli"])
@pytest.mark.parametrize("serve_artifacts", [False, True])
def test_seed_setup_skill(tracking_server, tmp_path, monkeypatch, entry_point, serve_artifacts):
    if serve_artifacts:
        monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
        monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, tmp_path.as_uri())

    if entry_point == "ui":
        response = requests.post(
            f"{tracking_server}/ajax-api/3.0/mlflow/demo/generate", json={"features": ["skills"]}
        )
        assert response.status_code == 200
    else:
        result = CliRunner().invoke(
            demo,
            ["--tracking-uri", tracking_server, "--no-browser", "--debug"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    client = mlflow.MlflowClient(tracking_server)
    skill = client.get_skill(name=DEMO_SETUP_SKILL_NAME)
    assert skill.status == SkillStatus.ACTIVE
    assert "Preview the setup steps in SKILL.md" in skill.description
    version = client.get_skill_version(name=DEMO_SETUP_SKILL_NAME, version=1)
    assert version.status == SkillStatus.ACTIVE
    if serve_artifacts:
        assert isinstance(version.source, MlflowSource)
        path = version.source.artifact_path.removeprefix("mlflow-artifacts:/")
        url = f"{tracking_server}/ajax-api/2.0/mlflow-artifacts/artifacts/{path}/SKILL.md"
        response = requests.get(url)
        assert response.status_code == 200
        assert "# MLflow Tracing Setup" in response.text

        response = requests.post(f"{tracking_server}/ajax-api/3.0/mlflow/demo/delete")
        assert response.status_code == 200
        assert not (tmp_path / path).exists()
    else:
        assert isinstance(version.source, GitSource)


@pytest.mark.parametrize("features", [["skills"], ["mcp_servers"], ["skills", "mcp_servers"]])
def test_generate_registry_demo_only_preserves_aliases(tracking_server, features):
    url = f"{tracking_server}/ajax-api/3.0/mlflow/demo/generate"
    response = requests.post(url, json={"features": features})

    assert response.status_code == 200
    data = response.json()
    assert data["features_generated"] == features
    assert data["experiment_id"] is not None

    client = mlflow.MlflowClient(tracking_server)
    if "skills" in features:
        client.set_skill_alias(
            name=DEMO_SKILL_NAME, organization=DEMO_SKILL_ORGANIZATION, alias="custom", version=1
        )
    if "mcp_servers" in features:
        client.set_mcp_server_alias(DEMO_MCP_SERVER_NAME, "custom", "1.1.0")

    repeated = requests.post(url, json={"features": features})

    assert repeated.status_code == 200
    repeated_data = repeated.json()
    assert repeated_data["status"] == "exists"
    assert repeated_data["features_generated"] == []
    assert repeated_data["experiment_id"] == data["experiment_id"]
    if "skills" in features:
        skill = client.get_skill(name=DEMO_SKILL_NAME, organization=DEMO_SKILL_ORGANIZATION)
        assert skill.aliases["custom"] == 1
    if "mcp_servers" in features:
        server = client.get_mcp_server(DEMO_MCP_SERVER_NAME)
        assert server.aliases["custom"] == "1.1.0"


def test_delete_demo_route_removes_data(tracking_server):
    requests.post(f"{tracking_server}/ajax-api/3.0/mlflow/demo/generate")

    response = requests.post(f"{tracking_server}/ajax-api/3.0/mlflow/demo/delete")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "deleted"
    assert {"skills", "mcp_servers"} <= set(data["features_deleted"])

    client = mlflow.MlflowClient(tracking_server)
    assert not client.search_skills()
    assert not client.search_mcp_servers()
    assert not client.search_mcp_access_endpoints()


def test_delete_demo_route_when_no_data(tracking_server):
    response = requests.post(f"{tracking_server}/ajax-api/3.0/mlflow/demo/delete")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "deleted"
    assert data["features_deleted"] == []


def test_generate_mcp_demo_replaces_preview_appointment_server(tracking_server):
    client = mlflow.MlflowClient(tracking_server)
    name = "org.mlflow.demo/appointment-booking"
    client.create_mcp_server(
        name, description="Draft MCP server for booking customer support appointments."
    )
    client.create_mcp_server_version(
        server_json={"name": name, "version": "0.1.0"}, status=MCPStatus.DRAFT, tools=[]
    )
    experiment_id = client.create_experiment("MLflow Demo")
    client.set_experiment_tag(experiment_id, "mlflow.demo.version.mcp_servers", "4")

    response = requests.post(
        f"{tracking_server}/ajax-api/3.0/mlflow/demo/generate", json={"features": ["mcp_servers"]}
    )

    assert response.status_code == 200
    assert response.json()["features_generated"] == ["mcp_servers"]
    server = client.get_mcp_server(name)
    assert server.status == MCPStatus.ACTIVE
    (endpoint,) = server.access_endpoints
    assert endpoint.resolved_version.version == "0.1.0"


@pytest.mark.parametrize("features", [None, ["skills", "mcp_servers"]])
def test_generate_after_delete_regenerates(tracking_server, features):
    url = f"{tracking_server}/ajax-api/3.0/mlflow/demo/generate"
    response1 = requests.post(url, json={"features": features})
    assert response1.json()["status"] == "created"

    requests.post(f"{tracking_server}/ajax-api/3.0/mlflow/demo/delete")

    response2 = requests.post(url, json={"features": features})
    assert response2.status_code == 200
    data = response2.json()
    assert data["status"] == "created"
    assert len(data["features_generated"]) > 0


def test_get_demo_endpoints_returns_routes():
    from mlflow.server.handlers import get_demo_endpoints

    endpoints = get_demo_endpoints()

    assert len(endpoints) == 2

    paths = [path for path, _, _ in endpoints]
    assert any("/mlflow/demo/generate" in path for path in paths)
    assert any("/mlflow/demo/delete" in path for path in paths)


def test_get_endpoints_includes_demo():
    from mlflow.server.handlers import get_endpoints

    endpoints = get_endpoints()
    paths = [path for path, _, _ in endpoints]

    assert any("/mlflow/demo/generate" in path for path in paths)
    assert any("/mlflow/demo/delete" in path for path in paths)
