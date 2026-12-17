import json
import logging
import re
import tarfile
from threading import Thread
from unittest import mock

import pytest
from fastapi import FastAPI
from sqlalchemy.exc import DataError, OperationalError
from sqlalchemy.orm import Session
from starlette.testclient import TestClient
from werkzeug.serving import make_server

from mlflow.entities.agent_plugin_version import AgentPluginVersion
from mlflow.entities.skill_version import SkillVersion
from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
from mlflow.exceptions import MlflowException
from mlflow.genai.skill_content.digest import compute_tree_digest
from mlflow.genai.skill_content.pull import pull_skill_version
from mlflow.protos.databricks_pb2 import RESOURCE_CONFLICT
from mlflow.server import STATIC_PREFIX_ENV_VAR, agent_plugin_import, handlers
from mlflow.server import app as flask_app
from mlflow.server.agent_plugin_api import (
    agent_plugin_router,
    get_agent_plugin_api_route_prefixes,
    is_agent_plugin_api_path,
)
from mlflow.server.constants import ARTIFACTS_ONLY_ENV_VAR
from mlflow.server.fastapi_app import add_registry_exception_handlers
from mlflow.server.skill_registry import delete_agent_plugin
from mlflow.server.skill_registry.artifacts import store_skill_tree
from mlflow.server.skill_registry_api import skill_registry_router
from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPluginUpload,
    SqlAgentPluginVersion,
    SqlMCPAccessEndpoint,
    SqlSkillVersion,
)
from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.tracking._tracking_service.utils import _use_tracking_uri
from mlflow.utils.workspace_context import WorkspaceContext

from tests.server.skill_registry.conftest import SKILL_FILES, skill_archive, stored_files

PREFIX = "/api/3.0/mlflow/agent-plugins"
MANIFEST = {
    "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
    "name": "plugin",
    "version": "1",
}
MEMBER = {"name": "reviewer", "subpath": "skills/reviewer", "description": "Reviews code"}
FILES = {
    "plugin.json": json.dumps(MANIFEST).encode(),
    **{f"skills/reviewer/{key}": value for key, value in SKILL_FILES.items()},
    "README.md": b"Extra package content",
}
METADATA = {"plugin_json": MANIFEST, "member_skills": [MEMBER]}


@pytest.fixture
def client(store):
    app = FastAPI()
    add_registry_exception_handlers(app)
    for prefix in get_agent_plugin_api_route_prefixes():
        app.include_router(agent_plugin_router, prefix=prefix)

    @app.middleware("http")
    async def username(request, call_next):
        request.state.username = "alice"
        return await call_next(request)

    with TestClient(app) as result:
        yield result


def _upload(client, metadata=None, files=None, *, prefix=PREFIX, extra_members=()):
    return client.post(
        f"{prefix}/import",
        files={
            "metadata": (None, json.dumps(METADATA if metadata is None else metadata)),
            "content": (
                "plugin.tar.gz",
                skill_archive(FILES if files is None else files, extra_members=extra_members),
                "application/gzip",
            ),
        },
    )


def _assert_empty(store):
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginUpload).count() == 0
        assert session.query(SqlAgentPluginVersion).count() == 0
        assert session.query(SqlSkillVersion).count() == 0


@pytest.fixture(params=["upload", "reference", "nested-reference"])
def import_stored_package(request, client, artifact_root):
    def register(metadata=None, files=None):
        metadata = METADATA if metadata is None else metadata
        files = FILES if files is None else files
        if request.param == "upload":
            return _upload(client, metadata, files)
        subpath = "nested/plugin" if request.param == "nested-reference" else None
        for path, data in files.items():
            target = artifact_root / "external/package" / (subpath or "") / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return client.post(
            f"{PREFIX}/import",
            json={
                **metadata,
                "source": "mlflow-artifacts:/external/package",
                "subpath": subpath,
            },
        )

    return register


def test_import_with_store_exposing_only_public_method(import_stored_package, store, monkeypatch):
    custom_store = mock.Mock(
        spec_set=["import_agent_plugin"],
        import_agent_plugin=mock.Mock(wraps=store.import_agent_plugin),
    )
    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: custom_store)
    response = import_stored_package()
    assert response.status_code == 200
    custom_store.import_agent_plugin.assert_called_once()
    assert response.json()["member_skill_versions"][0]["name"] == MEMBER["name"]
    assert store.get_skill_version(MEMBER["name"], 1).digest is not None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": ""}, "name"),
        ({"subpath": ""}, "subpath is required"),
        ({"subpath": "../escape"}, "Subpath .* is invalid"),
        ({"subpath": "/".join(["a" * 200] * 11)}, "at most 2048 characters"),
        ({"digest": "a" * 63}, "digest must be"),
        ({"digest": "A" * 64}, "digest must be"),
        ({"digest": "g" * 64}, "digest must be"),
    ],
)
def test_invalid_members_are_rejected_before_custom_store(
    client, store, monkeypatch, changes, message
):
    custom_store = mock.Mock(spec_set=["import_agent_plugin"])
    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: custom_store)
    response = client.post(
        f"{PREFIX}/import",
        json={
            **METADATA,
            "source": "https://example.com/plugin.git",
            "member_skills": [MEMBER | changes],
        },
    )
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_PARAMETER_VALUE"
    assert re.search(message, response.json()["message"])
    custom_store.import_agent_plugin.assert_not_called()
    _assert_empty(store)


@pytest.fixture
def artifact_http_server(artifact_root):
    server = make_server("127.0.0.1", 0, flask_app, threaded=True)
    thread = Thread(target=server.serve_forever, name="import-artifact-server", daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
@pytest.mark.parametrize(
    ("source_type", "source"),
    [
        ("git", "https://example.com/plugin"),
        ("zip", "https://example.com/plugin.zip"),
        ("oci", "ghcr.io/example/plugin:v1"),
    ],
)
def test_remote_import_returns_complete_entities_without_fetching(
    client, store, no_artifact_serving, prefix, source_type, source
):
    with mock.patch.object(agent_plugin_import, "_download_existing_package") as download:
        response = client.post(
            f"{prefix}/import",
            json={
                **METADATA,
                "source_type": source_type,
                "source": source,
                "status": "draft",
                "status_reason": "Review pending",
                "mcp_servers": {
                    "reviewer": {
                        "client_config": {
                            "type": "streamable-http",
                            "url": "https://example.com/mcp",
                        }
                    }
                },
            },
        )
        download.assert_not_called()
    assert response.status_code == 200, response.text
    data = response.json()
    plugin = data["plugin_version"]
    assert plugin["version"] == "1.0.0"
    assert plugin["skills"] == ["skills:/reviewer/1"]
    assert set(plugin["mcp_servers"]["reviewer"]) == {"endpoint_id"}
    assert (
        AgentPluginVersion.from_dict(plugin).mcp_servers["reviewer"].id
        == (plugin["mcp_servers"]["reviewer"]["endpoint_id"])
    )
    skill = data["member_skill_versions"][0]
    assert skill["name"] == "reviewer"
    assert skill["source_type"] == source_type
    assert skill["source"] == plugin["source"]
    assert skill["subpath"] == MEMBER["subpath"]
    assert skill["status_reason"] == plugin["status_reason"] == "Review pending"
    assert skill["created_by"] == plugin["created_by"] == "alice"
    assert store.get_skill("reviewer").description == "Reviews code"


@pytest.mark.parametrize("prefix", get_agent_plugin_api_route_prefixes())
def test_upload_stores_one_package_and_derives_member_sources(client, store, artifact_root, prefix):
    response = _upload(client, prefix=prefix)
    assert response.status_code == 200, response.text
    result = response.json()
    plugin = result["plugin_version"]
    skill = result["member_skill_versions"][0]
    assert plugin["source_type"] == skill["source_type"] == "mlflow"
    assert plugin["source"].startswith("mlflow-artifacts:/agent-plugins/plugin/")
    assert skill["source"] == plugin["source"]
    tree = artifact_root / plugin["source"].removeprefix("mlflow-artifacts:/")
    assert stored_files(tree) == sorted(FILES)
    assert (tree / skill["subpath"] / "SKILL.md").read_bytes() == SKILL_FILES["SKILL.md"]

    delete_agent_plugin("plugin", cascade=True)
    assert not tree.exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"source": None},
        {"source_type": "mlflow"},
        {"source_type": "assembled"},
        {"created_by": "forged"},
        {"skills": ["skills:/reviewer/1"]},
        {"plugin_json": {**MANIFEST, "name": None}},
        {"plugin_json": {**MANIFEST, "name": 123}},
        {"member_skills": [{**MEMBER, "source": "https://example.com/other.git"}]},
        {"member_skills": [{**MEMBER, "subpath": "../outside"}]},
        {"mcp_servers": {"bad": {"endpoint_id": "endpoint", "client_config": {}}}},
        {"mcp_servers": {"bad": {"endpoint_id": "endpoint", "server_name": None}}},
        {"mcp_servers": {"bad": {"id": "endpoint"}}},
        {"mcp_servers": {"bad": {"endpoint_id": ""}}},
        {"mcp_servers": {"bad": {"endpoint_id": "endpoint", "id": "endpoint"}}},
        {
            "mcp_servers": {
                "bad": {
                    "client_config": {
                        "type": "streamable-http",
                        "url": "https://example.com",
                        "headers": {"X": "a\r\nb"},
                    }
                }
            }
        },
    ],
)
def test_invalid_json_has_no_registry_effects(client, store, changes):
    response = client.post(
        f"{PREFIX}/import",
        json={
            **METADATA,
            "source": "https://example.com/plugin.git",
            **changes,
        },
    )
    assert response.status_code == 400, response.text
    _assert_empty(store)


@pytest.mark.parametrize(
    "changes",
    [
        {"source": "https://example.com/plugin.git"},
        {"source_type": "git"},
        {"ref": "main"},
        {"subpath": "nested"},
        {"member_skills": [{**MEMBER, "digest": "a" * 64}]},
        {"member_skills": [{**MEMBER, "description": "Wrong description"}]},
        {"member_skills": [{**MEMBER, "name": "other"}]},
        {"member_skills": [{**MEMBER, "subpath": "missing"}]},
        {"plugin_json": {**MANIFEST, "version": "2"}},
    ],
)
def test_invalid_upload_is_rejected_before_storage(client, store, artifact_root, changes):
    response = _upload(client, METADATA | changes)
    assert response.status_code in (400, 404), response.text
    assert stored_files(artifact_root) == []
    _assert_empty(store)


@pytest.mark.parametrize("kind", ["traversal", "symlink", "hardlink", "fifo"])
def test_unsafe_archive_is_rejected(client, store, artifact_root, kind):
    entry = tarfile.TarInfo("../escape" if kind == "traversal" else "unsafe")
    if kind != "traversal":
        entry.type = {
            "symlink": tarfile.SYMTYPE,
            "hardlink": tarfile.LNKTYPE,
            "fifo": tarfile.FIFOTYPE,
        }[kind]
        entry.linkname = "skills/reviewer/SKILL.md"
    response = _upload(client, extra_members=[entry])
    assert response.status_code == 400, response.text
    assert stored_files(artifact_root) == []
    _assert_empty(store)


def test_upload_checks_digest(client, store, artifact_root, tmp_path):
    skill_dir = tmp_path / "skill"
    for path, data in SKILL_FILES.items():
        target = skill_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    digest = compute_tree_digest(skill_dir)
    response = _upload(client, {**METADATA, "member_skills": [{**MEMBER, "digest": digest}]})
    assert response.status_code == 200, response.text
    assert response.json()["member_skill_versions"][0]["digest"] == digest


def test_stored_content_computes_omitted_digest(import_stored_package, store, artifact_root):
    response = import_stored_package()
    assert response.status_code == 200, response.text
    skill = response.json()["member_skill_versions"][0]
    directory = (
        artifact_root / skill["source"].removeprefix("mlflow-artifacts:/") / skill["subpath"]
    )
    assert skill["digest"] == compute_tree_digest(directory)
    assert store.get_skill_version("reviewer", 1).digest == skill["digest"]


def test_stored_content_rejects_mismatched_digest(import_stored_package, store):
    response = import_stored_package({
        **METADATA,
        "member_skills": [{**MEMBER, "digest": "a" * 64}],
    })
    assert response.status_code == 400
    assert response.json()["message"] == "Member digest does not match package content."
    _assert_empty(store)


@pytest.mark.parametrize(
    "stored_manifest",
    [
        {"name": "other", "version": "1"},
        {"name": "plugin", "version": "9.9.9"},
        {"name": None, "version": "1"},
        {"name": "plugin", "version": None},
        {"name": "plugin", "version": "invalid"},
        [],
    ],
)
def test_schema_less_manifest_cannot_contradict_package_identity(
    import_stored_package, store, stored_manifest
):
    response = import_stored_package(
        files=FILES | {"plugin.json": json.dumps(stored_manifest).encode()}
    )
    assert response.status_code == 400, response.text
    assert "plugin.json" in response.json()["message"]
    _assert_empty(store)


@pytest.mark.parametrize("stored_manifest", [{"name": "plugin", "version": "1.0"}, {}])
def test_schema_less_manifest_allows_consistent_or_synthesized_identity(
    import_stored_package, stored_manifest
):
    response = import_stored_package(
        files=FILES | {"plugin.json": json.dumps(stored_manifest).encode()}
    )
    assert response.status_code == 200, response.text
    assert response.json()["plugin_version"]["version"] == "1.0.0"


@pytest.mark.parametrize(
    "schema",
    [
        None,
        "https://other-tool.example/plugin.schema.json",
        "https://agent-plugins.org.example.com/schemas/1.0.0/plugin.schema.json",
        "https://agent-plugins.org/schemas/1.0.0/other.schema.json",
        "https://other-tool.example/plugin.schema.json#/$defs/plugin",
    ],
)
def test_unrelated_root_manifest_does_not_override_adapter(import_stored_package, schema):
    files = {path: content for path, content in FILES.items() if path != "plugin.json"}
    files[".claude-plugin/plugin.json"] = json.dumps({"name": "plugin", "version": "1"}).encode()
    if schema is not None:
        files["plugin.json"] = json.dumps({
            "$schema": schema,
            "name": "other-tool-plugin",
            "version": "9.9.9",
        }).encode()
    response = import_stored_package(files=files)
    assert response.status_code == 200
    assert response.json()["plugin_version"]["plugin_json"] == MANIFEST | {"version": "1.0.0"}


@pytest.mark.parametrize("schema_version", ["1.0.0", "v1.1.0", "99.0.0"])
def test_root_agent_plugin_manifest_accepts_newer_schema(import_stored_package, schema_version):
    manifest = MANIFEST | {
        "$schema": f"https://agent-plugins.org/schemas/{schema_version}/plugin.schema.json"
    }
    response = import_stored_package(
        metadata=METADATA | {"plugin_json": manifest},
        files=FILES | {"plugin.json": json.dumps(manifest).encode()},
    )
    assert response.status_code == 200
    assert response.json()["plugin_version"]["plugin_json"] == manifest | {"version": "1.0.0"}


@pytest.mark.parametrize(
    "schema",
    [
        "http://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
        "https://Agent-Plugins.org/schemas/1.0.0/plugin.schema.json",
        "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json#",
        "HTTP://Agent-Plugins.org/schemas/99.0.0/plugin.schema.json#",
    ],
)
@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({}, None),
        ({"name": "other"}, "Request and manifest plugin names must match."),
        ({"version": "9.9.9"}, "Path, request, and manifest plugin versions must match."),
    ],
)
def test_schema_url_variants_enforce_package_identity(
    import_stored_package, store, schema, changes, error
):
    manifest = MANIFEST | {"$schema": schema}
    response = import_stored_package(
        metadata=METADATA | {"plugin_json": manifest},
        files=FILES | {"plugin.json": json.dumps(manifest | changes).encode()},
    )
    if error:
        assert response.status_code == 400
        assert response.json()["message"] == error
        _assert_empty(store)
    else:
        assert response.status_code == 200
        assert response.json()["plugin_version"]["plugin_json"] == manifest | {"version": "1.0.0"}


@pytest.mark.parametrize("fragment", ["/$defs/plugin", "other-schema"])
def test_agent_plugin_schema_rejects_nonempty_fragment(import_stored_package, store, fragment):
    schema = f"{MANIFEST['$schema']}#{fragment}"
    response = import_stored_package(
        files=FILES | {"plugin.json": json.dumps(MANIFEST | {"$schema": schema}).encode()}
    )
    assert response.status_code == 400
    assert response.json()["message"] == (
        "Package plugin.json must identify the root Agent Plugins schema "
        "without a nonempty fragment."
    )
    _assert_empty(store)


def test_root_manifest_rejects_malformed_schema_url(import_stored_package, store):
    response = import_stored_package(
        files=FILES
        | {"plugin.json": json.dumps(MANIFEST | {"$schema": "https://[invalid/schema"}).encode()}
    )
    assert response.status_code == 400
    assert response.json()["message"] == "Package plugin.json contains an invalid schema URL."
    _assert_empty(store)


@pytest.mark.parametrize("schema_version", ["1.0.0", "99.0.0"])
@pytest.mark.parametrize("changes", [{"name": "other"}, {"version": "9.9.9"}, {"name": None}])
def test_invalid_agent_plugin_manifest_cannot_fall_back_to_adapter(
    import_stored_package, store, schema_version, changes
):
    manifest = MANIFEST | {
        "$schema": f"https://agent-plugins.org/schemas/{schema_version}/plugin.schema.json"
    }
    response = import_stored_package(
        metadata=METADATA | {"plugin_json": manifest},
        files=FILES
        | {
            "plugin.json": json.dumps(manifest | changes).encode(),
            ".claude-plugin/plugin.json": json.dumps({"name": "plugin", "version": "1"}).encode(),
        },
    )
    assert response.status_code == 400
    _assert_empty(store)


@pytest.mark.parametrize("schema", [None, "", " ", {}])
def test_root_manifest_rejects_invalid_schema_value(import_stored_package, store, schema):
    response = import_stored_package(
        files=FILES | {"plugin.json": json.dumps(MANIFEST | {"$schema": schema}).encode()}
    )
    assert response.status_code == 400
    assert (
        response.json()["message"] == "Package plugin.json requires a non-empty '$schema' string."
    )
    _assert_empty(store)


@pytest.mark.parametrize("tamper", [False, True])
def test_imported_skill_pulls_independently_and_verifies_digest(
    import_stored_package,
    client,
    artifact_root,
    artifact_http_server,
    tmp_path,
    tamper,
):
    response = import_stored_package()
    assert response.status_code == 200, response.text
    client.app.include_router(skill_registry_router, prefix="/api/3.0/mlflow/skills")
    response = client.get("/api/3.0/mlflow/skills/reviewer/versions/1")
    assert response.status_code == 200, response.text
    version = SkillVersion.from_dict(response.json())
    assert version.digest is not None
    if tamper:
        package = artifact_root / version.source.artifact_path.removeprefix("mlflow-artifacts:/")
        (package / version.source.subpath / "SKILL.md").write_text("Changed after import")
    destination = tmp_path / "pulled-skill"
    with _use_tracking_uri(artifact_http_server):
        if tamper:
            with pytest.raises(MlflowException, match="[Dd]igest"):
                pull_skill_version(version, destination)
            assert not destination.exists()
        else:
            assert pull_skill_version(version, destination) == destination
            assert stored_files(destination) == sorted(SKILL_FILES)
            assert (destination / "SKILL.md").read_bytes() == SKILL_FILES["SKILL.md"]
            assert compute_tree_digest(destination) == version.digest


@pytest.mark.parametrize("reuse", [False, True])
def test_prepared_mcp_overrides_may_differ_from_package_file(import_stored_package, store, reuse):
    original = {"type": "streamable-http", "url": "https://old.example.com/mcp"}
    replacement = {"type": "streamable-http", "url": "https://new.example.com/mcp"}
    if reuse:
        with store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlMCPAccessEndpoint(
                    id="existing",
                    workspace="default",
                    client_config=replacement,
                )
            )
    response = import_stored_package(
        metadata=METADATA
        | {
            "mcp_servers": {
                "search": {"endpoint_id": "existing"} if reuse else {"client_config": replacement},
                "extra": {"client_config": replacement},
            }
        },
        files=FILES | {"mcp.json": json.dumps({"mcpServers": {"search": original}}).encode()},
    )
    assert response.status_code == 200, response.text
    plugin = response.json()["plugin_version"]
    members = plugin["mcp_servers"]
    assert set(members) == {"search", "extra"}
    if reuse:
        assert members["search"] == {"endpoint_id": "existing"}
    decoded = AgentPluginVersion.from_dict(plugin)
    with store.ManagedSessionMaker() as session:
        for name, member in members.items():
            assert set(member) == {"endpoint_id"}
            assert decoded.mcp_servers[name].id == member["endpoint_id"]
            endpoint = session.get(SqlMCPAccessEndpoint, member["endpoint_id"])
            assert endpoint.client_config == replacement


@pytest.mark.parametrize(("code", "cleanup"), [(RESOURCE_CONFLICT, True), (None, False)])
def test_registry_failure_cleans_only_definitely_rejected_uploads(
    client, store, artifact_root, code, cleanup
):
    error = MlflowException("Commit failed", error_code=code)
    with mock.patch.object(store, "import_uploaded_agent_plugin", side_effect=error) as register:
        response = _upload(client)
        register.assert_called_once()
    assert response.status_code >= 400
    assert bool(stored_files(artifact_root)) is not cleanup
    _assert_empty(store)


@pytest.mark.parametrize(("error_type", "status"), [(DataError, 400), (OperationalError, 503)])
@pytest.mark.parametrize("failure_at", ["persist", "commit"])
def test_database_failure_does_not_expose_parameters(
    import_stored_package, store, artifact_root, error_type, status, failure_at, caplog, monkeypatch
):
    monkeypatch.setattr(logging.getLogger("mlflow"), "propagate", True)
    caplog.set_level(logging.DEBUG, logger="mlflow.server.mlflow_response")
    credential = "fake-secret-for-import-regression"
    error = error_type(
        "INSERT INTO mcp_access_endpoints (client_config) VALUES (:client_config)",
        {"client_config": {"headers": {"Authorization": credential}}},
        RuntimeError("Database rejected the write"),
    )
    target, method = (
        (store, "_persist_agent_plugin_version") if failure_at == "persist" else (Session, "commit")
    )
    with mock.patch.object(target, method, side_effect=error) as write:
        response = import_stored_package()
        write.assert_called_once()
    assert response.status_code == status
    assert response.json()["message"] == "Database operation failed during plugin import."
    assert credential not in response.text
    assert "INSERT INTO" not in response.text
    assert credential not in caplog.text
    assert "INSERT INTO" not in caplog.text
    if status == 503:
        assert any(record.name == "mlflow.server.mlflow_response" for record in caplog.records)
    assert stored_files(artifact_root)
    _assert_empty(store)


def test_partial_upload_is_removed(client, store, artifact_root):
    def partial(tree, path):
        store_skill_tree(tree, path)
        raise MlflowException("Upload interrupted")

    with mock.patch.object(agent_plugin_import, "store_skill_tree", side_effect=partial) as upload:
        response = _upload(client)
        upload.assert_called_once()
    assert response.status_code == 500
    assert stored_files(artifact_root) == []
    _assert_empty(store)


@pytest.mark.parametrize("subpath", [None, "nested/plugin"])
def test_existing_artifact_import_does_not_upload_or_claim_cleanup(
    client, store, artifact_root, subpath
):
    root = artifact_root / "external/package"
    for path, data in FILES.items():
        target = root / (subpath or "") / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    metadata = {**METADATA, "source": "mlflow-artifacts:/external/package", "subpath": subpath}
    with mock.patch.object(agent_plugin_import, "store_skill_tree") as upload:
        response = client.post(f"{PREFIX}/import", json=metadata)
        assert response.status_code == 200, response.text
        response = client.post(f"{PREFIX}/import", json=metadata)
        assert response.status_code == 400, response.text
        upload.assert_not_called()
    assert len(stored_files(root)) == len(FILES)
    version = store.get_skill_version("reviewer", 1)
    assert version.source.subpath == "/".join(filter(None, [subpath, MEMBER["subpath"]]))


@pytest.mark.parametrize("limit", ["bytes", "entries"])
@pytest.mark.parametrize("workspace", [None, "team-a"])
@pytest.mark.parametrize("path", ["external/package", f"agent-plugins/plugin/{'a' * 32}"])
def test_existing_package_limits_apply_only_to_selected_subpath(
    client, store, artifact_root, db_uri, monkeypatch, limit, workspace, path
):
    if workspace:
        monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
        store = WorkspaceAwareSqlAlchemyStore(db_uri, artifact_root.as_uri())
        monkeypatch.setattr(handlers, "_get_tracking_store", lambda: store)
    scoped = f"workspaces/{workspace}/{path}" if workspace else path
    base = artifact_root / scoped
    subpath = "nested/plugin"
    package = base / subpath
    for relative, content in FILES.items():
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (base / "unrelated.bin").write_bytes(b"x" * 4096)
    if limit == "bytes":
        monkeypatch.setattr(agent_plugin_import, "get_max_decompressed_size", lambda: 1024)
    else:
        monkeypatch.setattr(
            agent_plugin_import, "MAX_ARCHIVE_ENTRIES", len(list(package.rglob("*")))
        )
    source = f"mlflow-artifacts:/{path}"
    with (
        WorkspaceContext(workspace or "default"),
        mock.patch.object(
            LocalArtifactRepository,
            "download_artifacts",
            autospec=True,
            side_effect=LocalArtifactRepository.download_artifacts,
        ) as download,
    ):
        response = client.post(
            f"{PREFIX}/import", json=METADATA | {"source": source, "subpath": subpath}
        )
        assert response.status_code == 200
        download.assert_called_once()
        assert download.call_args.args[1] == f"{scoped}/{subpath}"
        plugin = store.get_agent_plugin_version("plugin", "1.0.0")
        skill = store.get_skill_version(MEMBER["name"], 1)
    assert plugin.source.artifact_path == skill.source.artifact_path == source
    assert plugin.source.subpath == subpath
    assert skill.source.subpath == f"{subpath}/{MEMBER['subpath']}"
    assert (base / "unrelated.bin").read_bytes() == b"x" * 4096


@pytest.mark.parametrize("subpath", ["../outside", "/outside", "nested/../../outside"])
def test_existing_package_subpath_cannot_escape_base(client, store, artifact_root, subpath):
    with mock.patch.object(agent_plugin_import, "_download_existing_package") as download:
        response = client.post(
            f"{PREFIX}/import",
            json=METADATA | {"source": "mlflow-artifacts:/external/package", "subpath": subpath},
        )
        download.assert_not_called()
    assert response.status_code == 400
    _assert_empty(store)


def test_existing_package_subpath_cannot_traverse_link(client, store, artifact_root):
    base = artifact_root / "external/package"
    target = base / "actual"
    target.mkdir(parents=True)
    for relative, content in FILES.items():
        file = target / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
    (base / "link").symlink_to(target, target_is_directory=True)
    with mock.patch.object(LocalArtifactRepository, "download_artifacts") as download:
        response = client.post(
            f"{PREFIX}/import",
            json=METADATA | {"source": "mlflow-artifacts:/external/package", "subpath": "link"},
        )
        download.assert_not_called()
    assert response.status_code == 400
    assert "symbolic link" in response.json()["message"]
    _assert_empty(store)


@pytest.mark.parametrize("organization", ["", "acme"])
@pytest.mark.parametrize("subpath", [None, "nested/plugin"])
def test_owned_package_references_preserve_upload_root(
    client, store, artifact_root, organization, subpath
):
    prefix = f"@{organization}/" if organization else ""
    path = f"agent-plugins/{prefix}original/{'a' * 32}"
    source = f"mlflow-artifacts:/{path}"
    for relative, content in FILES.items():
        target = artifact_root / path / (subpath or "") / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    response = client.post(
        f"{PREFIX}/import", json=METADATA | {"source": source, "subpath": subpath}
    )
    assert response.status_code == 200
    assert response.json()["plugin_version"]["source"] == source
    assert response.json()["plugin_version"]["subpath"] == subpath
    skill = store.get_skill_version("reviewer", 1)
    assert skill.source.artifact_path == source
    assert skill.source.subpath == "/".join(filter(None, [subpath, MEMBER["subpath"]]))

    delete_agent_plugin("plugin", cascade=True)
    assert stored_files(artifact_root / path / (subpath or "")) == sorted(FILES)


@pytest.mark.parametrize(
    ("path", "subpath"),
    [
        ("agent-plugins", f"plugin/{'a' * 32}"),
        ("agent-plugins/plugin", "a" * 32),
        ("agent-plugins/@acme", f"plugin/{'a' * 32}"),
        ("agent-plugins/@acme/plugin", "a" * 32),
        (f"agent-plugins/plugin/{'a' * 32}/skills", None),
        (f"agent-plugins/@acme/plugin/{'a' * 32}/skills", None),
        ("agent-plugins/plugin/not-a-token", None),
        (f"Agent-Plugins/plugin/{'a' * 32}", None),
    ],
)
def test_owned_package_references_reject_ambiguous_roots(
    client, store, artifact_root, path, subpath
):
    root = artifact_root / path / (subpath or "")
    for relative, content in FILES.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    before = stored_files(artifact_root)
    with mock.patch.object(agent_plugin_import, "_download_existing_package") as download:
        response = client.post(
            f"{PREFIX}/import",
            json=METADATA | {"source": f"mlflow-artifacts:/{path}", "subpath": subpath},
        )
        download.assert_not_called()
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_PARAMETER_VALUE"
    assert "referenced mlflow source" in response.json()["message"].lower()
    assert stored_files(artifact_root) == before
    _assert_empty(store)


@pytest.mark.parametrize("content", [None, b"\xff", b"---\n[\n---\n"])
def test_invalid_member_manifest_does_not_expose_server_paths(
    import_stored_package, store, content
):
    files = {path: data for path, data in FILES.items() if path != "skills/reviewer/SKILL.md"}
    if content is not None:
        files["skills/reviewer/SKILL.md"] = content
    response = import_stored_package(files=files)
    assert response.status_code == 400
    assert response.json()["message"] == (
        "Member Skill at subpath 'skills/reviewer' must contain a readable, valid SKILL.md."
    )
    _assert_empty(store)


@pytest.mark.parametrize(
    "source",
    [
        "mlflow-artifacts:/workspaces/other/package",
        "mlflow-artifacts:/external/%70ackage",
        "mlflow-artifacts:/skills/reviewer/token",
        "runs:/0123456789abcdef0123456789abcdef/package",
        "models:/model/1",
    ],
)
def test_invalid_existing_artifact_source(client, store, artifact_root, source):
    with mock.patch.object(agent_plugin_import, "_download_existing_package") as download:
        response = client.post(f"{PREFIX}/import", json={**METADATA, "source": source})
        download.assert_not_called()
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_PARAMETER_VALUE"
    _assert_empty(store)


@pytest.mark.parametrize("path", ["catalog", f"agent-plugins/plugin/{'a' * 32}"])
@pytest.mark.parametrize(
    "subpath", ["plugins/100%20coverage", "plugins/100%25coverage", "plugins/100%coverage"]
)
def test_existing_package_rejects_percent_subpath_before_repository_access(
    client, store, artifact_root, path, subpath
):
    package = artifact_root / path / subpath
    for relative, content in FILES.items():
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    with (
        mock.patch.object(
            agent_plugin_import,
            "_repo_and_scoped_path",
            wraps=agent_plugin_import._repo_and_scoped_path,
        ) as repository,
        mock.patch.object(
            store, "import_agent_plugin", wraps=store.import_agent_plugin
        ) as register,
    ):
        response = client.post(
            f"{PREFIX}/import",
            json=METADATA | {"source": f"mlflow-artifacts:/{path}", "subpath": subpath},
        )
        assert response.status_code == 400
        repository.assert_not_called()
        register.assert_not_called()
    assert response.json()["error_code"] == "INVALID_PARAMETER_VALUE"
    assert stored_files(package) == sorted(FILES)
    _assert_empty(store)


def test_missing_existing_artifact_package(client, store, artifact_root):
    with mock.patch.object(
        agent_plugin_import,
        "_download_existing_package",
        wraps=agent_plugin_import._download_existing_package,
    ) as download:
        response = client.post(
            f"{PREFIX}/import", json={**METADATA, "source": "mlflow-artifacts:/missing"}
        )
        download.assert_called_once()
    assert response.status_code == 404
    assert response.json()["error_code"] == "RESOURCE_DOES_NOT_EXIST"
    _assert_empty(store)


@pytest.mark.parametrize("namespace", ["skills", "SKILLS", "Skills"])
def test_standalone_upload_namespace_is_rejected_case_insensitively(
    client, store, artifact_root, namespace
):
    path = f"{namespace}/container/{'a' * 32}"
    root = artifact_root / path
    for relative, content in FILES.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    response = client.post(
        f"{PREFIX}/import",
        json=METADATA
        | {
            "source": f"mlflow-artifacts:/{path}",
        },
    )
    assert response.status_code == 400
    assert response.json()["message"] == (
        "A standalone Skill upload cannot be imported as a plugin package."
    )
    assert stored_files(root) == sorted(FILES)
    _assert_empty(store)


@pytest.mark.parametrize("upload", [False, True])
def test_mlflow_import_requires_artifact_serving(client, store, no_artifact_serving, upload):
    response = (
        _upload(client)
        if upload
        else client.post(
            f"{PREFIX}/import", json={**METADATA, "source": "mlflow-artifacts:/external/package"}
        )
    )
    assert response.status_code == 501, response.text
    _assert_empty(store)


def test_import_honors_static_prefix(monkeypatch, store):
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, "/mlflow")
    app = FastAPI()
    add_registry_exception_handlers(app)
    for prefix in get_agent_plugin_api_route_prefixes():
        assert prefix.startswith("/mlflow/")
        assert is_agent_plugin_api_path(f"{prefix}/import")
        app.include_router(agent_plugin_router, prefix=prefix)
    with TestClient(app) as client:
        response = client.post(
            f"/mlflow{PREFIX}/import",
            json={
                **METADATA,
                "source": "https://example.com/plugin.git",
            },
        )
    assert response.status_code == 200, response.text


def test_artifacts_only_server_rejects_import(client, monkeypatch):
    monkeypatch.setenv(ARTIFACTS_ONLY_ENV_VAR, "true")
    response = client.post(f"{PREFIX}/import", json=METADATA)
    assert response.status_code == 503, response.text


def test_import_openapi_documents_both_formats(client):
    spec = client.get("/openapi.json").json()
    content = spec["paths"][f"{PREFIX}/import"]["post"]["requestBody"]["content"]
    assert set(content) == {"application/json", "multipart/form-data"}
    assert (
        content["application/json"]["schema"]["properties"]["member_skills"]["items"]["type"]
        == "object"
    )
    endpoint_fields = content["application/json"]["schema"]["properties"]["mcp_servers"][
        "additionalProperties"
    ]["properties"]
    assert "endpoint_id" in endpoint_fields
    assert "id" not in endpoint_fields
    reference = spec["components"]["schemas"]["MCPAccessEndpointReference"]
    assert set(reference["properties"]) == {"endpoint_id"}
    assert reference["required"] == ["endpoint_id"]


@pytest.mark.parametrize("multipart", [False, True])
def test_metadata_size_is_bounded(client, store, artifact_root, multipart, monkeypatch):
    monkeypatch.setattr("mlflow.server.skill_registry_api._MAX_REGISTRATION_METADATA_SIZE", 10)
    response = _upload(client) if multipart else client.post(f"{PREFIX}/import", json=METADATA)
    assert response.status_code == 413, response.text
    assert response.json()["error_code"] == "BAD_REQUEST"
    _assert_empty(store)


def test_uncertain_result_after_commit_preserves_retrievable_package(client, store, artifact_root):
    register = store.import_uploaded_agent_plugin

    def uncertain(**kwargs):
        register(**kwargs)
        raise MlflowException("Connection lost after commit")

    with mock.patch.object(store, "import_uploaded_agent_plugin", side_effect=uncertain) as attempt:
        response = _upload(client)
        attempt.assert_called_once()
    assert response.status_code == 500
    version = store.get_agent_plugin_version("plugin", "1.0.0")
    tree = artifact_root / version.source.artifact_path.removeprefix("mlflow-artifacts:/")
    assert stored_files(tree) == sorted(FILES)
    assert (
        store.get_skill_version("reviewer", 1).source.artifact_path == version.source.artifact_path
    )


def test_workspace_import_keeps_records_and_artifacts_in_request_workspace(
    client, artifact_root, db_uri, monkeypatch
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    store = WorkspaceAwareSqlAlchemyStore(db_uri, artifact_root.as_uri())
    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: store)
    with WorkspaceContext("team-a"):
        response = _upload(client)
    assert response.status_code == 200, response.text
    data = response.json()
    plugin = data["plugin_version"]
    assert plugin["workspace"] == data["member_skill_versions"][0]["workspace"] == "team-a"
    path = plugin["source"].removeprefix("mlflow-artifacts:/")
    assert stored_files(artifact_root / "workspaces/team-a" / path) == sorted(FILES)
    assert not (artifact_root / path).exists()
    with WorkspaceContext("team-b"):
        response = client.post(f"{PREFIX}/import", json={**METADATA, "source": plugin["source"]})
        assert response.status_code == 404, response.text
        with pytest.raises(MlflowException, match="not found"):
            store.get_agent_plugin_version("plugin", "1.0.0")


@pytest.mark.parametrize("part", ["metadata", "content"])
def test_duplicate_multipart_parts_are_rejected(client, store, artifact_root, part):
    fields = [
        ("metadata", (None, json.dumps(METADATA))),
        ("content", ("package.tar.gz", skill_archive(FILES))),
        (part, (None, "duplicate")),
    ]
    response = client.post(f"{PREFIX}/import", files=fields)
    assert response.status_code == 400, response.text
    _assert_empty(store)


@pytest.mark.parametrize("kind", ["compressed", "decompressed"])
def test_archive_size_limits(client, store, artifact_root, monkeypatch, kind):
    if kind == "compressed":
        monkeypatch.setattr(agent_plugin_import, "get_max_upload_size", lambda: 10)
    else:
        monkeypatch.setattr(agent_plugin_import, "get_max_decompressed_size", lambda: 10)
    response = _upload(client)
    assert response.status_code == 400, response.text
    assert stored_files(artifact_root) == []
    _assert_empty(store)


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("subpath", [None, "nested/plugin"])
def test_existing_package_symlink_is_rejected_before_reading(
    client, store, artifact_root, tmp_path, directory, subpath
):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("secret")
    package = artifact_root / "external" / (subpath or "")
    for path, content in FILES.items():
        target = package / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    link = package / "link"
    link.symlink_to(outside if directory else outside / "secret", target_is_directory=directory)
    metadata = {**METADATA, "source": "mlflow-artifacts:/external", "subpath": subpath}
    with mock.patch.object(LocalArtifactRepository, "download_artifacts") as download:
        response = client.post(f"{PREFIX}/import", json=metadata)
        download.assert_not_called()
    assert response.status_code == 400
    assert response.json()["message"] == "Skill content must not contain symbolic links: 'link'."
    _assert_empty(store)
    link.unlink()
    assert client.post(f"{PREFIX}/import", json=metadata).status_code == 200


@pytest.mark.parametrize("selector", [{"server_version": "1.0.0"}, {"server_alias": "latest"}])
@pytest.mark.parametrize("legacy", [False, True])
def test_import_accepts_mcp_server_selectors_and_remote_forms(client, store, selector, legacy):
    name = "io.github.example/server"
    store.create_mcp_server_version(server_json={"name": name, "version": "1.0.0"})
    config = {"type": "streamable-http", "url": "https://example.com/mcp"}
    endpoint = {"url": config["url"]} if legacy else {"client_config": config}
    response = client.post(
        f"{PREFIX}/import",
        json={
            **METADATA,
            "source": "https://example.com/plugin.git",
            "mcp_servers": {"tool": endpoint | {"server_name": name} | selector},
        },
    )
    assert response.status_code == 200, response.text
    reference = response.json()["plugin_version"]["mcp_servers"]["tool"]
    stored = store.get_mcp_access_endpoint(name, reference["endpoint_id"])
    assert stored.server_name == name
    assert stored.server_version == selector.get("server_version")
    assert stored.server_alias == selector.get("server_alias")
