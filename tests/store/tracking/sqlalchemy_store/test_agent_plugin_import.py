from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from traceback import format_exception
from unittest import mock

import pytest
from sqlalchemy.exc import DataError, IntegrityError, OperationalError

from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.exceptions import MlflowException
from mlflow.store.tracking import agent_plugin_import
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPlugin,
    SqlAgentPluginVersion,
    SqlAgentPluginVersionMCPMember,
    SqlAgentPluginVersionMember,
    SqlMCPAccessEndpoint,
    SqlSkill,
    SqlSkillVersion,
)
from mlflow.utils.workspace_context import WorkspaceContext

MANIFEST = {
    "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
    "name": "plugin",
    "version": "1",
    "description": "Plugin description",
}
MEMBER = {
    "name": "review",
    "subpath": "skills/review",
    "description": "Reviews code",
    "digest": "a" * 64,
}
CONFIG = {"type": "streamable-http", "url": "https://example.com/mcp"}


def _import(store, **kwargs):
    return store.import_agent_plugin(**{
        "name": "plugin",
        "plugin_json": MANIFEST,
        "source": "https://example.com/plugin.git",
        "member_skills": [MEMBER],
        **kwargs,
    })


def _counts(store):
    with store.ManagedSessionMaker() as session:
        return {
            model: session.query(model).count()
            for model in (
                SqlAgentPlugin,
                SqlAgentPluginVersion,
                SqlSkill,
                SqlSkillVersion,
                SqlMCPAccessEndpoint,
                SqlAgentPluginVersionMember,
                SqlAgentPluginVersionMCPMember,
            )
        }


@pytest.mark.parametrize(
    ("error_type", "code"),
    [(DataError, "BAD_REQUEST"), (OperationalError, "TEMPORARILY_UNAVAILABLE")],
)
def test_database_errors_are_redacted_after_rollback(store, error_type, code):
    error = error_type("INSERT ...", {"secret": "fake-credential"}, RuntimeError("Failed"))
    with mock.patch.object(store, "_persist_agent_plugin_version", side_effect=error) as persist:
        with pytest.raises(
            MlflowException, match=r"^Database operation failed during plugin import\.$"
        ) as exc:
            _import(store)
        persist.assert_called_once()
    assert exc.value.error_code == code
    assert "fake-credential" not in "".join(format_exception(exc.value))
    assert not any(_counts(store).values())


def test_database_error_redaction_preserves_deadlock_retry(store):
    error = OperationalError(
        "INSERT ...", {"secret": "fake-credential"}, RuntimeError("deadlock detected")
    )
    with (
        mock.patch.object(
            store,
            "_persist_agent_plugin_version",
            wraps=store._persist_agent_plugin_version,
            side_effect=[error, mock.DEFAULT],
        ) as persist,
        mock.patch("mlflow.store.tracking.sqlalchemy_store.time.sleep") as sleep,
    ):
        plugin, skills = _import(store)
        assert persist.call_count == 2
        sleep.assert_called_once()
    assert plugin.version == "1.0.0"
    assert skills[0].version == 1
    assert store.get_skill_version("review", 1).version == 1


def test_exhausted_parent_creation_retries_redact_database_error(store):
    error = IntegrityError("INSERT ...", {"secret": "fake-credential"}, RuntimeError("Failed"))
    with mock.patch.object(store, "_persist_agent_plugin_version", side_effect=error) as persist:
        with pytest.raises(MlflowException, match="A dependency changed") as exc:
            _import(store)
        assert persist.call_count == store.CREATE_SKILL_VERSION_RETRIES
    assert exc.value.error_code == "RESOURCE_CONFLICT"
    assert "fake-credential" not in "".join(format_exception(exc.value))
    assert not any(_counts(store).values())


@pytest.mark.parametrize(("status", "reason"), [("active", None), ("draft", "Needs review")])
@pytest.mark.parametrize("organization", ["", "team"])
def test_import_creates_complete_snapshot(store, status, reason, organization):
    plugin, skills = _import(
        store,
        organization=organization,
        status=status,
        status_reason=reason,
        created_by="alice",
        subpath="plugins/demo",
        mcp_servers={"review": MCPAccessEndpoint(client_config=CONFIG)},
    )
    assert plugin.version == "1.0.0"
    assert plugin.status == status
    assert plugin.status_reason == reason
    assert len(skills) == 1
    assert skills[0].status == status
    assert skills[0].status_reason == reason
    assert skills[0].digest == MEMBER["digest"]
    assert skills[0].source.subpath == "plugins/demo/skills/review"
    assert skills[0].created_by == "alice"
    parent = store.get_skill("review", organization=organization)
    assert parent.description == "Reviews code"
    assert (
        store.get_skill_version("review", 1, organization=organization).digest == MEMBER["digest"]
    )
    assert plugin.mcp_servers["review"].id
    assert plugin.mcp_servers["review"].client_config is None
    assert all(n == 1 for n in _counts(store).values())


def test_imported_skill_keeps_draft_reason_when_status_omitted(store):
    _import(store, status="draft", status_reason="Needs review")

    assert store.update_skill_version("review", 1).status_reason == "Needs review"
    assert store.get_skill_version("review", 1).status_reason == "Needs review"


@pytest.mark.parametrize(
    ("method", "status"), [("update", "active"), ("update", "deleted"), ("delete", "deleted")]
)
def test_imported_skill_clears_draft_reason_on_status_change(store, method, status):
    _import(store, status="draft", status_reason="Needs review")

    if method == "delete":
        store.delete_skill_version("review", 1)
    else:
        updated = store.update_skill_version("review", 1, status=status)
        assert updated.status == status
        assert updated.status_reason is None

    with store.ManagedSessionMaker() as session:
        row = store._get_query(session, SqlSkillVersion).one()
        assert row.status == status
        assert row.status_reason is None


@pytest.mark.parametrize("members", [None, []])
@pytest.mark.parametrize("mcp", [False, True])
def test_import_accepts_empty_and_mcp_only_packages(store, members, mcp):
    endpoints = (
        {"server": MCPAccessEndpoint(client_config={"type": "stdio", "command": "./server"})}
        if mcp
        else {}
    )
    plugin, skills = _import(store, member_skills=members, mcp_servers=endpoints)
    assert skills == []
    assert plugin.skills == []
    assert len(plugin.mcp_servers) == int(mcp)


def test_import_reuses_endpoint_only_by_id(store):
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(SqlMCPAccessEndpoint(id="existing", workspace="default", client_config=CONFIG))
    plugin, _ = _import(
        store,
        mcp_servers={
            "existing": MCPAccessEndpoint(id="existing"),
            "new": MCPAccessEndpoint(client_config=CONFIG),
            "another": MCPAccessEndpoint(client_config=CONFIG),
        },
    )
    assert plugin.mcp_servers["existing"].id == "existing"
    assert len({e.id for e in plugin.mcp_servers.values()}) == 3
    with store.ManagedSessionMaker() as session:
        assert (
            session.query(SqlMCPAccessEndpoint).filter_by(id="existing").one().client_config
            == CONFIG
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"member_skills": [MEMBER, MEMBER]}, "Duplicate member Skill name"),
        ({"member_skills": [{**MEMBER, "name": 123}]}, "name must be a string"),
        ({"member_skills": [{**MEMBER, "subpath": "../escape"}]}, "Subpath .* is invalid"),
        ({"member_skills": [{**MEMBER, "digest": "invalid"}]}, "digest must be"),
        ({"member_skills": [{**MEMBER, "digest": "A" * 64}]}, "digest must be"),
        ({"member_skills": [{**MEMBER, "digest": 1}]}, "digest must be"),
        (
            {"member_skills": [{**MEMBER, "subpath": "/".join(["a" * 200] * 11)}]},
            "at most 2048 characters",
        ),
        (
            {"member_skills": [{**MEMBER, "keywords": ["ignored"]}]},
            "Invalid member Skill definition",
        ),
        ({"source": None}, "requires a package source"),
        ({"status": "deprecated"}, "must have status 'active' or 'draft'"),
        ({"status": "active", "status_reason": "reason"}, "Active versions cannot"),
        ({"mcp_servers": {"missing": MCPAccessEndpoint(id="missing")}}, "was not found"),
    ],
)
def test_invalid_import_has_no_registry_effects(store, kwargs, message):
    with pytest.raises(MlflowException, match=message):
        _import(store, **kwargs)
    assert not any(_counts(store).values())


def test_import_rejects_unowned_skill_name_and_rolls_back(store):
    store.create_skill("review")
    before = _counts(store)
    with pytest.raises(MlflowException, match="outside this plugin's history"):
        _import(store, member_skills=[{**MEMBER, "name": "new"}, MEMBER])
    assert _counts(store) == before


def test_import_duplicate_version_has_no_side_effects(store):
    _import(store)
    before = _counts(store)
    with pytest.raises(MlflowException, match="already exists"):
        _import(store, mcp_servers={"server": MCPAccessEndpoint(client_config=CONFIG)})
    assert _counts(store) == before


def test_import_history_allocates_fresh_versions_without_digest_reuse(store):
    first, _ = _import(store)
    second, skills = _import(store, plugin_json={**MANIFEST, "version": "2"})
    assert first.skills == ["skills:/review/1"]
    assert second.skills == ["skills:/review/2"]
    assert skills[0].version == 2
    with pytest.raises(MlflowException, match="packaged"):
        store.create_skill_version(
            "review", source_type="git", source="https://example.com/other.git"
        )


@pytest.mark.parametrize("description", [{}, {"description": None}, {"description": "New summary"}])
def test_existing_member_description_is_replaced_from_submitted_metadata(store, description):
    _import(store)
    member = {key: value for key, value in MEMBER.items() if key != "description"} | description
    _import(store, plugin_json=MANIFEST | {"version": "2"}, member_skills=[member])
    expected = description.get("description")
    assert store.get_skill("review").description == expected
    with store.ManagedSessionMaker() as session:
        parent = store._get_query(session, SqlSkill).filter_by(name="review").one()
        assert parent.search_text == ("review New summary" if expected else "review")
    assert store.get_agent_plugin_version("plugin", "1.0.0").skills == ["skills:/review/1"]


def test_imported_version_is_found_by_parent_and_manifest_text(store):
    store.create_agent_plugin("plugin", description="Team code tools")
    _import(store, plugin_json=MANIFEST | {"keywords": ["linting"]})

    for text in ["Team code tools", "Plugin description", "linting"]:
        found = store.search_agent_plugins(filter_string=f"search_text LIKE '%{text}%'")
        assert [p.name for p in found] == ["plugin"]


def test_import_helper_rejects_preexisting_skill_references(store):
    with pytest.raises(TypeError, match="unexpected keyword argument 'skills'"):
        agent_plugin_import.import_agent_plugin(store, name="plugin", skills=[])
    assert not any(_counts(store).values())


def test_import_rolls_back_after_endpoint_and_membership_insertion(store):
    persist = store._persist_agent_plugin_version

    def fail_after_insert(session, *args, **kwargs):
        persist(session, *args, **kwargs)
        session.flush()
        raise MlflowException.invalid_parameter_value("Injected failure")

    with mock.patch.object(
        store, "_persist_agent_plugin_version", side_effect=fail_after_insert
    ) as patched:
        with pytest.raises(MlflowException, match="Injected failure"):
            _import(store, mcp_servers={"server": MCPAccessEndpoint(client_config=CONFIG)})
        patched.assert_called_once()
    assert not any(_counts(store).values())


def test_import_workspace_isolation(store):
    if not store.supports_workspaces:
        pytest.skip("Requires workspace-aware store")
    with WorkspaceContext("default"):
        _import(store)
    with WorkspaceContext("other"):
        plugin, skills = _import(store)
        assert plugin.workspace == "other"
        assert skills[0].workspace == "other"


@pytest.mark.parametrize(
    ("source", "source_type"),
    [
        ("https://example.com/plugin.git", "git"),
        ("https://example.com/plugin.zip", "zip"),
        ("example.com/plugin:v1", "oci"),
        ("mlflow-artifacts:/agent-plugins/plugin/" + "a" * 32, None),
    ],
)
def test_import_preserves_package_pointers(store, source, source_type):
    plugin, skills = _import(store, source=source, source_type=source_type)
    assert plugin.source_type == (source_type or "mlflow")
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersion).one().source == source
        row = session.query(SqlSkillVersion).one()
        assert row.source == source
        assert row.subpath == MEMBER["subpath"]


@pytest.mark.parametrize("operation", ["single", "bulk", "plugin", "same-plugin"])
def test_concurrent_import_has_one_name_owner(store, operation):
    start = Barrier(2)

    def run(importing):
        with WorkspaceContext("default"):
            start.wait(timeout=10)
            try:
                if importing or operation in {"plugin", "same-plugin"}:
                    name = "other-plugin" if not importing and operation == "plugin" else "plugin"
                    return _import(store, name=name, plugin_json=MANIFEST | {"name": name})
                definition = {
                    "name": MEMBER["name"],
                    "source_type": "git",
                    "source": "https://example.com/standalone.git",
                    "digest": "b" * 64,
                }
                return (
                    store.create_skill_version(**definition)
                    if operation == "single"
                    else store.bulk_register_skills([definition])
                )
            except MlflowException as error:
                return error

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="import-ownership") as executor:
        results = [executor.submit(run, importing) for importing in (True, False)]
        results = [result.result(timeout=30) for result in results]
    errors = [result for result in results if isinstance(result, MlflowException)]
    assert len(errors) == 1, results
    assert errors[0].error_code == "RESOURCE_ALREADY_EXISTS"
    counts = _counts(store)
    assert counts[SqlSkill] == counts[SqlSkillVersion] == 1
    assert counts[SqlAgentPluginVersion] == counts[SqlAgentPluginVersionMember]
    if operation == "plugin":
        assert "outside this plugin's history" in str(errors[0])
        assert counts[SqlAgentPlugin] == counts[SqlAgentPluginVersion] == 1
    if counts[SqlAgentPluginVersion]:
        assert store.get_skill_version("review", 1).source.subpath == MEMBER["subpath"]
    else:
        assert (
            store.get_skill_version("review", 1).source.url == "https://example.com/standalone.git"
        )


def test_retry_revalidates_ownership_after_parent_creation_race(store):
    original = agent_plugin_import._import_once
    attempts = 0

    def conflict(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            store.create_skill("review")
            raise MlflowException("Concurrent insert") from IntegrityError(
                "insert", {}, Exception()
            )
        return original(*args, **kwargs)

    with mock.patch.object(agent_plugin_import, "_import_once", side_effect=conflict) as attempt:
        with pytest.raises(MlflowException, match="outside this plugin's history"):
            _import(store)
        assert attempt.call_count == 2
    assert _counts(store)[SqlSkill] == 1
    assert _counts(store)[SqlAgentPluginVersion] == 0


def test_failure_after_skills_rolls_back_and_preserves_existing_endpoint(store):
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(SqlMCPAccessEndpoint(id="existing", workspace="default", client_config=CONFIG))
    with store.ManagedSessionMaker() as session:
        endpoint = (
            session.query(SqlMCPAccessEndpoint).filter_by(id="existing").one().to_mlflow_entity()
        )
    before = _counts(store)
    with mock.patch.object(
        store,
        "_persist_agent_plugin_version",
        side_effect=MlflowException.invalid_parameter_value("Before plugin insertion"),
    ) as persist:
        with pytest.raises(MlflowException, match="Before plugin insertion"):
            _import(store, mcp_servers={"server": MCPAccessEndpoint(id=endpoint.id)})
        persist.assert_called_once()
    assert _counts(store) == before
    with store.ManagedSessionMaker() as session:
        assert (
            session.query(SqlMCPAccessEndpoint).filter_by(id="existing").one().to_mlflow_entity()
            == endpoint
        )
