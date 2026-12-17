import os
import re
import sqlite3
from datetime import date

import pytest
import sqlalchemy
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from click.testing import CliRunner

import mlflow.db

# Import workspace models temporarily for tests to pass.
# This can be removed once we have a workspace store imported.
import mlflow.store.workspace.dbmodels as _workspace_models  # noqa: F401
from mlflow.exceptions import MlflowException
from mlflow.store.db import workspace_migration
from mlflow.store.db.base_sql_model import Base
from mlflow.store.db.utils import _get_alembic_config, _verify_schema
from mlflow.store.db.workspace_migration import migrate_to_default_workspace
from mlflow.store.tracking.dbmodels.initial_models import Base as InitialBase
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.utils.semver_utils import encode_prerelease_sort_key, parse_semver
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

from tests.integration.utils import invoke_cli_runner
from tests.store.dump_schema import dump_db_schema


def _assert_schema_files_equal(generated_schema_file, expected_schema_file):
    """
    Assert equivalence of two SQL schema dump files consisting of CREATE TABLE statements delimited
    by double-newlines, allowing for the reordering of individual lines within each CREATE TABLE
    statement to account for differences in schema-dumping across platforms & Python versions.
    """
    # Extract "CREATE TABLE" statement chunks from both files, assuming tables are listed in the
    # same order across files
    with open(generated_schema_file) as generated_schema_handle:
        generated_schema_table_chunks = generated_schema_handle.read().split("\n\n")
    with open(expected_schema_file) as expected_schema_handle:
        expected_schema_table_chunks = expected_schema_handle.read().split("\n\n")
    # Compare the two files table-by-table. We assume each CREATE TABLE statement is valid and
    # so sort the lines within the statements before comparing them.
    for generated_schema_table, expected_schema_table in zip(
        generated_schema_table_chunks, expected_schema_table_chunks
    ):
        generated_lines = [
            line.strip() for line in sorted(generated_schema_table.split("\n")) if line.strip()
        ]
        expected_lines = [
            line.strip() for line in sorted(expected_schema_table.split("\n")) if line.strip()
        ]
        assert generated_lines == expected_lines, (
            "Generated schema did not match expected schema. Generated schema had table "
            f"definition:\n{generated_schema_table}\nExpected schema had table definition:"
            f"\n{expected_schema_table}\nIf you intended to make schema changes, run "
            f"'python tests/store/dump_schema.py {expected_schema_file}' from your checkout"
            " of MLflow to update the schema snapshot."
        )


@pytest.fixture
def expected_schema_file():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(
        os.path.join(
            current_dir, os.pardir, os.pardir, os.pardir, "resources", "db", "latest_schema.sql"
        )
    )


@pytest.fixture
def db_url(tmp_path):
    db_file = tmp_path.joinpath("db_file")
    return f"sqlite:///{db_file}"


def test_sqlalchemystore_idempotently_generates_up_to_date_schema(
    tmp_path, db_url, expected_schema_file
):
    generated_schema_file = tmp_path.joinpath("generated-schema.sql")
    # Repeatedly initialize a SQLAlchemyStore against the same DB URL. Initialization should
    # succeed and the schema should be the same.
    for _ in range(3):
        SqlAlchemyStore(db_url, tmp_path.joinpath("ARTIFACTS").as_uri())
        dump_db_schema(db_url, dst_file=generated_schema_file)
        _assert_schema_files_equal(generated_schema_file, expected_schema_file)


def test_running_migrations_generates_expected_schema(tmp_path, expected_schema_file, db_url):
    engine = sqlalchemy.create_engine(db_url)
    InitialBase.metadata.create_all(engine)
    invoke_cli_runner(mlflow.db.commands, ["upgrade", db_url])
    generated_schema_file = tmp_path.joinpath("generated-schema.sql")
    dump_db_schema(db_url, generated_schema_file)
    _assert_schema_files_equal(generated_schema_file, expected_schema_file)


def test_db_upgrade_initializes_fresh_database(tmp_path, expected_schema_file, db_url):
    invoke_cli_runner(mlflow.db.commands, ["upgrade", db_url])
    generated_schema_file = tmp_path.joinpath("generated-schema.sql")
    dump_db_schema(db_url, generated_schema_file)
    _assert_schema_files_equal(generated_schema_file, expected_schema_file)


def test_db_upgrade_does_not_bootstrap_non_empty_database(db_url):
    # Guard against silently creating MLflow tables in a foreign DB. If any
    # non-alembic table already exists, we should attempt migrations only
    # (which surfaces the missing-table error) rather than bootstrap.
    engine = sqlalchemy.create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(sqlalchemy.text("CREATE TABLE foreign_table (id INTEGER PRIMARY KEY)"))
    res = CliRunner().invoke(mlflow.db.commands, ["upgrade", db_url])
    assert res.exit_code != 0
    inspector = sqlalchemy.inspect(engine)
    assert "foreign_table" in inspector.get_table_names()
    assert "experiments" not in inspector.get_table_names()


def test_sqlalchemy_store_detects_schema_mismatch(db_url):
    def _assert_invalid_schema(engine):
        with pytest.raises(MlflowException, match="Detected out-of-date database schema."):
            _verify_schema(engine)

    # Initialize an empty database & verify that we detect a schema mismatch
    engine = sqlalchemy.create_engine(db_url)
    _assert_invalid_schema(engine)
    # Create legacy tables, verify schema is still out of date
    InitialBase.metadata.create_all(engine)
    _assert_invalid_schema(engine)
    # Run each migration. Until the last one, schema should be out of date
    config = _get_alembic_config(db_url)
    script = ScriptDirectory.from_config(config)
    revisions = list(script.walk_revisions())
    revisions.reverse()
    for rev in revisions[:-1]:
        command.upgrade(config, rev.revision)
        _assert_invalid_schema(engine)
    # Run migrations, schema verification should now pass
    invoke_cli_runner(mlflow.db.commands, ["upgrade", db_url])
    _verify_schema(engine)


def test_store_generated_schema_matches_base(tmp_path, db_url):
    # Create a SQLAlchemyStore against tmpfile, directly verify that tmpfile contains a
    # database with a valid schema
    SqlAlchemyStore(db_url, tmp_path.joinpath("ARTIFACTS").as_uri())
    engine = sqlalchemy.create_engine(db_url)
    mc = MigrationContext.configure(engine.connect(), opts={"compare_type": False})
    diff = compare_metadata(mc, Base.metadata)
    # `diff` contains several `remove_index` operations because `Base.metadata` does not contain
    # index metadata but `mc` does. Note this doesn't mean the MLflow database is missing indexes
    # as tested in `test_create_index_on_run_uuid`.
    diff = [d for d in diff if (d[0] not in ["remove_index", "add_index", "add_fk"])]
    assert len(diff) == 0, (
        "if this test is failing after writing a DB migration, please make sure you've "
        "updated the ORM definitions in `mlflow/store/tracking/dbmodels/models.py`."
    )


def test_create_index_on_run_uuid(tmp_path, db_url):
    # Test for mlflow/store/db_migrations/versions/bd07f7e963c5_create_index_on_run_uuid.py
    SqlAlchemyStore(db_url, tmp_path.joinpath("ARTIFACTS").as_uri())
    with sqlite3.connect(db_url[len("sqlite:///") :]) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        all_index_names = [r[0] for r in cursor.fetchall()]
        run_uuid_index_names = {
            "index_params_run_uuid",
            "index_metrics_run_uuid",
            "index_latest_metrics_run_uuid",
            "index_tags_run_uuid",
        }
        assert run_uuid_index_names.issubset(all_index_names)


def test_create_index_on_metrics_run_uuid_key_step_via_migration(tmp_path, db_url):
    # Test that the index is created when upgrading from initial schema via migrations
    engine = sqlalchemy.create_engine(db_url)
    InitialBase.metadata.create_all(engine)
    invoke_cli_runner(mlflow.db.commands, ["upgrade", db_url])
    with sqlite3.connect(db_url[len("sqlite:///") :]) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        all_index_names = [r[0] for r in cursor.fetchall()]
        assert "index_metrics_run_uuid_key_step" in all_index_names

        cursor.execute("PRAGMA index_info('index_metrics_run_uuid_key_step')")
        columns = [row[2] for row in cursor.fetchall()]
        assert columns == ["run_uuid", "key", "step"]


def test_create_index_on_metrics_run_uuid_key_step(tmp_path, db_url):
    # Test for
    # mlflow/store/db_migrations/versions/a5b4c3d2e1f0_add_metrics_run_key_step_index.py
    SqlAlchemyStore(db_url, tmp_path.joinpath("ARTIFACTS").as_uri())
    with sqlite3.connect(db_url[len("sqlite:///") :]) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        all_index_names = [r[0] for r in cursor.fetchall()]
        assert "index_metrics_run_uuid_key_step" in all_index_names

        # Verify the index columns and order
        cursor.execute("PRAGMA index_info('index_metrics_run_uuid_key_step')")
        columns = [row[2] for row in cursor.fetchall()]
        assert columns == ["run_uuid", "key", "step"]


@pytest.mark.parametrize("upgrade_from_initial_schema", [False, True])
def test_trace_archival_candidate_index(tmp_path, db_url, upgrade_from_initial_schema):
    if upgrade_from_initial_schema:
        engine = sqlalchemy.create_engine(db_url)
        InitialBase.metadata.create_all(engine)
        invoke_cli_runner(mlflow.db.commands, ["upgrade", db_url])
    else:
        SqlAlchemyStore(db_url, tmp_path.joinpath("ARTIFACTS").as_uri())

    with sqlite3.connect(db_url[len("sqlite:///") :]) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA index_info('index_trace_info_timestamp_ms_request_id')")
        columns = [row[2] for row in cursor.fetchall()]
        assert columns == ["timestamp_ms", "request_id"]


def test_index_for_dataset_tables(tmp_path, db_url):
    # Test for
    # mlflow/store/db_migrations/versions/7f2a7d5fae7d_add_datasets_inputs_input_tags_tables.py
    SqlAlchemyStore(db_url, tmp_path.joinpath("ARTIFACTS").as_uri())
    with sqlite3.connect(db_url[len("sqlite:///") :]) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        all_index_names = [r[0] for r in cursor.fetchall()]
        new_index_names = {
            "index_datasets_experiment_id_dataset_source_type",
            "index_inputs_input_uuid",
            "index_inputs_destination_type_destination_id_source_type",
        }
        assert new_index_names.issubset(all_index_names)


def test_skill_registry_indexes(tmp_path, db_url):
    # SqlAlchemyStore() on the empty db_url runs all migrations to build the schema
    # from scratch; then assert the resulting indexes match `expected` (names + exact
    # column order -- column order is what makes an index useful). `expected` is
    # hardcoded on purpose: it's an independent statement catch a bad change. The
    # golden schema dumps carry no index DDL, so nothing else guards these.
    SqlAlchemyStore(db_url, tmp_path.joinpath("ARTIFACTS").as_uri())
    expected = {
        "ix_skill_versions_latest_lookup": [
            "workspace",
            "organization",
            "name",
            "status",
            "version",
        ],
        "ix_skill_versions_digest": ["workspace", "organization", "name", "digest"],
        "ix_agent_plugin_versions_latest_lookup": [
            "workspace",
            "organization",
            "name",
            "status",
            "version_major",
            "version_minor",
            "version_patch",
            "created_at",
        ],
        "ix_agent_plugin_version_members_skill_fkey": [
            "plugin_workspace",
            "member_organization",
            "member_name",
            "member_version",
        ],
        "ix_agent_plugin_version_members_member_name": [
            "plugin_workspace",
            "member_name",
            "plugin_organization",
            "plugin_name",
        ],
    }
    with sqlite3.connect(db_url[len("sqlite:///") :]) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        all_index_names = {r[0] for r in cursor.fetchall()}
        assert set(expected).issubset(all_index_names)
        for index_name, columns in expected.items():
            cursor.execute(f"PRAGMA index_info('{index_name}')")
            assert [row[2] for row in cursor.fetchall()] == columns


def test_secrets_and_endpoints_tables(tmp_path, db_url):
    SqlAlchemyStore(db_url, tmp_path.joinpath("ARTIFACTS").as_uri())
    with sqlite3.connect(db_url[len("sqlite:///") :]) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        all_table_names = [r[0] for r in cursor.fetchall()]
        expected_tables = {
            "secrets",
            "endpoints",
            "model_definitions",
            "endpoint_model_mappings",
            "endpoint_bindings",
            "workspaces",
            "guardrails",
            "guardrail_configs",
        }
        assert expected_tables.issubset(all_table_names)

        cursor.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        all_index_names = [r[0] for r in cursor.fetchall()]
        expected_named_indexes = {
            "index_model_definitions_secret_id",
            "index_model_definitions_provider",
            "index_endpoint_model_mappings_endpoint_id",
            "index_endpoint_model_mappings_model_definition_id",
            "unique_endpoint_model_linkage_mapping",
            # endpoint_bindings uses composite PK (endpoint_id, resource_type, resource_id)
            # which serves as an implicit index
            "idx_secrets_workspace",
            "idx_endpoints_workspace",
            "idx_model_definitions_workspace",
            "idx_guardrails_workspace",
            "idx_guardrails_scorer",
            "idx_guardrail_configs_endpoint_id",
            "idx_guardrail_configs_guardrail_id",
        }
        assert expected_named_indexes.issubset(all_index_names)

        def _index_info(table_name):
            cursor.execute(f"PRAGMA index_list('{table_name}')")
            indexes = []
            for _, name, unique, *_ in cursor.fetchall():
                cursor.execute(f"PRAGMA index_info('{name}')")
                indexes.append({
                    "name": name,
                    "unique": bool(unique),
                    "columns": [row[2] for row in cursor.fetchall()],
                })
            return indexes

        def _has_unique_index(table_name, columns):
            return any(
                index["unique"] and index["columns"] == columns for index in _index_info(table_name)
            )

        assert _has_unique_index("secrets", ["workspace", "secret_name"])
        assert _has_unique_index("endpoints", ["workspace", "name"])
        assert _has_unique_index("model_definitions", ["workspace", "name"])


def test_workspace_migration_tables_include_all_workspace_tables(tmp_path, db_url):
    SqlAlchemyStore(db_url, tmp_path.joinpath("ARTIFACTS").as_uri())
    with sqlite3.connect(db_url[len("sqlite:///") :]) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        workspace_tables = set()
        for (table_name,) in cursor.fetchall():
            cursor.execute(f"PRAGMA table_info('{table_name}')")
            column_names = {row[1] for row in cursor.fetchall()}
            if "workspace" in column_names:
                workspace_tables.add(table_name)
    assert workspace_tables == set(workspace_migration._WORKSPACE_TABLES)


def _insert_row(conn, table_name, workspace, overrides=None, seed=1):
    table = sqlalchemy.Table(table_name, sqlalchemy.MetaData(), autoload_with=conn)
    mcp_server_version = f"{seed}.0.0"
    base_values = {
        "experiments": {
            "name": f"experiment_{seed}",
            "workspace": workspace,
            "artifact_location": f"file:///tmp/experiment/{seed}",
        },
        "registered_models": {
            "workspace": workspace,
            "name": f"model_{seed}",
        },
        "model_versions": {
            "workspace": workspace,
            "name": f"model_{seed}",
            "version": seed,
        },
        "registered_model_tags": {
            "workspace": workspace,
            "name": f"model_{seed}",
            "key": f"tag_{seed}",
            "value": f"value_{seed}",
        },
        "model_version_tags": {
            "workspace": workspace,
            "name": f"model_{seed}",
            "version": seed,
            "key": f"mv_tag_{seed}",
            "value": f"value_{seed}",
        },
        "registered_model_aliases": {
            "workspace": workspace,
            "name": f"model_{seed}",
            "alias": f"alias_{seed}",
            "version": seed,
        },
        "evaluation_datasets": {
            "dataset_id": f"dataset_{seed}",
            "workspace": workspace,
            "name": f"dataset_name_{seed}",
        },
        "webhooks": {
            "workspace": workspace,
            "webhook_id": f"wh_{seed}",
            "name": f"webhook_{seed}",
            "url": f"http://localhost/{seed}",
            "status": "ACTIVE",
        },
        "secrets": {
            "secret_id": f"secret_{seed}",
            "secret_name": f"secret_name_{seed}",
            "encrypted_value": b"encrypted",
            "wrapped_dek": b"wrapped",
            "kek_version": 1,
            "masked_value": f"masked_{seed}",
            "created_at": seed,
            "last_updated_at": seed,
            "workspace": workspace,
        },
        "endpoints": {
            "endpoint_id": f"endpoint_{seed}",
            "name": f"endpoint_{seed}",
            "created_at": seed,
            "last_updated_at": seed,
            "workspace": workspace,
        },
        "model_definitions": {
            "model_definition_id": f"model_def_{seed}",
            "name": f"model_def_{seed}",
            "provider": f"provider_{seed}",
            "model_name": f"model_{seed}",
            "created_at": seed,
            "last_updated_at": seed,
            "workspace": workspace,
        },
        "budget_policies": {
            "budget_policy_id": f"bp_{seed}",
            "budget_unit": "USD",
            "budget_amount": 100.0,
            "duration_unit": "DAYS",
            "duration_value": 30,
            "target_scope": "GLOBAL",
            "budget_action": "ALERT",
            "created_at": seed,
            "last_updated_at": seed,
            "workspace": workspace,
        },
        "guardrails": {
            "guardrail_id": f"gr_{seed}",
            "name": f"guardrail_{seed}",
            "scorer_id": f"scorer_{seed}",
            "scorer_version": seed,
            "stage": "BEFORE",
            "action": "VALIDATION",
            "created_at": seed,
            "last_updated_at": seed,
            "workspace": workspace,
        },
        "guardrail_configs": {
            "endpoint_id": f"endpoint_{seed}",
            "guardrail_id": f"gr_{seed}",
            "execution_order": seed,
            "created_at": seed,
            "workspace": workspace,
        },
        "jobs": {
            "id": f"job_{seed}",
            "creation_time": seed,
            "job_name": f"job_{seed}",
            "params": "{}",
            "workspace": workspace,
            "status": 0,
            "retry_count": 0,
            "last_update_time": seed,
        },
        "mcp_servers": {
            "workspace": workspace,
            "name": f"mcp_server_{seed}",
            "created_at": seed,
            "last_updated_at": seed,
        },
        "mcp_server_versions": {
            "workspace": workspace,
            "name": f"mcp_server_{seed}",
            "version": mcp_server_version,
            "server_json": "{}",
            "status": "draft",
            "created_at": seed,
            "last_updated_at": seed,
        },
        "mcp_server_tags": {
            "workspace": workspace,
            "name": f"mcp_server_{seed}",
            "key": f"tag_{seed}",
            "value": f"value_{seed}",
        },
        "mcp_server_version_tags": {
            "workspace": workspace,
            "name": f"mcp_server_{seed}",
            "version": mcp_server_version,
            "key": f"vtag_{seed}",
            "value": f"value_{seed}",
        },
        "mcp_server_aliases": {
            "workspace": workspace,
            "name": f"mcp_server_{seed}",
            "alias": f"alias_{seed}",
            "version": mcp_server_version,
        },
        "mcp_access_endpoints": {
            "id": f"ae-{seed}",
            "workspace": workspace,
            "server_name": f"mcp_server_{seed}",
            "url": f"http://localhost/{seed}",
            "transport_type": "streamable-http",
            "created_at": seed,
            "last_updated_at": seed,
        },
        "sql_trace_metric_daily_rollups": {
            "workspace": workspace,
            "experiment_id": seed,
            "rollup_day": date(2026, 1, 1),
            "metric_name": f"metric_{seed}",
            "grouping_set": "global",
            "sample_count": seed,
        },
        "sql_span_cost_daily_rollups": {
            "workspace": workspace,
            "experiment_id": seed,
            "rollup_day": date(2026, 1, 1),
            "metric_name": f"metric_{seed}",
            "grouping_set": "global",
            "sample_count": seed,
        },
        "sql_assessment_daily_rollups": {
            "workspace": workspace,
            "experiment_id": seed,
            "rollup_day": date(2026, 1, 1),
            "metric_name": f"metric_{seed}",
            "grouping_set": "global",
            "sample_count": seed,
        },
        "sql_trace_rollup_rebuild_queue": {
            "workspace": workspace,
            "experiment_id": seed,
            "rollup_day": date(2026, 1, 1),
            "rollup_family": f"family_{seed}",
        },
        "skills": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"skill_{seed}",
            "created_at": seed,
            "last_updated_at": seed,
        },
        "skill_versions": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"skill_{seed}",
            "version": seed,
            "status": "active",
            "created_at": seed,
            "last_updated_at": seed,
        },
        "skill_tags": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"skill_{seed}",
            "key": f"tag_{seed}",
            "value": f"value_{seed}",
        },
        "skill_version_tags": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"skill_{seed}",
            "version": seed,
            "key": f"vtag_{seed}",
            "value": f"value_{seed}",
        },
        "skill_aliases": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"skill_{seed}",
            "alias": f"alias_{seed}",
            "version": seed,
        },
        "agent_plugin_uploads": {
            "workspace": workspace,
            "path": f"agent-plugins/plugin/{seed:032x}",
            "retired": False,
        },
        "agent_plugins": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"plugin_{seed}",
            "created_at": seed,
            "last_updated_at": seed,
        },
        "agent_plugin_versions": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"plugin_{seed}",
            "version": f"{seed}.0.0",
            "plugin_json": "{}",
            "status": "active",
            "created_at": seed,
            "last_updated_at": seed,
        },
        "agent_plugin_tags": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"plugin_{seed}",
            "key": f"tag_{seed}",
            "value": f"value_{seed}",
        },
        "agent_plugin_version_tags": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"plugin_{seed}",
            "version": f"{seed}.0.0",
            "key": f"vtag_{seed}",
            "value": f"value_{seed}",
        },
        "agent_plugin_aliases": {
            "workspace": workspace,
            "organization": f"org_{seed}",
            "name": f"plugin_{seed}",
            "alias": f"alias_{seed}",
            "version": f"{seed}.0.0",
        },
    }
    if table_name not in base_values:
        raise AssertionError(f"Unexpected table: {table_name}")
    values = base_values[table_name]
    overrides = overrides or {}
    unknown = set(overrides) - set(table.c.keys())
    assert not unknown, f"Unknown columns for {table_name}: {unknown}"
    if table_name in ("mcp_server_versions", "agent_plugin_versions"):
        parsed = parse_semver(values["version"])
        if "version_major" in table.c:
            values["version_major"] = parsed.major
        if "version_minor" in table.c:
            values["version_minor"] = parsed.minor
        if "version_patch" in table.c:
            values["version_patch"] = parsed.patch
        if "version_prerelease_sort_key" in table.c:
            values["version_prerelease_sort_key"] = encode_prerelease_sort_key(parsed)
    values.update(overrides)
    conn.execute(table.insert().values(**values))


@pytest.mark.parametrize(
    ("table_name", "conflict_columns", "description"),
    [
        ("experiments", ("name",), "experiments with the same name"),
        ("registered_models", ("name",), "registered models with the same name"),
        ("evaluation_datasets", ("name",), "evaluation datasets with the same name"),
        (
            "model_versions",
            ("name", "version"),
            "model versions with the same model name and version",
        ),
        (
            "registered_model_tags",
            ("name", "key"),
            "registered model tags with the same model name and key",
        ),
        (
            "model_version_tags",
            ("name", "version", "key"),
            "model version tags with the same model name, version, and key",
        ),
        (
            "registered_model_aliases",
            ("name", "alias"),
            "registered model aliases with the same model name and alias",
        ),
        ("secrets", ("secret_name",), "secrets with the same name"),
        ("endpoints", ("name",), "endpoints with the same name"),
        ("model_definitions", ("name",), "model definitions with the same name"),
        ("mcp_servers", ("name",), "MCP servers with the same name"),
        # Skills key their conflict on (organization, name)
        ("skills", ("organization", "name"), "skills with the same organization and name"),
    ],
)
def test_migrate_to_default_workspace_conflict(tmp_path, table_name, conflict_columns, description):
    db_path = tmp_path / f"conflict-{table_name}.db"
    db_url = f"sqlite:///{db_path}"
    artifacts = tmp_path / f"artifacts-{table_name}"
    artifacts.mkdir()
    SqlAlchemyStore(db_url, artifacts.as_uri())
    engine = sqlalchemy.create_engine(db_url)
    conflict_values = {}
    for column in conflict_columns:
        if column == "version":
            conflict_values[column] = 1
        else:
            conflict_values[column] = "conflict"
    with engine.begin() as conn:
        conn.execute(sqlalchemy.text("PRAGMA foreign_keys = OFF"))
        _insert_row(
            conn,
            table_name,
            DEFAULT_WORKSPACE_NAME,
            overrides=conflict_values,
            seed=1,
        )
        _insert_row(
            conn,
            table_name,
            "team-a",
            overrides=conflict_values,
            seed=2,
        )
    with pytest.raises(RuntimeError, match=re.escape(description)):
        migrate_to_default_workspace(engine, dry_run=True)
    engine.dispose()


def test_migrate_to_default_workspace_moves_rows(tmp_path):
    db_path = tmp_path / "migrate-all.db"
    db_url = f"sqlite:///{db_path}"
    artifacts = tmp_path / "artifacts-all"
    artifacts.mkdir()
    SqlAlchemyStore(db_url, artifacts.as_uri())
    engine = sqlalchemy.create_engine(db_url)
    movable = [t for t in workspace_migration._WORKSPACE_TABLES if not t.startswith("agent_plugin")]
    pinned = [t for t in workspace_migration._WORKSPACE_TABLES if t.startswith("agent_plugin")]
    with engine.begin() as conn:
        conn.execute(sqlalchemy.text("PRAGMA foreign_keys = OFF"))
        for seed, table_name in enumerate(movable, start=1):
            _insert_row(conn, table_name, "team-a", seed=seed)
        for seed, table_name in enumerate(pinned, start=len(movable) + 1):
            _insert_row(conn, table_name, DEFAULT_WORKSPACE_NAME, seed=seed)

    counts = migrate_to_default_workspace(engine, dry_run=True)
    assert set(counts.keys()) == set(workspace_migration._WORKSPACE_TABLES)
    assert all(counts[table_name] == 1 for table_name in movable)
    assert all(counts[table_name] == 0 for table_name in pinned)

    migrate_to_default_workspace(engine, dry_run=False)

    with engine.begin() as conn:
        for table_name in workspace_migration._WORKSPACE_TABLES:
            table = sqlalchemy.Table(table_name, sqlalchemy.MetaData(), autoload_with=conn)
            stmt = sqlalchemy.select(sqlalchemy.func.count()).where(
                table.c.workspace != DEFAULT_WORKSPACE_NAME
            )
            assert conn.execute(stmt).scalar_one() == 0
    engine.dispose()


@pytest.mark.parametrize("dry_run", [True, False])
def test_migrate_to_default_workspace_blocks_mlflow_backed_skills(db_uri, dry_run):
    engine = sqlalchemy.create_engine(db_uri)
    with engine.begin() as conn:
        _insert_row(conn, "skills", "team-a", seed=1)
        _insert_row(
            conn,
            "skill_versions",
            "team-a",
            seed=1,
            overrides={
                "source_type": "mlflow",
                "source": "mlflow-artifacts:/skills/org_1/skill_1/content",
            },
        )

    with pytest.raises(RuntimeError, match="MLflow-backed skill versions"):
        migrate_to_default_workspace(engine, dry_run=dry_run)

    with engine.begin() as conn:
        skill_versions = sqlalchemy.Table(
            "skill_versions", sqlalchemy.MetaData(), autoload_with=conn
        )
        assert conn.execute(sqlalchemy.select(skill_versions.c.workspace)).scalar_one() == "team-a"
    engine.dispose()


def test_migrate_to_default_workspace_allows_external_skill_sources(db_uri):
    engine = sqlalchemy.create_engine(db_uri)
    with engine.begin() as conn:
        _insert_row(conn, "skills", "team-a", seed=1)
        _insert_row(
            conn,
            "skill_versions",
            "team-a",
            seed=1,
            overrides={"source_type": "git", "source": "https://example.com/skills.git"},
        )

    migrate_to_default_workspace(engine)

    with engine.begin() as conn:
        skill_versions = sqlalchemy.Table(
            "skill_versions", sqlalchemy.MetaData(), autoload_with=conn
        )
        assert conn.execute(sqlalchemy.select(skill_versions.c.workspace)).scalar_one() == (
            DEFAULT_WORKSPACE_NAME
        )
    engine.dispose()


def test_relationships_do_not_use_deprecated_noload_strategy():
    # SQLAlchemy 2.1 deprecates ``lazy="noload"`` and warns when mappers are configured.
    noload_relationships = [
        f"{mapper.class_.__name__}.{rel.key}"
        for mapper in Base.registry.mappers
        for rel in mapper.relationships
        if rel.lazy == "noload"
    ]
    assert noload_relationships == []


def _insert_agent_plugin(conn, workspace):
    conn.execute(
        sqlalchemy.text(
            "INSERT INTO agent_plugins (workspace, organization, name, created_at, "
            "last_updated_at) VALUES (:ws, 'acme', 'pr-review', 0, 0)"
        ),
        {"ws": workspace},
    )


def test_migrate_to_default_workspace_refuses_agent_plugins_outside_default(tmp_path):
    # Moving agent plugins between workspaces is not implemented yet, so the move must stop
    # rather than move part of a plugin.
    db_url = f"sqlite:///{tmp_path / 'plugins.db'}"
    artifacts = tmp_path / "artifacts-plugins"
    artifacts.mkdir()
    SqlAlchemyStore(db_url, artifacts.as_uri())
    engine = sqlalchemy.create_engine(db_url)
    with engine.begin() as conn:
        _insert_agent_plugin(conn, "team-a")

    # Matching the count too, so a message that forgets to interpolate it fails here.
    with pytest.raises(RuntimeError, match=r"found 1 agent plugin\(s\) outside"):
        migrate_to_default_workspace(engine, dry_run=True)
    engine.dispose()


def test_migrate_to_default_workspace_allows_agent_plugins_already_in_default(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'plugins-default.db'}"
    artifacts = tmp_path / "artifacts-plugins-default"
    artifacts.mkdir()
    SqlAlchemyStore(db_url, artifacts.as_uri())
    engine = sqlalchemy.create_engine(db_url)
    with engine.begin() as conn:
        _insert_agent_plugin(conn, DEFAULT_WORKSPACE_NAME)

    migrate_to_default_workspace(engine, dry_run=True)
    engine.dispose()


@pytest.mark.parametrize("dry_run", [True, False])
def test_migrate_to_default_workspace_keeps_upload_ownership_workspace_local(db_uri, dry_run):
    engine = sqlalchemy.create_engine(db_uri)
    with engine.begin() as conn:
        for workspace in (DEFAULT_WORKSPACE_NAME, "team-a"):
            _insert_row(conn, "agent_plugin_uploads", workspace, seed=1)
        uploads = sqlalchemy.Table(
            "agent_plugin_uploads", sqlalchemy.MetaData(), autoload_with=conn
        )

    with pytest.raises(RuntimeError, match="active registry uploads"):
        migrate_to_default_workspace(engine, dry_run=dry_run)
    with engine.begin() as conn:
        conn.execute(uploads.update().where(uploads.c.workspace == "team-a").values(retired=True))

    assert migrate_to_default_workspace(engine, dry_run=dry_run)["agent_plugin_uploads"] == 1
    with engine.begin() as conn:
        rows = dict(conn.execute(sqlalchemy.select(uploads.c.workspace, uploads.c.retired)).all())
    assert rows == (
        {DEFAULT_WORKSPACE_NAME: False, "team-a": True}
        if dry_run
        else {DEFAULT_WORKSPACE_NAME: False}
    )
    engine.dispose()
