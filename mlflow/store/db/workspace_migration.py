import sqlalchemy as sa

from mlflow.entities.skill_source import SkillSourceType
from mlflow.store.db.workspace_utils import (
    MODEL_CHILD_TABLES,
    OTHER_WORKSPACE_CHILD_TABLES,
    format_truncated_list,
    get_workspace_table,
)
from mlflow.store.workspace.sqlalchemy_store import _WORKSPACE_ROOT_MODELS
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

_WORKSPACE_TABLES = (
    [model.__tablename__ for model in _WORKSPACE_ROOT_MODELS]
    + MODEL_CHILD_TABLES
    + OTHER_WORKSPACE_CHILD_TABLES
)

_CONFLICT_SPECS = [
    ("experiments", ("name",), "experiments with the same name"),
    ("registered_models", ("name",), "registered models with the same name"),
    ("evaluation_datasets", ("name",), "evaluation datasets with the same name"),
    ("model_versions", ("name", "version"), "model versions with the same model name and version"),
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
    ("skills", ("organization", "name"), "skills with the same organization and name"),
    # No agent_plugins entry here. We raise in advance if there's any plugin outside the
    # default workspace, so this guard isn't even reached.
]


def _format_conflicts(
    conflicts: list[tuple[object, ...]],
    columns: tuple[str, ...],
    *,
    max_rows: int | None,
) -> str:
    display = conflicts if max_rows is None else conflicts[:max_rows]
    items = [
        ", ".join(f"{column}={value!r}" for column, value in zip(columns, row)) for row in display
    ]
    if max_rows is not None and len(conflicts) > max_rows:
        items.append(f"... ({len(conflicts) - max_rows} more)")
    return format_truncated_list(items, max_rows=None)


def _assert_no_workspace_conflicts(
    conn,
    table_name: str,
    columns: tuple[str, ...],
    resource_description: str,
    *,
    verbose: bool,
) -> None:
    table = get_workspace_table(conn, table_name)
    group_columns = [table.c[column] for column in columns]
    conflict_keys = (
        sa.select(*group_columns).group_by(*group_columns).having(sa.func.count() > 1).subquery()
    )
    join_conditions = [table.c[column] == conflict_keys.c[column] for column in columns]
    extra_columns = []
    if table_name == "experiments" and "experiment_id" in table.c:
        extra_columns.append(table.c.experiment_id)
    conflict_rows_stmt = (
        sa
        .select(*group_columns, table.c.workspace, *extra_columns)
        .select_from(table.join(conflict_keys, sa.and_(*join_conditions)))
        .order_by(*group_columns, table.c.workspace, *extra_columns)
    )
    if conflicts := conn.execute(conflict_rows_stmt).fetchall():
        formatted_conflicts = _format_conflicts(
            conflicts,
            (*columns, "workspace", *(column.name for column in extra_columns)),
            max_rows=None if verbose else 5,
        )
        raise RuntimeError(
            "Move aborted: merging workspaces would create duplicate "
            f"{resource_description}. Resolve the following conflicts by renaming the affected "
            "resources (restore deleted ones first) or permanently deleting them, then retry: "
            f"{formatted_conflicts}"
        )


_AGENT_PLUGIN_TABLE = "agent_plugins"


def _assert_no_agent_plugins_outside_default(conn) -> None:
    try:
        table = sa.Table(_AGENT_PLUGIN_TABLE, sa.MetaData(), autoload_with=conn)
    except sa.exc.NoSuchTableError:
        return
    count = conn.execute(
        sa
        .select(sa.func.count())
        .select_from(table)
        .where(table.c.workspace != DEFAULT_WORKSPACE_NAME)
    ).scalar_one()
    if count:
        raise RuntimeError(
            f"Move aborted: found {count} agent plugin(s) outside the "
            f"'{DEFAULT_WORKSPACE_NAME}' workspace. Moving agent plugins to the default "
            "workspace is not yet supported. Delete them first, then retry."
        )


def migrate_to_default_workspace(
    engine: sa.Engine,
    dry_run: bool = False,
    *,
    verbose: bool = False,
) -> dict[str, int]:
    """
    Move all workspace-scoped resources into the default workspace.
    Returns a mapping of table name -> number of rows moved (or that would be moved in dry-run).
    When verbose is True, conflict lists are not truncated.
    """
    with engine.begin() as conn:
        _assert_no_agent_plugins_outside_default(conn)
        skill_versions = get_workspace_table(conn, "skill_versions")
        mlflow_skill_version = (
            sa
            .select(skill_versions.c.name)
            .where(
                skill_versions.c.workspace != DEFAULT_WORKSPACE_NAME,
                skill_versions.c.source_type == SkillSourceType.MLFLOW.value,
            )
            .limit(1)
        )
        if conn.execute(mlflow_skill_version).first():
            raise RuntimeError(
                "Move aborted: MLflow-backed skill versions would lose access to their "
                "artifact content in the default workspace. Remove or re-register those "
                "versions before retrying."
            )

        for table_name, columns, description in _CONFLICT_SPECS:
            _assert_no_workspace_conflicts(
                conn,
                table_name,
                columns,
                description,
                verbose=verbose,
            )

        counts = {}
        for table_name in _WORKSPACE_TABLES:
            table = get_workspace_table(conn, table_name)
            stmt = (
                sa
                .select(sa.func.count())
                .select_from(table)
                .where(table.c.workspace != DEFAULT_WORKSPACE_NAME)
            )
            counts[table_name] = conn.execute(stmt).scalar_one()

            if counts[table_name] == 0:
                continue
            if table_name == "agent_plugin_uploads":
                # Upload paths refer to bytes in the original workspace's artifact namespace.
                outside_default = table.c.workspace != DEFAULT_WORKSPACE_NAME
                live_upload = (
                    sa.select(table.c.path).where(outside_default, ~table.c.retired).limit(1)
                )
                if conn.execute(live_upload).first():
                    raise RuntimeError(
                        "Move aborted: active registry uploads outside the default workspace "
                        "would lose access to their artifact content."
                    )
                if not dry_run:
                    conn.execute(table.delete().where(outside_default))
                continue
            if dry_run:
                continue
            conn.execute(
                table
                .update()
                .where(table.c.workspace != DEFAULT_WORKSPACE_NAME)
                .values(workspace=DEFAULT_WORKSPACE_NAME)
            )

        return counts
