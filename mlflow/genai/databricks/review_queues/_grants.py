"""
Grants reviewers the access they need when they're added to a review queue, as the review queue
UI does.

Every grant is made as the caller, so it only succeeds where the caller may grant: CAN_MANAGE on
the experiment, or MANAGE on a Unity Catalog object. Granting is best-effort: a grant that fails is
reported in one warning and never fails the call that added the reviewers.
"""

import logging
from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import quote

from mlflow.exceptions import MlflowException
from mlflow.genai.databricks.review_queues import _client
from mlflow.genai.databricks.review_queues.entities import ItemKind
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, ErrorCode
from mlflow.utils.mlflow_tags import (
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_ANNOTATIONS_TABLE,
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_LOG_STORAGE_TABLE,
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_SPAN_STORAGE_TABLE,
)

_logger = logging.getLogger(__name__)

_EXPERIMENT_TYPE_TAG = "mlflow.experimentType"
_NOTEBOOK_EXPERIMENT_TYPE = "NOTEBOOK"

# Notebook levels nest as CAN_READ < CAN_RUN < CAN_EDIT < CAN_MANAGE, and experiments have the same
# levels without CAN_RUN. A level that isn't listed counts as below all of them.
_LEVEL_RANK = {"CAN_READ": 1, "CAN_RUN": 2, "CAN_EDIT": 3, "CAN_MANAGE": 4}

_READ = ("SELECT",)
_READ_WRITE = ("SELECT", "MODIFY")


@dataclass(frozen=True)
class _Table:
    full_name: str
    catalog: str
    schema: str


@dataclass(frozen=True)
class _Securable:
    securable_type: str
    name: str
    privileges: tuple[str, ...]


@dataclass(frozen=True)
class _Failure:
    grant: str
    error: MlflowException


def _parse_table(full_name: str | None) -> _Table | None:
    match (full_name or "").split("."):
        case [catalog, schema, table] if catalog and schema and table:
            return _Table(full_name=f"{catalog}.{schema}.{table}", catalog=catalog, schema=schema)
        case _:
            return None


def grant_reviewer_access(
    experiment_id: str, users: list[str], *, queue_id: str | None = None
) -> None:
    """
    Grant ``users`` the access they need to review a queue in ``experiment_id``:

    - CAN_READ on the experiment when its traces are stored in Unity Catalog, otherwise CAN_EDIT.
      Users who already have that level or higher are left alone, so nobody is downgraded.
    - For Unity Catalog, USE CATALOG and USE SCHEMA, then SELECT on the trace spans and logs
      tables, and SELECT and MODIFY on the trace annotation table and on the table of each dataset
      whose records are in ``queue_id``.

    The caller is skipped, and if they can't be identified, nothing is granted. This never
    raises: grants that fail are listed in one warning.
    """
    try:
        _grant_reviewer_access(experiment_id, users, queue_id)
    except Exception as e:
        # Granting must never fail the call that added the reviewers.
        _logger.warning(
            "Couldn't give %s the access they need to review this queue: %s",
            ", ".join(users),
            e,
        )


def _grant_reviewer_access(experiment_id: str, users: list[str], queue_id: str | None) -> None:
    if (caller := _caller_or_warn(", ".join(users))) is None:
        return
    # Adding reviewers shouldn't change the caller's own access.
    if not (users := [u for u in users if u.lower() != caller.lower()]):
        return
    failures: list[_Failure] = []
    trace_tables = _grant_experiment_access(experiment_id, users, failures)
    dataset_tables = _queue_dataset_tables(experiment_id, queue_id, failures) if queue_id else []
    table_grants = trace_tables + [(table, _READ_WRITE) for table in dataset_tables]
    _grant_table_access(users, table_grants, failures)
    if failures:
        _warn(users, failures)


def grant_item_access(
    experiment_id: str,
    queue_id: str,
    *,
    trace_ids: list[str],
    dataset_ids: list[str],
    trace_tables_held: bool = False,
) -> None:
    """
    Grant the reviewers of ``queue_id`` the access they need to review items just added to it:

    - Traces added to a USER queue: its owner gets CAN_EDIT on the experiment if any trace is
      stored in MLflow (``tr-`` IDs) or the experiment's traces aren't in Unity Catalog,
      otherwise CAN_READ. They also get the trace tables, as :py:func:`grant_reviewer_access`
      grants them, unless ``trace_tables_held``: the server confirmed they can already write
      answers to everything added.
    - Dataset records: the USER queue's owner, or every member of a CUSTOM queue, gets CAN_READ
      on the experiment and SELECT and MODIFY on the table of each of ``dataset_ids``.

    Traces added to a CUSTOM queue need nothing, because members got the trace tables when they
    joined. As in :py:func:`grant_reviewer_access`, the caller is skipped, nobody is downgraded,
    and this never raises.
    """
    try:
        _grant_item_access(experiment_id, queue_id, trace_ids, dataset_ids, trace_tables_held)
    except Exception as e:
        # Granting must never fail the call that added the items.
        _logger.warning(
            "Couldn't give the reviewers of review queue %r the access they need to review the "
            "new items: %s",
            queue_id,
            e,
        )


def _grant_item_access(
    experiment_id: str,
    queue_id: str,
    trace_ids: list[str],
    dataset_ids: list[str],
    trace_tables_held: bool,
) -> None:
    if not trace_ids and not dataset_ids:
        return
    if (caller := _caller_or_warn(f"the reviewers of review queue {queue_id!r}")) is None:
        return
    queue = _client.call("GET", f"experiments/{experiment_id}/reviewQueues/{queue_id}")
    failures: list[_Failure] = []
    is_user_queue = queue.get("queue_type") == "USER"
    if is_user_queue:
        reviewers = [owner] if (owner := queue.get("owner")) else []
        if not owner:
            failures.append(
                _Failure(
                    f"access for the owner of review queue {queue_id!r}",
                    MlflowException("The server returned the queue without an owner."),
                )
            )
    elif dataset_ids:
        reviewers = _member_users(experiment_id, queue_id, failures)
    else:
        return
    if not (reviewers := [r for r in reviewers if r.lower() != caller.lower()]):
        if failures:
            _warn([f"the reviewers of review queue {queue_id!r}"], failures)
        return

    table_grants: list[tuple[_Table, tuple[str, ...]]] = []
    if (tags := _experiment_tags(experiment_id, failures)) is not None:
        level = "CAN_READ"
        if is_user_queue and trace_ids:
            trace_tables = _trace_tables(tags)
            if any(t.startswith("tr-") for t in trace_ids) or not trace_tables:
                # Answers on traces stored in MLflow need edit access to the experiment.
                level = "CAN_EDIT"
            if not trace_tables_held:
                table_grants += trace_tables
        _grant_experiment_level(experiment_id, tags, reviewers, level, failures)
    table_grants += [(table, _READ_WRITE) for table in _dataset_tables(dataset_ids, failures)]
    _grant_table_access(reviewers, table_grants, failures)
    if failures:
        _warn(reviewers, failures)


def _member_users(experiment_id: str, queue_id: str, failures: list[_Failure]) -> list[str]:
    users: list[str] = []
    page_token = None
    try:
        while True:
            resp = _client.call(
                "GET",
                f"experiments/{experiment_id}/reviewQueues/{queue_id}/members",
                params={"page_token": page_token},
            )
            users += [m["user"] for m in resp.get("review_queue_members", []) if m.get("user")]
            if not (page_token := resp.get("next_page_token")):
                return users
    except MlflowException as e:
        # Still grant the members listed before the failure.
        failures.append(_Failure(f"access for the other members of review queue {queue_id!r}", e))
        return users


def _caller_or_warn(reviewers: str) -> str | None:
    try:
        return _caller()
    except MlflowException as e:
        # The caller might be one of the reviewers, and having MANAGE on a table doesn't let them
        # read it, so granting anyway could give them data access. Grant nothing instead.
        _logger.warning(
            "Couldn't give %s the access they need to review this queue, because the current "
            "user couldn't be identified: %s",
            reviewers,
            e.message,
        )
        return None


def _caller() -> str:
    if not (name := _client.call_api("GET", "/api/2.0/preview/scim/v2/Me").get("userName")):
        raise MlflowException("The response doesn't include a user name.")
    return name


def _permission_ranks(acl: list[dict[str, Any]]) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for entry in acl:
        principal = entry.get("user_name") or entry.get("service_principal_name")
        if not principal:
            continue
        rank = max(
            (
                _LEVEL_RANK.get(p.get("permission_level"), 0)
                for p in entry.get("all_permissions", [])
            ),
            default=0,
        )
        ranks[principal.lower()] = max(ranks.get(principal.lower(), 0), rank)
    return ranks


def _grant_experiment_access(
    experiment_id: str, users: list[str], failures: list[_Failure]
) -> list[tuple[_Table, tuple[str, ...]]]:
    """Grant ``users`` access to the experiment, and return the trace table grants they need."""
    if (tags := _experiment_tags(experiment_id, failures)) is None:
        # Its trace tables are unknown too, but the queue's datasets can still be granted.
        return []
    trace_tables = _trace_tables(tags)
    # Unity Catalog authorizes answers on traces stored there, so viewing the experiment is enough.
    level = "CAN_READ" if trace_tables else "CAN_EDIT"
    _grant_experiment_level(experiment_id, tags, users, level, failures)
    return trace_tables


def _experiment_tags(experiment_id: str, failures: list[_Failure]) -> dict[str, str] | None:
    try:
        experiment = _client.call_api(
            "GET", "/api/2.0/mlflow/experiments/get", params={"experiment_id": experiment_id}
        ).get("experiment", {})
    except MlflowException as e:
        failures.append(_Failure(f"access to experiment {experiment_id!r}", e))
        return None
    return {tag.get("key"): tag.get("value") for tag in experiment.get("tags", [])}


def _trace_tables(tags: dict[str, str]) -> list[tuple[_Table, tuple[str, ...]]]:
    return [
        (table, privileges)
        for name, privileges in [
            (tags.get(MLFLOW_EXPERIMENT_DATABRICKS_TRACE_ANNOTATIONS_TABLE), _READ_WRITE),
            (tags.get(MLFLOW_EXPERIMENT_DATABRICKS_TRACE_SPAN_STORAGE_TABLE), _READ),
            (tags.get(MLFLOW_EXPERIMENT_DATABRICKS_TRACE_LOG_STORAGE_TABLE), _READ),
        ]
        if (table := _parse_table(name))
    ]


def _grant_experiment_level(
    experiment_id: str,
    tags: dict[str, str],
    users: list[str],
    level: str,
    failures: list[_Failure],
) -> None:
    is_notebook = tags.get(_EXPERIMENT_TYPE_TAG) == _NOTEBOOK_EXPERIMENT_TYPE
    try:
        endpoint, acl = _experiment_permissions(experiment_id, is_notebook)
        # PATCH replaces a listed user's own entry, so leave out anyone already at or above
        # `level` rather than lower their access.
        ranks = _permission_ranks(acl)
        if to_grant := [u for u in users if ranks.get(u.lower(), 0) < _LEVEL_RANK[level]]:
            _client.call_api(
                "PATCH",
                endpoint,
                json={
                    "access_control_list": [
                        {"user_name": u, "permission_level": level} for u in to_grant
                    ]
                },
            )
    except MlflowException as e:
        failures.append(_Failure(f"{level} on experiment {experiment_id!r}", e))


def _experiment_permissions(
    experiment_id: str, is_notebook: bool
) -> tuple[str, list[dict[str, Any]]]:
    """Return the experiment's permissions endpoint and its access control list."""
    # A notebook's experiment has the notebook's ID and uses the notebook's permissions. The tag
    # says which kind this is, but if the permissions API rejects that object type, try the other.
    first, second = ("notebooks", "experiments") if is_notebook else ("experiments", "notebooks")
    endpoint = f"/api/2.0/permissions/{first}/{experiment_id}"
    try:
        resp = _client.call_api("GET", endpoint)
    except MlflowException as e:
        if e.error_code != ErrorCode.Name(INVALID_PARAMETER_VALUE):
            raise
        endpoint = f"/api/2.0/permissions/{second}/{experiment_id}"
        resp = _client.call_api("GET", endpoint)
    return endpoint, resp.get("access_control_list", [])


def _queue_dataset_tables(
    experiment_id: str, queue_id: str, failures: list[_Failure]
) -> list[_Table]:
    # Each call reads every item in the queue. The server caps how many items a queue holds, and
    # `add_review_queue_members` and `set_review_queue_members` grant all their users in one call.
    dataset_ids: dict[str, None] = {}
    page_token = None
    try:
        while True:
            resp = _client.call(
                "GET",
                f"experiments/{experiment_id}/reviewQueues/{queue_id}/items",
                params={"page_token": page_token},
            )
            for item in resp.get("review_queue_items", []):
                if item.get("kind") == ItemKind.DATASET_RECORD.value:
                    if dataset_id := item.get("dataset_record", {}).get("dataset_id"):
                        dataset_ids[dataset_id] = None
            if not (page_token := resp.get("next_page_token")):
                break
    except MlflowException as e:
        failures.append(_Failure(f"access to the datasets in review queue {queue_id!r}", e))
    return _dataset_tables(dataset_ids, failures)


def _dataset_tables(dataset_ids: Iterable[str], failures: list[_Failure]) -> list[_Table]:
    tables: list[_Table] = []
    for dataset_id in dataset_ids:
        try:
            name = _client.call("GET", f"datasets/{quote(dataset_id, safe='')}").get("name")
        except MlflowException as e:
            failures.append(_Failure(f"SELECT, MODIFY on the table of dataset {dataset_id!r}", e))
            continue
        if table := _parse_table(name):
            tables.append(table)
    return tables


def _grant_table_access(
    users: list[str], grants: list[tuple[_Table, tuple[str, ...]]], failures: list[_Failure]
) -> None:
    if not grants:
        return
    # Reading or writing a table also needs USE CATALOG and USE SCHEMA on the objects above it.
    # The tables usually share one catalog and schema, so grant each of those once.
    privileges_by_table: dict[str, dict[str, None]] = {}
    for table, privileges in grants:
        privileges_by_table.setdefault(table.full_name, {}).update(dict.fromkeys(privileges))
    securables = [
        *(
            _Securable(securable_type="catalog", name=c, privileges=("USE_CATALOG",))
            for c in dict.fromkeys(t.catalog for t, _ in grants)
        ),
        *(
            _Securable(securable_type="schema", name=s, privileges=("USE_SCHEMA",))
            for s in dict.fromkeys(f"{t.catalog}.{t.schema}" for t, _ in grants)
        ),
        *(
            _Securable(securable_type="table", name=name, privileges=tuple(p))
            for name, p in privileges_by_table.items()
        ),
    ]
    # Each object has its own MANAGE, so one failing says nothing about the rest: try them all.
    for securable in securables:
        endpoint = (
            f"/api/2.1/unity-catalog/permissions/{securable.securable_type}/"
            f"{quote(securable.name, safe='.')}"
        )
        changes = [{"principal": u, "add": list(securable.privileges)} for u in users]
        try:
            _client.call_api("PATCH", endpoint, json={"changes": changes})
        except MlflowException as e:
            readable = ", ".join(p.replace("_", " ") for p in securable.privileges)
            failures.append(
                _Failure(f"{readable} on {securable.securable_type} {securable.name!r}", e)
            )


def _warn(users: list[str], failures: list[_Failure]) -> None:
    _logger.warning(
        "Couldn't give %s all the access they need to review this queue. Still needed: %s. "
        "Someone with CAN_MANAGE on the experiment, or MANAGE on those Unity Catalog objects, can "
        "grant it. First error: %s",
        ", ".join(users),
        "; ".join(f.grant for f in failures),
        failures[0].error.message,
    )
