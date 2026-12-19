from types import ModuleType
from typing import Any

import pytest

PR = {
    "id": "pr",
    "number": 123,
    "state": "OPEN",
    "isDraft": False,
    "mergeable": "MERGEABLE",
    "author": {"__typename": "Bot", "login": "mlflow-app"},
    "headRefName": "triage/123",
    "headRefOid": "head",
    "baseRefName": "master",
    "baseRefOid": "original",
    "baseRef": {"target": {"oid": "tip"}},
    "isCrossRepository": False,
    "comments": {"nodes": [], "pageInfo": {"hasNextPage": False}},
    "statusCheckRollup": None,
}


def failed_check(run_id: int, workflow: str, attempt: int | None = 1) -> dict[str, Any]:
    return {
        "__typename": "CheckRun",
        "databaseId": run_id * 10,
        "name": "test",
        "status": "COMPLETED",
        "conclusion": "FAILURE",
        "detailsUrl": f"https://github.com/mlflow/mlflow/actions/runs/{run_id}/job/{run_id * 10}",
        "checkSuite": {
            "app": {"slug": "github-actions"},
            "status": "COMPLETED",
            "conclusion": "FAILURE",
            "workflowRun": {
                "databaseId": run_id,
                "event": "pull_request",
                "createdAt": "2026-12-01T00:00:00Z",
                "workflow": {"resourcePath": f"/mlflow/mlflow/actions/workflows/{workflow}"},
                "runAttempt": attempt,
            },
        },
    }


def rollup(*checks: dict[str, Any]) -> dict[str, Any]:
    return {"id": "rollup", "contexts": {"nodes": checks, "pageInfo": {"hasNextPage": False}}}


@pytest.mark.parametrize("checks", [None, rollup()])
def test_conflict_without_checks(cli: ModuleType, checks: dict[str, Any] | None) -> None:
    conflict = PR | {"mergeable": "CONFLICTING", "statusCheckRollup": checks}
    other = PR | {"number": 456, "statusCheckRollup": rollup(failed_check(1, "lint.yml"))}
    first, second = cli.select_candidates([conflict, other], max_retries=3)
    assert first["base_sha"] == "tip"
    assert first["original_base_sha"] == "original"
    assert first["conflicting"]
    assert first["failed_runs"] == []
    assert not second["conflicting"]
    assert second["failed_runs"][0]["can_rerun"]


@pytest.mark.parametrize(
    "changes",
    [
        {"isCrossRepository": True},
        {"headRefName": "other"},
        {"author": {"__typename": "Bot", "login": "another-app"}},
        {"author": {"__typename": "User", "login": "mlflow-app"}},
        {"isDraft": True},
        {"state": "CLOSED"},
    ],
)
def test_skip_ineligible_conflicts(cli: ModuleType, changes: dict[str, Any]) -> None:
    pr = PR | {"mergeable": "CONFLICTING", "statusCheckRollup": rollup(failed_check(1, "ci.yml"))}
    assert cli.select_candidates([pr | changes], max_retries=3) == []


@pytest.mark.parametrize("checks", [None, rollup(), rollup(failed_check(1, "repair.yml"))])
def test_skip_without_failures_or_conflicts(cli: ModuleType, checks: dict[str, Any] | None) -> None:
    assert cli.select_candidates([PR | {"statusCheckRollup": checks}], max_retries=3) == []


def test_wait_for_unfinished_checks_even_with_conflicts(cli: ModuleType) -> None:
    check = failed_check(1, "ci.yml") | {"status": "IN_PROGRESS", "conclusion": None}
    pr = PR | {"mergeable": "CONFLICTING", "statusCheckRollup": rollup(check)}
    assert cli.select_candidates([pr], max_retries=3) == []


def test_retry_budget_is_per_run(cli: ModuleType) -> None:
    checks = rollup(
        failed_check(1, "tests.yml", attempt=4),
        failed_check(2, "lint.yml", attempt=3),
        failed_check(3, "docs.yml", attempt=None),
        failed_check(4, "rerun.yml", attempt=4),
    )
    (candidate,) = cli.select_candidates([PR | {"statusCheckRollup": checks}], max_retries=3)
    assert {run["run_id"]: run["can_rerun"] for run in candidate["failed_runs"]} == {
        1: False,
        2: True,
        3: False,
    }


@pytest.mark.parametrize(("mergeable", "max_retries"), [("CONFLICTING", 3), ("MERGEABLE", 0)])
def test_keep_failures_for_push(cli: ModuleType, mergeable: str, max_retries: int) -> None:
    pr = PR | {"mergeable": mergeable, "statusCheckRollup": rollup(failed_check(1, "ci.yml"))}
    (candidate,) = cli.select_candidates([pr], max_retries=max_retries)
    assert not candidate["failed_runs"][0]["can_rerun"]
