import argparse
import importlib.util
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest

BOT = {"__typename": "Bot", "login": "mlflow-app"}


@pytest.fixture
def cli() -> ModuleType:
    script = Path(__file__).resolve().parents[1] / "repair/scripts/cli.py"
    spec = importlib.util.spec_from_file_location("repair_cli", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


CONTEXT = {
    "number": 123,
    "head_sha": "abc",
    "base_sha": "tip",
    "head_ref": "triage/123",
    "author": "mlflow-app",
    "author_is_bot": True,
    "cross_repository": False,
    "conflicting": False,
    "failed_runs": [
        {"run_id": 1, "workflow": "protect.yml", "can_rerun": True, "job_runs": []},
        {"run_id": 2, "workflow": "master.yml", "can_rerun": True, "job_runs": []},
        {"run_id": 3, "workflow": "docs.yml", "can_rerun": False, "job_runs": []},
    ],
}
PLAN = {
    "rationale": "Network timeout",
    "merge_base": False,
    "commit_message": None,
    "run_ids": [1, 2],
}


@pytest.fixture
def args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> argparse.Namespace:
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    context_path = tmp_path / "context.json"
    context_path.write_text(json.dumps(CONTEXT))
    payload_path = tmp_path / "payload.json"
    payload_path.write_text(json.dumps(PLAN))
    return argparse.Namespace(
        context_path=context_path,
        payload_path=payload_path,
        result_path=tmp_path / "result.json",
        dry_run=False,
        refresh=True,
    )


@pytest.mark.parametrize(
    ("changes", "plan", "error"),
    [
        ({}, {"run_ids": [3]}, "eligible captured"),
        ({}, {"run_ids": [42]}, "eligible captured"),
        ({"cross_repository": True}, {"commit_message": "Fix"}, "triage PRs"),
        ({"conflicting": True}, {"merge_base": True}, "requires both"),
        ({"conflicting": True}, {"commit_message": "Fix"}, "requires both"),
    ],
)
def test_validate_plan(
    cli: ModuleType,
    args: argparse.Namespace,
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, Any],
    plan: dict[str, Any],
    error: str,
) -> None:
    schema = Mock(return_value="")
    monkeypatch.setattr(cli.subprocess, "check_output", schema)
    args.payload_path.write_text(json.dumps(PLAN | plan))
    if "commit_message" in plan:
        (args.payload_path.parent / "fix.patch").touch()
    with pytest.raises(ValueError, match=error):
        cli.load_plan(CONTEXT | changes, args.payload_path)
    schema.assert_called_once()


@pytest.mark.parametrize(
    ("merge_base", "message", "expected"),
    [
        (False, "Fix regression", ["patch"]),
        (True, None, ["merge_base"]),
        (True, "Fix regression", ["merge_base", "patch"]),
    ],
)
def test_push_supersedes_reruns(
    cli: ModuleType,
    args: argparse.Namespace,
    monkeypatch: pytest.MonkeyPatch,
    merge_base: bool,
    message: str | None,
    expected: list[str],
) -> None:
    plan = PLAN | {"merge_base": merge_base, "commit_message": message}
    load = Mock(return_value=plan)
    patch = Mock(return_value="new")
    update = Mock(return_value="new")
    rerun = Mock()
    monkeypatch.setattr(cli, "load_plan", load)
    monkeypatch.setattr(cli, "patch_action", patch)
    monkeypatch.setattr(cli, "update_branch", update)
    monkeypatch.setattr(cli, "rerun_action", rerun)
    assert cli.execute(args) == 0
    load.assert_called_once_with(CONTEXT, args.payload_path)
    if message:
        patch.assert_called_once_with(CONTEXT, plan, False, args.payload_path.parent)
        update.assert_not_called()
    else:
        update.assert_called_once_with(CONTEXT, False)
        patch.assert_not_called()
    rerun.assert_not_called()
    assert json.loads(args.result_path.read_text()) == {
        "actions": expected,
        "head_after": "new",
        "rationale": PLAN["rationale"],
        "run_ids": [],
    }


def test_rerun_protect_last(
    cli: ModuleType, args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = Mock(return_value=PLAN)
    submit = Mock()
    monkeypatch.setattr(cli, "load_plan", load)
    monkeypatch.setattr(cli.subprocess, "check_call", submit)
    assert cli.execute(args) == 0
    load.assert_called_once_with(CONTEXT, args.payload_path)
    assert [call.args[0][3] for call in submit.call_args_list] == ["2", "1"]
    assert json.loads(args.result_path.read_text())["run_ids"] == [2, 1]


@pytest.mark.parametrize(
    ("change", "merge", "eligible"),
    [
        ({"head_sha": "moved"}, False, False),
        ({"failed_runs": []}, False, False),
        ({"base_sha": "moved"}, True, True),
        ({"base_sha": "moved"}, False, True),
    ],
)
def test_refresh_before_apply(
    cli: ModuleType,
    args: argparse.Namespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    change: dict[str, Any],
    merge: bool,
    eligible: bool,
) -> None:
    load = Mock(return_value=PLAN | {"merge_base": merge})
    fetch = Mock(return_value=[{}])
    select = Mock(return_value=[CONTEXT | change])
    monkeypatch.setattr(cli, "load_plan", load)
    monkeypatch.setattr(cli, "fetch_prs", fetch)
    monkeypatch.setattr(cli, "select_candidates", select)
    assert cli.validate(args) == 0
    load.assert_called_once_with(CONTEXT, args.payload_path)
    fetch.assert_called_once_with(cli.REPO, ["123"])
    select.assert_called_once()
    output = tmp_path / "output"
    if eligible:
        operation = "merge_base" if merge else "rerun"
        assert output.read_text() == f"eligible=true\noperation={operation}\n"
    else:
        assert not output.exists()


MERGE_PLAN = {
    "rationale": "Resolve a conflict and fix a regression",
    "merge_base": True,
    "commit_message": "Fix regression",
    "run_ids": [],
}


@pytest.mark.parametrize("mergeable", ["CONFLICTING", "UNKNOWN"])
@pytest.mark.parametrize(
    ("plan", "operation"), [(MERGE_PLAN, "patch"), (PLAN | {"run_ids": []}, "")]
)
def test_refresh_conflict_after_base_push(
    cli: ModuleType,
    args: argparse.Namespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mergeable: str,
    plan: dict[str, Any],
    operation: str,
) -> None:
    pr = PR | {"mergeable": "CONFLICTING"}
    (context,) = cli.select_candidates([pr], max_retries=3)
    args.context_path.write_text(json.dumps(context))
    updated = pr | {"mergeable": mergeable, "baseRef": {"target": {"oid": "new"}}}
    monkeypatch.setattr(cli, "fetch_prs", Mock(return_value=[updated]))
    monkeypatch.setattr(cli, "load_plan", Mock(return_value=plan))
    assert cli.validate(args) == 0
    assert (tmp_path / "output").read_text() == f"eligible=true\noperation={operation}\n"
    assert cli.context_hash(context) == cli.context_hash(context | {"base_sha": "new"})


def git(repo: Path, *args: str | Path) -> str:
    return subprocess.check_output(["git", "-C", repo, *args], text=True).rstrip("\n")


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo = tmp_path / "pr"
    monkeypatch.setenv("PR_CHECKOUT", str(repo))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    # Keep conflict blob IDs deterministic to avoid Git's stale loose object cache bug.
    # https://github.com/git/git/commit/6fc023ccfb6114d4bd9d8f0a82df9864aaca7c88
    monkeypatch.setenv("GIT_AUTHOR_DATE", "1700000000 +0000")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "1700000000 +0000")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    git(tmp_path, "init", "-b", "master", repo)
    git(repo, "config", "core.hooksPath", os.devnull)
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.com")
    (repo / "mlflow").mkdir()
    (repo / "tests").mkdir()
    (repo / "mlflow/conflict.py").write_text("original\n")
    (repo / "mlflow/implementation.py").write_text("original\n")
    (repo / "tests/test_impl.py").write_text("def test_impl(): pass\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Initial")
    git(repo, "checkout", "-b", "triage/123")
    (repo / "mlflow/conflict.py").write_text("from_pr\n")
    (repo / "mlflow/implementation.py").write_text("regression\n")
    git(repo, "commit", "-am", "PR")
    git(repo, "checkout", "master")
    (repo / "mlflow/conflict.py").write_text("from_master\n")
    (repo / "pyproject.toml").write_text("# Clean upstream change outside the patch allowlist\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Upstream")
    git(repo, "checkout", "--detach", "triage/123")
    return repo


@pytest.fixture
def context(checkout: Path) -> dict[str, Any]:
    return {
        "number": 123,
        "head_sha": git(checkout, "rev-parse", "HEAD"),
        "head_ref": "triage/123",
        "base_sha": git(checkout, "rev-parse", "master"),
        "base_ref": "master",
        "conflicting": True,
        "cross_repository": False,
        "author": "mlflow-app",
        "author_is_bot": True,
    }


def save_patch(checkout: Path, tree: str) -> None:
    (checkout.parent / "fix.patch").write_text(git(checkout, "diff", tree) + "\n")
    git(checkout, "reset", "--hard", "HEAD")


def test_push_merge_and_patch(
    cli: ModuleType,
    checkout: Path,
    context: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote = tmp_path / "remote.git"
    git(tmp_path, "clone", "--bare", checkout, remote)
    git(checkout, "config", f"url.{remote}.insteadOf", f"https://github.com/{cli.REPO}.git")
    gh = tmp_path / "gh"
    gh.write_text('#!/bin/sh\necho "$*" >> "$PR_CHECKOUT/../gh-calls"\n')
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("RUN_URL", "https://example.com/run")

    tree, conflicts = cli.prepare_merge(checkout, context)
    assert conflicts == ["mlflow/conflict.py"]
    assert "<<<<<<<" in (checkout / "mlflow/conflict.py").read_text()
    (checkout / "mlflow/conflict.py").write_text("resolved\n")
    (checkout / "mlflow/implementation.py").write_text("fixed\n")
    save_patch(checkout, tree)
    assert cli.plan_actions(MERGE_PLAN) == ["merge_base", "patch"]
    new_head = cli.patch_action(context, MERGE_PLAN, dry_run=False, out_dir=tmp_path)

    branch = context["head_ref"]
    assert git(remote, "rev-parse", branch) == new_head
    assert git(remote, "log", "-1", "--format=%P", branch).split() == [
        context["head_sha"],
        context["base_sha"],
    ]
    assert git(remote, "show", f"{branch}:mlflow/conflict.py") == "resolved"
    assert git(remote, "show", f"{branch}:mlflow/implementation.py") == "fixed"
    assert git(remote, "diff", "master", branch, "--", "pyproject.toml") == ""
    assert (tmp_path / "gh-calls").read_text().splitlines() == [
        f"api repos/{cli.REPO}/issues/123/comments -f body=/review"
    ]


@pytest.mark.parametrize(
    ("edits", "error"),
    [
        ({"mlflow/implementation.py": "fixed\n"}, "conflict"),
        (
            {"mlflow/conflict.py": "resolved\n", "pyproject.toml": "# tampered\n"},
            "outside patch-paths",
        ),
        (
            {
                "mlflow/conflict.py": "resolved\n",
                "tests/test_impl.py": "def test_impl(): pytest.skip()\n",
            },
            "skips or xfails",
        ),
    ],
)
def test_reject_unsafe_merge_patch(
    cli: ModuleType,
    checkout: Path,
    context: dict[str, Any],
    tmp_path: Path,
    edits: dict[str, str],
    error: str,
) -> None:
    tree, _ = cli.prepare_merge(checkout, context)
    for path, content in edits.items():
        (checkout / path).write_text(content)
    save_patch(checkout, tree)
    with pytest.raises(ValueError, match=error):
        cli.patch_action(context, MERGE_PLAN, dry_run=True, out_dir=tmp_path)


def test_prepare_merge_for_old_pr_in_shallow_checkout(
    cli: ModuleType, checkout: Path, context: dict[str, Any], tmp_path: Path
) -> None:
    # Advance master by 600 commits without spawning one Git process per commit.
    commit = (
        "commit refs/heads/master\ncommitter Test <test@example.com> 1700000000 +0000\ndata 0\n\n"
    )
    subprocess.run(
        ["git", "-C", checkout, "fast-import", "--quiet"],
        input=commit + f"from {context['base_sha']}\n" + commit * 599,
        text=True,
        check=True,
    )
    context["base_sha"] = git(checkout, "rev-parse", "master")
    shallow = tmp_path / "shallow"
    git(checkout, "config", "uploadpack.allowFilter", "true")
    git(tmp_path, "clone", "--depth=1", "-b", context["head_ref"], checkout.as_uri(), shallow)
    assert git(shallow, "rev-parse", "--is-shallow-repository") == "true"
    _, conflicts = cli.prepare_merge(shallow, context)
    assert conflicts == ["mlflow/conflict.py"]


def test_reject_modify_delete_conflict(
    cli: ModuleType, checkout: Path, context: dict[str, Any]
) -> None:
    git(checkout, "rm", "mlflow/conflict.py")
    git(checkout, "commit", "-m", "Delete file modified upstream")
    context["head_sha"] = git(checkout, "rev-parse", "HEAD")
    with pytest.raises(ValueError, match="Unsupported merge conflict"):
        cli.prepare_merge(checkout, context)


@pytest.mark.parametrize("keep_unique", [True, False])
def test_preserve_tests_in_merge_conflict(
    cli: ModuleType, checkout: Path, context: dict[str, Any], tmp_path: Path, keep_unique: bool
) -> None:
    path = checkout / "tests/test_impl.py"
    shared = "def test_impl():\n"
    unique = "def test_unique(): pass\n"
    git(checkout, "checkout", "master")
    path.write_text(f"# upstream\n{shared}    assert 2\n{unique}")
    git(checkout, "commit", "-am", "Update tests upstream")
    context["base_sha"] = git(checkout, "rev-parse", "HEAD")
    git(checkout, "checkout", "--detach", context["head_sha"])
    path.write_text(f"# PR\n{shared}    assert 1\n")
    git(checkout, "commit", "-am", "Update test on PR")
    context["head_sha"] = git(checkout, "rev-parse", "HEAD")

    tree, _ = cli.prepare_merge(checkout, context)
    assert path.read_text().count(shared) == 2
    (checkout / "mlflow/conflict.py").write_text("resolved\n")
    path.write_text(f"{shared}    assert 1\n    assert 2\n" + (unique if keep_unique else ""))
    save_patch(checkout, tree)
    if keep_unique:
        cli.patch_action(context, MERGE_PLAN, dry_run=True, out_dir=tmp_path)
    else:
        with pytest.raises(ValueError, match="removes tests.*test_unique"):
            cli.patch_action(context, MERGE_PLAN, dry_run=True, out_dir=tmp_path)


@pytest.mark.parametrize("merge_base", [False, True])
def test_preview_patch(
    cli: ModuleType, checkout: Path, context: dict[str, Any], tmp_path: Path, merge_base: bool
) -> None:
    git(checkout, "checkout", "master", "--", "mlflow/conflict.py")
    git(checkout, "commit", "-m", "Match upstream")
    context["head_sha"] = git(checkout, "rev-parse", "HEAD")
    context["conflicting"] = False
    tree = cli.prepare_merge(checkout, context)[0] if merge_base else "HEAD"
    (checkout / "mlflow/implementation.py").write_text("fixed\n")
    save_patch(checkout, tree)
    cli.patch_action(
        context,
        {**MERGE_PLAN, "merge_base": merge_base},
        dry_run=True,
        out_dir=tmp_path,
    )
    assert git(checkout, "rev-parse", "HEAD") == context["head_sha"]
    assert git(checkout, "diff", "--cached", tree, "--name-only") == "mlflow/implementation.py"
    assert "Would push" in (tmp_path / "summary").read_text()


def test_read_history_ignores_old_and_untrusted_comments(cli: ModuleType) -> None:
    comments = [
        {"author": BOT, "body": "<!-- repair-ledger -->\n"},
        {"author": BOT, "body": "<!-- repair-history -->\n"},
        {"author": BOT, "body": f"Quoted marker\n{cli.HISTORY_MARKER}\n"},
        {"author": {**BOT, "__typename": "User"}, "body": f"{cli.HISTORY_MARKER}\n"},
        {"author": {**BOT, "login": "other-bot"}, "body": f"{cli.HISTORY_MARKER}\n"},
    ]
    pr = {"id": "pr", "comments": {"nodes": comments, "pageInfo": {"hasNextPage": False}}}
    assert cli.read_history(pr) == (None, {})


def test_force_only_bypasses_duplicate_check(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = {cli.context_hash(CONTEXT): {"run_url": "original"}}
    monkeypatch.delenv("REPAIR_FORCE", raising=False)
    assert cli.skip_reason(CONTEXT, history) == "context already processed: original"

    monkeypatch.setenv("REPAIR_FORCE", "true")
    assert cli.skip_reason(CONTEXT, history) is None
    history.update({str(i): {"run_url": str(i)} for i in range(cli.PR_BUDGET - 1)})
    assert "budget exhausted" in cli.skip_reason(CONTEXT, history)


@pytest.mark.parametrize(
    ("elapsed", "attempts", "expected"),
    [
        (timedelta(hours=8, seconds=-1), 1, "context already processed: original"),
        (timedelta(hours=8), 1, None),
        (timedelta(hours=8), 5, "PR budget exhausted (5 attempts)"),
    ],
)
def test_no_action_cooldown(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    elapsed: timedelta,
    attempts: int,
    expected: str | None,
) -> None:
    monkeypatch.delenv("REPAIR_FORCE", raising=False)
    recorded_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = Mock(wraps=datetime, now=Mock(return_value=recorded_at + elapsed))
    monkeypatch.setattr(cli, "datetime", clock)
    entry = {
        "run_url": "original",
        "recorded_at": recorded_at.isoformat(),
        "base_sha": "old",
        "actions": [],
    }
    history = {cli.context_hash(CONTEXT): entry}
    history.update({str(i): {} for i in range(attempts - 1)})
    assert cli.skip_reason(CONTEXT, history) == expected
    clock.now.assert_called_once_with(timezone.utc)
    clock.fromisoformat.assert_called_once_with(entry["recorded_at"])


@pytest.mark.parametrize(
    "previous",
    [
        {"base_sha": "tip", "actions": []},
        {"actions": []},
        {"base_sha": "old", "actions": ["rerun"]},
        {"base_sha": "old", "actions": ["patch"]},
        {"base_sha": "old", "actions": ["merge_base"]},
        {"base_sha": "old", "actions": [], "replay_count": 2},
    ],
)
def test_skip_duplicate_without_checking_time(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, previous: dict[str, Any]
) -> None:
    monkeypatch.delenv("REPAIR_FORCE", raising=False)
    clock = Mock()
    monkeypatch.setattr(cli, "datetime", clock)
    history = {cli.context_hash(CONTEXT): previous | {"run_url": "original"}}
    assert cli.skip_reason(CONTEXT, history) == "context already processed: original"
    clock.now.assert_not_called()
    clock.fromisoformat.assert_not_called()


def test_no_action_retries_leave_budget_for_new_failures(
    cli: ModuleType, args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REPAIR_FORCE", raising=False)
    monkeypatch.setenv("REPAIR_OUTCOME", "success")
    comment = {
        "id": "comment",
        "author": BOT,
        "body": f"{cli.HISTORY_MARKER}\n```json\n{{}}\n```",
    }
    pr = {"id": "pr", "comments": {"nodes": [comment], "pageInfo": {"hasNextPage": False}}}
    fetch = Mock(return_value=pr)
    graphql = Mock()
    monkeypatch.setattr(cli, "fetch_pr_comments", fetch)
    monkeypatch.setattr(cli, "graphql", graphql)
    args.result_path.write_text(json.dumps({"actions": [], "head_after": CONTEXT["head_sha"]}))
    history: dict[str, Any] = {}
    for retries, base in enumerate(("first", "second", "third")):
        context = CONTEXT | {"base_sha": base}
        assert cli.skip_reason(context, history) is None
        args.context_path.write_text(json.dumps(context))
        args.run_url = f"run-{base}"
        assert cli.record(args) == 0
        comment["body"] = graphql.call_args_list[-2].kwargs["body"]
        _, history = cli.read_history(pr)
        entry = history[cli.context_hash(context)]
        assert entry["replay_count"] == retries
        entry["recorded_at"] = "2020-01-01T00:00:00+00:00"

    assert fetch.call_count == 3
    assert graphql.call_count == 6
    assert len(history) == 3
    assert cli.skip_reason(CONTEXT, history) == "context already processed: run-third"
    assert cli.skip_reason(CONTEXT | {"head_sha": "new"}, history) is None
    new_failure = CONTEXT | {"failed_runs": [{"run_id": 4, "job_runs": []}]}
    assert cli.skip_reason(new_failure, history) is None


@pytest.mark.parametrize(
    ("dry_run", "outcome"), [(False, "success"), (False, "failure"), (True, "success")]
)
def test_record_replay_preserves_previous_run(
    cli: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry_run: bool, outcome: str
) -> None:
    monkeypatch.setenv("REPAIR_FORCE", "true")
    monkeypatch.setenv("REPAIR_OUTCOME", outcome)
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    context_path = tmp_path / "context.json"
    context_path.write_text(json.dumps(CONTEXT))
    key = cli.context_hash(CONTEXT)
    previous = {
        "run_url": "original",
        "recorded_at": "2026-01-01T00:00:00+00:00",
        "head_sha": "abc",
        "head_after": None,
        "actions": ["rerun"],
        "run_ids": [1],
        "rationale": "Transient failure",
        "outcome": "failure",
    }
    history = {key: previous}
    comment = {
        "id": "comment",
        "author": BOT,
        "body": f"{cli.HISTORY_MARKER}\n```json\n{json.dumps(history)}\n```",
    }
    pr = {"id": "pr", "comments": {"nodes": [comment], "pageInfo": {"hasNextPage": False}}}
    fetch = Mock(return_value=pr)
    graphql = Mock()
    monkeypatch.setattr(cli, "fetch_pr_comments", fetch)
    monkeypatch.setattr(cli, "graphql", graphql)
    result = {
        "actions": ["merge_base", "patch"],
        "head_after": "def" if outcome == "success" else None,
        "rationale": "See `f`\n```\n</details>\n@someone | extra |",
        "run_ids": [],
    }
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(result))
    args = argparse.Namespace(
        context_path=context_path, result_path=result_path, run_url="replay", dry_run=dry_run
    )
    assert cli.record(args) == 0
    fetch.assert_called_once_with(123)
    if dry_run:
        graphql.assert_not_called()
        body = summary.read_text()
    else:
        assert graphql.call_count == 2
        assert graphql.call_args_list[0].kwargs["id"] == "comment"
        body = graphql.call_args_list[0].kwargs["body"]
    assert "| `rerun` | failure | [View run](original)" in body
    assert f"| `merge_base` + `patch` | {outcome} | [View run](replay)" in body
    if outcome == "success":
        assert "/commits/abc) | [`def`]" in body
    assert body.count("```") == 2
    assert body.count("</details>") == 1
    assert "@someone" not in body
    comment["body"] = body
    _, updated = cli.read_history(pr)
    assert len(updated) == 2
    assert updated["original"] == previous
    assert updated[key]["base_sha"] == CONTEXT["base_sha"]
    assert updated[key].items() >= result.items()
    monkeypatch.setenv("REPAIR_FORCE", "false")
    assert cli.skip_reason(CONTEXT, updated) == "context already processed: replay"


@pytest.mark.parametrize("login", ["mlflow-app", "mlflow-app[bot]"])
def test_read_history_trusts_app(cli: ModuleType, login: str) -> None:
    comment = {
        "id": "comment",
        "author": {**BOT, "login": login},
        "body": f"{cli.HISTORY_MARKER}\n```json\n{{}}\n```",
    }
    pr = {"id": "pr", "comments": {"nodes": [comment], "pageInfo": {"hasNextPage": False}}}
    assert cli.read_history(pr) == ("comment", {})
