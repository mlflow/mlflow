import os
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

PLAN = {
    "rationale": "Resolve a conflict and fix a regression",
    "merge_base": True,
    "commit_message": "Fix regression",
    "run_ids": [],
}


def git(repo: Path, *args: str | Path) -> str:
    return subprocess.check_output(["git", "-C", repo, *args], text=True).rstrip("\n")


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo = tmp_path / "pr"
    monkeypatch.setenv("PR_CHECKOUT", str(repo))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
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


def test_push_merge_and_fix(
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
    new_head = cli.fix_action(context, PLAN, dry_run=False, out_dir=tmp_path)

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
        cli.fix_action(context, PLAN, dry_run=True, out_dir=tmp_path)


def test_reject_modify_delete_conflict(
    cli: ModuleType, checkout: Path, context: dict[str, Any]
) -> None:
    git(checkout, "rm", "mlflow/conflict.py")
    git(checkout, "commit", "-m", "Delete file modified upstream")
    context["head_sha"] = git(checkout, "rev-parse", "HEAD")
    with pytest.raises(ValueError, match="Unsupported merge conflict"):
        cli.prepare_merge(checkout, context)


@pytest.mark.parametrize("merge_base", [False, True])
def test_preview_fix(
    cli: ModuleType, checkout: Path, context: dict[str, Any], tmp_path: Path, merge_base: bool
) -> None:
    git(checkout, "checkout", "master", "--", "mlflow/conflict.py")
    git(checkout, "commit", "-m", "Match upstream")
    context["head_sha"] = git(checkout, "rev-parse", "HEAD")
    context["conflicting"] = False
    tree = cli.prepare_merge(checkout, context)[0] if merge_base else "HEAD"
    (checkout / "mlflow/implementation.py").write_text("fixed\n")
    save_patch(checkout, tree)
    cli.fix_action(
        context,
        {**PLAN, "merge_base": merge_base},
        dry_run=True,
        out_dir=tmp_path,
    )
    assert git(checkout, "rev-parse", "HEAD") == context["head_sha"]
    assert git(checkout, "diff", "--cached", tree, "--name-only") == "mlflow/implementation.py"
    assert "Would push" in (tmp_path / "summary").read_text()
