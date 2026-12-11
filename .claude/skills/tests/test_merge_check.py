import importlib.util
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "merge-check/scripts/merge.py"


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv("GITHUB_REPOSITORY", "mlflow/mlflow")
    monkeypatch.setenv("MODEL", "opus")
    monkeypatch.setenv("EFFORT", "medium")
    spec = importlib.util.spec_from_file_location("merge_check", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("reviewed_head", "revoked"), [("old", False), ("current", True)])
def test_approval_is_scoped_to_commit(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, reviewed_head: str, revoked: bool
) -> None:
    copilot = {"login": cli.COPILOT}
    reviews = [
        {"user": {"login": "mlflow-review[bot]"}, "commit_id": "current", "state": "APPROVED"},
        {
            "user": copilot,
            "commit_id": "current",
            "state": "COMMENTED",
            "body": "### 🟢 Approval recommended",
        },
        {"user": copilot, "commit_id": reviewed_head, "state": "CHANGES_REQUESTED"},
    ]
    gh = Mock(return_value=json.dumps([reviews]))
    monkeypatch.setattr(cli, "gh", gh)

    assert cli.missing_approvals(123, "current") == ([cli.COPILOT] if revoked else [])
    gh.assert_called_once_with(
        "api", "--paginate", "--slurp", "repos/mlflow/mlflow/pulls/123/reviews?per_page=100"
    )


def test_candidate_survives_base_advance(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PR_NUMBERS", "123")
    pr = {
        "number": 123,
        "isCrossRepository": True,
        "baseRefName": "master",
        "baseRefOid": "base",
        "headRefOid": "head",
        "title": "Title",
        "body": "Body",
    }
    candidate = cli.candidate(pr)
    assert candidate is not None
    assert cli.candidate(pr | {"baseRefOid": "new-base"}) == candidate
    assert cli.candidate(pr | {"headRefOid": "new-head"}) != candidate
    assert cli.candidate(pr | {"baseRefName": "release"}) != candidate


@pytest.mark.parametrize("name", ["MODEL", "EFFORT"])
def test_candidate_changes_with_agent_settings(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("PR_NUMBERS", "123")
    pr = {
        "number": 123,
        "isCrossRepository": True,
        "baseRefName": "master",
        "headRefOid": "head",
        "title": "Title",
        "body": "Body",
    }
    candidate = cli.candidate(pr)
    monkeypatch.setenv(name, "other")
    assert cli.candidate(pr) != candidate


@pytest.mark.parametrize(
    ("branch", "body", "eligible"),
    [
        ("triage/issue-456", "Closes #456", True),
        ("triage/issue-xc181db6884d1", "Relates to N/A", False),
        ("triage/issue-456", "Closes mlflow/internal#286", False),
    ],
)
def test_candidate_excludes_internal_issue_fixes(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, branch: str, body: str, eligible: bool
) -> None:
    monkeypatch.setenv("BASE_BRANCH", "master")
    monkeypatch.delenv("PR_NUMBERS", raising=False)
    issue = {"number": 456, "title": "Issue", "body": "Details"}
    gh = Mock(return_value=json.dumps(issue))
    missing_approvals = Mock(return_value=[])
    monkeypatch.setattr(cli, "gh", gh)
    monkeypatch.setattr(cli, "missing_approvals", missing_approvals)
    pr = {
        "number": 123,
        "state": "OPEN",
        "isDraft": False,
        "author": {"login": "app/mlflow-app"},
        "isCrossRepository": False,
        "headRefName": branch,
        "headRefOid": "head",
        "baseRefName": "master",
        "title": "Title",
        "body": body,
    }

    assert (cli.candidate(pr) is not None) == eligible
    if eligible:
        missing_approvals.assert_called_once_with(123, "head")
        gh.assert_called_once()
    else:
        missing_approvals.assert_not_called()
        gh.assert_not_called()


RUN = {"id": 7, "head_branch": "master", "head_repository_id": 1, "repository_id": 1}


@pytest.mark.parametrize(
    ("expired", "run", "expected"),
    [
        (False, RUN, 7),
        (True, RUN, None),
        (False, None, None),
        (False, RUN | {"head_branch": "other"}, None),
        (False, RUN | {"head_repository_id": 2}, None),
    ],
)
def test_assessed_run_requires_live_artifact_from_this_branch(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    expired: bool,
    run: dict[str, int | str] | None,
    expected: int | None,
) -> None:
    monkeypatch.setenv("GITHUB_REF_NAME", "master")
    artifacts = {"artifacts": [{"expired": expired, "workflow_run": run}]}
    gh = Mock(return_value=json.dumps(artifacts))
    monkeypatch.setattr(cli, "gh", gh)

    assert cli.assessed_run("merge-verdict-123-head-key") == expected
    gh.assert_called_once_with(
        "api", "repos/mlflow/mlflow/actions/artifacts?name=merge-verdict-123-head-key&per_page=100"
    )


@pytest.mark.parametrize(("event", "kept"), [("schedule", False), ("workflow_dispatch", True)])
def test_collect_skips_assessed_revision_on_schedule(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    event: str,
    kept: bool,
) -> None:
    summary = tmp_path / "summary.md"
    output = tmp_path / "output.txt"
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    entry = {"number": 123, "head": "head", "name": "merge-verdict-123-head-key"}
    pr = {"number": 123}
    pulls = Mock(return_value=[pr])
    candidate = Mock(return_value=entry)
    assessed_run = Mock(return_value=7)
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "candidate", candidate)
    monkeypatch.setattr(cli, "assessed_run", assessed_run)

    cli.collect()

    pulls.assert_called_once_with([])
    candidate.assert_called_once_with(pr)
    assert json.loads(output.read_text().removeprefix("candidates=")) == ([entry] if kept else [])
    if kept:
        assessed_run.assert_not_called()
    else:
        assessed_run.assert_called_once_with(entry["name"])
        assert "actions/runs/7" in summary.read_text()


@pytest.mark.parametrize(
    ("dry_run", "requested", "expected"),
    [("true", "", 3), ("true", "1,2,3,4,5", 5), ("false", "", 5), ("", "", 5)],
)
def test_collect_samples_unrequested_dry_run(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dry_run: str,
    requested: str,
    expected: int,
) -> None:
    output = tmp_path / "output.txt"
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("DRY_RUN", dry_run)
    monkeypatch.setenv("PR_NUMBERS", requested)
    pulls = Mock(return_value=[{"number": n} for n in range(1, 6)])
    candidate = Mock(side_effect=lambda pr: {"number": pr["number"], "head": "head", "name": "n"})
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "candidate", candidate)

    cli.collect()

    pulls.assert_called_once_with(requested.split(",") if requested else [])
    assert candidate.call_count == expected
    assert len(json.loads(output.read_text().removeprefix("candidates="))) == expected
