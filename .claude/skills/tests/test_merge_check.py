import importlib.util
import json
import subprocess
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, call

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


def test_candidate_survives_base_advance(cli: ModuleType) -> None:
    pr = {
        "number": 123,
        "isCrossRepository": True,
        "baseRefName": "master",
        "baseRefOid": "base",
        "headRefOid": "head",
        "title": "Title",
        "body": "Body",
    }
    candidate = cli.candidate(pr, requested=True)
    assert candidate is not None
    assert cli.candidate(pr | {"baseRefOid": "new-base"}, requested=True) == candidate
    assert cli.candidate(pr | {"headRefOid": "new-head"}, requested=True) != candidate
    assert cli.candidate(pr | {"baseRefName": "release"}, requested=True) != candidate


@pytest.mark.parametrize(
    ("name", "value"), [("MODEL", "other"), ("EFFORT", "high"), ("AUTO_MERGE", "true")]
)
def test_candidate_changes_with_run_settings(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    pr = {
        "number": 123,
        "isCrossRepository": True,
        "baseRefName": "master",
        "headRefOid": "head",
        "title": "Title",
        "body": "Body",
    }
    candidate = cli.candidate(pr, requested=True)
    monkeypatch.setenv(name, value)
    assert cli.candidate(pr, requested=True) != candidate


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
    candidate.assert_called_once_with(pr, requested=False)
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
    candidate = Mock(
        side_effect=lambda pr, *, requested: {"number": pr["number"], "head": "head", "name": "n"}
    )
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "candidate", candidate)

    cli.collect()

    pulls.assert_called_once_with(requested.split(",") if requested else [])
    assert candidate.call_count == expected
    assert len(json.loads(output.read_text().removeprefix("candidates="))) == expected


def test_publish_selects_only_positive_verdicts(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entries = [{"number": n, "head": "head", "name": f"merge-verdict-{n}.json"} for n in (1, 2, 3)]
    monkeypatch.setenv("CANDIDATES", json.dumps(entries))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    directory = tmp_path / "verdicts"
    directory.mkdir()
    for entry, merge in zip(entries[:2], [True, False], strict=True):
        (directory / str(entry["name"])).write_text(json.dumps({"merge": merge, "rationale": "OK"}))

    cli.publish()

    assert json.loads((tmp_path / "output").read_text().removeprefix("approved=")) == entries[:1]
    summary = (tmp_path / "summary").read_text()
    assert "Auto-merge is disabled" in summary
    assert "merge: false" in summary
    assert "No verdict available" in summary


@pytest.mark.parametrize(
    ("change", "missing", "status"),
    [
        ({}, [], "Requested auto-merge"),
        ({"headRefOid": "new"}, [], "stale"),
        ({"title": "changed"}, [], "stale"),
        ({"isCrossRepository": True}, [], "ineligible"),
        ({"isDraft": True}, [], "ineligible"),
        ({"state": "CLOSED"}, [], "ineligible"),
        ({}, ["mlflow-review[bot]"], "ineligible"),
        ({"autoMergeRequest": {"enabledAt": "2026-12-11T00:00:00Z"}}, [], "already enabled"),
    ],
)
def test_auto_merge_rechecks_eligibility_even_for_requested_pr(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    change: dict[str, str | bool | dict[str, str]],
    missing: list[str],
    status: str,
) -> None:
    monkeypatch.setenv("PR_NUMBERS", "123")
    monkeypatch.setenv("BASE_BRANCH", "master")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    pr = {
        "number": 123,
        "state": "OPEN",
        "isDraft": False,
        "isCrossRepository": False,
        "author": {"login": "app/mlflow-app"},
        "headRefName": "triage/issue-456",
        "headRefOid": "head",
        "baseRefName": "master",
        "title": "Title",
        "body": "Body",
        "autoMergeRequest": None,
    }
    issue = call("issue", "view", "456", "--repo", cli.REPO, "--json", "number,title,body")
    gh = Mock(return_value=b"{}")
    monkeypatch.setattr(cli, "gh", gh)
    monkeypatch.setenv("APPROVED", json.dumps([cli.candidate(pr, requested=True)]))
    gh.assert_called_once_with(*issue.args)
    gh.reset_mock()
    pulls = Mock(return_value=[pr | change])
    approvals = Mock(return_value=missing)
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "missing_approvals", approvals)

    cli.enable_auto_merge()

    pulls.assert_called_once_with(["123"])
    if change.keys() & {"isCrossRepository", "isDraft", "state"}:
        approvals.assert_not_called()
    else:
        approvals.assert_called_once_with(123, change.get("headRefOid", "head"))
    expected = [] if status == "ineligible" else [issue]
    if status == "Requested auto-merge":
        expected.append(
            call(
                "pr",
                "merge",
                "123",
                "--repo",
                cli.REPO,
                "--auto",
                "--squash",
                "--match-head-commit",
                "head",
            )
        )
    assert gh.call_args_list == expected
    assert status in (tmp_path / "summary").read_text()


def test_auto_merge_continues_after_github_failure(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entries = [{"number": n, "head": "head", "name": f"merge-verdict-{n}"} for n in (1, 2)]
    monkeypatch.setenv("APPROVED", json.dumps(entries))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    pulls = Mock(return_value=[{"autoMergeRequest": None}])
    candidate = Mock(side_effect=entries)
    gh = Mock(side_effect=[subprocess.CalledProcessError(1, "gh"), b""])
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "candidate", candidate)
    monkeypatch.setattr(cli, "gh", gh)

    with pytest.raises(SystemExit, match=r"Auto-merge failed for PRs \[1\]"):
        cli.enable_auto_merge()

    assert pulls.call_args_list == [call(["1"]), call(["2"])]
    assert candidate.call_count == 2
    assert gh.call_count == 2
    assert "Requested auto-merge" in (tmp_path / "summary").read_text()
