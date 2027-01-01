import importlib.util
import json
import subprocess
from io import BytesIO
from pathlib import Path
from types import ModuleType
from unittest.mock import ANY, Mock, call
from zipfile import ZipFile

import jsonschema  # type: ignore[import-untyped]
import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "merge-check/scripts/merge.py"
SUBMITTED_AT = "2026-12-17T00:00:00Z"


def review(author: str, commit: str, body: str) -> dict[str, str]:
    return {"author": author, "commit": commit, "submitted_at": SUBMITTED_AT, "body": body}


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv("GITHUB_REPOSITORY", "mlflow/mlflow")
    monkeypatch.setenv("RUN_URL", "https://github.com/mlflow/mlflow/actions/runs/456/attempts/2")
    monkeypatch.setenv("MODEL", "opus")
    monkeypatch.setenv("EFFORT", "medium")
    spec = importlib.util.spec_from_file_location("merge_check", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("length", [500, 501])
def test_rationale_length(cli: ModuleType, length: int) -> None:
    schema = yaml.safe_load((SCRIPT.parents[1] / "payload.schema.yml").read_text())
    payload = {"merge": True, "rationale": "界" * 499 + " " * (length - 499)}
    assert jsonschema.Draft7Validator(schema).is_valid(payload) == (length == 500)
    if length == 500:
        assert cli.verdict(json.dumps(payload)) == payload
    else:
        with pytest.raises(ValueError, match="exceeds 500 characters"):
            cli.verdict(json.dumps(payload))


@pytest.mark.parametrize(
    ("state", "body", "approved"),
    [
        ("APPROVED", "", True),
        ("COMMENTED", "### 🟢 Approval recommended", False),
        ("CHANGES_REQUESTED", "", False),
    ],
)
def test_approvals_count_across_commits(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, state: str, body: str, approved: bool
) -> None:
    base = {"submitted_at": SUBMITTED_AT, "commit_id": "current"}
    copilot = base | {"user": {"login": cli.COPILOT}}
    reviews = [
        copilot | {"commit_id": "old", "state": state, "body": body},
        base | {"user": {"login": "mlflow-review[bot]"}, "state": "APPROVED"},
    ]
    gh = Mock(return_value=json.dumps([reviews]))
    monkeypatch.setattr(cli, "gh", gh)

    approvals = cli.approved_reviews(123)
    assert (cli.COPILOT in approvals) == approved
    if approved:
        assert approvals[cli.COPILOT] == review(cli.COPILOT, "old", body)
    assert approvals[cli.MLFLOW_REVIEW] == review(cli.MLFLOW_REVIEW, "current", "")
    gh.assert_called_once_with(
        "api", "--paginate", "--slurp", "repos/mlflow/mlflow/pulls/123/reviews?per_page=100"
    )


REQUESTED_PR = {
    "number": 123,
    "state": "OPEN",
    "isCrossRepository": True,
    "baseRefName": "master",
    "baseRefOid": "base",
    "headRefOid": "head",
    "title": "Title",
    "body": "Body",
    "changedFiles": 1,
}


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("APPROVED", review("mlflow-review[bot]", "head", "Latest evidence")),
        ("DISMISSED", None),
        ("COMMENTED", None),
    ],
)
def test_latest_approval_across_pages(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, state: str, expected: dict[str, str] | None
) -> None:
    earlier = {
        "user": {"login": cli.MLFLOW_REVIEW},
        "commit_id": "old",
        "submitted_at": SUBMITTED_AT,
        "state": "APPROVED",
        "body": "Earlier approval",
    }
    latest = earlier | {"commit_id": "head", "state": state, "body": "Latest evidence"}
    gh = Mock(return_value=json.dumps([[earlier], [latest]]))
    monkeypatch.setattr(cli, "gh", gh)

    assert cli.approved_reviews(123).get(cli.MLFLOW_REVIEW) == expected
    gh.assert_called_once()


@pytest.mark.parametrize("body", ["Verified\n\n<details>Evidence</details>", "", None])
def test_prepare_reuses_review_and_rejects_changed_evidence(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: str | None
) -> None:
    monkeypatch.chdir(SCRIPT.parents[4])
    monkeypatch.setenv("PR_NUMBER", "123")
    monkeypatch.setenv("PR_NUMBERS", "123")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    approvals = {cli.COPILOT: review(cli.COPILOT, "old", "Copilot review")}
    if body is not None:
        approvals[cli.MLFLOW_REVIEW] = review(cli.MLFLOW_REVIEW, "head", body)
    expected = list(approvals.values())
    monkeypatch.setattr(cli, "approved_reviews", lambda number: approvals)
    pulls = Mock(return_value=[REQUESTED_PR])
    gh = Mock(return_value=b"diff --git a/file b/file\n")
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "gh", gh)

    entry, _ = cli.candidate(REQUESTED_PR, requested=True)
    monkeypatch.setenv("ARTIFACT", entry["name"])
    cli.prepare()

    data = json.loads((tmp_path / "merge-check/input.json").read_text())
    assert data["reviews"] == expected
    assert data["head"] == "head"
    gh.assert_called_once_with(
        "api",
        "-H",
        "Accept: application/vnd.github.diff",
        "repos/mlflow/mlflow/compare/base...head",
    )
    approvals[cli.MLFLOW_REVIEW] = review(cli.MLFLOW_REVIEW, "head", "Updated evidence")
    assert cli.current_candidate() is None
    assert pulls.call_args_list == [call(["123"]), call(["123"])]


def test_candidate_survives_base_advance(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "approved_reviews", lambda number: {})
    pr = REQUESTED_PR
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
    monkeypatch.setattr(cli, "approved_reviews", lambda number: {})
    candidate = cli.candidate(REQUESTED_PR, requested=True)
    monkeypatch.setenv(name, value)
    assert cli.candidate(REQUESTED_PR, requested=True) != candidate


TRIAGE_PR = {
    "number": 123,
    "state": "OPEN",
    "reviewDecision": "APPROVED",
    "isDraft": False,
    "author": {"login": "app/mlflow-app"},
    "isCrossRepository": False,
    "headRefName": "triage/issue-456",
    "headRefOid": "head",
    "baseRefName": "master",
    "title": "Title",
    "body": "Closes #456",
}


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
    approvals = Mock(return_value={k: review(k, "head", "Approved") for k in cli.REVIEWERS})
    monkeypatch.setattr(cli, "gh", gh)
    monkeypatch.setattr(cli, "approved_reviews", approvals)
    pr = TRIAGE_PR | {"headRefName": branch, "body": body}

    assert (cli.candidate(pr) is not None) == eligible
    if eligible:
        approvals.assert_called_once_with(123)
        gh.assert_called_once()
    else:
        approvals.assert_not_called()
        gh.assert_not_called()


def test_candidate_skips_requested_changes(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BASE_BRANCH", "master")
    gh = Mock()
    monkeypatch.setattr(cli, "gh", gh)

    assert cli.candidate(TRIAGE_PR | {"reviewDecision": "CHANGES_REQUESTED"}) is None
    gh.assert_not_called()


@pytest.mark.parametrize(
    ("copilot", "mlflow_review", "eligible"),
    [("old", "head", True), ("head", "head", True), ("head", "old", False)],
)
def test_candidate_requires_mlflow_review_approval_of_head(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    copilot: str,
    mlflow_review: str,
    eligible: bool,
) -> None:
    monkeypatch.setenv("BASE_BRANCH", "master")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    approvals = {
        cli.COPILOT: review(cli.COPILOT, copilot, "Approved"),
        cli.MLFLOW_REVIEW: review(cli.MLFLOW_REVIEW, mlflow_review, "Approved"),
    }
    gh = Mock(side_effect=lambda cmd, *args: b'{"users": []}' if cmd == "api" else b"{}")
    get_approvals = Mock(return_value=approvals)
    monkeypatch.setattr(cli, "gh", gh)
    monkeypatch.setattr(cli, "approved_reviews", get_approvals)

    assert (cli.candidate(TRIAGE_PR) is not None) == eligible
    issue = call("issue", "view", "456", "--repo", cli.REPO, "--json", "number,title,body")
    expected = [issue] if eligible else []
    if eligible and copilot != "head":
        expected.insert(0, call("api", f"repos/{cli.REPO}/pulls/123/requested_reviewers"))
    assert gh.call_args_list == expected
    assert cli.candidate(TRIAGE_PR, requested=True) is not None
    assert get_approvals.call_args_list == [call(123), call(123)]
    assert gh.call_args_list == expected + [issue]
    if not eligible:
        summary = (tmp_path / "summary").read_text()
        assert "awaits approval of this commit from mlflow-review[bot]" in summary


@pytest.mark.parametrize(
    ("requested", "eligible"),
    [
        ([], True),
        ([{"login": "octocat", "id": 1}], True),
        ([{"login": "Copilot", "id": 175728472}], False),
    ],
)
def test_candidate_waits_for_requested_copilot_review(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    requested: list[dict[str, str | int]],
    eligible: bool,
) -> None:
    monkeypatch.setenv("BASE_BRANCH", "master")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    approvals = {
        cli.COPILOT: review(cli.COPILOT, "old", "Approved"),
        cli.MLFLOW_REVIEW: review(cli.MLFLOW_REVIEW, "head", "Approved"),
    }
    reviewers = json.dumps({"users": requested, "teams": []}).encode()
    gh = Mock(side_effect=lambda cmd, *args: reviewers if cmd == "api" else b"{}")
    monkeypatch.setattr(cli, "gh", gh)
    monkeypatch.setattr(cli, "approved_reviews", lambda number: approvals)

    assert (cli.candidate(TRIAGE_PR) is not None) == eligible
    lookup = call("api", f"repos/{cli.REPO}/pulls/123/requested_reviewers")
    issue = call("issue", "view", "456", "--repo", cli.REPO, "--json", "number,title,body")
    assert gh.call_args_list == ([lookup, issue] if eligible else [lookup])
    if not eligible:
        summary = (tmp_path / "summary").read_text()
        assert f"awaits approval of this commit from {cli.COPILOT}" in summary


RUN = {"id": 7, "head_branch": "master", "head_repository_id": 1, "repository_id": 1}
RUN_URL = "https://github.com/mlflow/mlflow/actions/runs/7"
RUN_LINK = f"[run 7]({RUN_URL}/attempts/2)"


@pytest.mark.parametrize(
    ("expired", "run", "expected"),
    [
        (False, RUN, (RUN_LINK, 42)),
        (True, RUN, None),
        (False, None, None),
        (False, RUN | {"head_branch": "other"}, None),
        (False, RUN | {"head_repository_id": 2}, None),
    ],
)
def test_assessed_artifact_requires_live_artifact_from_this_branch(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    expired: bool,
    run: dict[str, int | str] | None,
    expected: tuple[str, int] | None,
) -> None:
    monkeypatch.setenv("GITHUB_REF_NAME", "master")
    artifact = {
        "id": 42,
        "expired": expired,
        "workflow_run": run,
        "created_at": "2026-12-01T10:05:00Z",
    }
    source = {
        "path": ".github/workflows/merge.yml",
        "event": "schedule",
        "html_url": RUN_URL,
        "run_attempt": 2,
        "run_started_at": "2026-12-01T10:00:00Z",
    }
    gh = Mock(side_effect=[json.dumps({"artifacts": [artifact]}), json.dumps(source)])
    monkeypatch.setattr(cli, "gh", gh)

    assert cli.assessed_artifact("merge-verdict-123-head-key") == expected
    calls = [
        call(
            "api",
            "repos/mlflow/mlflow/actions/artifacts?name=merge-verdict-123-head-key&per_page=100",
        )
    ]
    if expected:
        calls.append(call("api", "repos/mlflow/mlflow/actions/runs/7"))
    assert gh.call_args_list == calls


def test_artifact_run_link_after_partial_rerun(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    latest = {"html_url": RUN_URL, "run_attempt": 3, "run_started_at": "2026-12-01T11:00:00Z"}
    previous = {"html_url": RUN_URL, "run_attempt": 2, "run_started_at": "2026-12-01T10:00:00Z"}
    gh = Mock(side_effect=[json.dumps(latest), json.dumps(previous)])
    monkeypatch.setattr(cli, "gh", gh)

    assert cli.artifact_run_link(7, "2026-12-01T10:05:00Z") == RUN_LINK
    assert gh.call_args_list == [
        call("api", "repos/mlflow/mlflow/actions/runs/7"),
        call("api", "repos/mlflow/mlflow/actions/runs/7/attempts/2"),
    ]


@pytest.mark.parametrize(
    ("path", "event", "ancestry", "trusted"),
    [
        (".github/workflows/merge.yml", "schedule", "", True),
        (".github/workflows/other.yml", "schedule", "", False),
        (".github/workflows/merge.yml", "pull_request_target", "", False),
        (".github/workflows/merge.yml", "workflow_dispatch", "ahead", True),
        (".github/workflows/merge.yml", "workflow_dispatch", "diverged", False),
    ],
)
def test_trusted_run(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    event: str,
    ancestry: str,
    trusted: bool,
) -> None:
    monkeypatch.setenv("GITHUB_SHA", "base")
    run = {"path": path, "event": event, "head_sha": "source"}
    gh = Mock(side_effect=[json.dumps(run), ancestry.encode()])
    monkeypatch.setattr(cli, "gh", gh)
    assert cli.trusted_run(7) is trusted
    expected = [call("api", "repos/mlflow/mlflow/actions/runs/7")]
    if ancestry:
        expected.append(call("api", "repos/mlflow/mlflow/compare/source...base", "--jq", ".status"))
    assert gh.call_args_list == expected


CandidateFields = dict[str, str | int]


def outputs(path: Path) -> dict[str, list[dict[str, str | int | CandidateFields]]]:
    return {
        name: json.loads(value)
        for name, value in (line.split("=", 1) for line in path.read_text().splitlines())
    }


@pytest.mark.parametrize(
    ("event", "live", "assess_again", "use_cache"),
    [
        ("schedule", False, False, True),
        ("schedule", True, False, True),
        ("workflow_dispatch", True, True, False),
    ],
)
def test_collect_cached_verdict(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    event: str,
    live: bool,
    assess_again: bool,
    use_cache: bool,
) -> None:
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("AUTO_MERGE", str(live).lower())
    entry = {"number": 123, "head": "head", "name": "merge-verdict-123-head-key"}
    pr = {"number": 123}
    pulls = Mock(return_value=[pr])
    candidate = Mock(return_value=(entry, "Review evidence"))
    artifact = Mock(return_value=(RUN_LINK, 42))
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "candidate", candidate)
    monkeypatch.setattr(cli, "assessed_artifact", artifact)

    cli.collect()

    pulls.assert_called_once_with([])
    candidate.assert_called_once_with(pr, requested=False)
    assert outputs(output) == {
        "candidates": [entry] if assess_again else [],
        "cached_verdicts": [{"candidate": entry, "artifact_id": 42}] if use_cache else [],
    }
    if event == "schedule":
        artifact.assert_called_once_with(entry["name"])
        assert RUN_LINK in (tmp_path / "summary").read_text()
    else:
        artifact.assert_not_called()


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
        side_effect=lambda pr, *, requested: (
            {"number": pr["number"], "head": "head", "name": "n"},
            None,
        )
    )
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "candidate", candidate)

    cli.collect()

    pulls.assert_called_once_with(requested.split(",") if requested else [])
    assert candidate.call_count == expected
    assert len(outputs(output)["candidates"]) == expected


@pytest.mark.parametrize(
    ("fresh_merge", "cached_merge"), [(True, False), (False, True), (False, False), (True, True)]
)
def test_auto_merge_summarizes_all_verdicts_and_only_submits_positives(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fresh_merge: bool,
    cached_merge: bool,
) -> None:
    entries = [{"number": n, "head": "head", "name": f"merge-verdict-{n}"} for n in (1, 2, 3)]
    retry = {"number": 4, "head": "old", "name": "merge-verdict-4"}
    monkeypatch.setenv("CACHED_VERDICTS", json.dumps([{"candidate": retry, "artifact_id": 42}]))
    raw = json.dumps({"merge": cached_merge, "rationale": "Cached rationale"}).encode()
    zipped = BytesIO()
    with ZipFile(zipped, "w") as archive:
        archive.writestr(f"{retry['name']}.json", raw)
    monkeypatch.setenv("ARTIFACT_TOKEN", "read-only")
    gh = Mock(return_value=zipped.getvalue())
    monkeypatch.setattr(cli, "gh", gh)
    monkeypatch.setenv("CANDIDATES", json.dumps(entries))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("AUTO_MERGE", "false")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    directory = tmp_path / "verdicts"
    directory.mkdir()
    for entry, merge in zip(entries[:2], [fresh_merge, False], strict=True):
        (directory / f"{entry['name']}.json").write_text(
            json.dumps({"merge": merge, "rationale": "OK"})
        )

    submit = Mock(return_value="Would submit the assessed commit to the merge queue.")
    monkeypatch.setattr(cli, "enable_auto_merge", submit)
    cli.auto_merge()

    assert submit.call_args_list == ([call(entries[0], "OK")] if fresh_merge else []) + (
        [call(retry, "Cached rationale")] if cached_merge else []
    )
    gh.assert_called_once_with(
        "api", "repos/mlflow/mlflow/actions/artifacts/42/zip", token="read-only"
    )
    summary = (tmp_path / "summary").read_text()
    assert "Auto-merge is disabled" in summary
    assert "merge: false" in summary
    assert "No verdict available" in summary


@pytest.mark.parametrize(
    ("change", "missing", "status"),
    [
        ({}, [], "Enabled auto-merge"),
        ({"mergeStateStatus": "BLOCKED"}, [], "Enabled auto-merge"),
        ({"reviewDecision": "CHANGES_REQUESTED"}, [], "ineligible"),
        ({"mergeStateStatus": "BLOCKED"}, ["mlflow-review[bot]"], "ineligible"),
        ({"mergeStateStatus": "DIRTY"}, [], "Waiting"),
        ({"mergeStateStatus": "UNKNOWN"}, [], "Waiting"),
        ({"headRefOid": "new"}, [], "ineligible"),
        ({"title": "changed"}, [], "stale"),
        ({"isCrossRepository": True}, [], "ineligible"),
        ({"isDraft": True}, [], "ineligible"),
        ({"state": "CLOSED"}, [], "ineligible"),
        ({}, ["mlflow-review[bot]"], "ineligible"),
        ({"autoMergeRequest": {"enabledAt": "2026-12-11T00:00:00Z"}}, [], "already enabled"),
    ],
)
@pytest.mark.parametrize("live", [False, True])
def test_auto_merge_rechecks_eligibility_even_for_requested_pr(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    change: dict[str, str | bool | dict[str, str]],
    missing: list[str],
    status: str,
    live: bool,
) -> None:
    monkeypatch.setenv("AUTO_MERGE", str(live).lower())
    monkeypatch.setenv("PR_NUMBERS", "123")
    monkeypatch.setenv("BASE_BRANCH", "master")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    head = "0123456789abcdef0123456789abcdef01234567"
    pr = {
        "number": 123,
        "id": "PR_123",
        "mergeStateStatus": "CLEAN",
        "reviewDecision": "APPROVED",
        "state": "OPEN",
        "isDraft": False,
        "isCrossRepository": False,
        "author": {"login": "app/mlflow-app"},
        "headRefName": "triage/issue-456",
        "headRefOid": head,
        "baseRefName": "master",
        "title": "Title",
        "body": "Body",
        "autoMergeRequest": None,
    }
    issue = call("issue", "view", "456", "--repo", cli.REPO, "--json", "number,title,body")
    queue = {"data": {"node": {"isInMergeQueue": False, "timelineItems": {"nodes": []}}}}
    replies = {"issue": b"{}", "api": json.dumps(queue).encode(), "pr": b""}
    gh = Mock(
        side_effect=lambda cmd, *args, **kwargs: (
            b'{"users": []}'
            if cmd == "api" and args[0].endswith("/requested_reviewers")
            else replies[cmd]
        )
    )
    monkeypatch.setattr(cli, "gh", gh)
    approved = {
        cli.COPILOT: review(cli.COPILOT, "old", "Approved"),
        cli.MLFLOW_REVIEW: review(cli.MLFLOW_REVIEW, head, "Approved"),
    }
    monkeypatch.setattr(cli, "approved_reviews", lambda number: approved)
    entry, _ = cli.candidate(pr, requested=True)
    monkeypatch.setenv("CANDIDATES", json.dumps([entry]))
    monkeypatch.setenv("CACHED_VERDICTS", "[]")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    verdicts = tmp_path / "verdicts"
    verdicts.mkdir()
    (verdicts / f"{entry['name']}.json").write_text(
        json.dumps({"merge": True, "rationale": "Small fix.\nCovers <input> and @example."})
    )
    gh.assert_called_once_with(*issue.args)
    gh.reset_mock()
    pulls = Mock(return_value=[pr | change])
    approvals = Mock(return_value={k: v for k, v in approved.items() if k not in missing})
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "approved_reviews", approvals)

    cli.auto_merge()

    pulls.assert_called_once_with(["123"])
    if change.keys() & {"isCrossRepository", "isDraft", "state", "reviewDecision"}:
        approvals.assert_not_called()
    else:
        approvals.assert_called_once_with(123)
    expected = (
        []
        if status == "ineligible"
        else [call("api", f"repos/{cli.REPO}/pulls/123/requested_reviewers"), issue]
    )
    if status == "Enabled auto-merge":
        expected.append(
            call("api", "graphql", "-f", "id=PR_123", "-f", f"query={cli.QUEUE_STATUS_QUERY}")
        )
        if live:
            expected += [
                call(
                    "pr", "merge", "123", "--repo", cli.REPO, "--auto", "--match-head-commit", head
                ),
                call(
                    "pr",
                    "comment",
                    "123",
                    "--repo",
                    cli.REPO,
                    "--body-file",
                    "-",
                    stdin=ANY,
                ),
            ]
            body = gh.call_args_list[-1].kwargs["stdin"].decode()
            assert body == (
                f"✅ Enabled auto-merge for {head} ([workflow run]"
                "(https://github.com/mlflow/mlflow/actions/runs/456/attempts/2?pr=123)).\n\n"
                "<p>Small fix.<br>Covers &lt;input&gt; and &#64;example.</p>"
            )
        else:
            status = "Would enable auto-merge"
    assert gh.call_args_list == expected
    assert status in (tmp_path / "summary").read_text()


@pytest.mark.parametrize(
    ("queued", "latest_events", "status"),
    [
        (True, [], "Already in"),
        (False, [{"beforeCommit": {"oid": "head"}}], "was removed"),
        (False, [{"__typename": "AutoMergeDisabledEvent"}], "was disabled"),
        (False, [{"__typename": "PullRequestCommit"}], "Would enable"),
    ],
)
def test_scheduled_retry_respects_queue_state(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    queued: bool,
    latest_events: list[dict[str, str | dict[str, str]]],
    status: str,
) -> None:
    entry = {"number": 1, "head": "head", "name": "verdict"}
    pr = {"id": "PR_1", "autoMergeRequest": None, "mergeStateStatus": "CLEAN"}
    pulls = Mock(return_value=[pr])
    candidate = Mock(return_value=(entry, None))
    queue = {"isInMergeQueue": queued, "timelineItems": {"nodes": latest_events}}
    gh = Mock(return_value=json.dumps({"data": {"node": queue}}))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("AUTO_MERGE", "false")
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "candidate", candidate)
    monkeypatch.setattr(cli, "gh", gh)

    assert status in cli.enable_auto_merge(entry, "Small fix.")
    pulls.assert_called_once_with(["1"])
    candidate.assert_called_once_with(pr)
    gh.assert_called_once_with(
        "api", "graphql", "-f", "id=PR_1", "-f", f"query={cli.QUEUE_STATUS_QUERY}"
    )


@pytest.mark.parametrize("outcome", ["merge_error", "comment_error"])
def test_auto_merge_reports_enable_and_comment_failures(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str
) -> None:
    monkeypatch.setenv("AUTO_MERGE", "true")
    entry = {"number": 1, "head": "head", "name": "verdict"}
    monkeypatch.setenv("CANDIDATES", json.dumps([entry]))
    monkeypatch.setenv("CACHED_VERDICTS", "[]")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    verdicts = tmp_path / "verdicts"
    verdicts.mkdir()
    (verdicts / "verdict.json").write_text(json.dumps({"merge": True, "rationale": "Small fix."}))
    pr = {"id": "PR_1", "autoMergeRequest": None, "mergeStateStatus": "CLEAN"}
    monkeypatch.setattr(cli, "pulls", Mock(return_value=[pr]))
    monkeypatch.setattr(cli, "candidate", Mock(return_value=(entry, None)))
    queue = {"data": {"node": {"isInMergeQueue": False, "timelineItems": {"nodes": []}}}}
    failure = subprocess.CalledProcessError(1, "gh")
    replies = (
        [json.dumps(queue), failure]
        if outcome == "merge_error"
        else [json.dumps(queue), b"", failure]
    )
    gh = Mock(side_effect=replies)
    monkeypatch.setattr(cli, "gh", gh)

    with pytest.raises(SystemExit, match=r"Auto-merge failed for PRs \[1\]"):
        cli.auto_merge()

    summary = (tmp_path / "summary").read_text()
    if outcome == "comment_error":
        assert gh.call_args.args[:2] == ("pr", "comment")
        assert "Enabled auto-merge, but posting the rationale failed" in summary
    else:
        assert gh.call_count == 2
        assert gh.call_args == call(
            "pr", "merge", "1", "--repo", cli.REPO, "--auto", "--match-head-commit", "head"
        )
        assert "Failed to enable auto-merge" in summary


def test_auto_merge_continues_after_github_failure(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entries = [{"number": n, "head": "head", "name": f"merge-verdict-{n}"} for n in (1, 2)]
    monkeypatch.setattr(
        cli,
        "load_verdicts",
        Mock(return_value=[(entry, {"merge": True, "rationale": "OK"}) for entry in entries]),
    )
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    submit = Mock(side_effect=[subprocess.CalledProcessError(1, "gh"), "Enabled auto-merge"])
    monkeypatch.setattr(cli, "enable_auto_merge", submit)

    with pytest.raises(SystemExit, match=r"Auto-merge failed for PRs \[1\]"):
        cli.auto_merge()

    assert submit.call_args_list == [call(entry, "OK") for entry in entries]
    assert "Enabled auto-merge" in (tmp_path / "summary").read_text()


@pytest.mark.parametrize("default_token", ["app-token", "workflow-token"])
def test_gh_token_override_for_artifacts(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, default_token: str
) -> None:
    monkeypatch.setenv("GH_TOKEN", default_token)
    run = Mock(return_value=b"ok")
    monkeypatch.setattr(subprocess, "check_output", run)

    cli.gh("api", "artifact", token="workflow-token")
    assert run.call_args.kwargs["env"]["GH_TOKEN"] == "workflow-token"

    cli.gh("api", "graphql")
    assert run.call_args.kwargs["env"] is None
    assert cli.os.environ["GH_TOKEN"] == default_token
