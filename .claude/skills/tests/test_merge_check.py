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
def test_assessed_artifact_requires_live_artifact_from_this_branch(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    expired: bool,
    run: dict[str, int | str] | None,
    expected: int | None,
) -> None:
    monkeypatch.setenv("GITHUB_REF_NAME", "master")
    artifacts = {"artifacts": [{"id": 42, "expired": expired, "workflow_run": run}]}
    trusted_run = Mock(return_value=True)
    monkeypatch.setattr(cli, "trusted_run", trusted_run)
    gh = Mock(return_value=json.dumps(artifacts))
    monkeypatch.setattr(cli, "gh", gh)

    assert cli.assessed_artifact("merge-verdict-123-head-key") == ((7, 42) if expected else None)
    if expected:
        trusted_run.assert_called_once_with(7)
    else:
        trusted_run.assert_not_called()
    gh.assert_called_once_with(
        "api", "repos/mlflow/mlflow/actions/artifacts?name=merge-verdict-123-head-key&per_page=100"
    )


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
    candidate = Mock(return_value=entry)
    artifact = Mock(return_value=(7, 42))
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
        side_effect=lambda pr, *, requested: {"number": pr["number"], "head": "head", "name": "n"}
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
    gh.assert_called_once_with("api", "repos/mlflow/mlflow/actions/artifacts/42/zip")
    summary = (tmp_path / "summary").read_text()
    assert "Auto-merge is disabled" in summary
    assert "merge: false" in summary
    assert "No verdict available" in summary


@pytest.mark.parametrize(
    ("change", "missing", "status"),
    [
        ({}, [], "Added the assessed commit"),
        ({"mergeStateStatus": "BLOCKED"}, [], "Waiting"),
        ({"headRefOid": "new"}, [], "stale"),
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
    pr = {
        "number": 123,
        "id": "PR_123",
        "mergeStateStatus": "CLEAN",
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
    queue = {"data": {"node": {"isInMergeQueue": False, "timelineItems": {"nodes": []}}}}
    enqueued = {"data": {"enqueuePullRequest": {"mergeQueueEntry": {"id": "entry"}}}}
    gh = Mock(
        side_effect=lambda *args, **kwargs: json.dumps(
            enqueued if args[-1] == f"query={cli.ENQUEUE_MUTATION}" else queue
        )
    )
    monkeypatch.setattr(cli, "gh", gh)
    entry = cli.candidate(pr, requested=True)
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
    approvals = Mock(return_value=missing)
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "missing_approvals", approvals)

    cli.auto_merge()

    pulls.assert_called_once_with(["123"])
    if change.keys() & {"isCrossRepository", "isDraft", "state"}:
        approvals.assert_not_called()
    else:
        approvals.assert_called_once_with(123, change.get("headRefOid", "head"))
    expected = [] if status == "ineligible" else [issue]
    if status == "Added the assessed commit":
        expected.append(
            call("api", "graphql", "-f", "id=PR_123", "-f", f"query={cli.QUEUE_STATUS_QUERY}")
        )
        if live:
            expected += [
                call("api", "graphql", "-f", "id=PR_123", "-f", "head=head", "-f", ANY, write=True),
                call(
                    "pr",
                    "comment",
                    "123",
                    "--repo",
                    cli.REPO,
                    "--body-file",
                    "-",
                    stdin=ANY,
                    write=True,
                ),
            ]
            mutation = gh.call_args_list[-2].args[-1]
            assert (
                "enqueuePullRequest(input: {pullRequestId: $id, expectedHeadOid: $head})"
                in mutation
            )
            body = gh.call_args_list[-1].kwargs["stdin"].decode()
            assert "https://github.com/mlflow/mlflow/pull/123/commits/head" in body
            assert "Small fix.<br>Covers &lt;input&gt; and &#64;example." in body
        else:
            status = "Would submit the assessed commit"
    assert gh.call_args_list == expected
    assert status in (tmp_path / "summary").read_text()


@pytest.mark.parametrize(
    ("queued", "removed", "status"),
    [(True, [], "Already in"), (False, [{"beforeCommit": {"oid": "head"}}], "was removed")],
)
def test_scheduled_retry_respects_queue_state(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    queued: bool,
    removed: list[dict[str, dict[str, str]]],
    status: str,
) -> None:
    entry = {"number": 1, "head": "head", "name": "verdict"}
    pr = {"id": "PR_1", "autoMergeRequest": None, "mergeStateStatus": "CLEAN"}
    pulls = Mock(return_value=[pr])
    candidate = Mock(return_value=entry)
    queue = {"isInMergeQueue": queued, "timelineItems": {"nodes": removed}}
    gh = Mock(return_value=json.dumps({"data": {"node": queue}}))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setattr(cli, "pulls", pulls)
    monkeypatch.setattr(cli, "candidate", candidate)
    monkeypatch.setattr(cli, "gh", gh)

    assert status in cli.enable_auto_merge(entry, "Small fix.")
    pulls.assert_called_once_with(["1"])
    candidate.assert_called_once_with(pr)
    gh.assert_called_once_with(
        "api", "graphql", "-f", "id=PR_1", "-f", f"query={cli.QUEUE_STATUS_QUERY}"
    )


@pytest.mark.parametrize("outcome", ["enqueue_error", "no_entry", "comment_error"])
def test_auto_merge_reports_queue_and_comment_failures(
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
    monkeypatch.setattr(cli, "candidate", Mock(return_value=entry))
    queue = {"data": {"node": {"isInMergeQueue": False, "timelineItems": {"nodes": []}}}}
    failure = subprocess.CalledProcessError(1, "gh")
    mutation = {
        "data": {
            "enqueuePullRequest": {
                "mergeQueueEntry": ({"id": "entry"} if outcome == "comment_error" else None)
            }
        }
    }
    replies = (
        [json.dumps(queue), failure]
        if outcome == "enqueue_error"
        else [json.dumps(queue), json.dumps(mutation), failure]
    )
    gh = Mock(side_effect=replies)
    monkeypatch.setattr(cli, "gh", gh)

    if outcome == "no_entry":
        cli.auto_merge()
        assert "GitHub did not confirm a merge queue entry" in (tmp_path / "summary").read_text()
        assert gh.call_count == 2
        return

    with pytest.raises(SystemExit, match=r"Auto-merge failed for PRs \[1\]"):
        cli.auto_merge()

    summary = (tmp_path / "summary").read_text()
    if outcome == "comment_error":
        assert gh.call_args.args[:2] == ("pr", "comment")
        assert "Queued the assessed commit, but posting the rationale failed" in summary
    else:
        assert gh.call_count == 2
        assert gh.call_args.args[-1] == f"query={cli.ENQUEUE_MUTATION}"
        assert "Failed to request auto-merge" in summary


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
    submit = Mock(side_effect=[subprocess.CalledProcessError(1, "gh"), "Added to queue"])
    monkeypatch.setattr(cli, "enable_auto_merge", submit)

    with pytest.raises(SystemExit, match=r"Auto-merge failed for PRs \[1\]"):
        cli.auto_merge()

    assert submit.call_args_list == [call(entry, "OK") for entry in entries]
    assert "Added to queue" in (tmp_path / "summary").read_text()


@pytest.mark.parametrize("write", [False, True])
def test_gh_uses_app_token_only_for_writes(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, write: bool
) -> None:
    monkeypatch.setenv("GH_TOKEN", "read-only")
    monkeypatch.setenv("MERGE_TOKEN", "app-token")
    run = Mock(return_value=b"ok")
    monkeypatch.setattr(subprocess, "check_output", run)
    assert cli.gh("api", "graphql", write=write) == b"ok"
    env = run.call_args.kwargs["env"]
    assert env["GH_TOKEN"] == ("app-token" if write else "read-only")
    assert "MERGE_TOKEN" not in env


def test_gh_requires_app_token_for_writes(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MERGE_TOKEN", raising=False)
    run = Mock()
    monkeypatch.setattr(subprocess, "check_output", run)
    with pytest.raises(RuntimeError, match="Missing merge token"):
        cli.gh("api", "graphql", write=True)
    run.assert_not_called()
