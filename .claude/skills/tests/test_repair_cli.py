import argparse
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

CONTEXT = {"number": 123, "head_sha": "abc", "failed_runs": [{"run_id": 1, "job_runs": []}]}
BOT = {"__typename": "Bot", "login": "mlflow-app"}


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
        "actions": ["merge_base", "resolve_conflicts", "fix"],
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
    assert f"| `merge_base` + `resolve_conflicts` + `fix` | {outcome} | [View run](replay)" in body
    if outcome == "success":
        assert "/commits/abc) | [`def`]" in body
    assert body.count("```") == 2
    assert body.count("</details>") == 1
    assert "@someone" not in body
    comment["body"] = body
    _, updated = cli.read_history(pr)
    assert len(updated) == 2
    assert updated["original"] == previous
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
