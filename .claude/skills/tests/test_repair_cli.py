import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "repair/scripts/cli.py"
CONTEXT = {"number": 123, "head_sha": "abc", "failed_runs": [{"run_id": 1, "job_runs": []}]}


@pytest.fixture
def cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("repair_cli", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


@pytest.mark.parametrize("dry_run", [False, True])
def test_record_replay_preserves_previous_run(
    cli: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry_run: bool
) -> None:
    monkeypatch.setenv("REPAIR_FORCE", "true")
    monkeypatch.setenv("REPAIR_ACTION", "fix")
    monkeypatch.setenv("REPAIR_OUTCOME", "success")
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    context_path = tmp_path / "context.json"
    context_path.write_text(json.dumps(CONTEXT))
    key = cli.context_hash(CONTEXT)
    history = {key: {"run_url": "original"}}
    comment = {
        "id": "comment",
        "author": {"__typename": "Bot"},
        "body": f"{cli.HISTORY_MARKER}\n```json\n{json.dumps(history)}\n```",
    }
    pr = {"id": "pr", "comments": {"nodes": [comment], "pageInfo": {"hasNextPage": False}}}
    fetch = Mock(return_value=pr)
    graphql = Mock()
    monkeypatch.setattr(cli, "fetch_pr_comments", fetch)
    monkeypatch.setattr(cli, "graphql", graphql)
    args = argparse.Namespace(context_path=context_path, run_url="replay", dry_run=dry_run)
    assert cli.record(args) == 0
    fetch.assert_called_once_with(123)
    if dry_run:
        graphql.assert_not_called()
        comment["body"] = summary.read_text()
    else:
        assert graphql.call_count == 2
        comment["body"] = graphql.call_args_list[0].kwargs["body"]
    assert "| Unknown | [View run](original)" in comment["body"]
    assert "| `fix` | [View run](replay)" in comment["body"]
    _, updated = cli.read_history(pr)
    assert len(updated) == 2
    assert {entry["run_url"] for entry in updated.values()} == {"original", "replay"}
    monkeypatch.setenv("REPAIR_FORCE", "false")
    assert cli.skip_reason(CONTEXT, updated) == "context already processed: replay"


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"action": "rerun", "outcome": "success"}, "`rerun`"),
        ({"action": "push", "outcome": "success"}, "`push`"),
        ({"action": "fix", "outcome": "failure"}, "`fix` (failure)"),
        ({"action": "fix", "outcome": "skipped"}, "`fix` (skipped)"),
        ({"action": "fix", "outcome": "cancelled"}, "`fix` (cancelled)"),
        ({"action": "", "outcome": "success"}, "No action"),
        ({"action": "unexpected"}, "Unknown"),
    ],
)
def test_history_action(cli: ModuleType, entry: dict[str, str], expected: str) -> None:
    assert cli.history_action(entry) == expected
