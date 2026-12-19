import argparse
import json
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest

CONTEXT = {
    "number": 123,
    "head_sha": "head",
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
        (False, "Fix regression", ["fix"]),
        (True, None, ["merge_base"]),
        (True, "Fix regression", ["merge_base", "fix"]),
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
    fix = Mock(return_value="new")
    update = Mock(return_value="new")
    rerun = Mock()
    monkeypatch.setattr(cli, "load_plan", load)
    monkeypatch.setattr(cli, "fix_action", fix)
    monkeypatch.setattr(cli, "update_branch", update)
    monkeypatch.setattr(cli, "rerun_action", rerun)
    assert cli.execute(args) == 0
    load.assert_called_once_with(CONTEXT, args.payload_path)
    if message:
        fix.assert_called_once_with(CONTEXT, plan, False, args.payload_path.parent)
        update.assert_not_called()
    else:
        update.assert_called_once_with(CONTEXT, False)
        fix.assert_not_called()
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
        ({"base_sha": "moved"}, True, False),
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
        assert output.read_text() == "eligible=true\noperation=rerun\n"
    else:
        assert not output.exists()
