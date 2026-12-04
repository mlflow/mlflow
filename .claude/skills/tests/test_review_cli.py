import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "review/scripts"
HEAD = "a" * 40
BASE = "b" * 40


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"review_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setitem(sys.modules, "policy", load("policy"))
    return load("cli")


@pytest.fixture
def context() -> dict[str, Any]:
    return {
        "state": "open",
        "head": {"sha": HEAD},
        "base": {"sha": BASE},
        "author": {"login": "author", "type": "User"},
        "timeline": [],
    }


@pytest.mark.parametrize("change", ["none", "head", "base", "legacy", "incomplete"])
def test_cache_tracks_the_reviewed_merge(
    cli: ModuleType, context: dict[str, Any], change: str
) -> None:
    marker = cli.policy.cache_marker(HEAD, BASE, complete=change != "incomplete")
    if change == "legacy":
        marker = f"<!-- NaiLaOpus: head_sha={HEAD} v2 -->"
    context["timeline"] = [{"author": "mlflow-review[bot]", "body": marker}]
    if change in {"head", "base"}:
        context[change]["sha"] = "c" * 40
    assert cli.policy.already_reviewed(context) is (change == "none")


def test_dispatch_runs_reviewers_for_a_cached_head(
    cli: ModuleType, context: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context["timeline"] = [
        {
            "author": "mlflow-review[bot]",
            "created_at": "2000-01-01T00:00:00Z",
            "body": cli.policy.cache_marker(HEAD, BASE),
        }
    ]
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    with pytest.MonkeyPatch.context() as patch:
        command = Mock(return_value=json.dumps(context))
        outputs = Mock()
        patch.setattr(cli, "command", command)
        patch.setattr(cli, "write_step_outputs", outputs)
        cli.collect(
            argparse.Namespace(
                repo="mlflow/mlflow",
                pr_number="1",
                comment="/review",
                out_path=tmp_path / "pr.json",
            )
        )
        command.assert_called_once()
        outputs.assert_called_once_with(head=HEAD, base=BASE, allowed="true", cache_hit="false")


def test_dismissal_requires_the_same_finding(cli: ModuleType) -> None:
    finding = {"path": "a.py", "line": 12, "body": "One bug"}
    thread = {"path": "a.py", "line": 10, "body": "Different bug", "bot": True}
    assert not cli.policy.matches(finding, thread)
    thread["body"] = "One   bug" + cli.policy.FOOTER
    assert cli.policy.matches(finding, thread)
    thread["body"] = cli.policy.fallback_body("mlflow/mlflow", HEAD, finding)
    assert cli.policy.matches(finding, thread)


def test_body_concern_survives_resolving_inline_findings(
    cli: ModuleType, context: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload_path = tmp_path / "payload.json"
    payload_path.write_text(
        json.dumps({
            "event": "COMMENT",
            "body": "Combined review",
            "body_concerns": ["Unanchored defect"],
            "comments": [{"path": "a.py", "line": 3, "side": "RIGHT", "body": "Inline defect"}],
        })
    )
    args = argparse.Namespace(
        repo="mlflow/mlflow",
        pr_number="1",
        head_sha=HEAD,
        base_sha=BASE,
        run_url="https://github.com/mlflow/mlflow/actions/runs/1",
        payload_path=payload_path,
        cached=False,
        dry_run=False,
        posting_result=None,
    )
    pr = {**context, "labels": [{"name": "size/S"}]}
    api = Mock(side_effect=[pr, {"html_url": "issue-url"}, {"html_url": "review-url"}])
    feedback = Mock(return_value=(context, []))
    monkeypatch.setattr(cli, "api", api)
    monkeypatch.setattr(cli, "feedback", feedback)
    cli.publish(args)
    feedback.assert_called_once_with(args)
    assert api.call_count == 3
    posted_concern = api.call_args_list[1].kwargs["data"]["body"]
    assert "pr_level" in posted_concern
    assert "head_sha=" not in posted_concern
    assert api.call_args_list[2].args == ("repos/mlflow/mlflow/pulls/1/reviews",)
    assert len(api.call_args_list[2].kwargs["data"]["comments"]) == 1

    # On a later cache hit the inline thread is resolved, while the issue comment remains open.
    threads = [{"bot": True, "resolved": True}, {"bot": True, "resolved": False}]
    feedback.reset_mock(return_value=True)
    feedback.return_value = context, threads
    api.reset_mock(return_value=True, side_effect=True)
    api.return_value = pr
    args.cached = True
    args.payload_path = None
    cli.publish(args)
    feedback.assert_called_once_with(args)
    api.assert_called_once_with("repos/mlflow/mlflow/pulls/1")


def test_publish_rejects_a_changed_base(
    cli: ModuleType, context: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    args = argparse.Namespace(repo="mlflow/mlflow", pr_number="1", head_sha=HEAD, base_sha=BASE)
    pr = {**context, "base": {"sha": "c" * 40}}
    api = Mock(return_value=pr)
    feedback = Mock(return_value=(context, []))
    monkeypatch.setattr(cli, "api", api)
    monkeypatch.setattr(cli, "feedback", feedback)
    cli.publish(args)
    feedback.assert_called_once_with(args)
    api.assert_called_once_with("repos/mlflow/mlflow/pulls/1")


@pytest.mark.parametrize(
    ("author_type", "role", "expected"),
    [
        ("Bot", "maintain", True),
        ("Bot", "admin", True),
        ("Bot", "read", False),
        ("User", "maintain", False),
    ],
)
def test_maintainers_can_dismiss_bot_pr_fallbacks(
    cli: ModuleType,
    context: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    author_type: str,
    role: str,
    expected: bool,
) -> None:
    context["author"]["type"] = author_type
    comment = {
        "id": 2,
        "user": {"login": "mlflow-review[bot]"},
        "body": "Concern\n\n<!-- mlflow-review: pr_level -->",
    }
    responses = [
        [[comment]],
        [[{"user": {"login": "maintainer", "type": "User"}, "content": "-1"}]],
    ]
    if author_type == "Bot":
        responses.append({"role_name": role})
    command = Mock(return_value=json.dumps(context))
    api = Mock(side_effect=responses)
    monkeypatch.setattr(cli, "command", command)
    monkeypatch.setattr(cli, "api", api)
    _, threads = cli.feedback(argparse.Namespace(repo="mlflow/mlflow", pr_number="1"))
    assert threads[0]["resolved"] is expected
    command.assert_called_once()
    assert api.call_count == len(responses)


def test_invalid_codex_anchor_becomes_a_tracked_body_concern() -> None:
    codex = load("codex")
    payload: dict[str, Any] = {
        "event": "COMMENT",
        "body": "Review",
        "comments": [
            {"path": "a.py", "line": 1, "side": "RIGHT", "body": "Valid finding"},
            {"path": "other.py", "line": 99, "side": "RIGHT", "body": "Unanchorable finding"},
        ],
    }
    diff = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n"
    codex.fix_anchors(payload, diff)
    assert len(payload["comments"]) == 1
    assert payload["comments"][0]["body"] == "Valid finding"
    assert "Unanchorable finding" in payload["body"]
    assert len(payload["body_concerns"]) == 1
    assert "other.py:99" in payload["body_concerns"][0]
