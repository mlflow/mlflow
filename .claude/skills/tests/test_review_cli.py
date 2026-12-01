import argparse
import importlib.util
import json
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
REVIEW_CLI = ROOT / ".claude/skills/review/scripts/cli.py"
REVIEWED = "a" * 40
PUSHED = "b" * 40
COMMENT = {"path": "mlflow/x.py", "line": 3, "side": "RIGHT", "body": "finding"}


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("review_cli", REVIEW_CLI)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return module


def publish(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    head: str,
    payload: dict[str, Any] | None,
    post: Mock,
) -> None:
    payload_path = None
    if payload is not None:
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps(payload))

    def api(endpoint: str, data: dict[str, Any] | None = None) -> Any:
        if data is None:
            return {"state": "open", "head": {"sha": head}}
        return post(data)

    monkeypatch.setattr(cli, "api", api)
    args = argparse.Namespace(
        repo="mlflow/mlflow",
        pr_number="1",
        head_sha=REVIEWED,
        run_url="https://example.com/run",
        payload_path=payload_path,
        dry_run=False,
    )
    assert cli.publish(args) == 0


def test_publish_posts_approval_on_unchanged_head(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    post = Mock(return_value={"html_url": "https://example.com/review"})
    payload = {"event": "APPROVE", "body": "Looks good.", "comments": []}
    publish(cli, monkeypatch, tmp_path, head=REVIEWED, payload=payload, post=post)
    post.assert_called_once_with({
        "commit_id": REVIEWED,
        "event": "APPROVE",
        "body": "> [Review run](https://example.com/run).\n\nLooks good.",
        "comments": [],
    })


def test_publish_downgrades_approval_on_changed_head(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    post = Mock(return_value={"html_url": "https://example.com/review"})
    payload = {"event": "APPROVE", "body": "Looks good.", "comments": []}
    publish(cli, monkeypatch, tmp_path, head=PUSHED, payload=payload, post=post)
    post.assert_called_once_with({
        "commit_id": REVIEWED,
        "event": "COMMENT",
        "body": (
            "> [Review run](https://example.com/run).\n\n> [!WARNING]\n"
            f"> The PR head has changed from {REVIEWED} since this review started, "
            "so it was downgraded from an approval. "
            "Run `/review` again to cover the latest changes.\n\nLooks good."
        ),
        "comments": [],
    })


def test_publish_keeps_inline_comments_on_changed_head(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    post = Mock(return_value={"html_url": "https://example.com/review"})
    payload = {"event": "COMMENT", "body": "One finding.", "comments": [COMMENT]}
    publish(cli, monkeypatch, tmp_path, head=PUSHED, payload=payload, post=post)
    post.assert_called_once_with({
        "commit_id": REVIEWED,
        "event": "COMMENT",
        "body": (
            "> [Review run](https://example.com/run).\n\n> [!WARNING]\n"
            f"> The PR head has changed from {REVIEWED} since this review started. "
            "Run `/review` again to cover the latest changes.\n\nOne finding."
        ),
        "comments": [COMMENT],
    })


def test_publish_posts_incomplete_notice_on_changed_head(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    post = Mock(return_value={"html_url": "https://example.com/review"})
    publish(cli, monkeypatch, tmp_path, head=PUSHED, payload=None, post=post)
    (review,) = post.call_args.args
    assert review["event"] == "COMMENT"
    assert "downgraded" not in review["body"]
    assert review["body"].endswith(
        "Run `/review` again to cover the latest changes.\n\n"
        "Verification did not complete. See the workflow run for details."
    )


def test_publish_retries_without_anchors_when_post_fails_on_changed_head(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    post = Mock(
        side_effect=[
            subprocess.CalledProcessError(1, "gh"),
            {"html_url": "https://example.com/review"},
        ]
    )
    other = {"path": "mlflow/y.py", "line": 7, "side": "RIGHT", "body": "other"}
    payload = {"event": "COMMENT", "body": "One finding.", "comments": [COMMENT, other]}
    publish(cli, monkeypatch, tmp_path, head=PUSHED, payload=payload, post=post)
    assert post.call_count == 2
    (retry,) = post.call_args.args
    assert retry.keys() == {"event", "body"}
    assert retry["event"] == "COMMENT"
    assert retry["body"].endswith(
        "One finding.\n\n<details><summary>Comments</summary>\n\n"
        '```md\n---\npath: "mlflow/x.py"\nline: 3\nside: "RIGHT"\n---\nfinding\n```\n\n'
        '```md\n---\npath: "mlflow/y.py"\nline: 7\nside: "RIGHT"\n---\nother\n```\n\n'
        "</details>"
    )


def test_publish_does_not_retry_on_unchanged_head(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    post = Mock(side_effect=subprocess.CalledProcessError(1, "gh"))
    payload = {"event": "COMMENT", "body": "One finding.", "comments": [COMMENT]}
    with pytest.raises(subprocess.CalledProcessError, match="gh"):
        publish(cli, monkeypatch, tmp_path, head=REVIEWED, payload=payload, post=post)
    post.assert_called_once()
