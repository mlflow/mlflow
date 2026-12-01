import argparse
import importlib.util
import json
import subprocess
import sys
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


@pytest.mark.parametrize(
    "comment",
    [
        "/review",
        "/review\n\n<!-- resolve:mlflow-review[bot]:123:review-request -->",
        "/review<!-- first -->\n<!-- second\nmarker -->",
    ],
)
def test_collect_review_request(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, comment: str
) -> None:
    context = {"state": "open", "head": {"sha": REVIEWED}}
    command = Mock(return_value=json.dumps(context))
    monkeypatch.setattr(cli, "command", command)
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    args = argparse.Namespace(
        comment=comment, repo="mlflow/mlflow", pr_number="1", out_path=tmp_path / "context.json"
    )

    assert cli.collect(args) == 0
    command.assert_called_once_with(
        sys.executable, cli.PR_CONTEXT, "--repo", args.repo, "--pr-number", "1"
    )
    assert json.loads(args.out_path.read_text()) == context
    assert "allowed=true" in output.read_text().splitlines()


def test_collect_ignores_request_with_visible_text(
    cli: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(comment="/review <!-- first --> extra <!-- second -->")
    assert cli.collect(args) == 0
    assert capsys.readouterr().out == "Not a /review command.\n"


def publish(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    head: str,
    payload: dict[str, Any],
    post: Mock,
) -> None:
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


def test_publish_posts_findings_on_changed_head(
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


def test_publish_skips_approval_on_changed_head(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    post = Mock()
    payload = {"event": "APPROVE", "body": "ok", "comments": []}
    publish(cli, monkeypatch, tmp_path, head=PUSHED, payload=payload, post=post)
    post.assert_not_called()


def test_publish_requires_review_payload() -> None:
    result = subprocess.run(
        [
            sys.executable,
            REVIEW_CLI,
            "publish",
            "--repo",
            "mlflow/mlflow",
            "--pr-number",
            "1",
            "--head-sha",
            REVIEWED,
            "--run-url",
            "https://example.com/run",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "required: --payload" in result.stderr
