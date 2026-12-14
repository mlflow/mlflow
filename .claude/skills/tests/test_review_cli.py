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
import yaml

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
    ("comment", "model", "effort"),
    [
        ("/review", "", ""),
        ("/review\n\n<!-- resolve:mlflow-review[bot]:123:review-request -->", "", ""),
        ("/review<!-- first -->\n<!-- second\nmarker -->", "", ""),
        ("/review -e medium", "", "medium"),
        ("/review -m sonnet -e high", "sonnet", "high"),
        ("/review --model=system.ai.claude-haiku-5-5", "system.ai.claude-haiku-5-5", ""),
        (
            "/review -m system.ai.claude-sonnet-5-5 -e xhigh <!-- marker -->",
            "system.ai.claude-sonnet-5-5",
            "xhigh",
        ),
        (
            '/review --effort max --model "system.ai.claude-opus-5-5"',
            "system.ai.claude-opus-5-5",
            "max",
        ),
    ],
)
def test_collect_review_request(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    comment: str,
    model: str,
    effort: str,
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
    assert dict(line.split("=", 1) for line in output.read_text().splitlines()) == {
        "head": REVIEWED,
        "allowed": "true",
        "model": model,
        "effort": effort,
    }


@pytest.mark.parametrize(
    "options",
    [
        "--unknown",
        "--eff high",
        "-m",
        "-e high extra",
        '--effort ""',
        '-m "system.ai.claude-opus-5-5\nallowed=true"',
        '-e "high\rmodel=other"',
    ],
)
def test_collect_rejects_invalid_options(
    cli: ModuleType, options: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="^2$"):
        cli.collect(argparse.Namespace(comment=f"/review {options}"))
    assert "/review: error:" in capsys.readouterr().err


@pytest.mark.parametrize("alias", ["opus", "sonnet", "haiku"])
@pytest.mark.parametrize("use_alias", [True, False])
def test_resolve_review_model(tmp_path: Path, alias: str, use_alias: bool) -> None:
    config = yaml.safe_load((ROOT / ".github/workflows/review.yml").read_text())
    step = next(s for s in config["jobs"]["review"]["steps"] if s.get("id") == "agent")
    model = f"system.ai.claude-{alias}-5-5"
    output = tmp_path / "output"
    summary = tmp_path / "summary"
    subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env={
            "MODEL": alias if use_alias else model,
            "EFFORT": "high",
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        check=True,
    )
    assert output.read_text() == f"model={model}\neffort=high\n"
    assert f"`{model}`" in summary.read_text()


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


@pytest.mark.parametrize(
    ("event", "body", "comments"),
    [("COMMENT", "One finding.", [COMMENT]), ("APPROVE", "Looks good.", [])],
)
def test_publish_posts_comment_on_changed_head(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    event: str,
    body: str,
    comments: list[dict[str, Any]],
) -> None:
    post = Mock(return_value={"html_url": "https://example.com/review"})
    payload = {"event": event, "body": body, "comments": comments}
    publish(cli, monkeypatch, tmp_path, head=PUSHED, payload=payload, post=post)
    post.assert_called_once_with({
        "commit_id": REVIEWED,
        "event": "COMMENT",
        "body": (
            "> [Review run](https://example.com/run).\n\n> [!WARNING]\n"
            f"> The PR head has changed from {REVIEWED} since this review started. "
            f"Run `/review` again to cover the latest changes.\n\n{body}"
        ),
        "comments": comments,
    })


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
