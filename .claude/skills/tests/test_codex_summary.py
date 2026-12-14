import json
import subprocess
import sys
from pathlib import Path

import pytest

SUMMARY = Path(__file__).resolve().parents[1] / "triage/scripts/codex_summary.py"


def render(directory: Path, exit_code: int) -> str:
    session = {
        "model": "system.ai.gpt-6-3-astra",
        "effort": "medium",
        "started_at": 100,
        "finished_at": 183,
        "exit_code": exit_code,
        "checkout_changed": False,
    }
    (directory / "session.json").write_text(json.dumps(session))
    return subprocess.check_output([sys.executable, SUMMARY, directory], text=True)


def test_codex_summary(tmp_path: Path) -> None:
    events = [
        {"type": "item.started", "item": {"type": "command_execution", "command": "private"}},
        {"type": "item.completed", "item": {"type": "command_execution", "status": "completed"}},
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 100000,
                "cached_input_tokens": 50000,
                "cache_write_input_tokens": 20000,
                "output_tokens": 1000,
                "reasoning_output_tokens": 200,
            },
        },
    ]
    (tmp_path / "codex-stream.jsonl").write_text("\n".join(map(json.dumps, events)))
    (tmp_path / "review.md").write_text("**Finding** <img src=x> ![image](url)")
    result = render(tmp_path, 0)
    assert "| Duration | 1m 23s |" in result
    assert "| Estimated cost | $0.50 |" in result
    assert "retrieved on 2026-12-14" in result
    assert "| Shell commands | 1 |" in result
    assert "**Finding**" in result
    assert "private" not in result
    assert "<img" not in result
    assert "![image]" not in result


@pytest.mark.parametrize(("code", "status"), [(124, "Timed out"), (1, "Failed"), (0, "Incomplete")])
def test_partial_codex_summary(tmp_path: Path, code: int, status: str) -> None:
    (tmp_path / "codex-stream.jsonl").write_text('{"type":"turn.started"}\n{"type":')
    result = render(tmp_path, code)
    assert status in result
    assert "No final review" in result
    assert "| Estimated cost | Unavailable |" in result
