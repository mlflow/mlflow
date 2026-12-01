# /// script
# requires-python = ">=3.12"
# ///
"""Run Claude Code and Codex in parallel and combine their review payloads."""

import argparse
import asyncio
import json
import os
import shutil
import signal
from pathlib import Path
from typing import Any


async def execute(command: list[str | Path], cwd: Path, stream: Path, env: dict[str, str]) -> None:
    with stream.open("w") as output:
        process = await asyncio.create_subprocess_exec(
            *command, cwd=cwd, env=env, stdout=output, start_new_session=True
        )
        try:
            if await process.wait():
                raise RuntimeError(f"{command[0]} did not complete its review; see {stream.name}")
        finally:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()


def combine(claude: dict[str, Any], codex: dict[str, Any]) -> dict[str, Any]:
    comments = {}
    for payload in (claude, codex):
        for comment in payload["comments"]:
            key = (comment["path"], comment["line"], comment["side"], comment["body"])
            comments.setdefault(key, comment)
    return {
        "event": "APPROVE" if all(p["event"] == "APPROVE" for p in (claude, codex)) else "COMMENT",
        "body": f"**Claude Code**\n\n{claude['body']}\n\n**Codex**\n\n{codex['body']}",
        "comments": list(comments.values()),
    }


async def run(args: argparse.Namespace) -> None:
    task = asyncio.current_task()
    assert task is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    out = args.tmp_dir / "out"
    (out / "media").mkdir(parents=True, exist_ok=True)
    (args.tmp_dir / "work").mkdir(exist_ok=True)
    memory = args.tmp_dir / "claude-memory"
    shutil.copytree(args.memory, memory)
    settings = {"autoMemoryEnabled": True, "autoMemoryDirectory": str(memory)}
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("DATABRICKS_", "MLFLOW_"))
    }
    env["CLAUDE_CONFIG_DIR"] = str(args.tmp_dir / "claude-home")
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "0"
    inputs = " ".join(json.dumps(str(p)) for p in (args.trusted, args.checkout, args.tmp_dir))
    claude = [
        "claude",
        "--model",
        os.environ.get("MODEL", "databricks-claude-sonnet-5-5"),
        "--effort",
        os.environ.get("EFFORT", "high"),
        "--session-id",
        os.environ["SESSION_ID"],
        "--max-budget-usd",
        "5",
        "--permission-mode",
        "auto",
        "--disallowed-tools",
        "WebSearch,WebFetch",
        "--settings",
        json.dumps(settings),
        "--print",
        "--verbose",
        "--output-format",
        "stream-json",
        f"/review {inputs}",
    ]
    codex = [
        "uv",
        "run",
        "--no-project",
        "--exclude-newer",
        "P7D",
        "--python",
        "3.12",
        "--script",
        Path(__file__).with_name("codex.py"),
        "--checkout",
        args.checkout,
        "--context",
        args.tmp_dir / "in/pr_context.json",
        "--diff",
        args.tmp_dir / "in/pr.diff",
        "--out-dir",
        out,
        "--memory",
        args.memory,
    ]
    tasks = [
        asyncio.create_task(execute(claude, args.trusted, out / "claude-code-stream.jsonl", env)),
        asyncio.create_task(execute(codex, args.trusted, out / "codex-run.log", os.environ.copy())),
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for running in tasks:
            running.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    claude_payload = json.loads((out / "payload.json").read_text())
    (out / "claude.json").write_text(json.dumps(claude_payload, indent=2) + "\n")
    payload = combine(claude_payload, json.loads((out / "codex.json").read_text()))
    usage = json.loads((out / "codex-usage.json").read_text())
    usage["codex_cost_usd"] = usage.pop("estimated_cost_usd", None)
    usage["claude_cost_usd"] = None
    for line in (out / "claude-code-stream.jsonl").read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "result":
            if event.get("is_error"):
                raise RuntimeError("Claude did not finish its review")
            usage["claude_cost_usd"] = event.get("total_cost_usd")
    costs = [usage["claude_cost_usd"], usage["codex_cost_usd"]]
    usage["cost_complete"] = usage.get("cost_complete", False) and all(
        isinstance(cost, (float, int)) for cost in costs
    )
    if usage["cost_complete"]:
        usage["estimated_cost_usd"] = sum(costs)
        payload["body"] += f"\n\nEstimated reviewer cost: ${sum(costs):.4f} (list-price estimate)."
    else:
        payload["body"] += "\n\nReviewer cost is incomplete; see the saved usage artifact."
    (out / "usage.json").write_text(json.dumps(usage, indent=2) + "\n")
    (out / "payload.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trusted", "checkout", "tmp-dir", "memory"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
