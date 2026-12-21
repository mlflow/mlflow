"""Run the risky-paths skill on one pull request and write its JSON result.

The review workflow's silent job and evaluate.py both call this, so they run the same command.
Prints nothing about the result: the workflow log is public.
"""

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

import yaml

SKILL = Path(__file__).resolve().parents[1]
REPO_ROOT = SKILL.parents[2]


class NoResult(RuntimeError):
    """The run ended without a result (budget, turn limit); cost_usd is what it spent."""

    def __init__(self, subtype: str | None, cost_usd: float | None) -> None:
        super().__init__(f"no result: {subtype}")
        self.cost_usd = cost_usd


def schema() -> dict[str, Any]:
    doc: dict[str, Any] = yaml.safe_load((SKILL / "payload.schema.yml").read_text())
    # `claude --json-schema` cannot resolve the meta-schema reference.
    doc.pop("$schema")
    return doc


def run(
    pr_json: Path,
    diff: Path,
    pr_checkout: Path,
    model: str,
    effort: str | None = None,
    claude_args: str = "",
    timeout: int = 1500,
) -> dict[str, Any]:
    cmd = [
        "claude",
        "--model", model,
        *(["--effort", effort] if effort else []),
        "--max-budget-usd", "3",
        # Read-only tools and no shell: the agent never runs the PR checkout and never writes.
        "--tools", "Read,Grep,Glob",
        "--add-dir", str(pr_json.parent), str(diff.parent), str(pr_checkout),
        "--print",
        "--output-format", "json",
        "--json-schema", json.dumps(schema()),
        *shlex.split(claude_args),
        f"/risky-paths {pr_json} {diff} {pr_checkout}",
    ]  # fmt: skip
    # The skill is found from the repository root.
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)
    out = json.loads(proc.stdout)
    result = out.get("structured_output")
    if result is None:
        raise NoResult(out.get("subtype"), out.get("total_cost_usd"))
    return {"result": result, "cost_usd": out.get("total_cost_usd"), "turns": out.get("num_turns")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pr-json", required=True, type=Path)
    ap.add_argument("--diff", required=True, type=Path)
    ap.add_argument("--pr-checkout", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort")
    ap.add_argument("--claude-args", default="", help="extra arguments for the claude CLI")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    result = run(
        args.pr_json.resolve(),
        args.diff.resolve(),
        args.pr_checkout.resolve(),
        args.model,
        args.effort,
        args.claude_args,
    )
    args.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
