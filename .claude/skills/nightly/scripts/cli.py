import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

REPOSITORY = "mlflow/mlflow"


def post(endpoint: str, data: Any = None) -> dict[str, Any]:
    result = subprocess.run(
        ["gh", "api", f"repos/{REPOSITORY}/{endpoint}", "--method", "POST", "--input", "-"],
        input=json.dumps(data or {}),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return cast(dict[str, Any], json.loads(result.stdout)) if result.stdout.strip() else {}


def issue_body(group: dict[str, Any], run_url: str) -> str:
    # Triage treats issues from mlflow-app with this frontmatter as Nightly failures.
    frontmatter = "<!-- triage\ntype: nightly\n-->"
    note = f"> [!NOTE]\n> Created by the [Nightly workflow run]({run_url})."
    jobs = "\n".join(
        f"- [{job['workflow_name']} / {job['job_name']}]({job['job_run_url']})"
        for job in group["jobs"]
    )
    return "\n\n".join([
        frontmatter,
        note,
        f"### Summary\n\n{group['summary']}",
        f"### Evidence\n\n{group['evidence']}",
        f"### Failed jobs\n\n{jobs}",
    ])


def publish(analysis: dict[str, Any], *, run_url: str, dry_run: bool) -> None:
    new_count = 0
    for group in analysis["groups"]:
        if group["verdict"] != "new":
            sys.stdout.write(f"{group['verdict']}: {group['summary']}\n")
            continue
        body = issue_body(group, run_url)
        new_count += 1
        if dry_run:
            sys.stdout.write(f"Would create issue: {group['title']}\n\n{body}\n\n")
        else:
            number = post("issues", {"title": group["title"], "body": body, "labels": ["nightly"]})[
                "number"
            ]
            sys.stdout.write(f"Created https://github.com/{REPOSITORY}/issues/{number}\n")
    if new_count == 0:
        sys.stdout.write("No new nightly issues.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nightly CI analysis")
    commands = parser.add_subparsers(dest="command", required=True)
    publish_parser = commands.add_parser("publish", help="Print or create nightly issues")
    publish_parser.add_argument("analysis", type=Path)
    publish_parser.add_argument("--run-url", required=True, help="URL of the Nightly workflow run")
    publish_parser.add_argument("--dry-run", action="store_true", help="Print issue drafts")
    args = parser.parse_args()
    if args.command == "publish":
        publish(json.loads(args.analysis.read_text()), run_url=args.run_url, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
