from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

REPOSITORY = "mlflow/mlflow"


def api(endpoint: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    command = ["gh", "api", f"repos/{REPOSITORY}/{endpoint}"]
    if data is not None:
        command.extend(["--method", "POST", "--input", "-"])
    output = subprocess.check_output(
        command, input=json.dumps(data) if data is not None else None, text=True
    )
    return cast(dict[str, Any], json.loads(output))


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
            number = api("issues", {"title": group["title"], "body": body, "labels": ["nightly"]})[
                "number"
            ]
            sys.stdout.write(f"Created https://github.com/{REPOSITORY}/issues/{number}\n")
    if new_count == 0:
        sys.stdout.write("No new nightly issues.\n")


def rerun(analysis: dict[str, Any], *, run_ids: set[int], dry_run: bool) -> None:
    selected = set()
    for group in analysis["groups"]:
        if group["verdict"] != "rerun":
            continue
        for job in group["jobs"]:
            # The schema fixes the URL format, but the agent can supply arbitrary IDs.
            url = job["job_run_url"]
            run, _, job_id = url.rsplit("/", 3)[1:]
            run_id = int(run)
            if run_id not in run_ids:
                raise ValueError(f"Run was not supplied to Nightly: {run_id}")
            if run_id in selected:
                sys.stdout.write(f"Skipping {url}, already selected a job for this run.\n")
                continue
            selected.add(run_id)
            workflow = api(f"actions/runs/{run_id}")
            if workflow["status"] != "completed" or workflow["run_attempt"] != 1:
                sys.stdout.write(f"Skipping {url}, run is active or already retried.\n")
                continue
            target = api(f"actions/jobs/{int(job_id)}")
            if target["run_id"] != run_id or target["run_attempt"] != 1:
                raise ValueError(f"Job does not belong to the first attempt of run {run_id}")
            if target["conclusion"] not in {"failure", "timed_out"}:
                raise ValueError(f"Job did not fail: {url}")
            if dry_run:
                sys.stdout.write(f"Would rerun {url}\n")
            else:
                sys.stdout.write(f"Rerunning {url}\n")
                subprocess.check_call(["gh", "run", "rerun", "--repo", REPOSITORY, "--job", job_id])


def main() -> None:
    parser = argparse.ArgumentParser(description="Nightly CI analysis")
    commands = parser.add_subparsers(dest="command", required=True)
    publish_parser = commands.add_parser("publish", help="Print or create nightly issues")
    publish_parser.add_argument("--run-url", required=True, help="URL of the Nightly workflow run")
    rerun_parser = commands.add_parser("rerun", help="Retry selected nightly jobs once")
    rerun_parser.add_argument("--run-ids", required=True, help="Space-separated workflow run IDs")
    for subparser in (publish_parser, rerun_parser):
        subparser.add_argument("analysis", type=Path)
        subparser.add_argument("--dry-run", action="store_true", help="Preview changes")
    args = parser.parse_args()
    analysis = json.loads(args.analysis.read_text())
    if args.command == "publish":
        publish(analysis, run_url=args.run_url, dry_run=args.dry_run)
    elif args.command == "rerun":
        run_ids = {int(value) for value in args.run_ids.split()}
        rerun(analysis, run_ids=run_ids, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
