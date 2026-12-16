from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

REPOSITORY = "mlflow/mlflow"


def warn(message: str) -> None:
    if path := os.environ.get("NIGHTLY_WARNINGS"):
        # The workflow replays these commands after processing untrusted output.
        escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        with Path(path).open("a") as warnings:
            warnings.write(f"::warning::{escaped}\n")
    else:
        sys.stderr.write(f"Warning: {message}\n")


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


def publish(analysis: dict[str, Any], *, run_url: str, run_ids: set[int], dry_run: bool) -> None:
    new_count = 0
    selected: set[int] = set()
    for group in analysis["groups"]:
        if group["verdict"] == "rerun":
            for job in group["jobs"]:
                url = job["job_run_url"]
                try:
                    rerun(url, run_ids=run_ids, selected=selected, dry_run=dry_run)
                except subprocess.CalledProcessError as e:
                    warn(f"Skipping {url}, {e}")
            continue
        if group["verdict"] != "new":
            sys.stdout.write(f"{group['verdict']}: {group['summary']}\n")
            continue
        body = issue_body(group, run_url)
        new_count += 1
        if dry_run:
            sys.stdout.write(f"Would create issue: {group['title']}\n\n{body}\n\n")
        else:
            issue = api(
                "issues", {"title": group["title"], "body": body, "labels": ["nightly", "bug"]}
            )
            number = issue["number"]
            sys.stdout.write(f"Created https://github.com/{REPOSITORY}/issues/{number}\n")
    if new_count == 0:
        sys.stdout.write("No new nightly issues.\n")


def rerun(url: str, *, run_ids: set[int], selected: set[int], dry_run: bool) -> None:
    # The schema fixes the URL format, but the agent can supply arbitrary IDs.
    run, _, job_id = url.rsplit("/", 3)[1:]
    run_id = int(run)
    if run_id not in run_ids:
        warn(f"Skipping {url}, run was not supplied to Nightly.")
        return
    if run_id in selected:
        sys.stdout.write(f"Skipping {url}, already selected a job for this run.\n")
        return
    workflow = api(f"actions/runs/{run_id}")
    if workflow["status"] != "completed" or workflow["run_attempt"] != 1:
        sys.stdout.write(f"Skipping {url}, run is active or already retried.\n")
        return
    target = api(f"actions/jobs/{int(job_id)}")
    if target["run_id"] != run_id or target["run_attempt"] != 1:
        warn(f"Skipping {url}, job does not belong to run {run_id} attempt 1.")
        return
    if target["conclusion"] not in {"failure", "timed_out", "cancelled"}:
        warn(f"Skipping {url}, job conclusion is {target['conclusion']}.")
        return
    selected.add(run_id)
    if dry_run:
        sys.stdout.write(f"Would rerun {url}\n")
    else:
        sys.stdout.write(f"Rerunning {url}\n")
        subprocess.check_call(["gh", "run", "rerun", "--repo", REPOSITORY, "--job", job_id])


def main() -> None:
    parser = argparse.ArgumentParser(description="Nightly CI analysis")
    commands = parser.add_subparsers(dest="command", required=True)
    publish_parser = commands.add_parser(
        "publish", help="Publish nightly issues and retry selected jobs"
    )
    publish_parser.add_argument("--run-url", required=True, help="URL of the Nightly workflow run")
    publish_parser.add_argument("--run-ids", required=True, help="Space-separated workflow run IDs")
    publish_parser.add_argument("analysis", type=Path)
    publish_parser.add_argument("--dry-run", action="store_true", help="Preview changes")
    args = parser.parse_args()
    if args.command == "publish":
        publish(
            json.loads(args.analysis.read_text()),
            run_url=args.run_url,
            run_ids={int(value) for value in args.run_ids.split()},
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
