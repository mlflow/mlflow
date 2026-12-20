# /// script
# requires-python = ">=3.11"
# dependencies = ["mlflow-skinny"]
#
# [tool.uv]
# exclude-newer = "P7D"
# ///
"""Collect reviewer votes on feature verification reports and log them to MLflow.

Reviewers react 👍 or 👎 to a report comment, and may explain a 👎 in a reply that starts with
/verification. Only votes from people with write access count, and the report's author can't
vote on their own report. Each report becomes one MLflow run, updated in place on every pass.

Usage:
    uv run .claude/skills/feature-verify/scripts/feedback.py --repo mlflow/mlflow
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from functools import cache
from typing import Any

MARKER = "<!-- feature-verify-report:v1 "
REASON_COMMAND = "/verification"
VOTES = {"+1": "up", "-1": "down"}
VOTING_ROLES = {"admin", "maintain", "write"}
# MLflow rejects tag values longer than 8,000 characters.
MAX_TAG_LENGTH = 8000
MAX_REASON_LENGTH = 500


def gh_api(path: str) -> list[Any]:
    pages = json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", path]))
    return [item for page in pages for item in page]


@cache
def role(repo: str, login: str) -> str:
    try:
        output = subprocess.check_output(
            ["gh", "api", f"repos/{repo}/collaborators/{login}/permission", "--jq", ".role_name"],
            text=True,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as error:
        # A deleted or renamed account has no role. Anything else must fail the pass: dropping
        # its votes would overwrite good data on the next log().
        if "HTTP 404" not in (error.stderr or ""):
            raise
        return "none"
    return output.strip()


def reasons_tag(reasons: dict[str, str]) -> str:
    # A per-reason cap plus ensure_ascii keeps the JSON parseable under the tag length limit.
    # shortcut: with many long reasons the longest are dropped to fit; switch to log_dict if
    # that ever loses data.
    short = {login: reason[:MAX_REASON_LENGTH] for login, reason in reasons.items()}
    dumped = json.dumps(short, ensure_ascii=False)
    while len(dumped) > MAX_TAG_LENGTH and short:
        del short[max(short, key=lambda login: len(short[login]))]
        dumped = json.dumps(short, ensure_ascii=False)
    return dumped


def parse_marker(body: str) -> dict[str, Any] | None:
    start = body.find(MARKER)
    if start == -1:
        return None
    end = body.find(" -->", start)
    try:
        value = json.loads(body[start + len(MARKER) : end])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def reasons(repo: str, pr: int, since: str, until: str) -> dict[str, str]:
    latest: dict[str, str] = {}
    for comment in gh_api(f"repos/{repo}/issues/{pr}/comments?since={since}&per_page=100"):
        body = comment["body"].strip()
        if since <= comment["created_at"] < until and body.startswith(REASON_COMMAND):
            latest[comment["user"]["login"]] = body.removeprefix(REASON_COMMAND).strip()
    return latest


def collect(repo: str, since: str) -> list[dict[str, Any]]:
    # shortcut: listing by `since` only finds reports created or edited in the window, so votes
    # cast after it are missed. Widen --days if reports stay open longer.
    reports = []
    for comment in gh_api(f"repos/{repo}/issues/comments?since={since}&per_page=100"):
        if (marker := parse_marker(comment["body"])) is None:
            continue
        author = comment["user"]["login"]
        votes: dict[str, list[str]] = {"up": [], "down": []}
        for reaction in gh_api(f"repos/{repo}/issues/comments/{comment['id']}/reactions"):
            login = reaction["user"]["login"]
            vote = VOTES.get(reaction["content"])
            if vote and login != author and role(repo, login) in VOTING_ROLES:
                votes[vote].append(login)
        reports.append({
            "comment_id": str(comment["id"]),
            "created_at": comment["created_at"],
            "url": comment["html_url"],
            "pr": int(comment["issue_url"].rsplit("/", 1)[1]),
            "author": author,
            "head": marker.get("head"),
            "report_verdict": marker.get("verdict"),
            "features": marker.get("features", []),
            "up": sorted(votes["up"]),
            "down": sorted(votes["down"]),
        })
    # A reply explains the report it follows, so it must not reach earlier reports on the same PR.
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for report in reports:
        later = [
            r["created_at"]
            for r in reports
            if r["pr"] == report["pr"] and r["created_at"] > report["created_at"]
        ]
        found = reasons(repo, report["pr"], report["created_at"], min(later) if later else now)
        report["reasons"] = {login: found[login] for login in report["down"] if login in found}
    return reports


def log(client: Any, feedback: list[dict[str, Any]], experiment_id: str) -> None:
    for item in feedback:
        comment_id = item["comment_id"]
        runs = client.search_runs(
            [experiment_id], filter_string=f"tags.comment_id = '{comment_id}'", max_results=1
        )
        if runs:
            run_id = runs[0].info.run_id
        else:
            run_name = f"pr-{item['pr']}-{comment_id}"
            run_id = client.create_run(experiment_id, run_name=run_name).info.run_id
            # Tags and metrics still update a finished run; left as created, it stays Running.
            client.set_terminated(run_id)
        tags = {
            "comment_id": comment_id,
            "url": item["url"],
            "pr": str(item["pr"]),
            "author": item["author"],
            "head": str(item["head"]),
            "report_verdict": str(item["report_verdict"]),
            "features": ",".join(item["features"]),
            "up_voters": ",".join(item["up"]),
            "down_voters": ",".join(item["down"]),
            "down_reasons": reasons_tag(item["reasons"]),
        }
        for key, value in tags.items():
            client.set_tag(run_id, key, value[:MAX_TAG_LENGTH])
        client.log_metric(run_id, "up_votes", len(item["up"]))
        client.log_metric(run_id, "down_votes", len(item["down"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default="mlflow/mlflow")
    parser.add_argument("--days", type=int, default=30, help="Look at reports from this window")
    args = parser.parse_args()

    start = datetime.now(timezone.utc) - timedelta(days=args.days)
    feedback = collect(args.repo, start.strftime("%Y-%m-%dT%H:%M:%SZ"))
    sys.stdout.write(json.dumps(feedback, indent=2) + "\n")
    # Unset repository settings resolve to empty strings, so logging stays off until they exist.
    if os.environ.get("MLFLOW_TRACKING_URI") and (
        experiment_id := os.environ.get("MLFLOW_EXPERIMENT_ID")
    ):
        # The lint job runs the skill tests without mlflow, so only the logging path imports it.
        from mlflow import MlflowClient

        log(MlflowClient(), feedback, experiment_id)
        sys.stderr.write(f"Logged {len(feedback)} reports to experiment {experiment_id}.\n")
    else:
        sys.stderr.write("MLFLOW_TRACKING_URI or MLFLOW_EXPERIMENT_ID is unset; nothing logged.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
