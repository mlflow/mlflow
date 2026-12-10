import hashlib
import html
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from functools import cache
from pathlib import Path
from typing import Any, TypedDict, cast

REPO = os.environ["GITHUB_REPOSITORY"]
MAX_ASSESSMENTS = 32
FIELDS = [
    "number",
    "state",
    "isDraft",
    "author",
    "isCrossRepository",
    "headRefName",
    "headRefOid",
    "baseRefName",
    "baseRefOid",
    "title",
    "body",
    "changedFiles",
]
COPILOT = "copilot-pull-request-reviewer[bot]"
REVIEWERS = {COPILOT, "mlflow-review[bot]"}


class PullRequest(TypedDict):
    number: int
    state: str
    isDraft: bool
    author: dict[str, object] | None
    isCrossRepository: bool
    headRefName: str
    headRefOid: str
    baseRefName: str
    baseRefOid: str
    title: str
    body: str
    changedFiles: int


class Candidate(TypedDict):
    number: int
    head: str
    name: str
    id: int | None


class Verdict(TypedDict):
    merge: bool
    rationale: str


def gh(*args: str) -> bytes:
    return subprocess.check_output(["gh", *args])


def api(path: str) -> dict[str, Any]:
    response: dict[str, Any] = json.loads(gh("api", f"repos/{REPO}/{path}"))
    return response


def output(name: str, value: bool | list[Candidate]) -> None:
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as f:
        print(f"{name}={json.dumps(value, separators=(',', ':'))}", file=f)


def requested_numbers() -> list[str]:
    selection = os.environ.get("PR_NUMBERS", "").strip()
    if selection in {"", "0"}:
        return []
    numbers = [number.strip() for number in selection.split(",")]
    if not all(re.fullmatch(r"[1-9][0-9]*", number) for number in numbers):
        raise ValueError("Expected comma-separated positive PR numbers")
    return list(dict.fromkeys(numbers))


def pulls(numbers: list[str]) -> list[PullRequest]:
    fields = ",".join(FIELDS)
    if numbers:
        return [
            json.loads(gh("pr", "view", number, "--repo", REPO, "--json", fields))
            for number in numbers
        ]
    prs: list[PullRequest] = json.loads(
        gh(
            "pr",
            "list",
            "--repo",
            REPO,
            "--app",
            "mlflow-app",
            "--base",
            os.environ["BASE_BRANCH"],
            "--state",
            "open",
            "--search",
            "draft:false head:triage/issue-",
            "--limit",
            "1000",
            "--json",
            fields,
        )
    )
    return prs


def missing_approvals(number: int, head: str) -> list[str]:
    pages = json.loads(
        gh("api", "--paginate", "--slurp", f"repos/{REPO}/pulls/{number}/reviews?per_page=100")
    )
    # GitHub returns reviews in chronological order, including superseded and dismissed reviews.
    approved = set()
    for page in pages:
        for review in page:
            login = (review["user"] or {}).get("login")
            if login in REVIEWERS:
                approves = review["state"] == "APPROVED"
                if login == COPILOT and review["state"] == "COMMENTED":
                    # Copilot puts its assessment at the top of the review overview.
                    body = (review["body"] or "").strip().removeprefix("<!-- ccr-overview-v2 -->")
                    heading = body.lstrip().partition("\n")[0].rstrip()
                    approves = heading == "### 🟢 Approval recommended"
                if approves and review["commit_id"] == head:
                    approved.add(login)
                else:
                    approved.discard(login)
    return sorted(REVIEWERS - approved)


def candidate(pr: PullRequest) -> tuple[Candidate, list[str]] | None:
    triage = (
        not pr["isCrossRepository"]
        and (pr["author"] or {}).get("login") == "app/mlflow-app"
        and pr["headRefName"].startswith("triage/issue-")
    )
    number = pr["number"]
    head = pr["headRefOid"]
    if str(number) not in requested_numbers():
        if not triage or pr["state"] != "OPEN" or pr["isDraft"]:
            return None
        if pr["baseRefName"] != os.environ["BASE_BRANCH"]:
            return None
        if missing := missing_approvals(number, head):
            with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
                print(
                    f"- PR #{number} at `{head[:12]}` awaits approval from {', '.join(missing)}.",
                    file=summary,
                )
            return None
    commands = [f"gh pr view {number} --repo {REPO} --json title,body,headRefOid"]
    issue = None
    if triage and (match := re.fullmatch(r"triage/issue-([1-9][0-9]*)", pr["headRefName"])):
        issue_cmd = ["gh", "issue", "view", match[1], "--repo", REPO, "--json", "title,body"]
        issue = json.loads(subprocess.check_output(issue_cmd))
        commands.append(" ".join(issue_cmd))
    inputs = [
        pr["baseRefName"],
        pr["title"],
        pr["body"],
        commands,
        issue,
        os.environ["MODEL"],
        os.environ["POLICY"],
    ]
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return {
        "number": number,
        "head": head,
        "name": f"merge-verdict-{number}-{head}-{key}",
        "id": None,
    }, commands


@cache
def from_merge_workflow(run_id: int) -> bool:
    run = api(f"actions/runs/{run_id}")
    return (
        run["path"] == ".github/workflows/merge.yml"
        and (run["head_repository"] or {}).get("full_name") == REPO
        and run["head_branch"] == os.environ["GITHUB_REF_NAME"]
        and run["event"] in {"schedule", "workflow_dispatch"}
    )


def collect() -> None:
    candidates: list[Candidate] = []
    uncached: list[Candidate] = []
    for pr in pulls(requested_numbers()):
        if not (result := candidate(pr)):
            continue
        entry, _ = result
        artifacts = api(f"actions/artifacts?name={entry['name']}")["artifacts"]
        entry["id"] = next(
            (
                a["id"]
                for a in artifacts
                if not a["expired"] and from_merge_workflow(a["workflow_run"]["id"])
            ),
            None,
        )
        if entry["id"] is None:
            if len(uncached) == MAX_ASSESSMENTS:
                continue
            uncached.append(entry)
        candidates.append(entry)
    output("candidates", candidates)
    output("uncached", uncached)


def current_candidate() -> tuple[PullRequest, list[str]] | None:
    (pr,) = pulls([os.environ["PR_NUMBER"]])
    result = candidate(pr)
    if result and result[0]["name"] == os.environ["ARTIFACT"]:
        return pr, result[1]
    return None


def prepare() -> None:
    if not (current := current_candidate()):
        return
    pr, commands = current
    diff = gh(
        "api",
        "-H",
        "Accept: application/vnd.github.diff",
        f"repos/{REPO}/compare/{pr['baseRefOid']}...{pr['headRefOid']}",
    )
    if (
        not diff
        or sum(line.startswith(b"diff --git ") for line in diff.splitlines()) != pr["changedFiles"]
    ):
        raise ValueError("Could not verify the complete PR diff")
    data = {
        "number": pr["number"],
        "title": pr["title"],
        "body": pr["body"],
        "diff": subprocess.check_output([".claude/scripts/mask-diff.sh"], input=diff).decode(),
        "commands": commands,
    }
    Path("input.json").write_text(json.dumps(data))
    output("ready", True)


def verdict(raw: str | bytes | bytearray) -> Verdict:
    value = json.loads(raw)
    if not (
        isinstance(value, dict)
        and value.keys() == {"merge", "rationale"}
        and isinstance(value["merge"], bool)
        and isinstance(value["rationale"], str)
        and value["rationale"].strip()
    ):
        raise ValueError("Expected a boolean merge and a nonempty rationale")
    return cast(Verdict, value)


def publish() -> None:
    candidates: list[Candidate] = json.loads(os.environ["CANDIDATES"])
    current: dict[str, int] = {}
    if any(pr["id"] is None for pr in candidates):
        pages = json.loads(
            gh(
                "api",
                "--paginate",
                "--slurp",
                f"repos/{REPO}/actions/runs/{os.environ['GITHUB_RUN_ID']}/artifacts?per_page=100",
            )
        )
        current = {a["name"]: a["id"] for page in pages for a in page["artifacts"]}
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        if not candidates:
            print("No eligible triage PRs.", file=summary)
        for pr in candidates:
            print(f"### PR #{pr['number']} at `{pr['head'][:12]}`\n", file=summary)
            if not (artifact_id := pr["id"] or current.get(pr["name"])):
                print("No verdict available for this revision.\n", file=summary)
                continue
            archive = gh("api", f"repos/{REPO}/actions/artifacts/{artifact_id}/zip")
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                value = verdict(z.read("verdict.json"))
            if pr["id"]:
                print("Reused saved verdict.\n", file=summary)
            print(
                f"<pre>{html.escape(json.dumps(value, indent=2, ensure_ascii=False))}</pre>\n",
                file=summary,
            )


if __name__ == "__main__":
    match sys.argv[1]:
        case "collect":
            collect()
        case "prepare":
            prepare()
        case "validate":
            verdict((Path(os.environ["RUNNER_TEMP"]) / "verdict.json").read_bytes())
            # The PR or its source issue can change while Claude is reading it through gh.
            output("current", bool(current_candidate()))
        case "publish":
            publish()
