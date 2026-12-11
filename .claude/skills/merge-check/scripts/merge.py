import hashlib
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, cast

REPO = os.environ["GITHUB_REPOSITORY"]
MAX_ASSESSMENTS = 32
MAX_DRY_RUN_ASSESSMENTS = 3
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
    "autoMergeRequest",
]
ISSUE_BRANCH = r"triage/issue-([1-9][0-9]*)"
COPILOT = "copilot-pull-request-reviewer[bot]"
REVIEWERS = {COPILOT, "mlflow-review[bot]"}


class Author(TypedDict):
    login: str


class AutoMergeRequest(TypedDict):
    enabledAt: str


class PullRequest(TypedDict):
    number: int
    state: str
    isDraft: bool
    author: Author | None
    isCrossRepository: bool
    headRefName: str
    headRefOid: str
    baseRefName: str
    baseRefOid: str
    title: str
    body: str
    changedFiles: int
    autoMergeRequest: AutoMergeRequest | None


class Candidate(TypedDict):
    number: int
    head: str
    name: str


class Verdict(TypedDict):
    merge: bool
    rationale: str


def revision_link(number: int, head: str) -> str:
    url = f"https://github.com/{REPO}/pull/{number}"
    return f"[PR #{number}]({url}) at [`{head[:12]}`]({url}/commits/{head})"


def gh(*args: str) -> bytes:
    return subprocess.check_output(["gh", *args])


def write_output(name: str, value: bool | list[Candidate]) -> None:
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as f:
        print(f"{name}={json.dumps(value, separators=(',', ':'))}", file=f)


def requested_numbers() -> list[str]:
    selection = os.environ.get("PR_NUMBERS", "").strip()
    if selection in {"", "0"}:
        return []
    numbers = [n.strip() for n in selection.split(",")]
    if not all(re.fullmatch(r"[1-9][0-9]*", n) for n in numbers):
        raise ValueError("Expected comma-separated positive PR numbers")
    return list(dict.fromkeys(numbers))


def pulls(numbers: list[str]) -> list[PullRequest]:
    fields = ",".join(FIELDS)
    if numbers:
        return [json.loads(gh("pr", "view", n, "--repo", REPO, "--json", fields)) for n in numbers]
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
    approved: set[str] = set()
    for page in pages:
        for review in page:
            login = (review["user"] or {}).get("login")
            if login in REVIEWERS and review["commit_id"] == head:
                approves = review["state"] == "APPROVED"
                if login == COPILOT and review["state"] == "COMMENTED":
                    # Copilot puts its assessment at the top of the review overview.
                    body = (review["body"] or "").strip().removeprefix("<!-- ccr-overview-v2 -->")
                    heading = body.lstrip().partition("\n")[0].rstrip()
                    approves = heading == "### 🟢 Approval recommended"
                if approves:
                    approved.add(login)
                else:
                    approved.discard(login)
    return sorted(REVIEWERS - approved)


def candidate(pr: PullRequest, *, requested: bool = False) -> Candidate | None:
    triage = (
        not pr["isCrossRepository"]
        and pr["author"] is not None
        and pr["author"].get("login") == "app/mlflow-app"
        and pr["headRefName"].startswith("triage/issue-")
    )
    number = pr["number"]
    head = pr["headRefOid"]
    if not requested:
        if not triage or pr["state"] != "OPEN" or pr["isDraft"]:
            return None
        if pr["baseRefName"] != os.environ["BASE_BRANCH"]:
            return None
        # For now, skip fixes for mlflow/internal issues, which get a `triage/issue-x<hash>` branch.
        if not re.fullmatch(ISSUE_BRANCH, pr["headRefName"]) or "mlflow/internal" in pr["body"]:
            return None
        if missing := missing_approvals(number, head):
            with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
                print(
                    f"- {revision_link(number, head)} awaits approval from {', '.join(missing)}.",
                    file=summary,
                )
            return None
    issue = None
    if triage and (match := re.fullmatch(ISSUE_BRANCH, pr["headRefName"])):
        issue = json.loads(
            gh("issue", "view", match[1], "--repo", REPO, "--json", "number,title,body")
        )
    # Commits landing on the target branch can advance its tip during an assessment.
    agent = [os.environ["MODEL"], os.environ["EFFORT"]]
    inputs = [pr["baseRefName"], pr["title"], pr["body"], issue, agent]
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    # A summary-only run must not prevent a later live run from acting on the same revision.
    suffix = "-auto" if os.environ.get("AUTO_MERGE") == "true" else ""
    return {
        "number": number,
        "head": head,
        "name": f"merge-verdict-{number}-{head}-{key}{suffix}.json",
    }


def assessed_run(name: str) -> int | None:
    artifacts = json.loads(gh("api", f"repos/{REPO}/actions/artifacts?name={name}&per_page=100"))
    # Any workflow can upload an artifact under this name, including one triggered from a fork.
    return next(
        (
            run["id"]
            for a in artifacts["artifacts"]
            if not a["expired"]
            and (run := a["workflow_run"])
            and run["head_branch"] == os.environ["GITHUB_REF_NAME"]
            and run["head_repository_id"] == run["repository_id"]
        ),
        None,
    )


def collect() -> None:
    candidates: list[Candidate] = []
    scheduled = os.environ["GITHUB_EVENT_NAME"] == "schedule"
    numbers = requested_numbers()
    # A dry run that names no PRs only previews a sample.
    sample = os.environ.get("DRY_RUN") == "true" and not numbers
    limit = MAX_DRY_RUN_ASSESSMENTS if sample else MAX_ASSESSMENTS
    for pr in pulls(numbers):
        if not (entry := candidate(pr, requested=str(pr["number"]) in numbers)):
            continue
        number = entry["number"]
        # Identical inputs yield the same verdict, so a scheduled run assesses each revision once
        # until its artifact expires. A manual run always assesses again.
        if scheduled and (run := assessed_run(entry["name"])):
            with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
                print(
                    f"- {revision_link(number, entry['head'])} was already assessed in "
                    f"[run {run}](https://github.com/{REPO}/actions/runs/{run}).",
                    file=summary,
                )
            continue
        candidates.append(entry)
        if len(candidates) == limit:
            break
    write_output("candidates", candidates)


def current_candidate() -> PullRequest | None:
    (pr,) = pulls([os.environ["PR_NUMBER"]])
    result = candidate(pr, requested=str(pr["number"]) in requested_numbers())
    if result and result["name"] == os.environ["ARTIFACT"]:
        return pr
    return None


def prepare() -> None:
    if not (pr := current_candidate()):
        return
    # A merged head can already be part of its base. GitHub retains the PR's original diff.
    if pr["state"] == "MERGED":
        endpoint = f"repos/{REPO}/pulls/{pr['number']}"
    else:
        endpoint = f"repos/{REPO}/compare/{pr['baseRefOid']}...{pr['headRefOid']}"
    diff = gh("api", "-H", "Accept: application/vnd.github.diff", endpoint)
    if (
        not diff
        or sum(line.startswith(b"diff --git ") for line in diff.splitlines()) != pr["changedFiles"]
    ):
        raise ValueError("Could not verify the complete PR diff")
    directory = Path(os.environ["RUNNER_TEMP"]) / "merge-check"
    data = {
        "number": pr["number"],
        "title": pr["title"],
        "body": pr["body"],
        "head": pr["headRefOid"],
        "diff": subprocess.check_output([".claude/scripts/mask-diff.sh"], input=diff).decode(),
    }
    directory.mkdir(exist_ok=True)
    (directory / "input.json").write_text(json.dumps(data))
    write_output("ready", True)


def validate() -> None:
    subprocess.check_call([
        "uvx",
        "check-jsonschema@0.37.4",
        "--schemafile",
        Path(__file__).parents[1] / "payload.schema.yml",
        Path(os.environ["RUNNER_TEMP"]) / "merge-check" / "verdict.json",
    ])
    # The PR or its source issue can change while Claude is reading it through gh.
    write_output("current", bool(current_candidate()))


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
    approved: list[Candidate] = []
    verdicts = Path(os.environ["RUNNER_TEMP"]) / "verdicts"
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        print(f"Model: `{os.environ['MODEL']}`, effort: `{os.environ['EFFORT']}`\n", file=summary)
        if os.environ.get("AUTO_MERGE") != "true":
            print("Auto-merge is disabled for this run.\n", file=summary)
        if not candidates:
            print("No PRs to assess.", file=summary)
        for pr in candidates:
            print(f"### {revision_link(pr['number'], pr['head'])}\n", file=summary)
            path = verdicts / pr["name"]
            if not path.is_file():
                print("No verdict available for this revision.\n", file=summary)
                continue
            value = verdict(path.read_bytes())
            emoji = "✅" if value["merge"] else "✋"
            print(f"{emoji} `merge: {json.dumps(value['merge'])}`\n", file=summary)
            rationale = "<br>".join(html.escape(value["rationale"]).splitlines())
            print(f"<p>{rationale}</p>\n", file=summary)
            if value["merge"]:
                approved.append(pr)
    write_output("approved", approved)


def request_auto_merge(entry: Candidate) -> str:
    number = str(entry["number"])
    (pr,) = pulls([number])
    if candidate(pr) != entry:
        return "Skipped because the assessment is stale or the PR is ineligible."
    if pr["autoMergeRequest"] is not None:
        return "Auto-merge is already enabled."
    gh(
        "pr",
        "merge",
        number,
        "--repo",
        REPO,
        "--auto",
        "--squash",
        "--match-head-commit",
        entry["head"],
    )
    return "Requested auto-merge."


def enable_auto_merge() -> None:
    approved: list[Candidate] = json.loads(os.environ["APPROVED"])
    failed: list[int] = []
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        for entry in approved:
            try:
                status = request_auto_merge(entry)
            except subprocess.CalledProcessError:
                failed.append(entry["number"])
                status = "Failed to request auto-merge. See the job log."
            print(f"- {revision_link(entry['number'], entry['head'])} — {status}", file=summary)
    if failed:
        raise SystemExit(f"Auto-merge failed for PRs {failed}")


if __name__ == "__main__":
    match sys.argv[1]:
        case "collect":
            collect()
        case "prepare":
            prepare()
        case "validate":
            validate()
        case "publish":
            publish()
        case "enable-auto-merge":
            enable_auto_merge()
