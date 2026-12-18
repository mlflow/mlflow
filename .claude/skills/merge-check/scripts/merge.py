import hashlib
import html
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import TypedDict, cast
from zipfile import ZipFile

REPO = os.environ["GITHUB_REPOSITORY"]
MAX_ASSESSMENTS = 32
MAX_DRY_RUN_ASSESSMENTS = 3
MAX_RATIONALE_LENGTH = 500
FIELDS = [
    "id",
    "mergeStateStatus",
    "reviewDecision",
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
# Review requests list Copilot under the login `Copilot`, so match its account ID instead.
COPILOT_ID = 175728472
MLFLOW_REVIEW = "mlflow-review[bot]"
REVIEWERS = {COPILOT, MLFLOW_REVIEW}


QUEUE_STATUS_QUERY = """query($id: ID!) {
  node(id: $id) {
    ... on PullRequest {
      isInMergeQueue
      timelineItems(last: 1, itemTypes: [
        PULL_REQUEST_COMMIT, HEAD_REF_FORCE_PUSHED_EVENT,
        AUTO_MERGE_DISABLED_EVENT, REMOVED_FROM_MERGE_QUEUE_EVENT
      ]) {
        nodes { __typename ... on RemovedFromMergeQueueEvent { beforeCommit { oid } } }
      }
    }
  }
}"""


class Author(TypedDict):
    login: str


class AutoMergeRequest(TypedDict):
    enabledAt: str


class PullRequest(TypedDict):
    id: str
    mergeStateStatus: str
    reviewDecision: str | None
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


class Review(TypedDict):
    author: str
    commit: str | None
    submitted_at: str
    body: str


class Candidate(TypedDict):
    number: int
    head: str
    name: str


class CachedVerdict(TypedDict):
    candidate: Candidate
    artifact_id: int


class WorkflowRun(TypedDict):
    path: str
    event: str
    head_sha: str
    html_url: str
    run_attempt: int
    run_started_at: str


class Verdict(TypedDict):
    merge: bool
    rationale: str


class RationaleCommentError(Exception):
    pass


def revision_link(number: int, head: str) -> str:
    url = f"https://github.com/{REPO}/pull/{number}"
    return f"[PR #{number}]({url}) at [`{head[:12]}`]({url}/commits/{head})"


def gh(*args: str, stdin: bytes | None = None, token: str | None = None) -> bytes:
    env = {**os.environ, "GH_TOKEN": token} if token is not None else None
    return subprocess.check_output(["gh", *args], input=stdin, env=env)


def write_output(name: str, value: bool | Sequence[Candidate | CachedVerdict]) -> None:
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


def approved_reviews(number: int) -> dict[str, Review]:
    pages = json.loads(
        gh("api", "--paginate", "--slurp", f"repos/{REPO}/pulls/{number}/reviews?per_page=100")
    )
    # GitHub returns reviews in chronological order, including superseded and dismissed reviews.
    # A reviewer's latest review counts even if it covers a commit older than the head.
    approvals: dict[str, Review] = {}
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
                if approves:
                    approvals[login] = {
                        "author": login,
                        "commit": review["commit_id"],
                        "submitted_at": review["submitted_at"],
                        "body": review.get("body") or "",
                    }
                else:
                    approvals.pop(login, None)
    return approvals


def candidate(pr: PullRequest, *, requested: bool = False) -> tuple[Candidate, list[Review]] | None:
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
        if pr["reviewDecision"] == "CHANGES_REQUESTED":
            return None
        # For now, skip fixes for mlflow/internal issues, which get a `triage/issue-x<hash>` branch.
        if not re.fullmatch(ISSUE_BRANCH, pr["headRefName"]) or "mlflow/internal" in pr["body"]:
            return None
    approvals = approved_reviews(number)
    if not requested:
        reason = None
        if missing := sorted(REVIEWERS - approvals.keys()):
            reason = f"awaits approval from {', '.join(missing)}"
        # `/review` runs after every pushed fix, so its approval of an older commit means
        # a review of the head is pending. Copilot reviews again only on request.
        elif approvals[MLFLOW_REVIEW]["commit"] != head:
            reason = f"awaits approval of this commit from {MLFLOW_REVIEW}"
        elif approvals[COPILOT]["commit"] != head and any(
            reviewer["id"] == COPILOT_ID
            for reviewer in json.loads(
                gh("api", f"repos/{REPO}/pulls/{number}/requested_reviewers")
            )["users"]
        ):
            reason = f"awaits approval of this commit from {COPILOT}"
        if reason:
            with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
                print(f"- {revision_link(number, head)} {reason}.", file=summary)
            return None
    reviews = [approvals[k] for k in sorted(approvals)]
    issue = None
    if triage and (match := re.fullmatch(ISSUE_BRANCH, pr["headRefName"])):
        issue = json.loads(
            gh("issue", "view", match[1], "--repo", REPO, "--json", "number,title,body")
        )
    # Commits landing on the target branch can advance its tip during an assessment.
    agent = [os.environ["MODEL"], os.environ["EFFORT"]]
    inputs = [
        pr["baseRefName"],
        pr["title"],
        pr["body"],
        issue,
        reviews,
        agent,
        MAX_RATIONALE_LENGTH,
    ]
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    # A summary-only run must not prevent a later live run from acting on the same revision.
    suffix = "-auto" if os.environ.get("AUTO_MERGE") == "true" else ""
    entry: Candidate = {
        "number": number,
        "head": head,
        "name": f"merge-verdict-{number}-{head}-{key}{suffix}",
    }
    return entry, reviews


@cache
def workflow_run(run_id: int, attempt: int | None = None) -> WorkflowRun:
    endpoint = f"repos/{REPO}/actions/runs/{run_id}"
    if attempt is not None:
        endpoint += f"/attempts/{attempt}"
    run: WorkflowRun = json.loads(gh("api", endpoint))
    return run


@cache
def trusted_run(run_id: int) -> bool:
    run = workflow_run(run_id)
    if run["path"] != ".github/workflows/merge.yml":
        return False
    if run["event"] == "schedule":
        return True
    if run["event"] != "workflow_dispatch":
        return False
    # A tag and a protected branch can have the same short name in workflow_run.
    base = os.environ["GITHUB_SHA"]
    status = gh("api", f"repos/{REPO}/compare/{run['head_sha']}...{base}", "--jq", ".status")
    return status.strip() in {b"ahead", b"identical"}


def artifact_run_link(run_id: int, created_at: str) -> str:
    # A partial rerun can leave the verdict from an earlier attempt in place.
    run = workflow_run(run_id)
    while run["run_attempt"] > 1 and run["run_started_at"] > created_at:
        run = workflow_run(run_id, run["run_attempt"] - 1)
    return f"[run {run_id}]({run['html_url']}/attempts/{run['run_attempt']})"


def assessed_artifact(name: str) -> tuple[str, int] | None:
    artifacts = json.loads(gh("api", f"repos/{REPO}/actions/artifacts?name={name}&per_page=100"))
    for artifact in artifacts["artifacts"]:
        run = artifact["workflow_run"]
        if (
            not artifact["expired"]
            and run
            and run["head_branch"] == os.environ["GITHUB_REF_NAME"]
            and run["head_repository_id"] == run["repository_id"]
            and trusted_run(run["id"])
        ):
            return artifact_run_link(run["id"], artifact["created_at"]), artifact["id"]
    return None


def collect() -> None:
    candidates: list[Candidate] = []
    cached: list[CachedVerdict] = []
    scheduled = os.environ["GITHUB_EVENT_NAME"] == "schedule"
    numbers = requested_numbers()
    # A dry run that names no PRs only previews a sample.
    sample = os.environ.get("DRY_RUN") == "true" and not numbers
    limit = MAX_DRY_RUN_ASSESSMENTS if sample else MAX_ASSESSMENTS
    for pr in pulls(numbers):
        if not (result := candidate(pr, requested=str(pr["number"]) in numbers)):
            continue
        entry, _ = result
        number = entry["number"]
        # Identical inputs yield the same verdict, so a scheduled run assesses each revision once
        # until its artifact expires. A manual run always assesses again.
        if scheduled and (artifact := assessed_artifact(entry["name"])):
            run_link, artifact_id = artifact
            cached.append({"candidate": entry, "artifact_id": artifact_id})
            with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
                print(
                    f"- {revision_link(number, entry['head'])} was already assessed in {run_link}.",
                    file=summary,
                )
            continue
        candidates.append(entry)
        if len(candidates) == limit:
            break
    write_output("candidates", candidates)
    write_output("cached_verdicts", cached)


def current_candidate() -> tuple[PullRequest, list[Review]] | None:
    (pr,) = pulls([os.environ["PR_NUMBER"]])
    if not (result := candidate(pr, requested=str(pr["number"]) in requested_numbers())):
        return None
    entry, reviews = result
    return (pr, reviews) if entry["name"] == os.environ["ARTIFACT"] else None


def prepare() -> None:
    if not (result := current_candidate()):
        return
    pr, reviews = result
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
        "reviews": reviews,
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
    # The PR, its source issue, or the review evidence can change during the assessment.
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
    if len(value["rationale"]) > MAX_RATIONALE_LENGTH:
        raise ValueError(f"Rationale exceeds {MAX_RATIONALE_LENGTH} characters")
    return cast(Verdict, value)


def load_verdicts() -> list[tuple[Candidate, Verdict | None]]:
    candidates: list[Candidate] = json.loads(os.environ["CANDIDATES"])
    cached: list[CachedVerdict] = json.loads(os.environ["CACHED_VERDICTS"])
    verdicts = Path(os.environ["RUNNER_TEMP"]) / "verdicts"
    results: list[tuple[Candidate, Verdict | None]] = []
    for pr in candidates:
        path = verdicts / f"{pr['name']}.json"
        results.append((pr, verdict(path.read_bytes()) if path.is_file() else None))
    for record in cached:
        pr = record["candidate"]
        raw = gh(
            "api",
            f"repos/{REPO}/actions/artifacts/{record['artifact_id']}/zip",
            token=os.environ["ARTIFACT_TOKEN"],
        )
        with ZipFile(BytesIO(raw)) as archive:
            results.append((pr, verdict(archive.read(f"{pr['name']}.json"))))
    return results


def enable_auto_merge(entry: Candidate, rationale: str) -> str:
    number = str(entry["number"])
    (pr,) = pulls([number])
    result = candidate(pr)
    if not result or result[0] != entry:
        return "Skipped because the assessment is stale or the PR is ineligible."
    if pr["autoMergeRequest"] is not None:
        return "Auto-merge is already enabled."
    if pr["mergeStateStatus"] in {"DIRTY", "DRAFT", "UNKNOWN"}:
        return "Waiting for the PR to be eligible for auto-merge."
    pr_id = f"id={pr['id']}"
    queue = json.loads(gh("api", "graphql", "-f", pr_id, "-f", f"query={QUEUE_STATUS_QUERY}"))[
        "data"
    ]["node"]
    if queue["isInMergeQueue"]:
        return "Already in the merge queue."
    # A scheduled retry must respect cancellation until the head changes.
    if os.environ["GITHUB_EVENT_NAME"] == "schedule":
        match queue["timelineItems"]["nodes"]:
            case [{"__typename": "AutoMergeDisabledEvent"}]:
                return "Auto-merge was disabled for this revision."
            case [{"beforeCommit": {"oid": oid}}] if oid == entry["head"]:
                return "This revision was removed from the merge queue."
    if os.environ.get("AUTO_MERGE") != "true":
        return "Would enable auto-merge for the assessed commit."
    text = "<br>".join(html.escape(rationale).replace("@", "&#64;").splitlines())
    head = entry["head"]
    run_url = f"{os.environ['RUN_URL']}?pr={number}"
    comment = f"✅ Enabled auto-merge for {head} ([workflow run]({run_url})).\n\n<p>{text}</p>"
    gh("pr", "merge", number, "--repo", REPO, "--auto", "--match-head-commit", head)
    try:
        gh(
            "pr",
            "comment",
            number,
            "--repo",
            REPO,
            "--body-file",
            "-",
            stdin=comment.encode(),
        )
    except subprocess.CalledProcessError as e:
        raise RationaleCommentError from e
    return "Enabled auto-merge and posted the rationale."


def auto_merge() -> None:
    results = load_verdicts()
    failed: list[int] = []
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", buffering=1) as summary:
        print(f"Model: `{os.environ['MODEL']}`, effort: `{os.environ['EFFORT']}`\n", file=summary)
        if os.environ.get("AUTO_MERGE") != "true":
            print("Auto-merge is disabled for this run.\n", file=summary)
        if not results:
            print("No PRs to assess.", file=summary)
        for entry, result in results:
            print(f"### {revision_link(entry['number'], entry['head'])}\n", file=summary)
            if result is None:
                print("No verdict available for this revision.\n", file=summary)
                continue
            emoji = "✅" if result["merge"] else "✋"
            print(f"{emoji} `merge: {json.dumps(result['merge'])}`\n", file=summary)
            rationale = "<br>".join(html.escape(result["rationale"]).splitlines())
            print(f"<p>{rationale}</p>\n", file=summary)
            if not result["merge"]:
                continue
            try:
                status = enable_auto_merge(entry, result["rationale"])
            except RationaleCommentError:
                failed.append(entry["number"])
                status = "Enabled auto-merge, but posting the rationale failed."
            except subprocess.CalledProcessError:
                failed.append(entry["number"])
                status = "Failed to enable auto-merge. See the job log."
            print(f"{status}\n", file=summary)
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
        case "auto-merge":
            auto_merge()
