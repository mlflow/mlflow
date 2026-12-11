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


QUEUE_STATUS_QUERY = """query($id: ID!) {
  node(id: $id) {
    ... on PullRequest {
      isInMergeQueue
      timelineItems(last: 1, itemTypes: [REMOVED_FROM_MERGE_QUEUE_EVENT]) {
        nodes { ... on RemovedFromMergeQueueEvent { beforeCommit { oid } } }
      }
    }
  }
}"""
ENQUEUE_MUTATION = """mutation($id: ID!, $head: GitObjectID!) {
  enqueuePullRequest(input: {pullRequestId: $id, expectedHeadOid: $head}) {
    mergeQueueEntry { id }
  }
}"""


class Author(TypedDict):
    login: str


class AutoMergeRequest(TypedDict):
    enabledAt: str


class PullRequest(TypedDict):
    id: str
    mergeStateStatus: str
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


class CachedVerdict(TypedDict):
    candidate: Candidate
    artifact_id: int


class Verdict(TypedDict):
    merge: bool
    rationale: str


class RationaleCommentError(Exception):
    pass


def revision_link(number: int, head: str) -> str:
    url = f"https://github.com/{REPO}/pull/{number}"
    return f"[PR #{number}]({url}) at [`{head[:12]}`]({url}/commits/{head})"


def gh(*args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.check_output(["gh", *args], input=stdin)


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


def missing_approvals(number: int, head: str) -> list[str]:
    pages = json.loads(
        gh("api", "--paginate", "--slurp", f"repos/{REPO}/pulls/{number}/reviews?per_page=100")
    )
    # GitHub returns reviews in chronological order, including superseded and dismissed reviews.
    approvers: set[str] = set()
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
                    approvers.add(login)
                else:
                    approvers.discard(login)
    return sorted(REVIEWERS - approvers)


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
    inputs = [pr["baseRefName"], pr["title"], pr["body"], issue, agent, MAX_RATIONALE_LENGTH]
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    # A summary-only run must not prevent a later live run from acting on the same revision.
    suffix = "-auto" if os.environ.get("AUTO_MERGE") == "true" else ""
    return {
        "number": number,
        "head": head,
        "name": f"merge-verdict-{number}-{head}-{key}{suffix}",
    }


@cache
def trusted_run(run_id: int) -> bool:
    run = json.loads(gh("api", f"repos/{REPO}/actions/runs/{run_id}"))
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


def assessed_artifact(name: str) -> tuple[int, int] | None:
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
            return run["id"], artifact["id"]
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
        if not (entry := candidate(pr, requested=str(pr["number"]) in numbers)):
            continue
        number = entry["number"]
        # Identical inputs yield the same verdict, so a scheduled run assesses each revision once
        # until its artifact expires. A manual run always assesses again.
        if scheduled and (artifact := assessed_artifact(entry["name"])):
            run, artifact_id = artifact
            cached.append({"candidate": entry, "artifact_id": artifact_id})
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
    write_output("cached_verdicts", cached)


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
    if len(value["rationale"]) > MAX_RATIONALE_LENGTH:
        raise ValueError(f"Rationale exceeds {MAX_RATIONALE_LENGTH} characters")
    return cast(Verdict, value)


def summary() -> None:
    candidates: list[Candidate] = json.loads(os.environ["CANDIDATES"])
    cached: list[CachedVerdict] = json.loads(os.environ["CACHED_VERDICTS"])
    merge_candidates: list[Candidate] = []
    verdicts = Path(os.environ["RUNNER_TEMP"]) / "verdicts"
    verdicts.mkdir(exist_ok=True)
    for record in cached:
        pr = record["candidate"]
        raw = gh("api", f"repos/{REPO}/actions/artifacts/{record['artifact_id']}/zip")
        filename = f"{pr['name']}.json"
        with ZipFile(BytesIO(raw)) as archive:
            (verdicts / filename).write_bytes(archive.read(filename))
        candidates.append(pr)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary_file:
        print(
            f"Model: `{os.environ['MODEL']}`, effort: `{os.environ['EFFORT']}`\n", file=summary_file
        )
        if os.environ.get("AUTO_MERGE") != "true":
            print("Auto-merge is disabled for this run.\n", file=summary_file)
        if not candidates:
            print("No PRs to assess.", file=summary_file)
        for pr in candidates:
            print(f"### {revision_link(pr['number'], pr['head'])}\n", file=summary_file)
            path = verdicts / f"{pr['name']}.json"
            if not path.is_file():
                print("No verdict available for this revision.\n", file=summary_file)
                continue
            value = verdict(path.read_bytes())
            emoji = "✅" if value["merge"] else "✋"
            print(f"{emoji} `merge: {json.dumps(value['merge'])}`\n", file=summary_file)
            rationale = "<br>".join(html.escape(value["rationale"]).splitlines())
            print(f"<p>{rationale}</p>\n", file=summary_file)
            if value["merge"]:
                merge_candidates.append(pr)
    write_output("merge_candidates", merge_candidates)


def enable_auto_merge(entry: Candidate) -> str:
    number = str(entry["number"])
    (pr,) = pulls([number])
    if candidate(pr) != entry:
        return "Skipped because the assessment is stale or the PR is ineligible."
    if pr["autoMergeRequest"] is not None:
        return "Auto-merge is already enabled."
    if pr["mergeStateStatus"] in {"BLOCKED", "DIRTY", "DRAFT", "UNKNOWN"}:
        return "Waiting for the PR to be eligible for the merge queue."
    pr_id = f"id={pr['id']}"
    queue = json.loads(gh("api", "graphql", "-f", pr_id, "-f", f"query={QUEUE_STATUS_QUERY}"))[
        "data"
    ]["node"]
    if queue["isInMergeQueue"]:
        return "Already in the merge queue."
    # A scheduled retry must respect a maintainer's removal or a failed queue check.
    if os.environ["GITHUB_EVENT_NAME"] == "schedule":
        match queue["timelineItems"]["nodes"]:
            case [{"beforeCommit": {"oid": oid}}] if oid == entry["head"]:
                return "This revision was removed from the merge queue."
    path = Path(os.environ["RUNNER_TEMP"]) / "verdicts" / f"{entry['name']}.json"
    rationale = verdict(path.read_bytes())["rationale"]
    text = "<br>".join(html.escape(rationale).replace("@", "&#64;").splitlines())
    comment = (
        f"Added {revision_link(entry['number'], entry['head'])} to the merge queue.\n\n"
        f"**Merge rationale**\n\n<p>{text}</p>"
    )
    if os.environ.get("AUTO_MERGE") != "true":
        return "Would submit the assessed commit to the merge queue."
    response = gh(
        "api",
        "graphql",
        "-f",
        pr_id,
        "-f",
        f"head={entry['head']}",
        "-f",
        f"query={ENQUEUE_MUTATION}",
    )
    if not json.loads(response)["data"]["enqueuePullRequest"]["mergeQueueEntry"]:
        return "GitHub did not confirm a merge queue entry."
    try:
        gh("pr", "comment", number, "--repo", REPO, "--body-file", "-", stdin=comment.encode())
    except subprocess.CalledProcessError as e:
        raise RationaleCommentError from e
    return "Added the assessed commit to the merge queue and posted the rationale."


def auto_merge() -> None:
    merge_candidates: list[Candidate] = json.loads(os.environ["MERGE_CANDIDATES"])
    failed: list[int] = []
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        for entry in merge_candidates:
            try:
                status = enable_auto_merge(entry)
            except RationaleCommentError:
                failed.append(entry["number"])
                status = "Queued the assessed commit, but posting the rationale failed."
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
        case "summary":
            summary()
        case "auto-merge":
            auto_merge()
