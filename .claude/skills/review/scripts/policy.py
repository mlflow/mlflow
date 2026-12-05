"""Feedback and approval rules shared by collection and publication."""

import re
from typing import Any
from urllib.parse import quote

REVIEW_BOTS = {"nailaopus", "mlflow-review"}
IGNORED_BOTS = REVIEW_BOTS | {
    "copilot-pull-request-reviewer",
    "github-actions",
    "mlflow-app",
    "mlflow-automation",
    "dependabot",
    "pre-commit-ci",
}
HEAD_MARKER = re.compile(
    r"<!-- (?:NaiLaOpus|mlflow-review): head_sha=([0-9a-f]{40})"
    r"(?: base_sha=([0-9a-f]{40}))? (v2|v3|incomplete) -->"
)
FALLBACK_MARKER = re.compile(
    r"<!-- (?:NaiLaOpus|mlflow-review): (?:fallback path=(.+?) line=(\d+)|pr_level) -->"
)
FOOTER = (
    "\n\n---\nPosted by `mlflow-review` (auto-generated).\n\n"
    "*React 👍 if you've resolved this, or 👎 if it's not a concern. "
    "Either way the bot will not raise it again.*"
)


def login(value: str) -> str:
    return value.lower().removesuffix("[bot]")


def is_review_bot(author: str) -> bool:
    return login(author) in REVIEW_BOTS


def cache_marker(sha: str, base_sha: str, complete: bool = True) -> str:
    return (
        f"<!-- mlflow-review: head_sha={sha} base_sha={base_sha} "
        f"{'v3' if complete else 'incomplete'} -->"
    )


def already_reviewed(context: dict[str, Any]) -> bool:
    states = [
        match[3]
        for item in context["timeline"]
        if is_review_bot(item["author"])
        for match in HEAD_MARKER.finditer(item.get("body") or "")
        if match[1] == context["head"]["sha"] and match[2] == context["base"]["sha"]
    ]
    return states[-1:] == ["v3"]


def review_command(comment: str) -> bool | None:
    first, _, suffix = comment.partition("\n")
    if not re.match(r"/review(?:\s|$)", first):
        return None
    if not (match := re.fullmatch(r"/review(?:[ \t]+(--no-cache))?[ \t\r]*", first)):
        raise ValueError("Use /review or /review --no-cache; other options are not supported.")
    suffix = re.sub(r"<!-- resolve:[^:\s<>]+:\d+:review-request -->", "", suffix)
    suffix = re.sub(
        r"(?:---\s*)?(?:\[(?:Verification|Review|Workflow) run\]|🚀 \[NaiLaOpus running\.\.\.\])"
        r"\(https://github\.com/[^/\s)]+/[^/\s)]+/actions/runs/\d+(?:\?pr=\d+)?\)"
        r"(?:[ \t]+<!-- verify-run:\d+ -->)?",
        "",
        suffix,
    )
    if suffix.strip():
        raise ValueError("Unexpected content after /review command.")
    return bool(match[1])


def dismissed(comment: dict[str, Any], authors: set[str]) -> bool:
    return any(
        login((reaction.get("user") or {}).get("login", "")) in authors
        and reaction["content"] in {"+1", "-1"}
        for reaction in comment.get("author_reactions", [])
    )


def matches(comment: dict[str, Any], thread: dict[str, Any]) -> bool:
    def content(body: str) -> str:
        body = body.rsplit("\n\n---\n", 1)[0]
        body = re.sub(r"^\[`[^`]+`\]\(https://github\.com/[^)]+\): ", "", body)
        body = re.sub(
            r"\n\n(?:Estimated reviewer cost:|Reviewer cost is incomplete;)[^\n]*$", "", body
        )
        return " ".join(body.split())

    if content(comment["body"]) != content(thread["body"]):
        return False
    if not comment["path"] and not thread["path"] and thread["bot"]:
        return True
    return bool(
        comment["path"] == thread["path"]
        and thread["line"]
        and abs(comment["line"] - thread["line"]) <= 10
    )


def approval_blocker(
    context: dict[str, Any], threads: list[dict[str, Any]], labels: set[str]
) -> str:
    if "nailaopus-no-stamp" in labels:
        return "The nailaopus-no-stamp opt-out label is set."
    if any(t["bot"] and not t["resolved"] for t in threads):
        return "Prior bot concerns remain open; resolve them or react 👍/👎."
    states = {}
    for item in context["timeline"]:
        author = item["author"]
        if (
            item.get("state") in {"APPROVED", "DISMISSED", "CHANGES_REQUESTED"}
            and login(author) not in IGNORED_BOTS
            and not author.endswith("[bot]")
        ):
            states[login(author)] = item["state"]
    if "CHANGES_REQUESTED" in states.values():
        return "A human reviewer has outstanding CHANGES_REQUESTED."
    return ""


def fallback_body(repo: str, sha: str, comment: dict[str, Any]) -> str:
    path = comment.get("path", "")
    line = comment.get("line", 0)
    body = comment["body"].removesuffix(FOOTER)
    marker = "<!-- mlflow-review: pr_level -->"
    if path and line > 0:
        permalink = f"https://github.com/{repo}/blob/{sha}/{quote(path)}#L{line}"
        body = f"[`{path}:{line}`]({permalink}): {body}"
        marker = f"<!-- mlflow-review: fallback path={path} line={line} -->"
    return f"{body}{FOOTER}\n\n{marker}"
