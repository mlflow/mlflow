"""Deterministic feedback, rendering, and approval policy for both review engines."""

import importlib.util
import math
import re
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

REVIEW_BOTS = frozenset({"nailaopus", "mlflow-review"})
IGNORED_BOTS = REVIEW_BOTS | {
    "copilot-pull-request-reviewer",
    "github-actions",
    "mlflow-app",
    "mlflow-automation",
    "dependabot",
    "pre-commit-ci",
}
FALLBACK_MARKER = re.compile(
    r"<!-- (?:NaiLaOpus|mlflow-review): fallback path=(.+?) line=(\d+) -->"
)
PR_LEVEL_MARKER = re.compile(r"<!-- (?:NaiLaOpus|mlflow-review): pr_level -->")
HEAD_MARKER = re.compile(
    r"<!-- (?:NaiLaOpus|mlflow-review): head_sha=([0-9a-f]{40}) (v2|incomplete) -->"
)
REACTION_FOOTER = (
    "Posted by `mlflow-review` (auto-generated).\n\n"
    "*React 👍 if you've resolved this, or 👎 if it's not a concern. "
    "Either way the bot will not raise it again.*"
)
NON_BLOCKING_REASONS = frozenset({"resolved", "author_replied", "out_of_hunk_low_severity"})
TOKEN_FIELDS = (
    "call_count",
    "total_input_tokens",
    "total_output_tokens",
    "total_cached_input_tokens",
    "total_cache_write_input_tokens",
)


def login(value: str) -> str:
    return value.lower().removesuffix("[bot]")


def is_review_bot(author: str) -> bool:
    return login(author) in REVIEW_BOTS


def cache_marker(head_sha: str, *, complete: bool = True) -> str:
    state = "v2" if complete else "incomplete"
    return f"<!-- mlflow-review: head_sha={head_sha} {state} -->"


def already_reviewed(context: dict[str, Any]) -> bool:
    latest = None
    for item in sorted(context.get("timeline", []), key=lambda item: item["created_at"] or ""):
        if is_review_bot(item["author"]):
            for marker in HEAD_MARKER.finditer(item.get("body") or ""):
                if marker[1] == context["head"]["sha"]:
                    latest = marker[2]
    return latest == "v2"


def fallback_locations(body: str) -> list[tuple[str, int]]:
    locations = [(match[1], int(match[2])) for match in FALLBACK_MARKER.finditer(body)]
    if PR_LEVEL_MARKER.search(body):
        locations.append(("", 0))
    return locations


def author_dismissed(comment: dict[str, Any], author: str) -> bool:
    return any(
        login((reaction.get("user") or {}).get("login", "")) == login(author)
        and reaction.get("content") in {"+1", "-1"}
        for reaction in comment.get("author_reactions", [])
    )


def feedback_threads(context: dict[str, Any]) -> list[dict[str, Any]]:
    author = context["author"]["login"]
    threads = []
    for item in context.get("timeline", []):
        for thread in item.get("threads", []):
            if not (comments := thread["comments"]):
                continue
            opener = login(comments[0]["author"])
            resolved = thread["resolved"] or author_dismissed(comments[0], author)
            author_replied = (
                opener != login(author)
                and opener not in IGNORED_BOTS
                and any(login(c["author"]) == login(author) for c in comments[1:])
            )
            threads.append({
                "path": thread["path"],
                "line": thread["line"],
                "resolved": resolved,
                "author_replied": author_replied,
                "bot_started": is_review_bot(comments[0]["author"]),
                "body": comments[0]["body"],
            })
    for comment in context.get("fallback_comments", []):
        if not is_review_bot((comment.get("user") or {}).get("login", "")):
            continue
        for path, line in fallback_locations(comment["body"]):
            threads.append({
                "path": path,
                "line": line,
                "resolved": author_dismissed(comment, author),
                "author_replied": False,
                "bot_started": True,
                "body": comment["body"],
            })
    return threads


def has_human_changes_requested(context: dict[str, Any]) -> bool:
    actionable = {}
    for item in sorted(context.get("timeline", []), key=lambda item: item["created_at"] or ""):
        author = item["author"]
        if (
            item.get("state") in {"APPROVED", "DISMISSED", "CHANGES_REQUESTED"}
            and login(author) not in IGNORED_BOTS
            and not author.lower().endswith("[bot]")
        ):
            actionable[login(author)] = item["state"]
    return "CHANGES_REQUESTED" in actionable.values()


def read_hunks(diff: str) -> dict[str, list[dict[tuple[str, int], int]]]:
    path = Path(__file__).resolve().parents[3] / "scripts" / "validate_review.py"
    spec = importlib.util.spec_from_file_location("review_diff_positions", path)
    if spec is None or spec.loader is None:
        raise ImportError("The review diff parser is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(dict[str, list[dict[tuple[str, int], int]]], module.read_hunks(diff))


def in_diff(path: str, line: int, hunks: dict[str, list[dict[tuple[str, int], int]]]) -> bool:
    return any(("RIGHT", line) in hunk for hunk in hunks.get(path, []))


def _matches(finding: dict[str, Any], thread: dict[str, Any]) -> bool:
    if (
        (not finding["path"] or finding["line"] <= 0)
        and not thread["path"]
        and thread["bot_started"]
    ):
        return finding["body"].strip() == thread["body"].rsplit("\n\n---\n", 1)[0].strip()
    return bool(
        finding["path"] == thread["path"]
        and thread["path"]
        and thread["line"] is not None
        and thread["line"] > 0
        and abs(thread["line"] - finding["line"]) <= 10
    )


def validate_record(record: dict[str, Any]) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", record["head_sha"]):
        raise ValueError("Unexpected review record head SHA")
    for finding in record["findings"]:
        if (
            not isinstance(finding["path"], str)
            or type(finding["line"]) is not int
            or not isinstance(finding["body"], str)
            or not finding["body"].strip()
            or finding["severity"] not in {"nit", "ask", "firm", "block"}
            or not isinstance(finding["source"], str)
        ):
            raise ValueError("Malformed review finding")
    usage = record["usage"]
    if any(type(usage[field]) is not int or usage[field] < 0 for field in TOKEN_FIELDS):
        raise ValueError("Invalid review token usage")
    cost = usage["estimated_cost_usd"]
    if not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
        raise ValueError("Invalid estimated review cost")
    if type(record["cost_complete"]) is not bool:
        raise ValueError("Invalid cost completeness")
    for reviewer in record["reviewers"]:
        if reviewer["reviewer"] not in {"claude_code", "codex"} or not reviewer["model"]:
            raise ValueError("Invalid reviewer identity")


def format_fallback(repo: str, head_sha: str, finding: dict[str, Any]) -> str:
    body = finding["body"]
    if finding["path"] and finding["line"] > 0:
        path, line = finding["path"], finding["line"]
        permalink = f"https://github.com/{repo}/blob/{head_sha}/{quote(path)}#L{line}"
        body = f"[`{path}:{line}`]({permalink}): {body}"
        marker = f"<!-- mlflow-review: fallback path={path} line={line} -->"
    else:
        marker = "<!-- mlflow-review: pr_level -->"
    return f"{body}\n\n---\n{REACTION_FOOTER}\n\n{marker}"


def usage_summary(record: dict[str, Any]) -> str:
    names = {"claude_code": "Claude Code", "codex": "Codex"}
    models = ", ".join(
        f"{names[reviewer['reviewer']]} (`{reviewer['model']}`)" for reviewer in record["reviewers"]
    )
    usage = record["usage"]
    # The runner's input total already includes cache reads and cache writes.
    total = usage["total_input_tokens"]
    cache_pct = usage["total_cached_input_tokens"] / total * 100 if total else 0
    cost = f"estimated cost ~${usage['estimated_cost_usd']:.4f}"
    if not record["cost_complete"]:
        cost += " (incomplete: some model costs are unavailable)"
    return (
        f"Reviewers: {models or 'cached review (no model calls)'}.\n\n"
        f"Tokens: {total:,} input ({cache_pct:.2f}% from cache) / "
        f"{usage['total_output_tokens']:,} output across {usage['call_count']} API call(s); {cost}."
    )


def prepare_review(
    record: dict[str, Any],
    context: dict[str, Any],
    diff: str,
    *,
    repo: str = "mlflow/mlflow",
    cached: bool = False,
) -> dict[str, Any]:
    validate_record(record)
    if record["head_sha"] != context["head"]["sha"]:
        raise ValueError("Review record does not match PR head")
    hunks = read_hunks(diff)
    threads = feedback_threads(context)
    comments, fallbacks, decisions = [], [], []
    seen = set()
    for finding in record["findings"]:
        key = (finding["path"], finding["line"], finding["body"])
        if key in seen:
            continue
        seen.add(key)
        anchored = bool(finding["path"]) and finding["line"] > 0
        in_hunk = in_diff(finding["path"], finding["line"], hunks)
        reason = None
        matched = None
        if anchored and not in_hunk and finding["severity"] in {"nit", "ask"}:
            reason = "out_of_hunk_low_severity"
        else:
            for thread in threads:
                if not _matches(finding, thread):
                    continue
                if thread["resolved"]:
                    reason = "resolved"
                elif thread["author_replied"]:
                    reason = "author_replied"
                elif thread["bot_started"]:
                    reason = "self_dedup"
                else:
                    continue
                matched = thread
                break
        decisions.append({"finding": finding, "skip_reason": reason, "matched_thread": matched})
        if reason is not None:
            continue
        if in_hunk:
            comments.append({
                "path": finding["path"],
                "line": finding["line"],
                "side": "RIGHT",
                "body": f"{finding['body']}\n\n---\n{REACTION_FOOTER}",
            })
        else:
            fallbacks.append({
                "body": format_fallback(repo, record["head_sha"], finding),
                "finding": finding,
            })

    labels = [
        label if isinstance(label, str) else label["name"] for label in context.get("labels", [])
    ]
    size = next(
        (
            label.removeprefix("size/")
            for label in labels
            if label in {"size/XS", "size/S", "size/M", "size/L", "size/XL"}
        ),
        None,
    )
    if size is None:
        blocked = "No recognized `size/*` label is present."
    elif "nailaopus-no-stamp" in labels:
        blocked = "The `nailaopus-no-stamp` opt-out label is set."
    elif comments or fallbacks:
        blocked = "New findings need attention."
    elif any(d["skip_reason"] not in NON_BLOCKING_REASONS for d in decisions):
        blocked = "An existing concern has not been resolved or dismissed."
    elif any(t["bot_started"] and not t["resolved"] and not t["author_replied"] for t in threads):
        blocked = "Prior bot threads remain open; resolve or react 👍/👎 to dismiss them."
    elif has_human_changes_requested(context):
        blocked = "A human reviewer has an outstanding CHANGES_REQUESTED review."
    else:
        blocked = None
    approve = blocked is None and size in {"XS", "S", "M", "L"}
    team_review = blocked is None and size == "XL" and "team-review" not in labels
    count = len(comments) + len(fallbacks)
    headline = (
        f"Auto-approved this {size} PR after checking current review feedback."
        if approve
        else f"Review complete: {count} new finding(s), {len(decisions) - count} suppressed."
    )
    body = f"{headline}\n\n{usage_summary(record)}"
    if blocked:
        body += f"\n\n**Not auto-approved:** {blocked}"
    elif size == "XL":
        body += "\n\nThis XL PR requires team review."
    if not cached:
        body += (
            "\n\nRe-run `/review --no-cache` to force a fresh review."
            f"\n\n{cache_marker(record['head_sha'])}"
        )
    return {
        "payload": {
            "event": "APPROVE" if approve else "COMMENT",
            "body": body,
            "comments": comments,
        },
        "fallbacks": fallbacks,
        "decisions": decisions,
        "team_review": team_review,
        "skip_summary": cached and not approve,
    }


def cached_record(head_sha: str) -> dict[str, Any]:
    return {
        "head_sha": head_sha,
        "trace_id": None,
        "reviewers": [],
        "findings": [],
        "usage": dict.fromkeys(TOKEN_FIELDS, 0) | {"estimated_cost_usd": 0.0, "calls_by_model": {}},
        "cost_complete": True,
    }
