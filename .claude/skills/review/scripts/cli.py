import argparse
import json
import os
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import policy  # type: ignore[import-not-found]

SKILL_DIR = Path(__file__).resolve().parents[1]
SKILLS_DIR = SKILL_DIR.parent
SCHEMA = SKILL_DIR / "payload.schema.yml"
PR_CONTEXT = SKILLS_DIR.parent / "scripts" / "pr_context.py"
VALIDATE_REVIEW = SKILLS_DIR.parent / "scripts" / "validate_review.py"


def command(*args: str | Path, input: str | None = None) -> str:
    result = subprocess.run(args, input=input, text=True, capture_output=True, check=False)
    result.check_returncode()
    sys.stderr.write(result.stderr)
    return result.stdout


def api(*args: str, data: dict[str, Any] | None = None) -> Any:
    if data is not None:
        args += ("--method", "POST", "--input", "-")
    result = command("gh", "api", *args, input=json.dumps(data) if data is not None else None)
    return json.loads(result) if result.strip() else None


def write_step_summary(message: str) -> None:
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a") as stream:
            stream.write(message + "\n")
    else:
        sys.stderr.write(message + "\n")


def wrap_summary_body(body: str) -> str:
    wrapper = textwrap.TextWrapper(width=100, break_long_words=False, break_on_hyphens=False)
    lines = body.split("\n")
    fence = ""
    for index, line in enumerate(lines):
        if marker := re.match(r" {0,3}(`{3,}|~{3,})(.*)", line):
            run, info = marker.groups()
            if not fence:
                fence = run
            elif run.startswith(fence) and not info.strip():
                fence = ""
        elif (
            not fence
            and len(line) > wrapper.width
            and not line.startswith(("    ", "\t"))
            and not line.lstrip().startswith((">", "|"))
        ):
            lines[index] = wrapper.fill(line)
    return "\n".join(lines)


def summary_block(*, body: str, **fields: Any) -> str:
    metadata = "\n".join(
        f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in fields.items()
    )
    content = f"---\n{metadata}\n---\n{wrap_summary_body(body)}"
    longest = max((len(run) for run in re.findall(r"`+", content)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}md\n{content}\n{fence}"


def write_step_outputs(**values: str) -> None:
    if path := os.environ.get("GITHUB_OUTPUT"):
        with Path(path).open("a") as stream:
            stream.writelines(f"{k}={v}\n" for k, v in values.items())


def collect(args: argparse.Namespace) -> int:
    no_cache = policy.review_command(args.comment)
    if no_cache is None:
        sys.stdout.write("Not a /review command.\n")
        return 0
    context = json.loads(
        command(sys.executable, PR_CONTEXT, "--repo", args.repo, "--pr-number", args.pr_number)
    )
    if context["state"] != "open":
        raise ValueError("PR is not open")
    head = context["head"]["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("Unexpected PR head SHA")
    args.out_path.write_text(json.dumps(context, indent=2) + "\n")
    cached = (
        os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        and not no_cache
        and policy.already_reviewed(context)
    )
    since = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    count = sum(
        policy.is_review_bot(item["author"])
        and bool(policy.HEAD_MARKER.search(item.get("body") or ""))
        for item in context["timeline"]
        if item["created_at"] > since
    )
    write_step_outputs(
        head=head,
        base=context["base"]["sha"],
        allowed=str(cached or count < 5).lower(),
        cache_hit=str(cached).lower(),
    )
    if not cached and count >= 5:
        raise ValueError("Per-PR review limit reached (5 reviews in the last 24 hours).")
    return 0


def media_command(media_dir: Path) -> tuple[str | Path, ...]:
    return (
        "uv",
        "run",
        "--quiet",
        "--directory",
        SKILLS_DIR,
        "--package",
        "skills",
        "skills",
        "embed-media",
        "--dir",
        media_dir,
    )


def validate(args: argparse.Namespace) -> int:
    # The diff stays on the verification runner, so the publisher skips the position check.
    diff_args = () if args.diff_path is None else ("--diff", args.diff_path)
    command(
        sys.executable,
        VALIDATE_REVIEW,
        "--schema",
        SCHEMA,
        "--payload",
        args.payload_path,
        *diff_args,
    )
    payload = json.loads(args.payload_path.read_text())
    command(
        *media_command(args.media_dir),
        "--check",
        input="\n\n".join([
            payload["body"],
            *payload.get("body_concerns", []),
            *(comment["body"] for comment in payload["comments"]),
        ]),
    )
    sys.stdout.write("Review payload is valid.\n")
    return 0


def embed(args: argparse.Namespace) -> int:
    payload = json.loads(args.payload_path.read_text())

    def upload(text: str) -> str:
        return command(
            *media_command(args.media_dir),
            "--repository-id",
            os.environ["REPOSITORY_ID"],
            # A failed upload must fail this step so the publisher posts the
            # incomplete-verification notice instead of a review missing its evidence.
            "--strict",
            input=text,
        )

    payload["body"] = upload(payload["body"])
    if "body_concerns" in payload:
        payload["body_concerns"] = [upload(body) for body in payload["body_concerns"]]
    for comment in payload["comments"]:
        comment["body"] = upload(comment["body"])
    args.payload_path.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


def feedback(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    context = json.loads(
        command(sys.executable, PR_CONTEXT, "--repo", args.repo, "--pr-number", args.pr_number)
    )
    author = policy.login(context["author"]["login"])
    threads = []
    dismissers = {author}
    permissions: dict[str, bool] = {}

    def dismissed(comment: dict[str, Any], kind: str) -> bool:
        pages = api(
            "--paginate",
            "--slurp",
            f"repos/{args.repo}/{kind}/comments/{comment['id']}/reactions",
        )
        comment["author_reactions"] = [reaction for page in pages for reaction in page]
        if context["author"]["type"] == "Bot":
            for reaction in comment["author_reactions"]:
                user = reaction.get("user") or {}
                name = policy.login(user.get("login", ""))
                if user.get("type") != "User" or reaction["content"] not in {"+1", "-1"}:
                    continue
                if name not in permissions:
                    role = api(f"repos/{args.repo}/collaborators/{name}/permission")["role_name"]
                    permissions[name] = role in {"admin", "maintain"}
                if permissions[name]:
                    dismissers.add(name)
        return bool(policy.dismissed(comment, dismissers))

    for item in context["timeline"]:
        for thread in item.get("threads", []):
            comments = thread["comments"]
            if not comments:
                continue
            opener = policy.login(comments[0]["author"])
            bot = policy.is_review_bot(opener)
            resolved = (
                thread["resolved"]
                or (bot and dismissed(comments[0], "pulls"))
                or (
                    bool(opener)
                    and opener != author
                    and opener not in policy.IGNORED_BOTS
                    and any(policy.login(c["author"]) == author for c in comments[1:])
                )
            )
            threads.append({
                "path": thread["path"],
                "line": thread["line"],
                "body": comments[0]["body"],
                "bot": bot,
                "resolved": resolved,
            })
    pages = api("--paginate", "--slurp", f"repos/{args.repo}/issues/{args.pr_number}/comments")
    for comment in (comment for page in pages for comment in page):
        markers = list(policy.FALLBACK_MARKER.finditer(comment["body"] or ""))
        if policy.is_review_bot((comment.get("user") or {}).get("login", "")) and markers:
            resolved = dismissed(comment, "issues")
            threads.extend(
                {
                    "path": marker[1] or "",
                    "line": int(marker[2] or 0),
                    "body": comment["body"],
                    "bot": True,
                    "resolved": resolved,
                }
                for marker in markers
            )
    return context, threads


def publish(args: argparse.Namespace) -> int:
    endpoint = f"repos/{args.repo}/pulls/{args.pr_number}"
    context, threads = feedback(args)
    pr = api(endpoint)
    if pr["state"] != "open":
        write_step_summary("PR closed; no review will be posted.")
        return 0
    # Verification can run long enough for a new push to land, and a stale approval is
    # not dismissed on push.
    if (
        pr["head"]["sha"] != args.head_sha
        or context["head"]["sha"] != args.head_sha
        or pr["base"]["sha"] != args.base_sha
        or context["base"]["sha"] != args.base_sha
    ):
        write_step_summary("PR head or base changed during verification; run /review again.")
        return 0
    notice = f"> [Verification run]({args.run_url})."
    payload = (
        json.loads(args.payload_path.read_text())
        if args.payload_path
        else {
            "event": "APPROVE" if args.cached else "COMMENT",
            "body": "Reevaluated current feedback on the cached review."
            if args.cached
            else "Verification did not complete. See the workflow run for details.",
            "comments": [],
        }
    )
    body_concerns = payload.get(
        "body_concerns",
        [payload["body"]]
        if args.payload_path and payload["event"] == "COMMENT" and not payload["comments"]
        else [],
    )
    body_concerns = [
        concern
        for concern in dict.fromkeys(body_concerns)
        if not any(
            policy.matches({"path": "", "body": concern}, t) and (t["resolved"] or t["bot"])
            for t in threads
        )
    ]
    comments = [
        {**comment, "body": comment["body"] + policy.FOOTER}
        for comment in payload["comments"]
        if not any(policy.matches(comment, t) and (t["resolved"] or t["bot"]) for t in threads)
    ]
    labels = {label["name"] for label in pr["labels"]}
    size = next(
        (
            label.removeprefix("size/")
            for label in ("size/XL", "size/L", "size/M", "size/S", "size/XS")
            if label in labels
        ),
        None,
    )
    blocked = policy.approval_blocker(context, threads, labels)
    clean = payload["event"] == "APPROVE" and not comments and not body_concerns and not blocked
    approve = clean and size in {"XS", "S", "M", "L"}
    team_review = clean and size == "XL" and "team-review" not in labels
    body = f"{notice}\n\n{payload['body']}"
    if payload["event"] == "APPROVE" and not approve:
        body += (
            f"\n\n**Not auto-approved:** {blocked or 'New findings or PR size require attention.'}"
        )
    if not args.cached:
        body += f"\n\n{policy.cache_marker(args.head_sha, args.base_sha, bool(args.payload_path))}"
    review = {
        "commit_id": args.head_sha,
        "event": "APPROVE" if approve else "COMMENT",
        "body": body,
        "comments": comments,
    }
    fields = review.copy()
    comments = fields.pop("comments", [])
    sections = ["## Review", summary_block(**fields), "## Comments"]
    sections.extend([summary_block(**comment) for comment in comments] or ["No inline comments."])
    sections.append(f"Cache hit: {args.cached}. Request team-review label: {team_review}.")
    write_step_summary("\n\n".join(sections) + "\n")
    if args.dry_run:
        write_step_summary(
            "Dry run: no review or media was published. Local media paths are not GitHub links."
        )
    result = {"approved": False, "comments_posted": 0}
    if not args.dry_run:
        issue_comments = f"repos/{args.repo}/issues/{args.pr_number}/comments"
        if not args.cached or approve:
            for concern in body_concerns:
                api(
                    issue_comments,
                    data={
                        "body": policy.fallback_body(args.repo, args.head_sha, {"body": concern})
                    },
                )
            try:
                posted = api(f"{endpoint}/reviews", data=review)
            except subprocess.CalledProcessError as error:
                if not comments or "422" not in (error.stderr or "") + (error.stdout or ""):
                    raise
                for comment in comments:
                    api(
                        issue_comments,
                        data={"body": policy.fallback_body(args.repo, args.head_sha, comment)},
                    )
                posted = api(f"{endpoint}/reviews", data={**review, "comments": []})
            result = {"approved": approve, "comments_posted": len(body_concerns) + len(comments)}
            sys.stdout.write(posted["html_url"] + "\n")
        if team_review:
            api(
                f"repos/{args.repo}/issues/{args.pr_number}/labels",
                data={"labels": ["team-review"]},
            )
    if args.posting_result:
        args.posting_result.write_text(json.dumps(result) + "\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify workflow commands")
    commands = parser.add_subparsers(dest="command", required=True)
    collection = commands.add_parser("collect", help="Snapshot the PR for verification")
    collection.add_argument("--repo", required=True)
    collection.add_argument("--pr-number", required=True)
    collection.add_argument("--comment", required=True)
    collection.add_argument("--out-path", type=Path, required=True)
    collection.set_defaults(func=collect)
    validation = commands.add_parser("validate", help="Validate a review payload")
    validation.add_argument("--payload", dest="payload_path", type=Path, required=True)
    validation.add_argument("--media-dir", type=Path, required=True)
    validation.add_argument("--diff", dest="diff_path", type=Path)
    validation.set_defaults(func=validate)
    embedding = commands.add_parser("embed", help="Upload cited media and rewrite its links")
    embedding.add_argument("--payload", dest="payload_path", type=Path, required=True)
    embedding.add_argument("--media-dir", type=Path, required=True)
    embedding.set_defaults(func=embed)
    publication = commands.add_parser("publish", help="Post or preview the review")
    publication.add_argument("--repo", required=True)
    publication.add_argument("--pr-number", required=True)
    publication.add_argument("--head-sha", required=True)
    publication.add_argument("--base-sha", required=True)
    publication.add_argument("--run-url", required=True)
    publication.add_argument("--payload", dest="payload_path", type=Path)
    publication.add_argument("--cached", action="store_true")
    publication.add_argument("--posting-result", type=Path)
    publication.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True)
    publication.set_defaults(func=publish)
    args = parser.parse_args()
    handler: Callable[[argparse.Namespace], int] = args.func
    try:
        return handler(args)
    except subprocess.CalledProcessError as error:
        sys.stderr.write((error.stdout or "") + (error.stderr or str(error)) + "\n")
        return 1
    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as error:
        sys.stderr.write(f"Verify failed: {error}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
