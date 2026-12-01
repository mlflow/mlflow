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
from tempfile import TemporaryDirectory
from typing import Any

import policy

SKILL_DIR = Path(__file__).resolve().parents[1]
SKILLS_DIR = SKILL_DIR.parent
SCHEMA = SKILL_DIR / "payload.schema.yml"
PR_CONTEXT = SKILLS_DIR.parent / "scripts" / "pr_context.py"
VALIDATE_REVIEW = SKILLS_DIR.parent / "scripts" / "validate_review.py"


def command(*args: str | Path, input: str | None = None) -> str:
    result = subprocess.run(args, input=input, text=True, capture_output=True, check=False)
    result.check_returncode()
    # Preserve warnings and retain failed API diagnostics for anchor fallback handling.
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


def review_command(comment: str) -> bool | None:
    lines = comment.splitlines()
    if not lines or not re.match(r"/review(?:\s|$)", lines[0], re.ASCII):
        return None
    if not (match := re.fullmatch(r"/review(?:[ \t]+(--no-cache))?[ \t]*", lines[0])):
        raise ValueError("Use /review or /review --no-cache; other options are not supported.")
    suffix = "\n".join(lines[1:]).strip()
    trailer = re.compile(
        r"(?:---\s*)?(?:"
        r"<!-- resolve:[^:\s<>]+:\d+:review-request -->|"
        r"(?:\[(?:Verification|Review|Workflow) run\]|🚀 \[NaiLaOpus running\.\.\.\])"
        r"\(https://github\.com/[^/\s)]+/[^/\s)]+/actions/runs/\d+(?:\?pr=\d+)?\)"
        r"(?:[ \t]+<!-- verify-run:\d+ -->)?"
        r")\s*"
    )
    while suffix and (tail := trailer.match(suffix)):
        suffix = suffix[tail.end() :]
    if suffix:
        raise ValueError("Unexpected content after /review command.")
    return bool(match[1])


def recent_review_count(context: dict[str, Any]) -> int:
    since = datetime.now(UTC) - timedelta(days=1)
    return sum(
        1
        for item in context.get("timeline", [])
        if policy.is_review_bot(item["author"])
        and policy.HEAD_MARKER.search(item.get("body") or "")
        and datetime.fromisoformat(item["created_at"].replace("Z", "+00:00")) > since
    )


def collect(args: argparse.Namespace) -> int:
    no_cache = review_command(args.comment)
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
    cache_hit = not no_cache and policy.already_reviewed(context)
    args.out_path.write_text(json.dumps(context, indent=2) + "\n")
    # Cached feedback reevaluation never spends another model call.
    if not cache_hit and recent_review_count(context) >= 5:
        write_step_outputs(head=head, allowed="false", cache_hit="false")
        raise ValueError("Per-PR review limit reached (5 reviews in the last 24 hours).")
    write_step_outputs(head=head, allowed="true", cache_hit=str(cache_hit).lower())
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
    if getattr(args, "review_record", None) is not None:
        if args.diff_path is None:
            raise ValueError("--review-record validation requires --diff")
        record = json.loads(args.review_record.read_text())
        context = (
            json.loads(args.context_path.read_text())
            if args.context_path is not None
            else {"head": {"sha": record["head_sha"]}, "author": {"login": ""}, "timeline": []}
        )
        context.setdefault("labels", [])
        prepared = policy.prepare_review(
            record, context, args.diff_path.read_text(), repo=args.repo
        )
        with TemporaryDirectory(prefix="review-payload-") as directory:
            derived = Path(directory) / "payload.json"
            derived.write_text(json.dumps(prepared["payload"]) + "\n")
            validate_payload(derived, args.diff_path)
        command(
            *media_command(args.media_dir),
            "--check",
            input="\n\n".join([
                prepared["payload"]["body"],
                *(comment["body"] for comment in prepared["payload"]["comments"]),
                *(fallback["body"] for fallback in prepared["fallbacks"]),
            ]),
        )
        sys.stdout.write("Review record and derived payload are valid.\n")
        return 0
    validate_payload(args.payload_path, args.diff_path)
    payload = json.loads(args.payload_path.read_text())
    command(
        *media_command(args.media_dir),
        "--check",
        input="\n\n".join([payload["body"], *(comment["body"] for comment in payload["comments"])]),
    )
    sys.stdout.write("Review payload is valid.\n")
    return 0


def validate_payload(payload_path: Path, diff_path: Path | None) -> None:
    # The diff stays on the verification runner, so the publisher skips the position check.
    diff_args = () if diff_path is None else ("--diff", diff_path)
    command(
        sys.executable,
        VALIDATE_REVIEW,
        "--schema",
        SCHEMA,
        "--payload",
        payload_path,
        *diff_args,
    )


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
    for comment in payload["comments"]:
        comment["body"] = upload(comment["body"])
    args.payload_path.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


def list_items(endpoint: str) -> list[dict[str, Any]]:
    return [item for page in api("--paginate", "--slurp", endpoint) for item in page]


def refresh_feedback(args: argparse.Namespace, pr: dict[str, Any]) -> dict[str, Any]:
    context = json.loads(
        command(sys.executable, PR_CONTEXT, "--repo", args.repo, "--pr-number", args.pr_number)
    )
    context["labels"] = pr.get("labels", [])
    for item in context["timeline"]:
        for thread in item.get("threads", []):
            if thread["comments"] and policy.is_review_bot(thread["comments"][0]["author"]):
                opener = thread["comments"][0]
                opener["author_reactions"] = list_items(
                    f"repos/{args.repo}/pulls/comments/{opener['id']}/reactions"
                )
    # The shared context intentionally omits issue-comment IDs. Fetch them for reactions.
    context["fallback_comments"] = [
        comment
        for comment in list_items(f"repos/{args.repo}/issues/{args.pr_number}/comments")
        if policy.is_review_bot((comment.get("user") or {}).get("login", ""))
        and policy.fallback_locations(comment.get("body") or "")
    ]
    for comment in context["fallback_comments"]:
        comment["author_reactions"] = list_items(
            f"repos/{args.repo}/issues/comments/{comment['id']}/reactions"
        )
    return context


def anchor_rejected(error: subprocess.CalledProcessError) -> bool:
    return "422" in (error.stderr or "") + (error.stdout or "")


def publish_record(args: argparse.Namespace, pr: dict[str, Any]) -> int:
    cached = getattr(args, "cached", False)
    record_path = getattr(args, "review_record", None)
    record = policy.cached_record(args.head_sha) if cached else json.loads(record_path.read_text())
    context = refresh_feedback(args, pr)
    if context["state"] != "open" or context["head"]["sha"] != args.head_sha:
        write_step_summary("PR closed or head changed during verification; run /review again.")
        return 0
    diff = "" if cached else command("gh", "pr", "diff", args.pr_number, "--repo", args.repo)
    prepared = policy.prepare_review(record, context, diff, repo=args.repo, cached=cached)
    review = {"commit_id": args.head_sha, **prepared["payload"]}
    review["body"] = f"> [Verification run]({args.run_url}).\n\n{review['body']}"
    fields = review.copy()
    comments = fields.pop("comments")
    sections = ["## Review", summary_block(**fields), "## Comments"]
    sections.extend([summary_block(**comment) for comment in comments] or ["No inline comments."])
    sections.extend(summary_block(body=fallback["body"]) for fallback in prepared["fallbacks"])
    sections.append(f"Request team-review label: {prepared['team_review']}.")
    if cached:
        sections.append(
            f"Cache hit: approval reevaluated; post review: {not prepared['skip_summary']}."
        )
    write_step_summary("\n\n".join(sections) + "\n")
    result = {"approved": False, "comments_posted": 0}
    if args.dry_run:
        write_step_summary("Dry run: no review, findings, labels, or media were published.")
    else:
        endpoint = f"repos/{args.repo}/pulls/{args.pr_number}"
        # Refresh immediately before the first write, after feedback and diff collection.
        current = api(endpoint)
        if current["state"] != "open" or current["head"]["sha"] != args.head_sha:
            write_step_summary("PR closed or head changed before publication; run /review again.")
            return 0
        issue_comments = f"repos/{args.repo}/issues/{args.pr_number}/comments"
        for fallback in prepared["fallbacks"]:
            sys.stdout.write(
                api(issue_comments, data={"body": fallback["body"]})["html_url"] + "\n"
            )
            result["comments_posted"] += 1
        if not prepared["skip_summary"]:
            try:
                posted = api(f"{endpoint}/reviews", data=review)
            except subprocess.CalledProcessError as error:
                if not comments or not anchor_rejected(error):
                    raise
                # GitHub rejects the entire batch when even one anchor is unusable.
                # Retry individually so every finding remains visible, including fallbacks.
                for comment in comments:
                    try:
                        api(f"{endpoint}/comments", data={"commit_id": args.head_sha, **comment})
                    except subprocess.CalledProcessError as inline_error:
                        if not anchor_rejected(inline_error):
                            raise
                        finding = {
                            **comment,
                            "body": comment["body"].removesuffix(
                                f"\n\n---\n{policy.REACTION_FOOTER}"
                            ),
                        }
                        api(
                            issue_comments,
                            data={
                                "body": policy.format_fallback(args.repo, args.head_sha, finding)
                            },
                        )
                    result["comments_posted"] += 1
                posted = api(f"{endpoint}/reviews", data={**review, "comments": []})
            else:
                result["comments_posted"] += len(comments)
            result["approved"] = review["event"] == "APPROVE"
            sys.stdout.write(posted["html_url"] + "\n")
        if prepared["team_review"]:
            api(
                f"repos/{args.repo}/issues/{args.pr_number}/labels",
                data={"labels": ["team-review"]},
            )
    if record_path is not None:
        (record_path.parent / "posting.json").write_text(json.dumps(result) + "\n")
    return 0


def publish(args: argparse.Namespace) -> int:
    endpoint = f"repos/{args.repo}/pulls/{args.pr_number}"
    pr = api(endpoint)
    if pr["state"] != "open":
        write_step_summary("PR closed; no review will be posted.")
        return 0
    # Verification can run long enough for a new push to land, and a stale approval is
    # not dismissed on push.
    if pr["head"]["sha"] != args.head_sha:
        write_step_summary("PR head changed during verification; run /review again.")
        return 0
    if getattr(args, "review_record", None) is not None or getattr(args, "cached", False):
        return publish_record(args, pr)
    notice = f"> [Verification run]({args.run_url})."
    # Without a payload, verification did not produce a publishable review.
    if args.payload_path is not None:
        payload = json.loads(args.payload_path.read_text())
        review = {
            "commit_id": args.head_sha,
            "event": payload["event"],
            "body": f"{notice}\n\n{payload['body']}",
            "comments": payload["comments"],
        }
    else:
        review = {
            "commit_id": args.head_sha,
            "event": "COMMENT",
            "body": (
                f"{notice}\n\nVerification did not complete. See the workflow run for details."
                f"\n\n{policy.cache_marker(args.head_sha, complete=False)}"
            ),
        }
    fields = review.copy()
    comments = fields.pop("comments", [])
    sections = ["## Review", summary_block(**fields), "## Comments"]
    sections.extend([summary_block(**comment) for comment in comments] or ["No inline comments."])
    write_step_summary("\n\n".join(sections) + "\n")
    if args.dry_run:
        write_step_summary(
            "Dry run: no review or media was published. Local media paths are not GitHub links."
        )
    else:
        sys.stdout.write(api(f"{endpoint}/reviews", data=review)["html_url"] + "\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Review workflow commands")
    commands = parser.add_subparsers(dest="command", required=True)
    collection = commands.add_parser("collect", help="Snapshot the PR for paired static review")
    collection.add_argument("--repo", required=True)
    collection.add_argument("--pr-number", required=True)
    collection.add_argument("--comment", required=True)
    collection.add_argument("--out-path", type=Path, required=True)
    collection.set_defaults(func=collect)
    validation = commands.add_parser("validate", help="Validate a review payload")
    validation.add_argument("--payload", dest="payload_path", type=Path, required=True)
    validation.add_argument("--media-dir", type=Path, required=True)
    validation.add_argument("--diff", dest="diff_path", type=Path)
    validation.add_argument("--review-record", type=Path)
    validation.add_argument("--context", dest="context_path", type=Path)
    validation.add_argument("--repo", default="mlflow/mlflow")
    validation.set_defaults(func=validate)
    embedding = commands.add_parser("embed", help="Upload cited media and rewrite its links")
    embedding.add_argument("--payload", dest="payload_path", type=Path, required=True)
    embedding.add_argument("--media-dir", type=Path, required=True)
    embedding.set_defaults(func=embed)
    publication = commands.add_parser("publish", help="Post or preview the review")
    publication.add_argument("--repo", required=True)
    publication.add_argument("--pr-number", required=True)
    publication.add_argument("--head-sha", required=True)
    publication.add_argument("--run-url", required=True)
    publication.add_argument("--payload", dest="payload_path", type=Path)
    publication.add_argument("--review-record", type=Path)
    publication.add_argument("--cached", action="store_true")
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
