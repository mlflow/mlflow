import argparse
import json
import os
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parents[1]
SKILLS_DIR = SKILL_DIR.parent
SCHEMA = SKILL_DIR / "payload.schema.yml"
PR_CONTEXT = SKILLS_DIR.parent / "scripts" / "pr_context.py"
VALIDATE_REVIEW = SKILLS_DIR.parent / "scripts" / "validate_review.py"


def command(*args: str | Path, input: str | None = None) -> str:
    # stderr is inherited so subcommand warnings reach the workflow log.
    return subprocess.check_output(args, input=input, text=True)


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
    if re.match(r"/review\s+--", args.comment, re.ASCII):
        raise ValueError("Options are no longer supported; use plain /review.")
    if not re.fullmatch(r"/review\s*", args.comment, re.ASCII):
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
    write_step_outputs(head=head, allowed="true")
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
        input="\n\n".join([payload["body"], *(comment["body"] for comment in payload["comments"])]),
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
    for comment in payload["comments"]:
        comment["body"] = upload(comment["body"])
    args.payload_path.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


def publish(args: argparse.Namespace) -> int:
    endpoint = f"repos/{args.repo}/pulls/{args.pr_number}"
    pr = api(endpoint)
    if pr["state"] != "open":
        write_step_summary("PR closed; no review will be posted.")
        return 0
    # Without a payload, verification did not produce a publishable review.
    payload = None if args.payload_path is None else json.loads(args.payload_path.read_text())
    # Verification can run long enough for a new push to land. An approval posted after a push
    # is not dismissed, so it would count toward commits that were never reviewed.
    stale = pr["head"]["sha"] != args.head_sha
    downgrade = stale and payload is not None and payload["event"] == "APPROVE"
    notice = f"> [Review run]({args.run_url})."
    if stale:
        reason = f"The PR head has changed from {args.head_sha} since this review started"
        reason += ", so it was downgraded from an approval." if downgrade else "."
        notice += f"\n\n> [!WARNING]\n> {reason} Run `/review` again to cover the latest changes."
    if payload is not None:
        review = {
            "commit_id": args.head_sha,
            "event": "COMMENT" if downgrade else payload["event"],
            "body": f"{notice}\n\n{payload['body']}",
            "comments": payload["comments"],
        }
    else:
        review = {
            "commit_id": args.head_sha,
            "event": "COMMENT",
            "body": f"{notice}\n\nVerification did not complete. See the workflow run for details.",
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
        return 0
    try:
        posted = api(f"{endpoint}/reviews", data=review)
    except subprocess.CalledProcessError:
        if not stale:
            raise
        # A force-push can drop the reviewed commit from the PR, and a review can't be
        # anchored to a commit outside it, so the inline comments move into the body.
        body = review["body"]
        if comments:
            folded = "\n\n".join(summary_block(**c) for c in comments)
            body += f"\n\n<details><summary>Comments</summary>\n\n{folded}\n\n</details>"
        posted = api(f"{endpoint}/reviews", data={"event": review["event"], "body": body})
    sys.stdout.write(posted["html_url"] + "\n")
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
    publication.add_argument("--run-url", required=True)
    publication.add_argument("--payload", dest="payload_path", type=Path)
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
