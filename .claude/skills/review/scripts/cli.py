import argparse
import ast
import json
import os
import re
import shlex
import subprocess
import sys
import textwrap
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

SKILL_DIR = Path(__file__).resolve().parents[1]
SKILLS_DIR = SKILL_DIR.parent
SCHEMA = SKILL_DIR / "payload.schema.yml"
PR_CONTEXT = SKILLS_DIR.parent / "scripts" / "pr_context.py"
_HUNK_HEADER = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_Side = Literal["LEFT", "RIGHT"]
_Anchor = tuple[_Side, int]
# Maps each anchor in a hunk to its row, so a range can be checked for order.
_Hunk = dict[_Anchor, int]
_ROW_SIDES: dict[str, tuple[_Side, ...]] = {
    "-": ("LEFT",),
    "+": ("RIGHT",),
    " ": ("LEFT", "RIGHT"),
}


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


def review_option(value: str) -> str:
    # Keep comment values safe for line-based GITHUB_OUTPUT. The review job checks
    # the allowed models and efforts after resolving all sources.
    if not re.fullmatch(r"[\w.-]+", value, re.ASCII):
        raise argparse.ArgumentTypeError("expected a single model name or effort level")
    return value


def collect(args: argparse.Namespace) -> int:
    comment = re.sub(r"<!--.*?-->", " ", args.comment, flags=re.DOTALL)
    match = re.fullmatch(r"/review(?:\s+(-.*))?\s*", comment, re.ASCII | re.DOTALL)
    if not match:
        sys.stdout.write("Not a /review command.\n")
        return 0
    parser = argparse.ArgumentParser(prog="/review", add_help=False, allow_abbrev=False)
    parser.add_argument("-m", "--model", type=review_option)
    parser.add_argument("-e", "--effort", type=review_option)
    options = parser.parse_args(shlex.split(match[1] or ""))

    context = json.loads(
        command(sys.executable, PR_CONTEXT, "--repo", args.repo, "--pr-number", args.pr_number)
    )
    if context["state"] != "open":
        raise ValueError("PR is not open")
    # GitHub returns null while it computes mergeability.
    if context["mergeable"] is False:
        message = "This PR has merge conflicts. Resolve them and push the changes."
        write_step_outputs(conflict=message)
        sys.stdout.write(f"::error::{message}\n")
        return 1
    head = context["head"]["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("Unexpected PR head SHA")
    args.out_path.write_text(json.dumps(context, indent=2) + "\n")
    write_step_outputs(
        head=head, allowed="true", model=options.model or "", effort=options.effort or ""
    )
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


def _read_path(header: str, prefix: str) -> str | None:
    path = header[4:].split("\t", 1)[0]
    if path == "/dev/null":
        return None
    if path.startswith('"') and path.endswith('"'):
        # Git uses C-style escapes, with one octal escape per UTF-8 byte.
        path = ast.literal_eval(path).encode("latin-1").decode()
    return path.removeprefix(prefix)


def _read_hunk(header: str, lines: Iterator[str]) -> _Hunk:
    if not (match := _HUNK_HEADER.match(header)):
        raise ValueError(f"Invalid hunk header: {header!r}")

    old_start, old_count, new_start, new_count = match.groups()
    current: dict[_Side, int] = {"LEFT": int(old_start), "RIGHT": int(new_start)}
    stops: dict[_Side, int] = {
        "LEFT": current["LEFT"] + int(old_count or 1),
        "RIGHT": current["RIGHT"] + int(new_count or 1),
    }
    hunk: _Hunk = {}
    row = 0
    # The header's line counts, not the next header, decide where the hunk ends.
    while current != stops:
        line = next(lines, None)
        if line is None:
            raise ValueError(f"Diff ends inside hunk {header!r}")
        if line.startswith("\\"):
            continue
        # An empty line is an unchanged blank line under `diff.suppressBlankEmpty`.
        sides = _ROW_SIDES.get(line[:1] or " ", ())
        if not sides or any(current[s] >= stops[s] for s in sides):
            raise ValueError(f"Hunk body does not match {header!r}")
        for side in sides:
            hunk[side, current[side]] = row
            current[side] += 1
        row += 1
    return hunk


def read_hunks(diff: str) -> dict[str, list[_Hunk]]:
    files: dict[str, list[_Hunk]] = {}
    old_path = path = None
    # Drop the final newline so it is not read as a blank row of a truncated hunk.
    lines = iter(diff.removesuffix("\n").split("\n"))
    for line in lines:
        if line.startswith("diff --git "):
            old_path = path = None
        elif line.startswith("--- "):
            old_path = _read_path(line, "a/")
        elif line.startswith("+++ "):
            path = _read_path(line, "b/") or old_path
        elif line.startswith("@@"):
            if path is None:
                raise ValueError(f"Hunk {line!r} is missing a file path")
            files.setdefault(path, []).append(_read_hunk(line, lines))
    return files


def _label(anchor: _Anchor) -> str:
    side, line = anchor
    return f"{side[0]}{line}"


def _check_comment(comment: dict[str, Any], files: dict[str, list[_Hunk]]) -> str | None:
    path = comment["path"]
    if not (hunks := files.get(path)):
        return f"{path} has no lines in the diff"

    end: _Anchor = (comment["side"], comment["line"])
    anchors = [end]
    if "start_line" in comment:
        anchors.insert(0, (comment["start_side"], comment["start_line"]))

    found = [next((h for h in hunks if a in h), None) for a in anchors]
    if missing := [_label(a) for a, h in zip(anchors, found) if h is None]:
        return f"{' and '.join(missing)} not in the diff of {path}"

    match anchors, [h for h in found if h is not None]:
        case [start, end], [start_hunk, end_hunk]:
            if start_hunk is not end_hunk:
                return f"{_label(start)} and {_label(end)} are in different hunks of {path}"
            if start_hunk[start] >= start_hunk[end]:
                return f"{_label(start)} does not come before {_label(end)} in {path}"
    return None


def check_positions(payload: dict[str, Any], diff: str) -> list[str]:
    files = read_hunks(diff)
    return [
        f"comments[{i}]: {error}"
        for i, c in enumerate(payload["comments"])
        if (error := _check_comment(c, files))
    ]


def validate(args: argparse.Namespace) -> int:
    command("uvx", "check-jsonschema@0.37.4", "--schemafile", args.schema, args.payload_path)
    payload = json.loads(args.payload_path.read_text())
    # The diff stays on the review runner, so the publisher skips the position check.
    if args.diff_path is not None:
        try:
            errors = check_positions(payload, args.diff_path.read_text())
        except ValueError as e:
            raise ValueError(f"Invalid diff: {e}") from e
        if errors:
            raise ValueError("\n".join(errors))
    if args.media_dir is not None:
        command(
            *media_command(args.media_dir),
            "--check",
            input="\n\n".join([payload["body"], *(c["body"] for c in payload["comments"])]),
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
            # A failed upload must stop publication of a review missing its evidence.
            "--strict",
            input=text,
        )

    payload["body"] = upload(payload["body"])
    for comment in payload["comments"]:
        comment["body"] = upload(comment["body"])
    args.payload_path.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


def run_details(args: argparse.Namespace) -> str:
    family, _, version = args.model.removeprefix("system.ai.claude-").partition("-")
    model = f"{family.title()} {version.replace('-', '.')}"
    usage = json.loads(args.usage or "{}")
    turns = usage.get("num_turns", "—")
    cost = f"${usage['total_cost_usd']:.2f}" if "total_cost_usd" in usage else "—"
    duration = "—"
    if "duration_ms" in usage:
        minutes, seconds = divmod(round(usage["duration_ms"] / 1000), 60)
        duration = f"{minutes}m {seconds}s" if minutes else f"{seconds}s"
    return (
        "<details><summary>Run details</summary>\n\n"
        "| Run | Commit | Model | Effort | Turns | Cost | Duration |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        f"| [View]({args.run_url}) | {args.head_sha} | {model} "
        f"| `{args.effort}` | {turns} | {cost} | {duration} |\n\n"
        "</details>"
    )


def publish(args: argparse.Namespace) -> int:
    endpoint = f"repos/{args.repo}/pulls/{args.pr_number}"
    pr = api(endpoint)
    if pr["state"] != "open":
        write_step_summary("PR closed; no review will be posted.")
        return 0
    payload = json.loads(args.payload_path.read_text())
    event = payload["event"]
    body = f"{payload['body'].rstrip()}\n\n{run_details(args)}"
    if pr["head"]["sha"] != args.head_sha:
        # Publish the review without approving commits the reviewer hasn't seen.
        event = "COMMENT"
        body = (
            f"> [!WARNING]\n> The PR head has changed from {args.head_sha} since this review"
            f" started. Run `/review` again to cover the latest changes.\n\n{body}"
        )
    review = {
        "commit_id": args.head_sha,
        "event": event,
        "body": body,
    }
    comments = payload["comments"]
    sections = ["## Review", summary_block(**review), "## Comments"]
    sections.extend([summary_block(**comment) for comment in comments] or ["No inline comments."])
    write_step_summary("\n\n".join(sections) + "\n")
    if args.dry_run:
        write_step_summary(
            "Dry run: no review or media was published. Local media paths are not GitHub links."
        )
    else:
        posted = api(f"{endpoint}/reviews", data={**review, "comments": comments})
        sys.stdout.write(posted["html_url"] + "\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Review workflow commands")
    commands = parser.add_subparsers(dest="command", required=True)
    collection = commands.add_parser("collect", help="Snapshot the PR for review")
    collection.add_argument("--repo", required=True)
    collection.add_argument("--pr-number", required=True)
    collection.add_argument("--comment", required=True)
    collection.add_argument("--out-path", type=Path, required=True)
    collection.set_defaults(func=collect)
    validation = commands.add_parser("validate", help="Validate a review payload")
    validation.add_argument("--payload", dest="payload_path", type=Path, required=True)
    validation.add_argument(
        "--schema", type=Path, default=SCHEMA, help="Defaults to payload.schema.yml"
    )
    validation.add_argument(
        "--media-dir", type=Path, help="Check media references in this directory"
    )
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
    publication.add_argument("--payload", dest="payload_path", type=Path, required=True)
    publication.add_argument("--model", required=True)
    publication.add_argument("--effort", required=True)
    publication.add_argument("--usage", default="")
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
        sys.stderr.write(f"Review failed: {error}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
