# /// script
# requires-python = ">=3.11"
# dependencies = ["jsonschema", "pyyaml"]
# ///
"""Validate and publish a feature verification report as one PR comment.

Usage:
    uv run .claude/skills/feature-verify/scripts/report.py validate --payload payload.json \
      --media-dir "$tmp_dir/out/media"
    uv run .claude/skills/feature-verify/scripts/report.py publish --payload payload.json \
      --media-dir "$tmp_dir/out/media" --pr 123 [--no-dry-run]
"""

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema  # type: ignore[import-untyped]
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_map


def load_review_cli() -> Any:
    # /review's cli.py builds the embed-media command, so both skills call the uploader alike.
    path = Path(__file__).resolve().parents[2] / "review" / "scripts" / "cli.py"
    spec = importlib.util.spec_from_file_location("review_cli", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


review_cli = load_review_cli()

SCHEMA = Path(__file__).resolve().parents[1] / "payload.schema.yml"
# The feedback job finds reports by this marker, so keep it stable across report versions.
MARKER = "feature-verify-report:v1"
# Reviewers vote with 👍 or 👎 on the report, and may explain a 👎 in a reply starting with this.
REASON_COMMAND = "/verification"
STATUS_ICONS = {"pass": "✅", "fail": "❌", "inconclusive": "⚠️"}
VERDICT_LABELS = {"pass": "✅ Pass", "fail": "❌ Fail", "incomplete": "⚠️ Incomplete"}
# GitHub rejects comments longer than 65,536 characters.
MAX_COMMENT_LENGTH = 60_000
# An @ inside a word or path, like shot@2x.png or /home/me@corp, isn't a mention on GitHub. Any
# other @ is neutralized, even in a code span, since stray backticks make spans unreliable.
MENTION = re.compile(r"(?<![\w/.@-])@(?=[A-Za-z0-9])")


def prose(text: str) -> str:
    # A zero-width space after the @ of each mention keeps the comment from notifying anyone.
    # Markdown also ends a line at a lone CR.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return MENTION.sub("@\u200b", text)


def schema_errors(report: Any) -> list[str]:
    validator = jsonschema.Draft202012Validator(yaml.safe_load(SCHEMA.read_text()))
    return [
        f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}"
        for error in sorted(validator.iter_errors(report), key=lambda e: list(e.absolute_path))
    ]


def map_errors(report: dict[str, Any], features_dir: Path) -> list[str]:
    features, load_errors = feature_map.load(features_dir, check_commits=False)
    # A broken entry loads without its sub-features, which would let the pass rule skip it.
    if load_errors:
        return [f"feature map: {error}" for error in load_errors]
    sub_features = {feature.id: set(feature.sub_features) for feature in features}
    errors: list[str] = []
    for index, check in enumerate(report["checks"]):
        feature = check["feature"]
        sub_feature = check["sub_feature"]
        if feature is None:
            if sub_feature is not None:
                errors.append(f"checks/{index}: sub_feature needs a feature")
        elif feature not in sub_features:
            errors.append(f"checks/{index}: unknown feature {feature!r}")
        elif sub_feature is not None and sub_feature not in sub_features[feature]:
            errors.append(f"checks/{index}: {feature} has no sub-feature {sub_feature!r}")
    errors.extend(
        f"matched_features: unknown feature {feature!r}"
        for feature in report["matched_features"]
        if feature not in sub_features
    )
    if report["verdict"] == "pass":
        # A matched feature with no check at all must fail this too.
        driven: dict[str, set[str]] = {
            feature: set() for feature in report["matched_features"] if feature in sub_features
        }
        for check in report["checks"]:
            if check["feature"] in driven:
                driven[check["feature"]].add(check["sub_feature"])
        for feature, subs in sorted(driven.items()):
            if missing := sorted(sub_features[feature] - subs):
                errors.append(
                    f"verdict: pass needs a check for every sub-feature of {feature}, "
                    f"but {', '.join(missing)} has none. Check it, or report a gap."
                )
    for index, learning in enumerate(report["learnings"]):
        if learning["feature"] is not None and learning["feature"] not in sub_features:
            errors.append(f"learnings/{index}: unknown feature {learning['feature']!r}")
    return errors


def verdict_errors(report: dict[str, Any]) -> list[str]:
    statuses = {check["status"] for check in report["checks"]}
    verdict = report["verdict"]
    if ("fail" in statuses or report["findings"]) and verdict != "fail":
        return [f"verdict: a failed check or a finding needs a fail verdict, not {verdict}"]
    if verdict == "pass" and ("inconclusive" in statuses or report["findings"] or report["gaps"]):
        return ["verdict: pass needs every check passed and no findings or gaps"]
    if verdict == "fail" and "fail" not in statuses and not report["findings"]:
        return ["verdict: fail needs a failed check or a finding"]
    if verdict == "incomplete" and "inconclusive" not in statuses and not report["gaps"]:
        return ["verdict: incomplete needs an inconclusive check or a gap"]
    return []


def strings(value: Any, skip: str = "") -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        items = [item for key, item in value.items() if key != skip]
    else:
        items = value if isinstance(value, list) else []
    return [text for item in items for text in strings(item, skip)]


# HTML tag names are case-insensitive. An HTML comment can hide the rest of the report or forge
# the marker the feedback job reads.
HTML_BREAKERS = re.compile(r"(?i)</?details\b|<!--")


def unbalanced_fence(text: str) -> bool:
    return feature_map.fenced_lines(text.splitlines())[1]


def validate(report: Any, features_dir: Path) -> list[str]:
    if errors := schema_errors(report):
        return errors
    if any(HTML_BREAKERS.search(text) for text in strings(report)):
        return ["payload: remove <details> tags and HTML comments from the report text"]
    # A finding path goes into a link and a code span, so it must be one plain token.
    errors = [
        f"findings/{index}/path: must be a repository path with no spaces, backticks, or brackets"
        for index, finding in enumerate(report["findings"])
        if not re.fullmatch(r"[^\s`()\[\]<>]+", finding["path"])
    ]
    if errors:
        return errors
    # render fences `input` itself, so only the free text must close its own code blocks.
    if any(unbalanced_fence(text) for text in strings(report, skip="input")):
        return ["payload: close every code fence in the report text"]
    return map_errors(report, features_dir) + verdict_errors(report)


def fenced(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text}\n{fence}"


def check_label(check: dict[str, Any]) -> str:
    parts = [check["feature"] or "unmapped", check["sub_feature"]]
    return " · ".join(f"`{part}`" for part in parts if part)


def render(report: dict[str, Any], repo: str) -> str:
    head = report["head_sha"]
    verdict = report["verdict"]
    features = sorted(report["matched_features"])
    lines = [
        f"### Feature verification · `{head[:7]}` · {VERDICT_LABELS[verdict]}",
        "",
        prose(report["summary"]),
        "",
    ]
    lines += [
        f"- {STATUS_ICONS[c['status']]} {check_label(c)}: {prose(c['entry_point'])}"
        for c in report["checks"]
    ]
    if report["findings"]:
        lines += ["", "**Findings**", ""]
        for finding in report["findings"]:
            path = finding["path"]
            # JSON Schema's integer type also accepts 5.0.
            line = int(finding["line"]) if finding["line"] else None
            anchor = f"#L{line}" if line else ""
            location = f"{path}:{line}" if line else path
            url = f"https://github.com/{repo}/blob/{head}/{path}{anchor}"
            lines += [f"[`{location}`]({url})", "", prose(finding["body"]), ""]
    if report["gaps"]:
        lines += ["", "**Not verified**", ""]
        lines += [f"- {prose(gap['behavior'])}" for gap in report["gaps"]]

    lines += ["", "<details><summary>Evidence</summary>", ""]
    for check in report["checks"]:
        lines += [
            f"**{check_label(check)}** ({check['status']})",
            "",
            fenced(check["input"]),
            "",
            "**Expected:**",
            "",
            prose(check["expected"]),
            "",
            # Its own paragraph, so a recording cited alone renders as a player.
            "**Observed:**",
            "",
            prose(check["observed"]),
            "",
        ]
    for gap in report["gaps"]:
        lines += [f"**Not verified:** {prose(gap['behavior'])}", "", prose(gap["attempt"]), ""]
    lines += ["</details>", ""]

    if report["learnings"]:
        lines += ["<details><summary>Learnings for the feature map</summary>", ""]
        lines += [
            f"- `{learning['kind']}`"
            + (f" · `{learning['feature']}`" if learning["feature"] else "")
            + f": {prose(learning['note'])}"
            for learning in report["learnings"]
        ]
        lines += ["", "</details>", ""]

    lines += [
        "**Reviewers:** is this proof convincing? React 👍 or 👎 to this comment. For 👎, you can "
        f"also reply `{REASON_COMMAND} <what's wrong or missing>` so the feature map gets fixed.",
        "",
        f"<!-- {MARKER} {json.dumps({'head': head, 'verdict': verdict, 'features': features})} -->",
    ]
    body = "\n".join(lines)
    # Fields are balanced on their own, but a prefix or list item around one can still open a fence.
    if feature_map.fenced_lines(body.splitlines())[1]:
        raise ValueError("Report leaves a code fence open; put fenced text on its own lines")
    if len(body) > MAX_COMMENT_LENGTH:
        raise ValueError(f"Report is {len(body)} characters; shorten it below {MAX_COMMENT_LENGTH}")
    return body + "\n"


def gh(*args: str, input: str | None = None) -> str:
    return subprocess.check_output(["gh", *args], input=input, text=True)


def embed_media(body: str, media_dir: Path, *args: str) -> str:
    # The same uploader /review uses: it swaps cited local paths for attachment URLs.
    command = [*review_cli.media_command(media_dir), *args]
    return subprocess.check_output(command, input=body, text=True)


def stale_head(report: dict[str, Any], repo: str, pr: int) -> str | None:
    head = json.loads(gh("pr", "view", str(pr), "--repo", repo, "--json", "headRefOid"))[
        "headRefOid"
    ]
    if head == report["head_sha"]:
        return None
    return f"PR head is {head}, but the report verified {report['head_sha']}"


def publish(report: dict[str, Any], body: str, repo: str, pr: int, media_dir: Path) -> str:
    if error := stale_head(report, repo, pr):
        raise ValueError(error)
    repository_id = gh("api", f"repos/{repo}", "--jq", ".id").strip()
    body = embed_media(body, media_dir, "--repository-id", repository_id, "--strict")
    return gh("pr", "comment", str(pr), "--repo", repo, "--body-file", "-", input=body).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features-dir", type=Path, default=feature_map.FEATURES_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help in [
        ("validate", "Check a payload against the schema and the feature map"),
        ("publish", "Print the comment, or post it on its PR with --no-dry-run"),
    ]:
        command = commands.add_parser(name, help=help)
        command.add_argument("--payload", dest="payload_path", type=Path, required=True)
        # The uploader runs from the skills directory and matches citations as literal paths.
        command.add_argument("--media-dir", type=lambda p: Path(p).absolute(), required=True)
        command.add_argument("--repo", default="mlflow/mlflow")
        if name == "publish":
            command.add_argument("--pr", type=int, required=True)
            command.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    try:
        report = json.loads(args.payload_path.read_text())
    except ValueError as error:
        sys.stderr.write(f"{args.payload_path}: invalid JSON: {error}\n")
        return 1
    if errors := validate(report, args.features_dir):
        sys.stderr.writelines(f"{error}\n" for error in errors)
        return 1
    try:
        body = render(report, args.repo)
        embed_media(body, args.media_dir, "--check")
        if args.command == "validate":
            sys.stdout.write("Report payload is valid.\n")
        elif args.dry_run:
            # Like /review, look up the PR even in a dry run, so a wrong number or a moved head
            # shows up before the real post.
            try:
                warning = stale_head(report, args.repo, args.pr)
            except subprocess.CalledProcessError as error:
                warning = f"could not look up PR {args.pr} ({error})"
            if warning:
                sys.stderr.write(f"Warning: {warning}. Publishing would fail.\n")
            sys.stdout.write(body)
        else:
            sys.stdout.write(publish(report, body, args.repo, args.pr, args.media_dir) + "\n")
    except (ValueError, subprocess.CalledProcessError) as error:
        sys.stderr.write(f"{error}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
