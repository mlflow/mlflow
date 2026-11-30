# /// script
# requires-python = ">=3.11"
# dependencies = ["jsonschema", "pyyaml"]
# ///
"""Validate, render, and post a feature verification report as one PR comment.

Usage:
    uv run .claude/skills/feature-verify/scripts/report.py validate --report report.json
    uv run .claude/skills/feature-verify/scripts/report.py render --report report.json
    uv run .claude/skills/feature-verify/scripts/report.py post --report report.json --pr 123
"""

import argparse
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

SCHEMA = Path(__file__).resolve().parents[1] / "report.schema.yml"
# The feedback job finds reports by this marker, so keep it stable across report versions.
MARKER = "feature-verify-report:v1"
# Reviewers reply with this command to record a verdict on the report.
VERDICT_COMMAND = "/verification"
STATUS_ICONS = {"pass": "✅", "fail": "❌", "inconclusive": "⚠️"}
# GitHub rejects comments longer than 65,536 characters.
MAX_COMMENT_LENGTH = 60_000
MENTION = re.compile(r"@(?=[A-Za-z0-9])")


def schema_errors(report: Any) -> list[str]:
    validator = jsonschema.Draft202012Validator(yaml.safe_load(SCHEMA.read_text()))
    return [
        f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}"
        for error in sorted(validator.iter_errors(report), key=lambda e: list(e.absolute_path))
    ]


def map_errors(report: dict[str, Any], features_dir: Path) -> list[str]:
    features, _ = feature_map.load(features_dir, check_commits=False)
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
    for index, learning in enumerate(report["learnings"]):
        if learning["feature"] is not None and learning["feature"] not in sub_features:
            errors.append(f"learnings/{index}: unknown feature {learning['feature']!r}")
    return errors


def validate(report: Any, features_dir: Path) -> list[str]:
    return schema_errors(report) or map_errors(report, features_dir)


def fenced(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text}\n{fence}"


def check_label(check: dict[str, Any]) -> str:
    parts = [check["feature"] or "unmapped", check["sub_feature"]]
    return " · ".join(f"`{part}`" for part in parts if part)


def render(report: dict[str, Any]) -> str:
    head = report["head_sha"]
    features = sorted({c["feature"] for c in report["checks"] if c["feature"]})
    lines = [f"### Feature verification · `{head[:7]}`", "", report["summary"], ""]
    lines += [
        f"- {STATUS_ICONS[c['status']]} {check_label(c)}: {c['entry_point']}"
        for c in report["checks"]
    ]
    if report["gaps"]:
        lines += ["", "**Not verified**", ""]
        lines += [f"- {gap['behavior']}" for gap in report["gaps"]]

    lines += ["", "<details><summary>Evidence</summary>", ""]
    for check in report["checks"]:
        lines += [
            f"**{check_label(check)}** ({check['status']})",
            "",
            fenced(check["input"]),
            "",
            f"Expected: {check['expected']}",
            "",
            f"Observed: {check['observed']}",
            "",
        ]
    for gap in report["gaps"]:
        lines += [f"**Not verified:** {gap['behavior']}", "", gap["attempt"], ""]
    lines += ["</details>", ""]

    if report["learnings"]:
        lines += ["<details><summary>Learnings for the feature map</summary>", ""]
        lines += [
            f"- `{learning['kind']}`"
            + (f" · `{learning['feature']}`" if learning["feature"] else "")
            + f": {learning['note']}"
            for learning in report["learnings"]
        ]
        lines += ["", "</details>", ""]

    lines += [
        "**Reviewers:** is this proof convincing? Reply with one of:",
        "",
        "```text",
        f"{VERDICT_COMMAND} good",
        f"{VERDICT_COMMAND} bad <what's wrong or missing>",
        "```",
        "",
        f"<!-- {MARKER} {json.dumps({'head': head, 'features': features})} -->",
    ]
    body = MENTION.sub("@​", "\n".join(lines))
    if len(body) > MAX_COMMENT_LENGTH:
        raise ValueError(f"Report is {len(body)} characters; shorten it below {MAX_COMMENT_LENGTH}")
    return body + "\n"


def gh(*args: str, input: str | None = None) -> str:
    return subprocess.check_output(["gh", *args], input=input, text=True)


def post(report: dict[str, Any], body: str, repo: str, pr: int) -> str:
    head = json.loads(gh("pr", "view", str(pr), "--repo", repo, "--json", "headRefOid"))[
        "headRefOid"
    ]
    if head != report["head_sha"]:
        raise ValueError(f"PR head is {head}, but the report verified {report['head_sha']}")
    return gh("pr", "comment", str(pr), "--repo", repo, "--body-file", "-", input=body).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features-dir", type=Path, default=feature_map.FEATURES_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help in [
        ("validate", "Check a report against the schema and the feature map"),
        ("render", "Print the comment a report would post"),
        ("post", "Post a report as a comment on its PR"),
    ]:
        command = commands.add_parser(name, help=help)
        command.add_argument("--report", type=Path, required=True)
        if name == "post":
            command.add_argument("--pr", type=int, required=True)
            command.add_argument("--repo", default="mlflow/mlflow")
    args = parser.parse_args()

    report = json.loads(args.report.read_text())
    if errors := validate(report, args.features_dir):
        sys.stderr.writelines(f"{error}\n" for error in errors)
        return 1
    try:
        body = render(report)
        match args.command:
            case "validate":
                sys.stdout.write("Report is valid.\n")
            case "render":
                sys.stdout.write(body)
            case "post":
                sys.stdout.write(post(report, body, args.repo, args.pr) + "\n")
    except (ValueError, subprocess.CalledProcessError) as error:
        sys.stderr.write(f"{error}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
