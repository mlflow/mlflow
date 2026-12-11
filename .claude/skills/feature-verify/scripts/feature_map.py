# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml"]
# ///
"""Validate the feature map and find the features a change touches.

Usage:
    uv run .claude/skills/feature-verify/scripts/feature_map.py validate
    base=$(git merge-base HEAD origin/master)
    # From the repository root, since ls-files lists paths relative to the current directory.
    { git -c core.quotepath=false diff --name-only --no-renames "$base"
      git -c core.quotepath=false ls-files --others --exclude-standard; } |
      uv run .claude/skills/feature-verify/scripts/feature_map.py match
"""

import argparse
import json
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

FEATURES_DIR = Path(__file__).resolve().parents[1] / "features"
REPO_ROOT = Path(__file__).resolve().parents[4]
# Files in the features directory that describe the map rather than a feature.
NON_FEATURE_FILES = {"README.md", "CLAUDE.md", "AGENTS.md"}
DRIVING = "Driving it with"
SECTIONS = ["Sub-features", "How to get to it (user POV)", f"{DRIVING} <harness>", "Gotchas"]
FEATURE_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
SUB_FEATURE = re.compile(
    rf"- `(?P<id>{FEATURE_ID.pattern})`(?: \(incident: (?P<incident>[^)\s]+)\))? (?!\(incident:)\S"
)
INCIDENT_URL = re.compile(r"https://github\.com/mlflow/mlflow/issues/\d+")
SHA = re.compile(r"[0-9a-f]{40}")
INDEX_LINK = re.compile(r"\]\((?:\./)?([^)/]+\.md)\)")


@dataclass
class Feature:
    id: str
    file: Path
    paths: list[str] = field(default_factory=list)
    sub_features: list[str] = field(default_factory=list)


def split_front_matter(text: str) -> tuple[object, str] | None:
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end == -1:
        return None
    try:
        return yaml.safe_load(text[4:end]), text[end + 5 :]
    except yaml.YAMLError:
        return None


FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")


def fenced_lines(lines: list[str]) -> tuple[list[bool], bool]:
    """Mark the lines inside code fences, and say whether a fence is left open.

    As in CommonMark, a fence closes only on the same character, at least as long, alone on its
    line.
    """
    mask: list[bool] = []
    opening = None
    for line in lines:
        match = FENCE.match(line)
        mask.append(opening is not None or match is not None)
        if match is None:
            continue
        run = match[1]
        if opening is None:
            opening = run
        elif run[0] == opening[0] and len(run) >= len(opening) and not line[match.end() :].strip():
            opening = None
    return mask, opening is not None


def strip_fences(text: str) -> str:
    # Headings and bullets inside a code block are examples, not structure.
    lines = text.splitlines()
    mask, _ = fenced_lines(lines)
    return "\n".join("" if inside else line for line, inside in zip(lines, mask))


def split_sections(body: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in body.splitlines():
        if line.startswith("## "):
            current = sections.setdefault(line[3:].strip(), [])
        elif current is not None:
            current.append(line)
    return sections


def commit_exists(sha: str) -> bool:
    result = subprocess.run(
        ["git", "-C", REPO_ROOT, "cat-file", "-e", f"{sha}^{{commit}}"],
        capture_output=True,
    )
    return result.returncode == 0


def check_feature(file: Path, check_commits: bool) -> tuple[Feature | None, list[str]]:
    name = file.name
    if not FEATURE_ID.fullmatch(file.stem):
        return None, [f"{name}: file name must be a lowercase, hyphenated feature id"]
    parsed = split_front_matter(file.read_text())
    if parsed is None:
        return None, [f"{name}: missing or invalid YAML front matter"]
    meta, raw_body = parsed
    body = strip_fences(raw_body)
    if not isinstance(meta, dict):
        return None, [f"{name}: front matter must be a mapping"]

    errors: list[str] = []
    feature = Feature(id=file.stem, file=file)

    last_proven = meta.get("last_proven")
    if not isinstance(last_proven, str) or not SHA.fullmatch(last_proven):
        errors.append(f"{name}: last_proven must be a 40-character commit SHA")
    elif check_commits and not commit_exists(last_proven):
        errors.append(f"{name}: last_proven {last_proven} is not a commit in this repository")

    paths = meta.get("paths")
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
        errors.append(f"{name}: paths must be a non-empty list of repository paths")
    else:
        feature.paths = paths
        errors.extend(
            f"{name}: path {p} does not exist" for p in paths if not (REPO_ROOT / p).exists()
        )
        # `match` compares paths as strings, so other spellings of a path would never match.
        errors.extend(
            f"{name}: path {p} must be a normalized repository-relative path"
            for p in paths
            if p.startswith("/")
            or p.split("/")[0] in {".", ".."}
            or posixpath.normpath(p) != p.rstrip("/")
        )

    if not next((line for line in body.splitlines() if line.strip()), "").startswith("# "):
        errors.append(f"{name}: the first line after the front matter must be an H1 title")

    sections = split_sections(body)
    # split_sections merges repeated headings, so check the H2 lines themselves.
    headings = [line[3:].strip() for line in body.splitlines() if line.startswith("## ")]
    if not (
        len(headings) == 4
        and headings[:2] == SECTIONS[:2]
        and headings[2].startswith(f"{DRIVING} ")
        and headings[3] == SECTIONS[3]
    ):
        errors.append(f"{name}: H2 sections must be exactly, in order: {', '.join(SECTIONS)}")
        return feature, errors

    sub_features: list[str] = []
    for line in sections["Sub-features"]:
        if not line.startswith("- "):
            continue
        if not (match := SUB_FEATURE.match(line)):
            errors.append(f"{name}: sub-feature must look like - `id` description: {line}")
            continue
        sub_id = match["id"]
        incident = match["incident"]
        if sub_id in sub_features:
            errors.append(f"{name}: duplicate sub-feature `{sub_id}`")
        sub_features.append(sub_id)
        if incident is not None and not INCIDENT_URL.fullmatch(incident):
            errors.append(f"{name}: incident for `{sub_id}` must be an mlflow/mlflow issue URL")
    if not sub_features:
        errors.append(f"{name}: Sub-features lists no sub-features")
    feature.sub_features = sub_features

    driving_lines = sections[headings[2]]
    if next((line for line in driving_lines if line.strip()), "") != "Preconditions:":
        errors.append(f"{name}: {headings[2]} must start with Preconditions:")
    errors.extend(
        f"{name}: sub-feature `{sub_id}` has no driving bullet"
        for sub_id in sub_features
        if not any(line.startswith(f"- `{sub_id}`") for line in driving_lines)
    )
    return feature, errors


def load(features_dir: Path, check_commits: bool) -> tuple[list[Feature], list[str]]:
    features: list[Feature] = []
    errors: list[str] = []
    for file in sorted(features_dir.glob("*.md")):
        if file.name in NON_FEATURE_FILES:
            continue
        feature, feature_errors = check_feature(file, check_commits)
        errors.extend(feature_errors)
        if feature is not None:
            features.append(feature)
    return features, errors


def check_index(features_dir: Path, features: list[Feature]) -> list[str]:
    sections = split_sections(strip_fences((features_dir / "README.md").read_text()))
    if "Features" not in sections:
        return ["README.md: missing the Features section"]
    listed = INDEX_LINK.findall("\n".join(sections["Features"]))
    files = {feature.file.name for feature in features}
    duplicates = sorted({f for f in listed if listed.count(f) > 1})
    errors = [f"README.md: Features lists {f} more than once" for f in duplicates]
    errors.extend(f"README.md: Features links to missing {f}" for f in sorted(set(listed) - files))
    errors.extend(f"README.md: Features does not list {f}" for f in sorted(files - set(listed)))
    return errors


def validate(features_dir: Path, check_commits: bool = True) -> list[str]:
    features, errors = load(features_dir, check_commits)
    return errors + check_index(features_dir, features)


def covers(prefix: str, path: str) -> bool:
    prefix = prefix.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")


def match(features_dir: Path, changed: list[str]) -> dict[str, list[str]]:
    features, errors = load(features_dir, check_commits=False)
    # A file that fails to load is skipped, so say so instead of reporting its paths as unmapped.
    sys.stderr.writelines(f"Warning: {error}\n" for error in errors)
    matched = [f for f in features if any(covers(p, c) for p in f.paths for c in changed)]
    unmapped = [c for c in changed if not any(covers(p, c) for f in features for p in f.paths)]
    return {"features": [f.id for f in matched], "unmapped": unmapped}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    validation = commands.add_parser(
        "validate", help="Check every feature file against the contract"
    )
    validation.add_argument(
        "--no-check-commits",
        dest="check_commits",
        action="store_false",
        help="Skip checking that last_proven exists, for shallow clones",
    )
    matching = commands.add_parser("match", help="Print the features that changed paths touch")
    matching.add_argument("paths", nargs="*", help="Changed paths; read from stdin when omitted")
    args = parser.parse_args()

    if args.command == "validate":
        errors = validate(args.features_dir, args.check_commits)
        sys.stderr.writelines(f"{error}\n" for error in errors)
        if not errors:
            sys.stdout.write("Feature map is valid.\n")
        return 1 if errors else 0

    changed = args.paths or [line.strip() for line in sys.stdin if line.strip()]
    if not changed:
        # A failed git diff in the pipe also gives no input, which must not read as "no features".
        sys.stderr.write("No changed paths given. Check the git diff command.\n")
        return 1
    sys.stdout.write(json.dumps(match(args.features_dir, changed), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
