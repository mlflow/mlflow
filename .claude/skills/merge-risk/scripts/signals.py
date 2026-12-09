"""Mechanical merge-risk signals: floors, surfaces, areas, size.

Stdlib-only so the agent can run it with python3 directly. Prints the signals
JSON for the merge-risk rubric; see ../SKILL.md.
"""

import argparse
import json
import re
import sys
from typing import Any

FLOORS = {
    "storage-layer": [re.compile(r"^mlflow/store/")],
    "migrations": [re.compile(r"/migrations/")],
    "shared-utilities": [
        re.compile(r"^mlflow/utils/"),
        re.compile(r"^mlflow/environment_variables"),
        re.compile(r"^mlflow/exceptions"),
    ],
    "auth/security": [
        re.compile(r"^mlflow/server/handlers(\.py$|/)"),
        re.compile(r"^mlflow/server/auth/"),
        re.compile(r"rest_utils"),
    ],
    "ci/pipeline": [
        re.compile(r"^\.github/(workflows|actions)/"),
        re.compile(r"^\.claude/sandbox/"),
    ],
    # test-requirements pins are exempt: test-only, CI catches regressions.
    "dependencies": [
        re.compile(r"^pyproject\.toml"),
        re.compile(r"^requirements/(?!test-requirements)"),
        re.compile(r"package\.json$"),
    ],
}
SURFACES = {
    "UI": [re.compile(r"^mlflow/server/js/")],
    "docs": [re.compile(r"^docs/")],
    "protos": [re.compile(r"\.proto$"), re.compile(r"_pb2")],
    "backend": [re.compile(r"^mlflow/"), re.compile(r"^tests/")],
    "CI": [re.compile(r"^\.github/")],
}
AREAS = [
    "store",
    "tracking",
    "tracing",
    "evaluation",
    "models",
    "deployments",
    "projects",
    "gateway",
    "server",
    "system_metrics",
    "utils",
    "entities",
]
CRITICAL_RE = re.compile(r"- \[x\] (?:yes \()?this PR (?:will be|is critical)", re.IGNORECASE)


def compute_signals(pr: dict[str, Any], diff: str) -> dict[str, Any]:
    paths = sorted(set(re.findall(r"^diff --git a/\S+ b/(\S+)$", diff, re.MULTILINE)))
    # Skip only the file-header forms (+++ b/…, --- a/…); real content lines can
    # start with -- (YAML/Markdown separators) or ++.
    added = len(re.findall(r"^\+(?!\+\+ (?:b/|/dev/null))", diff, re.MULTILINE))
    deleted = len(re.findall(r"^-(?!-- (?:a/|/dev/null))", diff, re.MULTILINE))
    floors = sorted(
        name for name, pats in FLOORS.items() if any(p.search(path) for p in pats for path in paths)
    )
    # Hard floor: sandbox/security-control removal from agent jobs (the deny keys
    # are srt.json's camelCase JSON keys).
    if re.search(
        r"^-(?!-).*(srt --settings|bubblewrap|sandbox-runtime|denyRead|denyWrite)",
        diff,
        re.MULTILINE,
    ) and any(p.startswith((".github/workflows/", ".claude/sandbox/")) for p in paths):
        floors = sorted(set(floors + ["security-posture-removal"]))
    return {
        "title": pr.get("title", ""),
        "author": (pr.get("user") or {}).get("login"),
        "author_type": (pr.get("user") or {}).get("type"),
        "changed_files": len(paths),
        "changed_lines": added + deleted,
        "surfaces_touched": sorted(
            s for s, pats in SURFACES.items() if any(p.search(path) for p in pats for path in paths)
        ),
        "product_areas": sorted(
            a
            for a in AREAS
            if any(p.startswith(f"mlflow/{a}/") or f"mlflow/{a}.py" == p for p in paths)
        ),
        "floors_hit": floors,
        "docs_only": bool(paths) and all(p.startswith("docs/") for p in paths),
        "critical_to_release": bool(CRITICAL_RE.search(pr.get("body") or "")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pr-json", required=True)
    ap.add_argument("--diff", required=True)
    args = ap.parse_args()
    with open(args.pr_json) as f:
        pr = json.load(f)
    with open(args.diff) as f:
        diff = f.read()
    sys.stdout.write(json.dumps(compute_signals(pr, diff)) + "\n")


if __name__ == "__main__":
    main()
