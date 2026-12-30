"""Remove RunLLM's chat widget from a release branch's docs before they're built.

RunLLM's "Ask AI" widget was removed from the docs in #28475, but release branches cut
before that still load it, so docs built from them publish it again (3.8.2 and 3.12.1
did). `.github/workflows/build-docs.yml` runs this script on its checkout of the branch
it builds, so docs built from any branch come out without RunLLM. The branch itself
isn't changed.

The changes match the cleanup of the already published docs
(https://github.com/mlflow/mlflow-legacy-website/pull/171):

- Every `runllm.js` loads the shared Ask MLflow script instead. The site configs load
  these files by name, so they stay as they are.
- The "Ask AI" box comes off the GenAI landing page, along with its "Ask AI About
  MLflow" heading where there is one, and its component is deleted.

The script then checks that nothing in the docs still loads or calls RunLLM, and if
something does, it exits with an error that explains how to fix the branch.

Usage: python dev/remove_runllm.py [--ref BRANCH] [DOCS_DIR]
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

# Byte for byte the file that replaced RunLLM's loader in the published docs.
LOADER = (
    "// This file used to load the docs' former chat widget. It now loads the shared Ask MLflow"
    " docs assistant hook,\n"
    "// which does nothing until the assistant launches.\n"
    "(function () {\n"
    "  var script = document.createElement('script');\n"
    "  script.src = 'https://mlflow.org/ask-mlflow.js';\n"
    "  script.async = true;\n"
    "  document.head.appendChild(script);\n"
    "})();\n"
)

GENAI_PAGE = Path("docs", "genai", "index.mdx")
SEARCH_BOX_DIR = Path("src", "components", "SearchBox")
SEARCH_BOX_IMPORT = re.compile(
    r"^import SearchBox from ['\"]@site/src/components/SearchBox['\"];?\n", re.MULTILINE
)
# 3.8 and later: the box has its own section.
SEARCH_BOX_SECTION = re.compile(
    r"^## Ask AI About MLflow\n\n<SearchBox\b[^\n]*/>\n\n", re.MULTILINE
)
# 3.1 to 3.7: the box sits in the page header, after a blank line.
SEARCH_BOX_IN_HEADER = re.compile(r"\n[ \t]*\n[ \t]*<SearchBox\b[^\n]*/>(?=\n)")

LEFTOVER = re.compile(r"widget\.runllm\.com|window\.runllm|components/SearchBox")
TEXT_SUFFIXES = {
    ".css",
    ".html",
    ".js",
    ".json",
    ".jsx",
    ".md",
    ".mdx",
    ".py",
    ".rst",
    ".ts",
    ".tsx",
    ".txt",
}
SKIP_DIRS = {".docusaurus", "build", "node_modules"}


def _text_files(docs: Path) -> list[Path]:
    files: list[Path] = []
    for root, dirs, names in os.walk(docs):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        files.extend(Path(root, n) for n in sorted(names) if Path(n).suffix in TEXT_SUFFIXES)
    return files


def remove_runllm(docs: Path) -> list[str]:
    """Edits `docs` in place and returns a line for each change."""
    changes = []
    for path in _text_files(docs):
        if path.name == "runllm.js" and path.read_text() != LOADER:
            path.write_text(LOADER)
            relative_path = path.relative_to(docs).as_posix()
            changes.append(f"{relative_path} now loads https://mlflow.org/ask-mlflow.js")

    page = docs / GENAI_PAGE
    if page.is_file() and "<SearchBox" in (text := page.read_text()):
        new, imports = SEARCH_BOX_IMPORT.subn("", text, count=1)
        new, boxes = SEARCH_BOX_SECTION.subn("", new, count=1)
        if not boxes:
            new, boxes = SEARCH_BOX_IN_HEADER.subn("", new, count=1)
        # A layout this script doesn't know is left alone, and the check reports it.
        if imports == boxes == 1 and "SearchBox" not in new:
            page.write_text(new)
            changes.append(f'Removed the "Ask AI" box from {GENAI_PAGE.as_posix()}')

    box_dir = docs / SEARCH_BOX_DIR
    if box_dir.is_dir():
        users = [
            p
            for p in _text_files(docs)
            if box_dir not in p.parents and "components/SearchBox" in p.read_text()
        ]
        if not users:
            shutil.rmtree(box_dir)
            changes.append(f"Deleted {SEARCH_BOX_DIR.as_posix()}, which nothing uses anymore")
    return changes


def find_leftovers(docs: Path) -> list[str]:
    leftovers = []
    for path in _text_files(docs):
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if LEFTOVER.search(line):
                relative_path = path.relative_to(docs).as_posix()
                leftovers.append(f"{relative_path}:{number}: {line.strip()[:120]}")
    return leftovers


def _failure(docs: Path, ref: str, leftovers: list[str]) -> str:
    places = "\n".join(f"  {docs.name}/{leftover}" for leftover in leftovers)
    return f"""\
RunLLM is still in these docs, in places dev/remove_runllm.py doesn't handle:
{places}

build-docs stops here, before building or publishing anything.

RunLLM's chat widget was removed from MLflow's docs in
https://github.com/mlflow/mlflow/pull/28475. The docs must not load
https://widget.runllm.com, call window.runllm, or use the SearchBox component that
opened it.

To fix this:
1. On a new branch from {ref}, remove or change the lines above. The pull request
   above shows how the same lines were removed on master.
2. Check that this prints nothing:
   git grep -n -E 'widget\\.runllm\\.com|window\\.runllm|components/SearchBox' -- docs/
3. Open a pull request into {ref} and merge it.
4. Run the build-docs workflow again with the same inputs."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("docs", nargs="?", default="docs", help="The docs directory")
    parser.add_argument("--ref", default="the release branch", help="Branch the docs are from")
    args = parser.parse_args()
    docs = Path(args.docs)
    if not docs.is_dir():
        sys.exit(f"{docs.as_posix()} is not a directory")

    changes = remove_runllm(docs)
    if leftovers := find_leftovers(docs):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::error title=RunLLM is still in the docs::Found in {len(leftovers)} places")
        sys.exit(_failure(docs, args.ref, leftovers))
    if changes:
        print("Removed RunLLM from this build of the docs:")
        print("\n".join(f"- {change}" for change in changes))
    else:
        print("No RunLLM in the docs, nothing to change.")


if __name__ == "__main__":
    main()
