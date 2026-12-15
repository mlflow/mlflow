"""
Pre-commit hook to check that relative links in markdown files under `.claude` point to
existing paths.

Usage:
    uv run .claude/scripts/check_md.py

URLs, absolute paths, and same-file anchors are skipped, and so are links in code blocks and
code spans, which are examples.
"""

import re
import subprocess
import sys
from pathlib import Path

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
CODE_SPAN_RE = re.compile(r"(`+).+?\1")
# An inline link or image, with an optional title: `[text](target "title")`.
LINK_RE = re.compile(r"""\[[^\]]*\]\((<[^>]*>|[^)\s]+)(?:\s+(?:"[^"]*"|'[^']*'))?\)""")
# A reference-style link definition: `[label]: target`. `[^label]:` is a footnote.
REF_DEF_RE = re.compile(r"^\s{0,3}\[(?!\^)[^\]]+\]:\s*(<[^>]*>|\S+)")
# A URL scheme, an absolute path, or an anchor in the same file.
NON_RELATIVE_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*:|/|#)")


def find_broken_links(path: Path) -> list[tuple[int, str]]:
    broken: list[tuple[int, str]] = []
    fence: str | None = None
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if m := FENCE_RE.match(line):
            marker = m.group(1)
            if fence is None:
                fence = marker
            elif marker.startswith(fence):
                fence = None
            continue
        if fence is not None:
            continue
        text = CODE_SPAN_RE.sub("", line)
        targets = [m.group(1) for m in LINK_RE.finditer(text)]
        if m := REF_DEF_RE.match(text):
            targets.append(m.group(1))
        for raw in targets:
            # `<target>` is the same destination as `target`, and may contain spaces.
            target = raw[1:-1] if raw.startswith("<") and raw.endswith(">") else raw
            if NON_RELATIVE_RE.match(target):
                continue
            if not (path.parent / target.partition("#")[0]).exists():
                broken.append((lineno, target))
    return broken


def list_markdown_paths() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files", "--", ":(glob).claude/**/*.md"], text=True)
    return [Path(p) for p in out.splitlines()]


def main() -> int:
    failed = False
    for path in list_markdown_paths():
        for lineno, target in find_broken_links(path):
            sys.stderr.write(f"{path}:{lineno}: broken relative link `{target}`\n")
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
