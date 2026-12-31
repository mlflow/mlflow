"""
Warn about `mock.patch(...)` context managers added in a diff whose mock is never verified.

`.claude/skills/python-style/SKILL.md` requires every mocked function to have an assertion.
Only lines added relative to `--base-revision` are checked, so existing tests are not flagged.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
from dataclasses import dataclass

VERIFY_ATTRS = {
    "await_args",
    "await_args_list",
    "await_count",
    "call_args",
    "call_args_list",
    "call_count",
    "called",
    "method_calls",
    "mock_calls",
}
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass
class Error:
    file_path: str
    line: int
    column: int
    message: str

    def format(self, github: bool = False) -> str:
        if github:
            location = f"file={self.file_path},line={self.line},col={self.column}"
            return f"::warning {location}::{self.message}"
        return f"{self.file_path}:{self.line}:{self.column}: {self.message}"


def is_github_actions() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def _is_mock_patch(node: ast.expr) -> bool:
    if not isinstance(node, ast.Call):
        return False
    match ast.unparse(node.func).rsplit(".", 2)[-2:]:
        case [*_, "patch"]:
            max_args = 1
        case ["patch", "object"]:
            max_args = 2
        case _:
            return False
    # With `new`, patch installs the given object instead of creating a mock.
    return len(node.args) <= max_args and not any(k.arg == "new" for k in node.keywords)


def _pos(node: ast.expr) -> tuple[int, int]:
    return node.lineno, node.col_offset


def _is_verified(name: str, func: ast.AST, start: tuple[int, int]) -> bool:
    # Only uses after the binding and before the next rebinding of `name` count.
    end = min(
        (
            _pos(n)
            for n in ast.walk(func)
            if isinstance(n, ast.Name)
            and n.id == name
            and isinstance(n.ctx, ast.Store)
            and _pos(n) > start
        ),
        default=None,
    )

    def in_scope(node: ast.expr) -> bool:
        return start < _pos(node) and (end is None or _pos(node) < end)

    for node in ast.walk(func):
        for child in ast.iter_child_nodes(node):
            if not (isinstance(child, ast.Name) and child.id == name and in_scope(child)):
                continue
            if not isinstance(child.ctx, ast.Load):
                continue
            if not isinstance(node, ast.Attribute):
                # Passed to a function, compared, returned, yielded, etc.
                return True
    for node in ast.walk(func):
        attrs = []
        root = node
        while isinstance(root, ast.Attribute):
            attrs.append(root.attr)
            root = root.value
        if isinstance(root, ast.Name) and root.id == name and in_scope(root):
            if any(a.startswith("assert") or a in VERIFY_ATTRS for a in attrs):
                return True
    # Follow aliases such as `client = mock_cls.return_value`.
    for node in ast.walk(func):
        if not isinstance(node, ast.Assign):
            continue
        root = node.value
        while isinstance(root, ast.Attribute):
            root = root.value
        if not (isinstance(root, ast.Name) and root.id == name and in_scope(root)):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id != name:
                if _is_verified(target.id, func, _pos(target)):
                    return True
    return False


def check_source(source: str, path: str, added_lines: set[int]) -> list[Error]:
    errors = []
    seen = set()
    tree = ast.parse(source)
    # `ast.walk` visits outer functions first, so each `with` is checked in its outermost scope.
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(func):
            if not isinstance(node, (ast.With, ast.AsyncWith)) or node in seen:
                continue
            seen.add(node)
            for item in node.items:
                expr = item.context_expr
                if expr.lineno not in added_lines or not _is_mock_patch(expr):
                    continue
                match item.optional_vars:
                    case None:
                        message = (
                            "This mock is not bound, so the test cannot verify it was called. "
                            "Bind it with `as mock_x` and assert its calls."
                        )
                    case ast.Name(id=name) if not _is_verified(
                        name, func, _pos(item.optional_vars)
                    ):
                        message = (
                            f"`{name}` is never asserted. Verify its calls "
                            "(e.g. `assert_called_once_with`)."
                        )
                    case _:
                        continue
                errors.append(Error(path, expr.lineno, expr.col_offset + 1, message))
    return errors


def get_added_lines(base_revision: str, head_revision: str) -> dict[str, set[int]]:
    diff = subprocess.check_output(
        [
            "git",
            "diff",
            "--unified=0",
            "--diff-filter=AMR",
            "--no-color",
            base_revision,
            head_revision,
            "--",
            "tests/*.py",
        ],
        text=True,
    )
    added: dict[str, set[int]] = {}
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line.removeprefix("+++ b/")
        elif path and (m := HUNK_RE.match(line)):
            start = int(m.group(1))
            count = int(m.group(2) or 1)
            added.setdefault(path, set()).update(range(start, start + count))
    return added


def check(base_revision: str, head_revision: str) -> list[Error]:
    errors = []
    for path, lines in get_added_lines(base_revision, head_revision).items():
        source = subprocess.check_output(["git", "show", f"{head_revision}:{path}"], text=True)
        try:
            errors.extend(check_source(source, path, lines))
        except SyntaxError:
            continue
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-revision", default=os.environ.get("GITHUB_BASE_REF") or "master")
    parser.add_argument("--head-revision", default="HEAD")
    args = parser.parse_args()
    for error in check(args.base_revision, args.head_revision):
        print(error.format(github=is_github_actions()))


if __name__ == "__main__":
    main()
