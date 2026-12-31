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
from collections.abc import Iterator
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


FUNCTION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _walk_scope(func: ast.AST, name: str | None = None) -> Iterator[ast.AST]:
    # Skips nested functions that bind `name`, or all nested functions if `name` is None.
    todo = list(ast.iter_child_nodes(func))
    while todo:
        node = todo.pop()
        if isinstance(node, FUNCTION_TYPES) and (name is None or _binds(node, name)):
            continue
        yield node
        todo.extend(ast.iter_child_nodes(node))


def _binds(func: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, name: str) -> bool:
    args = func.args
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    return any(p is not None and p.arg == name for p in params) or any(
        isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
        for n in _walk_scope(func)
    )


def _is_verified(name: str, func: ast.AST, start: tuple[int, int]) -> bool:
    nodes = list(_walk_scope(func, name))
    # Only uses after the binding and before the next rebinding of `name` count.
    end = min(
        (
            _pos(n)
            for n in nodes
            if isinstance(n, ast.Name)
            and n.id == name
            and isinstance(n.ctx, ast.Store)
            and _pos(n) > start
        ),
        default=None,
    )

    def is_mock(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Name)
            and node.id == name
            and start < _pos(node)
            and (end is None or _pos(node) < end)
        )

    for node in nodes:
        if isinstance(node, ast.Attribute):
            continue
        for child in ast.iter_child_nodes(node):
            root = child
            while isinstance(root, ast.Attribute):
                root = root.value
            if (
                not isinstance(child, (ast.Name, ast.Attribute))
                or not is_mock(root)
                or not isinstance(child.ctx, ast.Load)
            ):
                continue
            if isinstance(node, ast.Call) and child is node.func:
                # Calling `m()` or `m.x()` is not verification.
                continue
            if isinstance(child, ast.Attribute) and isinstance(node, (ast.Assign, ast.Subscript)):
                # `m.x[0]` is not verification. Aliases such as `c = m.x` are followed below.
                continue
            # `m` or `m.return_value` is passed to a function, compared, returned, yielded, etc.
            return True
    for node in nodes:
        attrs = []
        root = node
        while isinstance(root, (ast.Attribute, ast.Call)):
            if isinstance(root, ast.Attribute):
                attrs.append(root.attr)
                root = root.value
            else:
                root = root.func
        if is_mock(root) and any(a.startswith("assert") or a in VERIFY_ATTRS for a in attrs):
            return True
    # Follow aliases such as `client = mock_cls.return_value`.
    for node in nodes:
        if not isinstance(node, ast.Assign):
            continue
        root = node.value
        while isinstance(root, ast.Attribute):
            root = root.value
        if not is_mock(root):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id != name:
                if _is_verified(target.id, func, _pos(target)):
                    return True
    return False


def check_source(source: str, path: str, added_lines: set[int]) -> list[Error]:
    errors = []
    tree = ast.parse(source)
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # A `with ... as m` binds `m` in its innermost enclosing function.
        for node in _walk_scope(func):
            if not isinstance(node, (ast.With, ast.AsyncWith)):
                continue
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
    errors.sort(key=lambda e: (e.line, e.column))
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
