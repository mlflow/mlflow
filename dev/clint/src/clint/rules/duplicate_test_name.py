import ast
from collections.abc import Iterator
from typing import Self

from clint.rules.base import Rule


class DuplicateTestName(Rule):
    def __init__(self, name: str, first_lineno: int) -> None:
        self.test_name = name
        self.first_lineno = first_lineno

    def _message(self) -> str:
        return (
            f"Test `{self.test_name}` is already defined on line {self.first_lineno}. "
            "Only the last definition runs, so the earlier one is silently skipped. "
            "Rename or remove one of them."
        )

    @classmethod
    def check(
        cls, node: ast.Module, path_name: str
    ) -> Iterator[tuple[ast.FunctionDef | ast.AsyncFunctionDef, Self]]:
        """
        Yields each top-level test function that reuses the name of an earlier one,
        along with the rule instance to report.
        """
        if not path_name.startswith("test_"):
            return

        first_linenos: dict[str, int] = {}
        for stmt in node.body:
            match stmt:
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                    if not name.startswith("test_"):
                        continue
                    if first_lineno := first_linenos.get(name):
                        yield stmt, cls(name, first_lineno)
                    else:
                        first_linenos[name] = stmt.lineno
