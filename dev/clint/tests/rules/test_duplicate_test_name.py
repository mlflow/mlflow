from pathlib import Path

from clint.config import Config
from clint.index import SymbolIndex
from clint.linter import Position, Range, lint_file
from clint.rules.duplicate_test_name import DuplicateTestName


def test_duplicate_test_name(index: SymbolIndex) -> None:
    code = """import pytest

def test_foo():
    assert True

def test_bar():
    assert True

# Bad
def test_foo():
    assert False

# Bad
@pytest.mark.asyncio
async def test_bar():
    assert False

# Bad
def test_foo():
    assert False
"""
    config = Config(select={DuplicateTestName.name})
    violations = lint_file(Path("test_something.py"), code, config, index)
    assert len(violations) == 3
    assert all(isinstance(v.rule, DuplicateTestName) for v in violations)
    assert [v.range for v in violations] == [
        Range(Position(9, 0)),
        Range(Position(14, 0)),
        Range(Position(18, 0)),
    ]
    assert "`test_foo` is already defined on line 3" in violations[0].rule.message
    assert "`test_bar` is already defined on line 6" in violations[1].rule.message
    assert "`test_foo` is already defined on line 3" in violations[2].rule.message


def test_duplicate_test_name_ignores_non_tests_and_nested_functions(index: SymbolIndex) -> None:
    code = """import sys

def helper():
    pass

def helper():
    pass

def test_foo():
    def test_inner():
        pass

def test_inner():
    def test_foo():
        pass

if sys.platform == "win32":
    def test_platform():
        pass
else:
    def test_platform():
        pass
"""
    config = Config(select={DuplicateTestName.name})
    violations = lint_file(Path("test_something.py"), code, config, index)
    assert len(violations) == 0


def test_duplicate_test_name_non_test_file(index: SymbolIndex) -> None:
    code = """
def test_foo():
    pass

def test_foo():
    pass
"""
    config = Config(select={DuplicateTestName.name})
    violations = lint_file(Path("utils.py"), code, config, index)
    assert len(violations) == 0
