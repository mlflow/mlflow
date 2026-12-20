import re
from pathlib import Path

from clint.config import Config
from clint.index import SymbolIndex
from clint.linter import Position, Range, lint_file
from clint.rules.forbidden_root_import import ForbiddenRootImport


def test_forbidden_root_import(index: SymbolIndex) -> None:
    code = """
import mlflow
import mlflow as mf
from mlflow import MlflowClient
from mlflow import tracking
"""
    config = Config(select={ForbiddenRootImport.name})
    violations = lint_file(Path("mlflow/utils/foo.py"), code, config, index)
    assert len(violations) == 4
    assert all(isinstance(v.rule, ForbiddenRootImport) for v in violations)
    assert [v.range for v in violations] == [
        Range(Position(1, 0)),
        Range(Position(2, 0)),
        Range(Position(3, 0)),
        Range(Position(4, 0)),
    ]


def test_forbidden_root_import_exemptions(index: SymbolIndex) -> None:
    code = """
import mlflow.tracking
from mlflow.tracking import get_tracking_uri
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mlflow
    from mlflow import MlflowClient


def f():
    import mlflow
    from mlflow import MlflowClient
"""
    config = Config(select={ForbiddenRootImport.name})
    violations = lint_file(Path("mlflow/utils/foo.py"), code, config, index)
    assert len(violations) == 0


def test_forbidden_root_import_outside_package(index: SymbolIndex) -> None:
    code = """
import mlflow
from mlflow import MlflowClient
"""
    config = Config(select={ForbiddenRootImport.name})
    violations = lint_file(Path("tests/test_foo.py"), code, config, index)
    assert len(violations) == 0


def test_forbidden_root_import_allows_facade_re_exports(index: SymbolIndex) -> None:
    code = """
from mlflow import artifacts, client, config, data
"""
    config = Config(select={ForbiddenRootImport.name})
    violations = lint_file(Path("mlflow/__init__.py"), code, config, index)
    assert len(violations) == 0


def test_forbidden_root_import_per_file_ignores(index: SymbolIndex) -> None:
    code = "import mlflow\n"
    config = Config(
        select={ForbiddenRootImport.name},
        per_file_ignores={re.compile(r"mlflow/utils/foo\.py"): {ForbiddenRootImport.name}},
    )
    violations = lint_file(Path("mlflow/utils/foo.py"), code, config, index)
    assert len(violations) == 0
