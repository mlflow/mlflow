from pathlib import Path

from clint.config import Config
from clint.index import SymbolIndex
from clint.linter import Position, Range, lint_file
from clint.rules import RedundantLazyImport


def test_redundant_lazy_import(index: SymbolIndex) -> None:
    code = """
import numpy
from mlflow.utils.time import get_current_time_millis

def f():
    # Bad - already imported at top level
    import numpy
    from mlflow.utils.time import get_current_time_millis

    # Good - different symbol or alias
    import numpy as np
    from mlflow.utils.time import conv_longdate_to_str
"""
    config = Config(select={RedundantLazyImport.name})
    results = lint_file(Path("mlflow/foo.py"), code, config, index)
    assert len(results) == 2
    assert all(isinstance(r.rule, RedundantLazyImport) for r in results)
    assert results[0].range == Range(Position(6, 4))
    assert results[1].range == Range(Position(7, 4))


def test_redundant_lazy_import_ignores_conditional_top_level(index: SymbolIndex) -> None:
    code = """
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlflow.tracking.client import MlflowClient

try:
    import optional_pkg
except ImportError:
    optional_pkg = None

def f():
    # Good - top-level imports were conditional
    from mlflow.tracking.client import MlflowClient
    import optional_pkg
"""
    config = Config(select={RedundantLazyImport.name})
    results = lint_file(Path("mlflow/foo.py"), code, config, index)
    assert results == []


def test_redundant_lazy_import_ignores_shadowed_param(index: SymbolIndex) -> None:
    code = """
import numpy as np
from mlflow.utils.time import get_current_time_millis

def f(np=None, get_current_time_millis=None):
    if np is None:
        import numpy as np
    if get_current_time_millis is None:
        from mlflow.utils.time import get_current_time_millis
    return np, get_current_time_millis
"""
    config = Config(select={RedundantLazyImport.name})
    results = lint_file(Path("mlflow/foo.py"), code, config, index)
    assert results == []


def test_redundant_lazy_import_ignores_local_binding(index: SymbolIndex) -> None:
    code = """
import numpy as np

def f(flag):
    if flag:
        import numpy as np
    else:
        np = None
    return np
"""
    config = Config(select={RedundantLazyImport.name})
    results = lint_file(Path("mlflow/foo.py"), code, config, index)
    assert results == []


def test_redundant_lazy_import_ignores_del_and_match_capture(index: SymbolIndex) -> None:
    code = """
import numpy as np

def f():
    import numpy as np
    x = np.zeros(1)
    del np
    return x

def g(v):
    import numpy as np
    match v:
        case [np]:
            return np
"""
    config = Config(select={RedundantLazyImport.name})
    results = lint_file(Path("mlflow/foo.py"), code, config, index)
    assert results == []


def test_redundant_lazy_import_ignores_nonlocal_in_nested_function(index: SymbolIndex) -> None:
    code = """
import numpy as np

def g():
    import numpy as np

    def inner():
        nonlocal np
        np = 1

    inner()
    return np
"""
    config = Config(select={RedundantLazyImport.name})
    results = lint_file(Path("mlflow/foo.py"), code, config, index)
    assert results == []


def test_redundant_lazy_import_ignores_function_defined_before_top_level_import(
    index: SymbolIndex,
) -> None:
    code = """
def early():
    from mlflow.utils.time import get_current_time_millis
    return get_current_time_millis

early()

from mlflow.utils.time import get_current_time_millis
"""
    config = Config(select={RedundantLazyImport.name})
    results = lint_file(Path("mlflow/foo.py"), code, config, index)
    assert results == []


def test_redundant_lazy_import_flags_function_defined_after_top_level_import(
    index: SymbolIndex,
) -> None:
    code = """
from mlflow.utils.time import get_current_time_millis

def late():
    from mlflow.utils.time import get_current_time_millis
    return get_current_time_millis
"""
    config = Config(select={RedundantLazyImport.name})
    results = lint_file(Path("mlflow/foo.py"), code, config, index)
    assert len(results) == 1
    assert isinstance(results[0].rule, RedundantLazyImport)
