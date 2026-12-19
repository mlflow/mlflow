import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def cli() -> ModuleType:
    script = Path(__file__).resolve().parents[1] / "repair/scripts/cli.py"
    spec = importlib.util.spec_from_file_location("repair_cli", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
