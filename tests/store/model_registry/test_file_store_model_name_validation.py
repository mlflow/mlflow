from pathlib import Path
from typing import Callable

import pytest

from mlflow.entities.model_registry import ModelVersionTag, RegisteredModelTag
from mlflow.environment_variables import MLFLOW_ALLOW_FILE_STORE
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, ErrorCode
from mlflow.store.model_registry.file_store import FileStore
from mlflow.utils.os import is_windows

# On Windows, "m." and "m. " name the folder of the existing model "m", and ". " and " ." name
# the `models/` folder itself.
_NAMES_WINDOWS_WOULD_TRIM = [". ", " .", "m.", "m. ", "m ", "m .", "m.."]


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FileStore:
    monkeypatch.setenv(MLFLOW_ALLOW_FILE_STORE.name, "true")
    store = FileStore(str(tmp_path / "registry"))
    store.create_registered_model("m")
    store.create_model_version("m", "path/to/source")
    store.set_registered_model_alias("m", "champion", "1")
    return store


_OPERATIONS = [
    pytest.param(lambda store, name: store.create_registered_model(name), id="create"),
    pytest.param(lambda store, name: store.get_registered_model(name), id="get"),
    pytest.param(
        lambda store, name: store.update_registered_model(name, "description"), id="update"
    ),
    pytest.param(lambda store, name: store.delete_registered_model(name), id="delete"),
    pytest.param(
        lambda store, name: store.rename_registered_model(name, "renamed"), id="rename_from"
    ),
    pytest.param(lambda store, name: store.rename_registered_model("m", name), id="rename_to"),
    pytest.param(
        lambda store, name: store.set_registered_model_tag(name, RegisteredModelTag("k", "v")),
        id="set_tag",
    ),
    pytest.param(lambda store, name: store.get_latest_versions(name), id="get_latest_versions"),
    pytest.param(
        lambda store, name: store.create_model_version(name, "path/to/other"), id="create_version"
    ),
    pytest.param(lambda store, name: store.get_model_version(name, "1"), id="get_version"),
    pytest.param(lambda store, name: store.delete_model_version(name, "1"), id="delete_version"),
    pytest.param(
        lambda store, name: store.set_model_version_tag(name, "1", ModelVersionTag("k", "v")),
        id="set_version_tag",
    ),
    pytest.param(
        lambda store, name: store.set_registered_model_alias(name, "alias", "1"), id="set_alias"
    ),
    pytest.param(
        lambda store, name: store.get_model_version_by_alias(name, "champion"), id="get_by_alias"
    ),
    pytest.param(
        lambda store, name: store.delete_registered_model_alias(name, "champion"), id="delete_alias"
    ),
]


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("name", _NAMES_WINDOWS_WOULD_TRIM)
def test_operations_reject_names_windows_would_trim(
    store: FileStore,
    monkeypatch: pytest.MonkeyPatch,
    operation: Callable[[FileStore, str], object],
    name: str,
):
    monkeypatch.setattr("mlflow.store.model_registry.file_store.is_windows", lambda: True)
    models_dir = Path(store.models_directory)
    files_before = sorted(models_dir.rglob("*"))

    with pytest.raises(MlflowException, match="cannot end in a space or period") as e:
        operation(store, name)

    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert sorted(models_dir.rglob("*")) == files_before


@pytest.mark.parametrize("name", ["my.model", "my model", "v1.0 final", ".hidden", " leading"])
def test_windows_accepts_names_without_trailing_space_or_period(
    store: FileStore, monkeypatch: pytest.MonkeyPatch, name: str
):
    monkeypatch.setattr("mlflow.store.model_registry.file_store.is_windows", lambda: True)
    store.create_registered_model(name)
    assert store.get_registered_model(name).name == name
    store.delete_registered_model(name)


# A real Windows filesystem would map these names to the folder of "m", whatever `is_windows`
# returns.
@pytest.mark.skipif(is_windows(), reason="Not a distinct directory name on Windows")
@pytest.mark.parametrize("name", ["m.", "m. ", "m.."])
def test_names_with_trailing_space_or_period_are_accepted_off_windows(
    store: FileStore, monkeypatch: pytest.MonkeyPatch, name: str
):
    monkeypatch.setattr("mlflow.store.model_registry.file_store.is_windows", lambda: False)
    store.create_registered_model(name)
    assert store.get_registered_model(name).name == name
    store.delete_registered_model(name)
    assert store.get_registered_model("m").name == "m"
