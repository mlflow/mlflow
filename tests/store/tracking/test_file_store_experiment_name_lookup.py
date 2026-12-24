from pathlib import Path

import pytest

from mlflow.environment_variables import MLFLOW_ALLOW_FILE_STORE
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS, ErrorCode
from mlflow.store.tracking.file_store import FileStore


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FileStore:
    monkeypatch.setenv(MLFLOW_ALLOW_FILE_STORE.name, "true")
    return FileStore(str(tmp_path / "mlruns"))


@pytest.mark.parametrize(
    "name",
    [
        "Bob's experiment",
        'experiment "quoted"',
        "foo' AND name != 'zzz",
    ],
)
def test_get_experiment_by_name_with_quotes_and_filter_syntax(store: FileStore, name: str):
    store.create_experiment("foo")
    assert store.get_experiment_by_name(name) is None

    exp_id = store.create_experiment(name)
    exp = store.get_experiment_by_name(name)
    assert exp is not None
    assert exp.experiment_id == exp_id
    assert exp.name == name

    with pytest.raises(MlflowException, match="already exists") as exc_info:
        store.create_experiment(name)
    assert exc_info.value.error_code == ErrorCode.Name(RESOURCE_ALREADY_EXISTS)

    store.delete_experiment(exp_id)
    deleted = store.get_experiment_by_name(name)
    assert deleted is not None
    assert deleted.experiment_id == exp_id


def test_rename_experiment_to_name_with_apostrophe(store: FileStore):
    exp_id = store.create_experiment("plain")
    store.rename_experiment(exp_id, "Alice's experiment")

    assert store.get_experiment_by_name("plain") is None
    renamed = store.get_experiment_by_name("Alice's experiment")
    assert renamed is not None
    assert renamed.experiment_id == exp_id
