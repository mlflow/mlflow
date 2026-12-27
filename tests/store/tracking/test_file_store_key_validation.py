from pathlib import Path
from typing import Callable

import pytest

from mlflow.entities import (
    ExperimentTag,
    LoggedModelParameter,
    LoggedModelTag,
    Metric,
    Param,
    RunTag,
    TraceInfo,
    TraceLocation,
    TraceState,
)
from mlflow.entities.model_registry import ModelVersionTag, RegisteredModelTag
from mlflow.environment_variables import MLFLOW_ALLOW_FILE_STORE
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, ErrorCode
from mlflow.store.model_registry.file_store import FileStore as RegistryFileStore
from mlflow.store.tracking.file_store import FileStore

# On Windows, "foo/.. " and ". " resolve to the folder that holds the keys, and "x. " names the
# same file as "x".
_KEYS_WINDOWS_WOULD_TRIM = ["foo/.. ", ". ", "x. ", "a /b"]


@pytest.fixture
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[FileStore, RegistryFileStore]:
    monkeypatch.setenv(MLFLOW_ALLOW_FILE_STORE.name, "true")
    return FileStore(str(tmp_path / "mlruns")), RegistryFileStore(str(tmp_path / "registry"))


def _log_metric(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    run = store.create_run("0", "user", 0, [], "run")
    store.log_metric(run.info.run_id, Metric(key, 1.0, 0, 0))


def _log_param(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    run = store.create_run("0", "user", 0, [], "run")
    store.log_param(run.info.run_id, Param(key, "v"))


def _set_run_tag(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    run = store.create_run("0", "user", 0, [], "run")
    store.set_tag(run.info.run_id, RunTag(key, "v"))


def _log_batch_metric(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    run = store.create_run("0", "user", 0, [], "run")
    store.log_batch(run.info.run_id, metrics=[Metric(key, 1.0, 0, 0)], params=[], tags=[])


def _log_batch_param(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    run = store.create_run("0", "user", 0, [], "run")
    store.log_batch(run.info.run_id, metrics=[], params=[Param(key, "v")], tags=[])


def _log_batch_tag(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    run = store.create_run("0", "user", 0, [], "run")
    store.log_batch(run.info.run_id, metrics=[], params=[], tags=[RunTag(key, "v")])


def _set_experiment_tag(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    store.set_experiment_tag("0", ExperimentTag(key, "v"))


def _set_logged_model_tag(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    model = store.create_logged_model(experiment_id="0")
    store.set_logged_model_tags(model.model_id, [LoggedModelTag(key, "v")])


def _log_logged_model_param(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    model = store.create_logged_model(experiment_id="0")
    store.log_logged_model_params(model.model_id, [LoggedModelParameter(key, "v")])


def _create_logged_model_with_param(
    store: FileStore, registry: RegistryFileStore, key: str
) -> None:
    store.create_logged_model(experiment_id="0", params=[LoggedModelParameter(key, "v")])


def _start_trace(
    store: FileStore, tags: dict[str, str] | None = None, metadata: dict[str, str] | None = None
) -> str:
    trace_info = TraceInfo(
        trace_id="tr-1",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=0,
        state=TraceState.OK,
        tags=tags or {},
        trace_metadata=metadata or {},
    )
    return store.start_trace(trace_info).trace_id


def _set_trace_tag(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    store.set_trace_tag(_start_trace(store), key, "v")


def _start_trace_with_tag(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    _start_trace(store, tags={key: "v"})


def _start_trace_with_metadata(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    _start_trace(store, metadata={key: "v"})


def _set_registered_model_tag(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    registry.create_registered_model("model")
    registry.set_registered_model_tag("model", RegisteredModelTag(key, "v"))


def _set_model_version_tag(store: FileStore, registry: RegistryFileStore, key: str) -> None:
    registry.create_registered_model("model")
    version = registry.create_model_version("model", "path/to/source")
    registry.set_model_version_tag("model", version.version, ModelVersionTag(key, "v"))


_WRITES = [
    _log_metric,
    _log_param,
    _set_run_tag,
    _log_batch_metric,
    _log_batch_param,
    _log_batch_tag,
    _set_experiment_tag,
    _set_logged_model_tag,
    _log_logged_model_param,
    _create_logged_model_with_param,
    _set_trace_tag,
    _start_trace_with_tag,
    _start_trace_with_metadata,
    _set_registered_model_tag,
    _set_model_version_tag,
]


@pytest.mark.parametrize("write", _WRITES)
@pytest.mark.parametrize("key", _KEYS_WINDOWS_WOULD_TRIM)
def test_writes_reject_keys_windows_would_trim(
    stores: tuple[FileStore, RegistryFileStore],
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[[FileStore, RegistryFileStore, str], None],
    key: str,
):
    monkeypatch.setattr("mlflow.utils.validation.is_windows", lambda: True)
    with pytest.raises(MlflowException, match="ending in a space or period") as e:
        write(*stores, key)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_log_batch_writes_nothing_when_a_key_is_rejected(
    stores: tuple[FileStore, RegistryFileStore], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("mlflow.utils.validation.is_windows", lambda: True)
    store, _ = stores
    run_id = store.create_run("0", "user", 0, [], "run").info.run_id
    with pytest.raises(MlflowException, match=r"metrics\[1\]") as e:
        store.log_batch(
            run_id,
            metrics=[Metric("good", 1.0, 0, 0), Metric("x.", 1.0, 0, 0)],
            params=[Param("good", "v")],
            tags=[RunTag("good", "v")],
        )
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    data = store.get_run(run_id).data
    assert data.metrics == {}
    assert data.params == {}
    assert "good" not in data.tags


@pytest.mark.parametrize("write", _WRITES)
@pytest.mark.parametrize("is_windows", [True, False])
def test_writes_accept_nested_keys(
    stores: tuple[FileStore, RegistryFileStore],
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[[FileStore, RegistryFileStore, str], None],
    is_windows: bool,
):
    monkeypatch.setattr("mlflow.utils.validation.is_windows", lambda: is_windows)
    write(*stores, "a.b/c d/.e")


@pytest.mark.parametrize("write", _WRITES)
def test_writes_accept_trailing_period_off_windows(
    stores: tuple[FileStore, RegistryFileStore],
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[[FileStore, RegistryFileStore, str], None],
):
    monkeypatch.setattr("mlflow.utils.validation.is_windows", lambda: False)
    write(*stores, "b.")


def test_nested_trace_keys_round_trip(stores: tuple[FileStore, RegistryFileStore]):
    store, _ = stores
    trace_id = _start_trace(store, tags={"env/team": "ml"}, metadata={"service/owner": "alice"})
    store.set_trace_tag(trace_id, "env/region", "us")

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags["env/team"] == "ml"
    assert trace_info.tags["env/region"] == "us"
    assert trace_info.trace_metadata == {"service/owner": "alice"}

    store.delete_trace_tag(trace_id, "env/team")
    tags = store.get_trace_info(trace_id).tags
    assert "env/team" not in tags
    assert tags["env/region"] == "us"
