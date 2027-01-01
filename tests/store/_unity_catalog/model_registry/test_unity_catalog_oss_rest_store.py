import json
import os
from pathlib import Path
from unittest import mock

import pytest

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.protos.unity_catalog_messages_pb2 import (
    AwsCredentials,
    CreateRegisteredModel,
    DeleteModelVersion,
    DeleteRegisteredModel,
    FinalizeModelVersion,
    GetModelVersion,
    GetRegisteredModel,
    ListModelVersions,
    ListRegisteredModels,
    ModelVersionInfo,
    TemporaryCredentials,
    UpdateModelVersion,
    UpdateRegisteredModel,
)
from mlflow.store._unity_catalog.registry.uc_oss_rest_store import UnityCatalogOssStore
from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository
from mlflow.store.artifact.optimized_s3_artifact_repo import OptimizedS3ArtifactRepository
from mlflow.utils.file_utils import local_file_uri_to_path
from mlflow.utils.proto_json_utils import message_to_json
from mlflow.utils.rest_utils import _UNPROCESSED_REQUEST_RESPONSE_CODES

from tests.helper_functions import mock_http_200
from tests.store._unity_catalog.conftest import _REGISTRY_HOST_CREDS


@pytest.fixture
def store(mock_databricks_uc_oss_host_creds):
    with mock.patch("mlflow.utils.oss_registry_utils.get_oss_host_creds"):
        yield UnityCatalogOssStore(store_uri="uc")


@pytest.fixture
def creds():
    with mock.patch(
        "mlflow.store._unity_catalog.registry.uc_oss_rest_store.get_oss_host_creds",
        return_value=_REGISTRY_HOST_CREDS,
    ):
        yield


def _args(endpoint, method, json_body, host_creds, extra_headers, retries_unprocessed_only=False):
    res = {
        "host_creds": host_creds,
        "endpoint": f"/api/2.1/unity-catalog/{endpoint}",
        "method": method,
        "raise_on_status": False,
        "extra_headers": extra_headers,
    }
    if extra_headers is None:
        del res["extra_headers"]
    if retries_unprocessed_only:
        res |= {
            "retry_codes": _UNPROCESSED_REQUEST_RESPONSE_CODES,
            "retry_read_errors": False,
            "retry_on_retry_after": False,
        }
    if method == "GET":
        res["params"] = json.loads(json_body)
    else:
        res["json"] = json.loads(json_body)
    return res


def _verify_requests(
    http_request,
    endpoint,
    method,
    proto_message,
    host_creds=_REGISTRY_HOST_CREDS,
    extra_headers=None,
    retries_unprocessed_only=False,
):
    json_body = message_to_json(proto_message)
    call_args = _args(
        endpoint, method, json_body, host_creds, extra_headers, retries_unprocessed_only
    )
    http_request.assert_any_call(**call_args)


@mock_http_200
def test_create_registered_model(mock_http, store):
    description = "best model ever"
    store.create_registered_model(name="catalog_1.schema_1.model_1", description=description)
    _verify_requests(
        mock_http,
        "models",
        "POST",
        CreateRegisteredModel(
            name="model_1",
            catalog_name="catalog_1",
            schema_name="schema_1",
            comment=description,
        ),
        retries_unprocessed_only=True,
    )


@mock_http_200
def test_update_registered_model(mock_http, store, creds):
    description = "best model ever"
    store.update_registered_model(name="catalog_1.schema_1.model_1", description=description)
    _verify_requests(
        mock_http,
        "models/catalog_1.schema_1.model_1",
        "PATCH",
        UpdateRegisteredModel(
            full_name="catalog_1.schema_1.model_1",
            comment=description,
        ),
    )


@mock_http_200
def test_get_registered_model(mock_http, store, creds):
    model_name = "catalog_1.schema_1.model_1"
    store.get_registered_model(name=model_name)
    _verify_requests(
        mock_http,
        "models/catalog_1.schema_1.model_1",
        "GET",
        GetRegisteredModel(full_name="catalog_1.schema_1.model_1"),
    )


@mock_http_200
def test_delete_registered_model(mock_http, store, creds):
    model_name = "catalog_1.schema_1.model_1"
    store.delete_registered_model(name=model_name)
    _verify_requests(
        mock_http,
        "models/catalog_1.schema_1.model_1",
        "DELETE",
        DeleteRegisteredModel(
            full_name="catalog_1.schema_1.model_1",
        ),
    )


@mock_http_200
def test_create_model_version(mock_http, store, creds):
    # Mock the context manager for _local_model_dir
    mock_local_model_dir = mock.Mock()
    mock_local_model_dir.__enter__ = mock.Mock(return_value="/mock/local/model/dir")
    mock_local_model_dir.__exit__ = mock.Mock(return_value=None)

    with (
        mock.patch.object(store, "_local_model_dir", return_value=mock_local_model_dir),
        mock.patch.object(store, "_get_artifact_repo") as mock_artifact_repo,
    ):
        mock_artifact_repo.log_artifacts.return_value = None

        model_name = "catalog_1.schema_1.model_1"
        store.create_model_version(
            name=model_name, source="source", run_id="run_id", description="description"
        )
        _verify_requests(
            mock_http,
            "models/catalog_1.schema_1.model_1/versions/0/finalize",
            "PATCH",
            FinalizeModelVersion(full_name=model_name, version=0),
        )


@pytest.mark.parametrize("version", [0, "0"])
@mock_http_200
def test_get_model_version(mock_http, store, creds, version):
    model_name = "catalog_1.schema_1.model_1"
    store.get_model_version(name=model_name, version=version)
    _verify_requests(
        mock_http,
        "models/catalog_1.schema_1.model_1/versions/0",
        "GET",
        GetModelVersion(full_name=model_name, version=int(version)),
    )


@pytest.mark.parametrize("version", [0, "0"])
@mock_http_200
def test_update_model_version(mock_http, store, creds, version):
    model_name = "catalog_1.schema_1.model_1"
    store.update_model_version(name=model_name, version=version, description="new description")
    _verify_requests(
        mock_http,
        "models/catalog_1.schema_1.model_1/versions/0",
        "PATCH",
        UpdateModelVersion(
            full_name=model_name,
            version=int(version),
            comment="new description",
        ),
    )


@pytest.mark.parametrize("version", [0, "0"])
@mock_http_200
def test_delete_model_version(mock_http, store, creds, version):
    model_name = "catalog_1.schema_1.model_1"
    store.delete_model_version(name=model_name, version=version)
    _verify_requests(
        mock_http,
        "models/catalog_1.schema_1.model_1/versions/0",
        "DELETE",
        DeleteModelVersion(full_name=model_name, version=int(version)),
    )


@mock_http_200
def test_search_registered_models(mock_http, store, creds):
    max_results = 10
    page_token = "page_token"
    store.search_registered_models(
        max_results=max_results,
        page_token=page_token,
    )
    _verify_requests(
        mock_http,
        "models",
        "GET",
        ListRegisteredModels(
            max_results=max_results,
            page_token=page_token,
        ),
    )


@mock_http_200
def test_search_model_versions(mock_http, store, creds):
    filter_string = "name = 'catalog_1.schema_1.model_1'"
    max_results = 10
    page_token = "page_token"

    store.search_model_versions(
        filter_string=filter_string,
        max_results=max_results,
        page_token=page_token,
    )

    _verify_requests(
        mock_http,
        "models/catalog_1.schema_1.model_1/versions",
        "GET",
        ListModelVersions(
            full_name="catalog_1.schema_1.model_1", page_token=page_token, max_results=max_results
        ),
    )


def test_get_artifact_repo_file_uri(store, creds):
    model_version_response = ModelVersionInfo(
        model_name="model_1",
        catalog_name="catalog_1",
        schema_name="schema_1",
        version=0,
        source="models:/catalog_1.schema_1.model_1/0",
        storage_location="file:/mock/local/model/dir",
    )
    result = store._get_artifact_repo(model_version_response)
    assert isinstance(result, LocalArtifactRepository)


def test_get_artifact_repo_s3(store, creds):
    model_version_response = ModelVersionInfo(
        model_name="model_1",
        catalog_name="catalog_1",
        schema_name="schema_1",
        version=0,
        source="models:/catalog_1.schema_1.model_1/0",
        storage_location="s3://my_bucket/my/file.txt",
    )
    temporary_creds = TemporaryCredentials(
        aws_temp_credentials=AwsCredentials(
            access_key_id="fake_key_id",
            secret_access_key="fake_secret_access_key",
            session_token="fake_session_token",
        )
    )
    with mock.patch.object(
        store, "_get_temporary_model_version_write_credentials_oss", return_value=temporary_creds
    ):
        result = store._get_artifact_repo(model_version_response)
        assert isinstance(result, OptimizedS3ArtifactRepository)


def test_local_model_dir_preserves_file_uri_source(tmp_path, store):
    model_dir = tmp_path / "my model"
    model_dir.mkdir()
    model_dir.joinpath("MLmodel").touch()
    with store._local_model_dir(source=model_dir.as_uri(), local_model_path=None) as local_dir:
        assert os.path.samefile(local_dir, model_dir)
    assert model_dir.joinpath("MLmodel").exists()


def test_local_model_dir_preserves_logged_model_artifacts(tmp_path, store):
    tmp_path.joinpath("MLmodel").touch()
    client = MlflowClient()
    model = client.create_logged_model(experiment_id="0")
    client.log_model_artifacts(model.model_id, str(tmp_path))
    artifact_dir = Path(local_file_uri_to_path(model.artifact_location))
    with store._local_model_dir(source=model.model_uri, local_model_path=None) as local_dir:
        assert Path(local_dir, "MLmodel").exists()
        assert not os.path.samefile(local_dir, artifact_dir)
    assert not os.path.exists(local_dir)
    assert artifact_dir.joinpath("MLmodel").exists()


def test_local_model_dir_removes_entire_copy_of_nested_source(tmp_path, store):
    model_dir = tmp_path / "source" / "inner" / "model"
    model_dir.mkdir(parents=True)
    model_dir.joinpath("MLmodel").touch()
    copy_dir = tmp_path / "copy"
    copy_dir.mkdir()
    client = MlflowClient()
    client.create_registered_model("m")
    client.create_model_version("m", source=str(tmp_path / "source"))
    with mock.patch(
        "mlflow.store._unity_catalog.registry.uc_oss_rest_store.create_tmp_dir",
        return_value=str(copy_dir),
    ) as mock_create_tmp_dir:
        with store._local_model_dir(
            source="models:/m/1/inner/model", local_model_path=None
        ) as local_dir:
            assert Path(local_dir) == copy_dir / "inner" / "model"
            assert Path(local_dir, "MLmodel").exists()
    mock_create_tmp_dir.assert_called_once_with()
    assert not copy_dir.exists()
    assert model_dir.joinpath("MLmodel").exists()


def test_local_model_dir_removes_partial_copy_when_download_fails(store):
    dst_paths = []

    def fail_partway(artifact_uri, dst_path, tracking_uri):
        dst_paths.append(Path(dst_path))
        Path(dst_path, "MLmodel").touch()
        raise OSError("disk error")

    with mock.patch("mlflow.artifacts.download_artifacts", side_effect=fail_partway):
        with pytest.raises(MlflowException, match="disk error"):
            with store._local_model_dir(source="models:/m-123", local_model_path=None):
                pass
    assert len(dst_paths) == 1
    assert not dst_paths[0].exists()


def test_create_model_version_fails_when_logged_model_has_no_artifacts(tmp_path, store):
    model = MlflowClient().create_logged_model(experiment_id="0")
    copy_dir = tmp_path / "copy"
    copy_dir.mkdir()
    with (
        mock.patch(
            "mlflow.store._unity_catalog.registry.uc_oss_rest_store.create_tmp_dir",
            return_value=str(copy_dir),
        ) as mock_create_tmp_dir,
        mock.patch.object(store, "_call_endpoint") as mock_call_endpoint,
        pytest.raises(MlflowException, match="No artifacts found"),
    ):
        store.create_model_version(name="catalog_1.schema_1.model_1", source=model.model_uri)
    mock_create_tmp_dir.assert_called_once_with()
    mock_call_endpoint.assert_not_called()
    assert not copy_dir.exists()


def test_local_model_dir_removes_remote_download_without_decoding_source(tmp_path, store):
    download_dir = tmp_path / "download"
    download_dir.mkdir()
    with (
        mock.patch(
            "mlflow.artifacts.download_artifacts", return_value=str(download_dir)
        ) as mock_download_artifacts,
        # On Windows, `url2pathname` raises for URIs such as `s3://...`
        mock.patch(
            "urllib.request.url2pathname", side_effect=OSError("Bad URL")
        ) as mock_url2pathname,
    ):
        with store._local_model_dir(source="s3://bucket/model", local_model_path=None):
            assert download_dir.exists()
    mock_download_artifacts.assert_called_once_with(
        artifact_uri="s3://bucket/model", dst_path=None, tracking_uri=store.tracking_uri
    )
    mock_url2pathname.assert_not_called()
    assert not download_dir.exists()
