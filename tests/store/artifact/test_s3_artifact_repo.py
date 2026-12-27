import base64
import gzip
import hashlib
import json
import os
import posixpath
import tarfile
import threading
import urllib.parse
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock
from unittest.mock import ANY

import botocore.exceptions
import pytest
import requests
from opentelemetry import context as otel_context
from opentelemetry.sdk.trace import ReadableSpan as OTelReadableSpan

from mlflow.entities import TraceData
from mlflow.entities.multipart_upload import MultipartUploadPart
from mlflow.entities.span import Span, SpanAttributeKey
from mlflow.exceptions import MlflowException, MlflowTraceDataCorrupted
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
from mlflow.store.artifact.optimized_s3_artifact_repo import (
    OptimizedS3ArtifactRepository,
)
from mlflow.store.artifact.s3_artifact_repo import (
    _MAX_CACHE_SECONDS,
    S3ArtifactRepository,
    _attachment_content_disposition,
    _cached_get_s3_client,
)
from mlflow.tracing.export.async_export_queue import Task
from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME
from mlflow.tracing.utils import build_otel_context

from tests.helper_functions import set_boto_credentials  # noqa: F401


@pytest.fixture
def s3_artifact_root(mock_s3_bucket):
    return f"s3://{mock_s3_bucket}"


@pytest.fixture(params=[True, False])
def s3_artifact_repo(s3_artifact_root, request):
    if request.param:
        return OptimizedS3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))
    return S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))


@pytest.fixture(autouse=True)
def reset_cached_get_s3_client():
    _cached_get_s3_client.cache_clear()


def teardown_function():
    if "MLFLOW_S3_UPLOAD_EXTRA_ARGS" in os.environ:
        del os.environ["MLFLOW_S3_UPLOAD_EXTRA_ARGS"]


def test_file_artifact_is_logged_and_downloaded_successfully(s3_artifact_repo, tmp_path):
    file_name = "test.txt"
    file_path = tmp_path / file_name
    file_text = "Hello world!"
    file_path.write_text(file_text)

    s3_artifact_repo.log_artifact(file_path)
    with open(s3_artifact_repo.download_artifacts(file_name)) as f:
        assert f.read() == file_text


def test_file_artifact_is_logged_with_content_metadata(
    s3_artifact_repo, s3_artifact_root, tmp_path
):
    file_name = "test.txt"
    file_path = tmp_path / file_name
    file_text = "Hello world!"
    file_path.write_text(file_text)

    s3_artifact_repo.log_artifact(file_path)

    bucket, _ = s3_artifact_repo.parse_s3_compliant_uri(s3_artifact_root)
    s3_client = s3_artifact_repo._get_s3_client()
    response = s3_client.head_object(Bucket=bucket, Key="some/path/test.txt")
    assert response.get("ContentType") == "text/plain"
    assert response.get("ContentEncoding") == "aws-chunked"


def test_get_s3_client_hits_cache(s3_artifact_root, monkeypatch):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))
    repo._get_s3_client()
    cache_info = _cached_get_s3_client.cache_info()
    assert cache_info.hits == 0
    assert cache_info.misses == 1
    assert cache_info.currsize == 1

    repo._get_s3_client()
    cache_info = _cached_get_s3_client.cache_info()
    assert cache_info.hits == 1
    assert cache_info.misses == 1
    assert cache_info.currsize == 1

    monkeypatch.setenv("MLFLOW_EXPERIMENTAL_S3_SIGNATURE_VERSION", "s3v2")
    repo._get_s3_client()
    cache_info = _cached_get_s3_client.cache_info()
    assert cache_info.hits == 1
    assert cache_info.misses == 2
    assert cache_info.currsize == 2

    with mock.patch(
        "mlflow.store.artifact.s3_artifact_repo._get_utcnow_timestamp",
        return_value=datetime.now(timezone.utc).timestamp() + _MAX_CACHE_SECONDS,
    ):
        repo._get_s3_client()
    cache_info = _cached_get_s3_client.cache_info()
    assert cache_info.hits == 1
    assert cache_info.misses == 3
    assert cache_info.currsize == 3


@pytest.mark.parametrize(
    ("ignore_tls_env", "verify"),
    [("0", None), ("1", False), ("true", False), ("false", None)],
)
def test_get_s3_client_verify_param_set_correctly(
    s3_artifact_root, ignore_tls_env, verify, monkeypatch
):
    monkeypatch.setenv("MLFLOW_S3_IGNORE_TLS", ignore_tls_env)
    with mock.patch("boto3.client") as mock_get_s3_client:
        repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))
        repo._get_s3_client()
        mock_get_s3_client.assert_called_with(
            "s3",
            config=ANY,
            endpoint_url=ANY,
            verify=verify,
            aws_access_key_id=None,
            aws_secret_access_key=None,
            aws_session_token=None,
            region_name=ANY,
        )


def test_s3_client_config_set_correctly(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))
    s3_client = repo._get_s3_client()
    assert s3_client.meta.config.s3.get("addressing_style") == "auto"


def test_s3_creds_passed_to_client(s3_artifact_root):
    with mock.patch("boto3.client") as mock_get_s3_client:
        repo = S3ArtifactRepository(
            s3_artifact_root,
            access_key_id="my-id",
            secret_access_key="my-key",
            session_token="my-session-token",
        )
        repo._get_s3_client()
        mock_get_s3_client.assert_called_with(
            "s3",
            config=ANY,
            endpoint_url=ANY,
            verify=None,
            aws_access_key_id="my-id",
            aws_secret_access_key="my-key",
            aws_session_token="my-session-token",
            region_name=ANY,
        )


def test_file_artifacts_are_logged_with_content_metadata_in_batch(
    s3_artifact_repo, s3_artifact_root, tmp_path
):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (subdir / "nested").mkdir(parents=True)
    subdir_path = str(subdir)
    path_a = subdir / "a.txt"
    path_b = subdir / "b.tar.gz"
    path_c = subdir / "nested" / "c.csv"

    path_a.write_text("A")
    with tarfile.open(path_b, "w:gz") as f:
        f.add(path_a)
    path_c.write_text("col1,col2\n1,3\n2,4\n")

    s3_artifact_repo.log_artifacts(subdir_path)

    bucket, _ = s3_artifact_repo.parse_s3_compliant_uri(s3_artifact_root)
    s3_client = s3_artifact_repo._get_s3_client()

    response_a = s3_client.head_object(Bucket=bucket, Key="some/path/a.txt")
    assert response_a.get("ContentType") == "text/plain"
    assert response_a.get("ContentEncoding") == "aws-chunked"

    response_b = s3_client.head_object(Bucket=bucket, Key="some/path/b.tar.gz")
    assert response_b.get("ContentType") == "application/x-tar"
    assert response_b.get("ContentEncoding") == "gzip,aws-chunked"

    response_c = s3_client.head_object(Bucket=bucket, Key="some/path/nested/c.csv")
    assert response_c.get("ContentType") == "text/csv"
    assert response_c.get("ContentEncoding") == "aws-chunked"


def test_file_and_directories_artifacts_are_logged_and_downloaded_successfully_in_batch(
    s3_artifact_repo, tmp_path
):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (subdir / "nested").mkdir(parents=True)
    (subdir / "a.txt").write_text("A")
    (subdir / "b.txt").write_text("B")
    (subdir / "nested" / "c.txt").write_text("C")

    s3_artifact_repo.log_artifacts(str(subdir))

    # Download individual files and verify correctness of their contents
    with open(s3_artifact_repo.download_artifacts("a.txt")) as f:
        assert f.read() == "A"
    with open(s3_artifact_repo.download_artifacts("b.txt")) as f:
        assert f.read() == "B"
    with open(s3_artifact_repo.download_artifacts("nested/c.txt")) as f:
        assert f.read() == "C"

    # Download the nested directory and verify correctness of its contents
    downloaded_dir = s3_artifact_repo.download_artifacts("nested")
    assert os.path.basename(downloaded_dir) == "nested"
    with open(os.path.join(downloaded_dir, "c.txt")) as f:
        assert f.read() == "C"

    # Download the root directory and verify correctness of its contents
    downloaded_dir = s3_artifact_repo.download_artifacts("")
    dir_contents = os.listdir(downloaded_dir)
    assert "nested" in dir_contents
    assert os.path.isdir(os.path.join(downloaded_dir, "nested"))
    assert "a.txt" in dir_contents
    assert "b.txt" in dir_contents


def test_file_and_directories_artifacts_are_logged_and_listed_successfully_in_batch(
    s3_artifact_repo, tmp_path
):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (subdir / "nested").mkdir(parents=True)
    (subdir / "a.txt").write_text("A")
    (subdir / "b.txt").write_text("B")
    (subdir / "nested" / "c.txt").write_text("C")

    s3_artifact_repo.log_artifacts(str(subdir))

    root_artifacts_listing = sorted([
        (f.path, f.is_dir, f.file_size) for f in s3_artifact_repo.list_artifacts()
    ])
    assert root_artifacts_listing == [
        ("a.txt", False, 1),
        ("b.txt", False, 1),
        ("nested", True, None),
    ]

    nested_artifacts_listing = sorted([
        (f.path, f.is_dir, f.file_size) for f in s3_artifact_repo.list_artifacts("nested")
    ])
    assert nested_artifacts_listing == [("nested/c.txt", False, 1)]


def test_download_directory_artifact_succeeds_when_artifact_root_is_s3_bucket_root(
    s3_artifact_root, tmp_path
):
    file_a_name = "a.txt"
    file_a_text = "A"
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (subdir / "nested").mkdir(parents=True)
    (subdir / "nested" / file_a_name).write_text(file_a_text)

    repo = get_artifact_repository(s3_artifact_root)
    repo.log_artifacts(str(subdir))

    downloaded_dir_path = repo.download_artifacts("nested")
    assert file_a_name in os.listdir(downloaded_dir_path)
    with open(os.path.join(downloaded_dir_path, file_a_name)) as f:
        assert f.read() == file_a_text


def test_download_file_artifact_succeeds_when_artifact_root_is_s3_bucket_root(
    s3_artifact_root, tmp_path
):
    file_a_name = "a.txt"
    file_a_text = "A"
    file_a_path = tmp_path / file_a_name
    file_a_path.write_text(file_a_text)

    repo = get_artifact_repository(s3_artifact_root)
    repo.log_artifact(file_a_path)

    downloaded_file_path = repo.download_artifacts(file_a_name)
    with open(downloaded_file_path) as f:
        assert f.read() == file_a_text


def test_download_missing_file_artifact_raises_resource_does_not_exist(s3_artifact_root):
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))

    with pytest.raises(MlflowException, match="Not Found") as exc_info:
        repo.download_artifacts("missing/model")

    assert exc_info.value.error_code == "RESOURCE_DOES_NOT_EXIST"
    assert exc_info.value.get_http_status_code() == 404


@pytest.mark.parametrize(
    ("boto_error_code", "expected_error_code"),
    [
        ("NoSuchKey", "RESOURCE_DOES_NOT_EXIST"),
        ("404", "RESOURCE_DOES_NOT_EXIST"),
        ("AccessDenied", "PERMISSION_DENIED"),
        ("403", "PERMISSION_DENIED"),
        ("InvalidAccessKeyId", "UNAUTHENTICATED"),
        ("SlowDown", "INTERNAL_ERROR"),
    ],
)
def test_download_file_maps_client_error_to_mlflow_error_code(
    s3_artifact_root, tmp_path, boto_error_code, expected_error_code
):
    repo = S3ArtifactRepository(s3_artifact_root)
    mock_s3 = mock.Mock()
    mock_s3.download_file.side_effect = botocore.exceptions.ClientError(
        {"Error": {"Code": boto_error_code, "Message": "Some error"}}, "HeadObject"
    )

    with mock.patch.object(repo, "_get_s3_client", return_value=mock_s3):
        with pytest.raises(MlflowException, match="Some error") as exc_info:
            repo._download_file("a.txt", str(tmp_path / "a.txt"))

    mock_s3.download_file.assert_called_once()
    assert exc_info.value.error_code == expected_error_code


def test_get_s3_file_upload_extra_args():
    os.environ.setdefault(
        "MLFLOW_S3_UPLOAD_EXTRA_ARGS",
        '{"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": "123456"}',
    )

    parsed_args = S3ArtifactRepository.get_s3_file_upload_extra_args()

    assert parsed_args == {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": "123456"}


def test_get_s3_file_upload_extra_args_env_var_not_present():
    parsed_args = S3ArtifactRepository.get_s3_file_upload_extra_args()

    assert parsed_args is None


def test_get_s3_file_upload_extra_args_invalid_json():
    os.environ.setdefault(
        "MLFLOW_S3_UPLOAD_EXTRA_ARGS",
        '"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": "123456"}',
    )

    with pytest.raises(json.decoder.JSONDecodeError, match=r".+"):
        S3ArtifactRepository.get_s3_file_upload_extra_args()


def test_delete_artifacts(s3_artifact_repo, tmp_path):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    nested_path = subdir / "nested"
    nested_path.mkdir()
    path_a = subdir / "a.txt"

    path_a.write_text("A")
    with tarfile.open(str(subdir / "b.tar.gz"), "w:gz") as f:
        f.add(str(path_a))
    (nested_path / "c.csv").write_text("col1,col2\n1,3\n2,4\n")

    s3_artifact_repo.log_artifacts(str(subdir))

    # confirm that artifacts are present
    artifact_file_names = [obj.path for obj in s3_artifact_repo.list_artifacts()]
    assert "a.txt" in artifact_file_names
    assert "b.tar.gz" in artifact_file_names
    assert "nested" in artifact_file_names

    s3_artifact_repo.delete_artifacts()
    assert s3_artifact_repo.list_artifacts() == []


def test_delete_artifacts_single_object(s3_artifact_repo, tmp_path):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    path_a = subdir / "a.txt"
    path_a.write_text("A")

    s3_artifact_repo.log_artifacts(str(subdir))

    # confirm that artifact is present
    artifact_file_names = [obj.path for obj in s3_artifact_repo.list_artifacts()]
    assert "a.txt" in artifact_file_names

    s3_artifact_repo.delete_artifacts(artifact_path="a.txt")
    assert s3_artifact_repo.list_artifacts() == []


def test_delete_artifacts_preserves_prefix_siblings(s3_artifact_repo, tmp_path):
    target = tmp_path / "target.txt"
    sibling_dir_file = tmp_path / "keep.txt"
    sibling_file = tmp_path / "foo_baz.txt"
    target.write_text("target")
    sibling_dir_file.write_text("sibling directory file")
    sibling_file.write_text("sibling file")

    s3_artifact_repo.log_artifact(target, artifact_path="foo")
    s3_artifact_repo.log_artifact(sibling_dir_file, artifact_path="foobar")
    s3_artifact_repo.log_artifact(sibling_file)

    s3_artifact_repo.delete_artifacts("foo")

    assert s3_artifact_repo.list_artifacts("foo") == []
    assert [artifact.path for artifact in s3_artifact_repo.list_artifacts("foobar")] == [
        "foobar/keep.txt"
    ]
    assert "foo_baz.txt" in [artifact.path for artifact in s3_artifact_repo.list_artifacts()]


@pytest.mark.parametrize("artifact_path", ["subdir", "subdir/"])
def test_list_and_delete_artifacts_path(s3_artifact_repo, tmp_path, artifact_path):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    path_a = subdir / "a.txt"
    path_a.write_text("A")

    s3_artifact_repo.log_artifacts(str(subdir), artifact_path.rstrip("/"))

    # confirm that artifact is present
    artifact_file_names = [obj.path for obj in s3_artifact_repo.list_artifacts(artifact_path)]
    assert "subdir/a.txt" in artifact_file_names

    s3_artifact_repo.delete_artifacts(artifact_path=artifact_path)
    assert s3_artifact_repo.list_artifacts(artifact_path) == []
    assert s3_artifact_repo.list_artifacts() == []


def test_list_artifacts_directory_marker_filtering(s3_artifact_repo):
    mock_s3 = mock.Mock()
    mock_paginator = mock.Mock()
    mock_s3.get_paginator.return_value = mock_paginator
    mock_paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "some/path/b/", "Size": 0},
                {"Key": "some/path/b/b", "Size": 0},
                {"Key": "some/path/b/c.txt", "Size": 42},
            ],
            "CommonPrefixes": [{"Prefix": "some/path/b/d/"}],
        }
    ]

    with mock.patch.object(s3_artifact_repo, "_get_s3_client", return_value=mock_s3):
        artifacts = s3_artifact_repo.list_artifacts("b")

    actual = [(f.path, f.is_dir, f.file_size) for f in artifacts]
    expected = [
        ("b/b", False, 0),
        ("b/c.txt", False, 42),
        ("b/d", True, None),
    ]
    assert actual == expected


@pytest.mark.parametrize(
    ("boto_error_code", "expected_mlflow_error"),
    [
        ("AccessDenied", "PERMISSION_DENIED"),
        ("NoSuchBucket", "RESOURCE_DOES_NOT_EXIST"),
        ("NoSuchKey", "RESOURCE_DOES_NOT_EXIST"),
        ("InvalidAccessKeyId", "UNAUTHENTICATED"),
        ("SignatureDoesNotMatch", "UNAUTHENTICATED"),
    ],
)
def test_list_artifacts_error_handling(s3_artifact_root, boto_error_code, expected_mlflow_error):
    artifact_path = "some/path/"
    s3_repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, artifact_path))

    with mock.patch.object(s3_repo, "_get_s3_client") as mock_client:
        mock_paginator = mock.Mock()
        boto_error_message = "Error message from the client"
        mock_paginator.paginate.side_effect = botocore.exceptions.ClientError(
            {"Error": {"Code": boto_error_code, "Message": boto_error_message}},
            "ListObjectsV2",
        )
        mock_client.return_value.get_paginator.return_value = mock_paginator

        with pytest.raises(
            MlflowException,
            match=f"Failed to list artifacts in {s3_repo.artifact_uri}:",
        ) as exc_info:
            s3_repo.list_artifacts(artifact_path)
        assert exc_info.value.error_code == expected_mlflow_error
        assert boto_error_message in exc_info.value.message


def test_delete_artifacts_pagination(s3_artifact_repo, tmp_path):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    # The maximum number of objects that can be listed in a single call is 1000
    # https://docs.aws.amazon.com/AmazonS3/latest/API/API_ListObjectsV2.html
    for i in range(1100):
        (subdir / f"{i}.txt").write_text("A")

    s3_artifact_repo.log_artifacts(str(subdir))

    # confirm that artifacts are present
    artifact_file_names = [obj.path for obj in s3_artifact_repo.list_artifacts()]
    for i in range(1100):
        assert f"{i}.txt" in artifact_file_names

    s3_artifact_repo.delete_artifacts()
    assert s3_artifact_repo.list_artifacts() == []


def test_create_multipart_upload(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))
    create = repo.create_multipart_upload("local_file")

    # confirm that a mpu is created with the correct upload_id
    bucket, _ = repo.parse_s3_compliant_uri(s3_artifact_root)
    s3_client = repo._get_s3_client()
    response = s3_client.list_multipart_uploads(Bucket=bucket)
    uploads = response.get("Uploads")
    assert len(uploads) == 1
    assert uploads[0]["UploadId"] == create.upload_id


@pytest.mark.parametrize("algorithm", ["SHA256", "CRC32", "CRC32C"])
def test_create_multipart_upload_rejects_unsupported_checksums_before_creating_upload(
    tmp_path, monkeypatch, algorithm
):
    monkeypatch.setenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", json.dumps({"ChecksumAlgorithm": algorithm}))
    local_file = tmp_path / "artifact.bin"
    local_file.write_bytes(b"data")
    repo = S3ArtifactRepository("s3://bucket/root")
    with (
        mock.patch.object(repo, "_get_s3_client") as get_client,
        pytest.raises(MlflowException, match="Presigned artifact transfers are unavailable") as exc,
    ):
        repo.create_multipart_upload(str(local_file))
    assert exc.value.error_code == "NOT_IMPLEMENTED"
    get_client.assert_not_called()


@pytest.mark.parametrize("num_parts", [0, 10_001])
def test_create_multipart_upload_rejects_out_of_range_num_parts(num_parts):
    repo = S3ArtifactRepository("s3://bucket/root")
    with (
        mock.patch.object(repo, "_get_s3_client") as get_client,
        pytest.raises(MlflowException, match="num_parts must be between 1 and 10000") as exc,
    ):
        repo.create_multipart_upload("local_file", num_parts=num_parts)
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"
    get_client.assert_not_called()


def test_create_multipart_upload_reports_unsupported_config_before_num_parts(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", json.dumps({"ChecksumAlgorithm": "SHA256"}))
    local_file = tmp_path / "artifact.bin"
    local_file.write_bytes(b"data")
    repo = S3ArtifactRepository("s3://bucket/root")
    with (
        mock.patch.object(repo, "_get_s3_client") as get_client,
        pytest.raises(MlflowException, match="Presigned artifact transfers are unavailable") as exc,
    ):
        repo.create_multipart_upload(str(local_file), num_parts=10_001)
    assert exc.value.error_code == "NOT_IMPLEMENTED"
    get_client.assert_not_called()


def test_create_multipart_upload_preserves_content_metadata_and_encryption_headers(
    tmp_path, monkeypatch
):
    local_file = tmp_path / "model.json.gz"
    local_file.write_bytes(b"content")
    monkeypatch.setenv(
        "MLFLOW_S3_UPLOAD_EXTRA_ARGS",
        json.dumps({
            "ServerSideEncryption": "aws:kms",
            "SSEKMSKeyId": "kms-key",
        }),
    )
    repo = S3ArtifactRepository("s3://bucket/root")
    s3_client = mock.Mock()
    s3_client.meta.service_model.operation_model.return_value.input_shape.members = {
        "ContentType",
        "ContentEncoding",
        "ServerSideEncryption",
        "SSEKMSKeyId",
    }
    s3_client.create_multipart_upload.return_value = {"UploadId": "upload-id"}
    s3_client.generate_presigned_url.return_value = "https://example.com/upload"

    with mock.patch.object(repo, "_get_s3_client", return_value=s3_client):
        response = repo.create_multipart_upload(str(local_file))

    s3_client.create_multipart_upload.assert_called_once_with(
        Bucket="bucket",
        Key="root/model.json.gz",
        ContentType="application/json",
        ContentEncoding="gzip",
        ServerSideEncryption="aws:kms",
        SSEKMSKeyId="kms-key",
    )
    s3_client.generate_presigned_url.assert_called_once_with(
        "upload_part",
        Params={
            "Bucket": "bucket",
            "Key": "root/model.json.gz",
            "PartNumber": 1,
            "UploadId": "upload-id",
        },
    )
    assert response.credentials[0].headers == {}


@pytest.mark.parametrize(
    "presigned_method",
    ["create_multipart_upload", "create_presigned_upload_url", "get_download_presigned_url"],
)
def test_presigned_transfers_reject_sse_customer_key_before_s3_calls(
    tmp_path, monkeypatch, presigned_method
):
    monkeypatch.setenv(
        "MLFLOW_S3_UPLOAD_EXTRA_ARGS",
        json.dumps({"SSECustomerAlgorithm": "AES256", "SSECustomerKey": "customer-key"}),
    )
    local_file = tmp_path / "artifact.bin"
    local_file.write_bytes(b"content")
    repo = S3ArtifactRepository("s3://bucket/root")
    argument = str(local_file) if presigned_method == "create_multipart_upload" else local_file.name
    with (
        mock.patch.object(repo, "_get_s3_client") as get_client,
        pytest.raises(MlflowException, match="Presigned artifact transfers are unavailable") as exc,
    ):
        getattr(repo, presigned_method)(argument)
    assert exc.value.error_code == "NOT_IMPLEMENTED"
    get_client.assert_not_called()


@pytest.mark.parametrize(
    ("extra_args", "expected_args"),
    [
        (
            {"SSECustomerAlgorithm": "AES256", "SSECustomerKey": "customer-key"},
            {
                "SSECustomerAlgorithm": "AES256",
                "SSECustomerKey": "Y3VzdG9tZXIta2V5",
                "SSECustomerKeyMD5": "xUvIiqGwjknkCReLkVcZIw==",
            },
        ),
        ({"RequestPayer": "requester"}, {"RequestPayer": "requester"}),
    ],
)
def test_complete_multipart_upload_preserves_required_headers(
    monkeypatch, extra_args, expected_args
):
    monkeypatch.setenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", json.dumps(extra_args))
    repo = S3ArtifactRepository("s3://bucket/root")
    parts = [MultipartUploadPart(part_number=1, etag="part-etag")]
    with mock.patch.object(repo, "_get_s3_client") as get_client:
        repo.complete_multipart_upload("artifact.bin", "upload-id", parts)

    get_client.assert_called_once()
    get_client.return_value.complete_multipart_upload.assert_called_once_with(
        Bucket="bucket",
        Key="root/artifact.bin",
        UploadId="upload-id",
        MultipartUpload={"Parts": [{"PartNumber": 1, "ETag": "part-etag"}]},
        **expected_args,
    )


def test_complete_multipart_upload(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))
    local_file = "local_file"
    create = repo.create_multipart_upload(local_file, 2)

    # cannot complete invalid upload
    fake_parts = [
        MultipartUploadPart(part_number=1, etag="fake_etag1"),
        MultipartUploadPart(part_number=2, etag="fake_etag2"),
    ]
    with pytest.raises(botocore.exceptions.ClientError, match=r"InvalidPart"):
        repo.complete_multipart_upload(local_file, create.upload_id, fake_parts)

    # can complete valid upload
    parts = []
    data = b"0" * 5 * 1024 * 1024
    for credential in create.credentials:
        url = credential.url
        response = requests.put(url, data=data)
        parts.append(
            MultipartUploadPart(part_number=credential.part_number, etag=response.headers["ETag"])
        )

    repo.complete_multipart_upload(local_file, create.upload_id, parts)

    # verify upload is completed
    bucket, _ = repo.parse_s3_compliant_uri(s3_artifact_root)
    s3_client = repo._get_s3_client()
    response = s3_client.list_multipart_uploads(Bucket=bucket)
    assert response.get("Uploads") is None


def test_abort_multipart_upload_preserves_request_payer(monkeypatch):
    monkeypatch.setenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", json.dumps({"RequestPayer": "requester"}))
    repo = S3ArtifactRepository("s3://bucket/root")
    with mock.patch.object(repo, "_get_s3_client") as get_client:
        repo.abort_multipart_upload("artifact.bin", "upload-id")

    get_client.assert_called_once()
    get_client.return_value.abort_multipart_upload.assert_called_once_with(
        Bucket="bucket", Key="root/artifact.bin", UploadId="upload-id", RequestPayer="requester"
    )


def test_abort_multipart_upload(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))
    local_file = "local_file"
    create = repo.create_multipart_upload(local_file, 2)

    # cannot abort a non-existing upload
    with pytest.raises(botocore.exceptions.ClientError, match=r"NoSuchUpload"):
        repo.abort_multipart_upload(local_file, "fake_upload_id")

    # can abort the created upload
    repo.abort_multipart_upload(local_file, create.upload_id)

    # verify upload is aborted
    bucket, _ = repo.parse_s3_compliant_uri(s3_artifact_root)
    s3_client = repo._get_s3_client()
    response = s3_client.list_multipart_uploads(Bucket=bucket)
    assert response.get("Uploads") is None


def test_trace_data(s3_artifact_root):
    repo = get_artifact_repository(s3_artifact_root)
    # s3 download_file raises exception directly if the file doesn't exist
    with pytest.raises(Exception, match=r"Trace data not found"):
        repo.download_trace_data()
    repo.upload_trace_data("invalid data")
    with pytest.raises(MlflowTraceDataCorrupted, match=r"Trace data is corrupted for path="):
        repo.download_trace_data()

    mock_trace_data = {"spans": [], "request": {"test": 1}, "response": {"test": 2}}
    repo.upload_trace_data(json.dumps(mock_trace_data))
    assert repo.download_trace_data() == mock_trace_data


def _put_object_calls_in_export_task(repo, upload, *args):
    # Trace export runs uploads in a Task that suppresses instrumentation through a contextvar.
    # Record whether each PutObject still sees it, and the bucket owner it sends.
    s3_client = repo._get_s3_client()
    calls = []
    s3_client.meta.events.register(
        "before-call.s3.PutObject",
        lambda params, **kwargs: calls.append((
            otel_context.get_value(otel_context._SUPPRESS_INSTRUMENTATION_KEY),
            params["headers"].get("x-amz-expected-bucket-owner"),
        )),
    )
    with mock.patch.object(repo, "_get_s3_client", return_value=s3_client) as mock_get_s3_client:
        Task(handler=upload, args=args).handle()

    mock_get_s3_client.assert_called()
    return calls


def test_upload_trace_data_puts_object_with_instrumentation_suppressed(
    s3_artifact_root, mock_s3_bucket, monkeypatch
):
    monkeypatch.setenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", '{"Metadata": {"origin": "mlflow"}}')
    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))

    calls = _put_object_calls_in_export_task(repo, repo.upload_trace_data, '{"spans": []}')

    assert calls == [(True, "123456789012")]
    obj = repo._get_s3_client().get_object(Bucket=mock_s3_bucket, Key="some/path/traces.json")
    assert obj["Body"].read() == b'{"spans": []}'
    assert obj["ContentType"] == "application/json"
    assert obj["Metadata"] == {"origin": "mlflow"}
    assert repo.download_trace_data() == {"spans": []}


def test_upload_attachment_puts_object_with_instrumentation_suppressed(
    s3_artifact_root, mock_s3_bucket, monkeypatch
):
    monkeypatch.setenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", '{"Metadata": {"origin": "mlflow"}}')
    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))
    attachment_id = str(uuid.uuid4())

    calls = _put_object_calls_in_export_task(
        repo, repo.upload_attachment, attachment_id, b"\x89PNG data"
    )

    assert calls == [(True, "123456789012")]
    obj = repo._get_s3_client().get_object(
        Bucket=mock_s3_bucket, Key=f"some/path/attachments/{attachment_id}"
    )
    assert obj["Body"].read() == b"\x89PNG data"
    # Attachment IDs have no extension, so no type is guessed and S3 applies its default.
    assert obj["ContentType"] == "binary/octet-stream"
    assert obj["Metadata"] == {"origin": "mlflow"}
    assert repo.download_trace_attachment(attachment_id) == b"\x89PNG data"


def _record_multipart_calls(s3_client):
    calls = {}
    for op in ("CreateMultipartUpload", "UploadPart", "CompleteMultipartUpload"):
        s3_client.meta.events.register(
            f"before-call.s3.{op}",
            lambda params, op=op, **kwargs: calls.setdefault(op, []).append((
                threading.current_thread() is threading.main_thread(),
                otel_context.get_value(otel_context._SUPPRESS_INSTRUMENTATION_KEY),
            )),
        )
    return calls


def test_upload_attachment_uses_multipart_on_calling_thread(
    s3_artifact_root, mock_s3_bucket, monkeypatch
):
    # moto stores multipart bodies with aws-chunked checksum framing unless this is set.
    monkeypatch.setenv("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required")
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))
    s3_client = repo._get_s3_client()
    calls = _record_multipart_calls(s3_client)
    attachment_id = str(uuid.uuid4())
    body = os.urandom(8 * 1024 * 1024 + 1024)

    with mock.patch.object(repo, "_get_s3_client", return_value=s3_client):
        Task(handler=repo.upload_attachment, args=(attachment_id, body)).handle()

    assert calls == {
        "CreateMultipartUpload": [(True, True)],
        "UploadPart": [(True, True)] * 2,
        "CompleteMultipartUpload": [(True, True)],
    }
    assert repo.download_trace_attachment(attachment_id) == body


def test_trace_uploads_go_through_log_artifact(s3_artifact_root):
    # Plugins on the `s3` scheme, such as presigned-upload repositories, override `log_artifact`
    # and expect trace data and attachments to go through it.
    class PluginRepo(S3ArtifactRepository):
        def log_artifact(self, local_file, artifact_path=None):
            logged.append((os.path.basename(local_file), artifact_path))

    logged = []
    repo = PluginRepo(s3_artifact_root)
    attachment_id = str(uuid.uuid4())

    repo.upload_trace_data("{}")
    repo.upload_attachment(attachment_id, b"x")

    assert logged == [("traces.json", None), (attachment_id, "attachments")]


def test_upload_file_disables_transfer_threads_only_during_trace_export(s3_artifact_root, tmp_path):
    repo = S3ArtifactRepository(s3_artifact_root)
    local_file = tmp_path / "model.pkl"
    local_file.write_bytes(b"x")

    with mock.patch.object(repo, "_get_s3_client") as mock_get_s3_client:
        repo.log_artifact(local_file)
        Task(handler=repo.log_artifact, args=(local_file,)).handle()

    ordinary, trace_export = mock_get_s3_client.return_value.upload_file.call_args_list
    assert "Config" not in ordinary.kwargs
    assert trace_export.kwargs["Config"].use_threads is False


def test_upload_attachment_rejects_invalid_id(s3_artifact_root, mock_s3_bucket):
    repo = S3ArtifactRepository(s3_artifact_root)

    with pytest.raises(MlflowException, match=r"Attachment path must be a valid UUID"):
        repo.upload_attachment("../traces.json", b"x")

    assert "Contents" not in repo._get_s3_client().list_objects_v2(Bucket=mock_s3_bucket)


def _make_span() -> Span:
    otel_span = OTelReadableSpan(
        name="test-span",
        context=build_otel_context(1, 10),
        start_time=1_000_000,
        end_time=2_000_000,
        attributes={
            SpanAttributeKey.REQUEST_ID: json.dumps("tr-abc123"),
            SpanAttributeKey.INPUTS: json.dumps({"q": "hello"}),
            SpanAttributeKey.OUTPUTS: json.dumps({"a": "world"}),
            SpanAttributeKey.SPAN_TYPE: json.dumps("UNKNOWN"),
        },
    )
    return Span(otel_span)


def test_upload_archived_trace_data_bytes_uses_in_memory_s3_upload():
    repo = S3ArtifactRepository("s3://test-bucket/some/path")
    mock_s3 = mock.Mock()

    with mock.patch.object(repo, "_get_s3_client", return_value=mock_s3):
        repo.upload_archived_trace_data_bytes(b"protobuf-bytes")

    mock_s3.upload_fileobj.assert_called_once()
    call_kwargs = mock_s3.upload_fileobj.call_args.kwargs
    assert call_kwargs["Bucket"] == "test-bucket"
    assert call_kwargs["Key"] == f"some/path/{TRACE_ARCHIVAL_FILENAME}"
    assert call_kwargs["ExtraArgs"]["ContentType"] == "application/octet-stream"
    assert call_kwargs["Fileobj"].read() == b"protobuf-bytes"


def test_upload_archived_trace_data_file_streams_from_disk(tmp_path):
    repo = S3ArtifactRepository("s3://test-bucket/some/path")
    archive_file = tmp_path / TRACE_ARCHIVAL_FILENAME
    archive_file.write_bytes(b"protobuf-bytes")
    uploads = []

    def upload_fileobj(*, Fileobj, Bucket, Key, ExtraArgs):
        uploads.append((Fileobj.name, Fileobj.read(), Bucket, Key, ExtraArgs["ContentType"]))

    mock_s3 = mock.Mock(upload_fileobj=upload_fileobj)
    with mock.patch.object(repo, "_get_s3_client", return_value=mock_s3) as mock_get_client:
        repo._upload_archived_trace_data_file(archive_file)

    mock_get_client.assert_called_once()
    assert uploads == [
        (
            str(archive_file),
            b"protobuf-bytes",
            "test-bucket",
            f"some/path/{TRACE_ARCHIVAL_FILENAME}",
            "application/octet-stream",
        )
    ]


def test_upload_archived_trace_data_file_honors_subclass_bytes_override(tmp_path):
    class PrefixingRepository(S3ArtifactRepository):
        def upload_archived_trace_data_bytes(self, data):
            super().upload_archived_trace_data_bytes(b"ENC" + data)

    repo = PrefixingRepository("s3://test-bucket/some/path")
    archive_file = tmp_path / TRACE_ARCHIVAL_FILENAME
    archive_file.write_bytes(b"protobuf-bytes")
    mock_s3 = mock.Mock()

    with mock.patch.object(repo, "_get_s3_client", return_value=mock_s3) as mock_get_client:
        repo._upload_archived_trace_data_file(archive_file)

    mock_get_client.assert_called_once()
    mock_s3.upload_fileobj.assert_called_once()
    assert mock_s3.upload_fileobj.call_args.kwargs["Fileobj"].read() == b"ENCprotobuf-bytes"


def test_archived_trace_data_round_trip():
    repo = S3ArtifactRepository("s3://test-bucket/some/path")
    trace_data = TraceData(spans=[_make_span()])
    stored = {}

    mock_s3 = mock.Mock()

    def upload_fileobj(*, Fileobj, Bucket, Key, ExtraArgs):
        stored["bucket"] = Bucket
        stored["key"] = Key
        stored["extra_args"] = ExtraArgs
        stored["data"] = Fileobj.read()

    def download_file(bucket, key, local_path, **_kwargs):
        assert bucket == stored["bucket"]
        assert key == stored["key"]
        with open(local_path, "wb") as f:
            f.write(stored["data"])

    mock_s3.upload_fileobj.side_effect = upload_fileobj
    mock_s3.download_file.side_effect = download_file

    with mock.patch.object(repo, "_get_s3_client", return_value=mock_s3):
        repo.upload_archived_trace_data(trace_data)
        restored = repo.download_archived_trace_data()

    assert restored.to_dict() == trace_data.to_dict()


def test_bucket_ownership_verification_with_env_var(s3_artifact_repo, tmp_path, monkeypatch):
    file_name = "test.txt"
    file_path = tmp_path / file_name
    file_path.touch()

    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo_with_owner = S3ArtifactRepository(s3_artifact_repo.artifact_uri)
    assert repo_with_owner._bucket_owner_params == {"ExpectedBucketOwner": "123456789012"}

    mock_s3 = mock.Mock()

    with mock.patch.object(repo_with_owner, "_get_s3_client", return_value=mock_s3):
        repo_with_owner.log_artifact(file_path)

    mock_s3.upload_file.assert_called_once()
    call_kwargs = mock_s3.upload_file.call_args[1]
    assert "ExtraArgs" in call_kwargs
    assert call_kwargs["ExtraArgs"]["ExpectedBucketOwner"] == "123456789012"


def test_bucket_ownership_verification_without_env_var(s3_artifact_root, tmp_path, monkeypatch):
    file_name = "test.txt"
    file_path = tmp_path / file_name
    file_path.touch()

    monkeypatch.delenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", raising=False)
    s3_artifact_repo = S3ArtifactRepository(s3_artifact_root)
    assert s3_artifact_repo._bucket_owner_params == {}

    mock_s3 = mock.Mock()

    with mock.patch.object(s3_artifact_repo, "_get_s3_client", return_value=mock_s3):
        s3_artifact_repo.log_artifact(file_path)

    mock_s3.upload_file.assert_called_once()
    call_kwargs = mock_s3.upload_file.call_args[1]
    assert "ExpectedBucketOwner" not in call_kwargs.get("ExtraArgs", {})


def test_bucket_takeover_scenario(s3_artifact_root, tmp_path, monkeypatch):
    """
    Test the bucket takeover scenario where:
    1. A user creates and uses a bucket (e.g., `my-mlflow-artifacts`)
    2. The bucket is deleted
    3. An attacker creates a new bucket with the same name
    4. MLflow continues to use the same bucket URI, unknowingly sending
       artifacts to the attacker's bucket

    This test verifies that when MLFLOW_S3_EXPECTED_BUCKET_OWNER is set, operations
    will fail if the bucket owner doesn't match, preventing the takeover attack.
    """
    file_name = "sensitive_data.txt"
    file_path = tmp_path / file_name
    file_text = "Sensitive information"
    file_path.write_text(file_text)

    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo_with_owner = S3ArtifactRepository(s3_artifact_root)

    mock_s3 = mock.Mock()
    mock_s3.upload_file.side_effect = botocore.exceptions.ClientError(
        {
            "Error": {
                "Code": "AccessDenied",
                "Message": "The bucket owner does not match the expected bucket owner",
            }
        },
        "PutObject",
    )

    with mock.patch.object(repo_with_owner, "_get_s3_client", return_value=mock_s3):
        with pytest.raises(
            botocore.exceptions.ClientError,
            match=r"The bucket owner does not match the expected bucket owner",
        ):
            repo_with_owner.log_artifact(file_path)


def test_list_artifacts_with_bucket_owner(s3_artifact_root, tmp_path, monkeypatch):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    path_a = subdir / "a.txt"
    path_a.touch()

    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo_with_owner = S3ArtifactRepository(s3_artifact_root)
    repo_with_owner.log_artifacts(str(subdir))

    mock_s3 = mock.Mock()
    mock_paginator = mock.Mock()
    mock_s3.get_paginator.return_value = mock_paginator
    mock_paginator.paginate.return_value = [{"Contents": [], "CommonPrefixes": []}]

    with mock.patch.object(repo_with_owner, "_get_s3_client", return_value=mock_s3):
        repo_with_owner.list_artifacts()

    mock_paginator.paginate.assert_called_once()
    call_kwargs = mock_paginator.paginate.call_args[1]
    assert "ExpectedBucketOwner" in call_kwargs
    assert call_kwargs["ExpectedBucketOwner"] == "123456789012"


def test_multipart_upload_with_bucket_owner(monkeypatch):
    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo_with_owner = S3ArtifactRepository("s3://bucket/root")

    mock_s3 = mock.Mock()
    mock_s3.meta.service_model.operation_model.return_value.input_shape.members = {
        "ExpectedBucketOwner"
    }
    mock_s3.create_multipart_upload.return_value = {"UploadId": "test-upload-id"}
    mock_s3.generate_presigned_url.return_value = "https://example.com/presigned"

    with mock.patch.object(repo_with_owner, "_get_s3_client", return_value=mock_s3):
        response = repo_with_owner.create_multipart_upload("local_file", num_parts=2)

    mock_s3.create_multipart_upload.assert_called_once()
    call_kwargs = mock_s3.create_multipart_upload.call_args[1]
    assert "ExpectedBucketOwner" in call_kwargs
    assert call_kwargs["ExpectedBucketOwner"] == "123456789012"
    presigned_calls = mock_s3.generate_presigned_url.call_args_list
    for call in presigned_calls:
        params = call[1]["Params"]
        assert "ExpectedBucketOwner" in params
        assert params["ExpectedBucketOwner"] == "123456789012"
    assert all(
        credential.headers == {"x-amz-expected-bucket-owner": "123456789012"}
        for credential in response.credentials
    )


def test_delete_artifacts_with_bucket_owner(s3_artifact_root, tmp_path, monkeypatch):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    path_a = subdir / "a.txt"
    path_a.touch()

    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo_with_owner = S3ArtifactRepository(s3_artifact_root)
    repo_with_owner.log_artifacts(str(subdir))

    mock_s3 = mock.Mock()
    mock_paginator = mock.Mock()
    mock_s3.get_paginator.return_value = mock_paginator
    mock_paginator.paginate.return_value = [
        {"Contents": [{"Key": "some/path/a.txt"}], "CommonPrefixes": []}
    ]

    with mock.patch.object(repo_with_owner, "_get_s3_client", return_value=mock_s3):
        repo_with_owner.delete_artifacts()

    mock_paginator.paginate.assert_called_once()
    paginate_call_kwargs = mock_paginator.paginate.call_args[1]
    assert "ExpectedBucketOwner" in paginate_call_kwargs
    assert paginate_call_kwargs["ExpectedBucketOwner"] == "123456789012"
    mock_s3.delete_objects.assert_called_once()
    delete_call_kwargs = mock_s3.delete_objects.call_args[1]
    assert "ExpectedBucketOwner" in delete_call_kwargs
    assert delete_call_kwargs["ExpectedBucketOwner"] == "123456789012"


def test_create_presigned_upload_url(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    # Generate a presigned upload URL
    presigned_response = repo.create_presigned_upload_url("model.pkl")

    # Verify response structure
    assert presigned_response.presigned_url is not None
    assert isinstance(presigned_response.presigned_url, str)
    assert "X-Amz-Algorithm" in presigned_response.presigned_url
    assert "X-Amz-Credential" in presigned_response.presigned_url
    assert "X-Amz-Signature" in presigned_response.presigned_url
    # Verify the key contains the artifact path
    assert "model.pkl" in presigned_response.presigned_url

    # Verify headers include Content-Type
    assert "Content-Type" in presigned_response.headers
    # .pkl has no standard MIME type, so it should fallback to application/octet-stream
    assert presigned_response.headers["Content-Type"] == "application/octet-stream"


def test_create_presigned_upload_url_with_known_content_type(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    presigned_response = repo.create_presigned_upload_url("data.json")

    assert presigned_response.presigned_url is not None
    assert presigned_response.headers["Content-Type"] == "application/json"


def test_create_presigned_upload_url_nested_path(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    presigned_response = repo.create_presigned_upload_url("models/subdir/model.pkl")

    assert presigned_response.presigned_url is not None
    # Verify the presigned URL references the full nested path
    assert "models" in presigned_response.presigned_url


def test_create_presigned_upload_url_custom_expiration(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    presigned_response = repo.create_presigned_upload_url("model.pkl", expiration=60)

    assert presigned_response.presigned_url is not None
    assert "X-Amz-Expires=60" in presigned_response.presigned_url


def test_create_presigned_upload_url_default_expiration(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    presigned_response = repo.create_presigned_upload_url("model.pkl")

    assert presigned_response.presigned_url is not None
    assert "X-Amz-Expires=900" in presigned_response.presigned_url


def test_create_presigned_upload_url_upload_works(s3_artifact_root, tmp_path):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    # Create a test file
    file_name = "test_upload.txt"
    file_content = "Hello, presigned upload!"
    file_path = tmp_path / file_name
    file_path.write_text(file_content)

    # Get presigned upload URL
    presigned_response = repo.create_presigned_upload_url(file_name)

    # Upload using the presigned URL
    with open(file_path, "rb") as f:
        resp = requests.put(
            presigned_response.presigned_url,
            data=f,
            headers=presigned_response.headers,
        )
    assert resp.status_code == 200

    # Verify the file was uploaded correctly by downloading it
    with open(repo.download_artifacts(file_name)) as f:
        assert f.read() == file_content


def test_create_presigned_upload_url_with_extra_args(s3_artifact_root, monkeypatch):
    monkeypatch.setenv(
        "MLFLOW_S3_UPLOAD_EXTRA_ARGS",
        '{"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": "my-key-id"}',
    )
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))

    presigned_response = repo.create_presigned_upload_url("model.pkl")

    assert presigned_response.presigned_url is not None
    # Verify headers include the extra args mapped to HTTP headers
    assert presigned_response.headers.get("x-amz-server-side-encryption") == "aws:kms"
    assert (
        presigned_response.headers.get("x-amz-server-side-encryption-aws-kms-key-id") == "my-key-id"
    )
    # Content-Type should still be present
    assert "Content-Type" in presigned_response.headers


def test_create_presigned_upload_url_without_extra_args(s3_artifact_root, monkeypatch):
    monkeypatch.delenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", raising=False)
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))

    presigned_response = repo.create_presigned_upload_url("model.pkl")

    # Only Content-Type should be in headers
    assert presigned_response.headers == {"Content-Type": "application/octet-stream"}


def test_create_presigned_upload_url_with_bucket_owner(s3_artifact_root, monkeypatch):
    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))

    mock_s3 = mock.Mock()
    mock_s3.generate_presigned_url.return_value = "https://example.com/presigned"

    with mock.patch.object(repo, "_get_s3_client", return_value=mock_s3):
        repo.create_presigned_upload_url("model.pkl")

    mock_s3.generate_presigned_url.assert_called_once()
    call_kwargs = mock_s3.generate_presigned_url.call_args
    params = call_kwargs[1]["Params"]
    assert "ExpectedBucketOwner" in params
    assert params["ExpectedBucketOwner"] == "123456789012"


def test_create_presigned_upload_url_to_dict(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    presigned_response = repo.create_presigned_upload_url("model.pkl")
    response_dict = presigned_response.to_dict()

    assert "presigned_url" in response_dict
    assert "headers" in response_dict
    assert response_dict["presigned_url"] == presigned_response.presigned_url
    assert response_dict["headers"] == presigned_response.headers


def test_create_presigned_upload_url_to_proto(s3_artifact_root):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    presigned_response = repo.create_presigned_upload_url("model.pkl")
    proto = presigned_response.to_proto()

    assert proto.presigned_url == presigned_response.presigned_url
    assert dict(proto.headers) == presigned_response.headers


def test_create_presigned_upload_url_from_dict():
    from mlflow.entities.presigned_upload import CreatePresignedUploadResponse

    d = {
        "presigned_url": "https://example.com/presigned",
        "headers": {"Content-Type": "application/octet-stream"},
    }
    response = CreatePresignedUploadResponse.from_dict(d)
    assert response.presigned_url == "https://example.com/presigned"
    assert response.headers == {"Content-Type": "application/octet-stream"}


def test_create_presigned_upload_url_from_dict_no_headers():
    from mlflow.entities.presigned_upload import CreatePresignedUploadResponse

    d = {"presigned_url": "https://example.com/presigned"}
    response = CreatePresignedUploadResponse.from_dict(d)
    assert response.presigned_url == "https://example.com/presigned"
    assert response.headers == {}


def test_create_presigned_upload_url_from_proto():
    from mlflow.entities.presigned_upload import CreatePresignedUploadResponse
    from mlflow.protos.service_pb2 import CreatePresignedUploadUrl

    proto = CreatePresignedUploadUrl.Response()
    proto.presigned_url = "https://example.com/presigned"
    proto.headers["Content-Type"] = "application/octet-stream"

    response = CreatePresignedUploadResponse.from_proto(proto)
    assert response.presigned_url == "https://example.com/presigned"
    assert response.headers == {"Content-Type": "application/octet-stream"}


def test_get_download_presigned_url(s3_artifact_root, tmp_path):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    # Create and log a test file
    file_name = "test_download.txt"
    file_path = tmp_path / file_name
    file_text = "Hello, presigned download!"
    file_path.write_text(file_text)
    repo.log_artifact(file_path)

    # Get presigned URL
    presigned_response = repo.get_download_presigned_url(file_name)

    # Verify the response structure
    assert presigned_response.url is not None
    assert isinstance(presigned_response.url, str)
    assert presigned_response.headers == {}
    assert presigned_response.file_size == len(file_text)

    # Verify the URL contains expected S3 presigned URL components
    assert "X-Amz-Algorithm" in presigned_response.url
    assert "X-Amz-Credential" in presigned_response.url
    assert "X-Amz-Signature" in presigned_response.url
    assert file_name in presigned_response.url

    # Verify the presigned URL can be used to download the file
    response = requests.get(presigned_response.url)
    assert response.status_code == 200
    assert response.text == file_text


@pytest.mark.parametrize("chunk_size", [None, 17])
def test_gzip_multipart_presigned_download_preserves_stored_bytes(
    s3_artifact_root, tmp_path, chunk_size
):
    from mlflow.utils.request_utils import download_chunk

    original = os.urandom(128)
    compressed = gzip.compress(original)
    local_file = tmp_path / "artifact.bin.gz"
    local_file.write_bytes(compressed)
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))
    upload = repo.create_multipart_upload(str(local_file))
    credential = upload.credentials[0]
    part_response = requests.put(
        credential.url, data=compressed, headers=credential.headers, timeout=10
    )
    part_response.raise_for_status()
    repo.complete_multipart_upload(
        str(local_file),
        upload.upload_id,
        [MultipartUploadPart(part_number=1, etag=part_response.headers["ETag"])],
    )

    presigned = repo.get_download_presigned_url(local_file.name)
    query = urllib.parse.parse_qs(urllib.parse.urlparse(presigned.url).query)
    assert query["response-content-encoding"] == ["identity"]
    assert presigned.file_size == len(compressed)
    bucket, root = repo.parse_s3_compliant_uri(repo.artifact_uri)
    assert (
        repo._get_s3_client().head_object(Bucket=bucket, Key=f"{root}/{local_file.name}")[
            "ContentEncoding"
        ]
        == "gzip"
    )

    # Moto does not implement GetObject's response-content-encoding override. Use a
    # real HTTP response to exercise Requests' decoder and Range handling with the
    # signed override, while retaining the gzip metadata on the stored S3 object.
    class StorageHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            override = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            start, end = (
                int(value) for value in self.headers["Range"].removeprefix("bytes=").split("-")
            )
            content = compressed[start : end + 1]
            self.send_response(206)
            self.send_header(
                "Content-Encoding", override.get("response-content-encoding", ["gzip"])[0]
            )
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    downloaded = tmp_path / "downloaded.gz"
    downloaded.touch()
    with HTTPServer(("127.0.0.1", 0), StorageHandler) as server:
        thread = threading.Thread(
            target=server.serve_forever, daemon=True, name="gzip-range-storage"
        )
        thread.start()
        try:
            local_url = (
                urllib.parse
                .urlparse(presigned.url)
                ._replace(scheme="http", netloc=f"127.0.0.1:{server.server_port}")
                .geturl()
            )
            size = chunk_size or len(compressed)
            for offset in range(0, len(compressed), size):
                download_chunk(
                    range_start=offset,
                    range_end=min(offset + size, len(compressed)) - 1,
                    headers=presigned.headers,
                    download_path=str(downloaded),
                    http_uri=local_url,
                )
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert downloaded.read_bytes() == compressed
    assert gzip.decompress(downloaded.read_bytes()) == original


@pytest.mark.parametrize("encoded_key", [False, True])
def test_sse_customer_artifact_repository_round_trip(
    s3_artifact_root, tmp_path, monkeypatch, encoded_key
):
    key = b"0123456789abcdef0123456789abcdef"
    normalized_key = base64.b64encode(key).decode()
    key_md5 = base64.b64encode(hashlib.md5(key, usedforsecurity=False).digest()).decode()
    extra_args = {"SSECustomerAlgorithm": "AES256", "SSECustomerKey": key.decode()}
    if encoded_key:
        extra_args.update(SSECustomerKey=normalized_key, SSECustomerKeyMD5=key_md5)
    monkeypatch.setenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", json.dumps(extra_args))
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "root"))
    local_file = tmp_path / "encrypted.txt"
    content = b"encrypted artifact contents"
    local_file.write_bytes(content)
    repo.log_artifact(str(local_file))
    with open(repo.download_artifacts(local_file.name), "rb") as downloaded:
        assert downloaded.read() == content


def test_sse_customer_download_preserves_expected_bucket_owner(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    monkeypatch.setenv(
        "MLFLOW_S3_UPLOAD_EXTRA_ARGS",
        json.dumps({"SSECustomerAlgorithm": "AES256", "SSECustomerKey": "customer-key"}),
    )
    repo = S3ArtifactRepository("s3://bucket/root")
    client = mock.Mock()
    local_file = tmp_path / "artifact.bin"

    with mock.patch.object(repo, "_get_s3_client", return_value=client) as get_client:
        repo._download_file("artifact.bin", str(local_file))

    get_client.assert_called_once()
    client.download_file.assert_called_once_with(
        "bucket",
        "root/artifact.bin",
        str(local_file),
        ExtraArgs={
            "ExpectedBucketOwner": "123456789012",
            "SSECustomerAlgorithm": "AES256",
            "SSECustomerKey": "Y3VzdG9tZXIta2V5",
            "SSECustomerKeyMD5": "xUvIiqGwjknkCReLkVcZIw==",
        },
    )


def test_get_download_presigned_url_nested_path(s3_artifact_root, tmp_path):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    # Create a nested directory structure
    nested_dir = tmp_path / "nested" / "subdir"
    nested_dir.mkdir(parents=True)
    file_name = "nested_file.txt"
    file_path = nested_dir / file_name
    file_text = "Nested content"
    file_path.write_text(file_text)

    # Log artifacts preserving directory structure
    repo.log_artifacts(tmp_path / "nested")

    # Get presigned URL for nested file
    presigned_response = repo.get_download_presigned_url("subdir/nested_file.txt")

    # Verify the URL works
    response = requests.get(presigned_response.url)
    assert response.status_code == 200
    assert response.text == file_text


def test_get_download_presigned_url_custom_expiration(s3_artifact_root, tmp_path):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    # Create and log a test file
    file_name = "expiration_test.txt"
    file_path = tmp_path / file_name
    file_path.write_text("test")
    repo.log_artifact(file_path)

    # Get presigned URL with custom expiration (60 seconds)
    presigned_response = repo.get_download_presigned_url(file_name, expiration=60)

    # Verify the URL is generated (we can't easily verify the exact expiration time
    # in the URL, but we can verify it's a valid presigned URL)
    assert presigned_response.url is not None
    assert "X-Amz-Expires=60" in presigned_response.url


def test_get_download_presigned_url_to_dict(s3_artifact_root, tmp_path):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    # Create and log a test file
    file_name = "dict_test.txt"
    file_content = "test"
    file_path = tmp_path / file_name
    file_path.write_text(file_content)
    repo.log_artifact(file_path)

    # Get presigned URL and convert to dict
    presigned_response = repo.get_download_presigned_url(file_name)
    response_dict = presigned_response.to_dict()

    # Verify dict structure
    assert "url" in response_dict
    assert "headers" in response_dict
    assert "file_size" in response_dict
    assert response_dict["url"] == presigned_response.url
    assert response_dict["headers"] == {}
    assert response_dict["file_size"] == len(file_content)


def test_get_download_presigned_url_returns_file_size(s3_artifact_root, tmp_path):
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    # Create and log a test file with known content
    file_name = "size_test.txt"
    file_content = "This is test content for file size verification"
    file_path = tmp_path / file_name
    file_path.write_text(file_content)
    repo.log_artifact(file_path)

    # Get presigned URL
    presigned_response = repo.get_download_presigned_url(file_name)

    # Verify file size matches
    assert presigned_response.file_size == len(file_content)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("model.pkl", 'attachment; filename="model.pkl"'),
        ('quo"ted.txt', 'attachment; filename="quo\\"ted.txt"'),
        ("back\\slash.bin", 'attachment; filename="back\\\\slash.bin"'),
        ("modèle.txt", "attachment; filename*=UTF-8''mod%C3%A8le.txt"),
        # Control characters must never reach a header value verbatim (header
        # injection); they are routed through the percent-encoded form.
        ("new\nline.txt", "attachment; filename*=UTF-8''new%0Aline.txt"),
    ],
)
def test_attachment_content_disposition(filename, expected):
    assert _attachment_content_disposition(filename) == expected


def test_get_download_presigned_url_sets_attachment_disposition(s3_artifact_root, tmp_path):
    # The URL must carry an `attachment` Content-Disposition override so that a browser
    # navigating to it saves the artifact under its own filename instead of rendering
    # renderable types (text, HTML, images) inline. The override is part of the
    # SigV4-signed query, so it cannot be stripped or altered without invalidating the URL.
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    file_name = "report.html"
    file_path = tmp_path / file_name
    file_text = "<html><body>hello</body></html>"
    file_path.write_text(file_text)
    repo.log_artifact(file_path)

    presigned_response = repo.get_download_presigned_url(file_name)
    query = urllib.parse.parse_qs(urllib.parse.urlparse(presigned_response.url).query)
    assert query.get("response-content-disposition") == ['attachment; filename="report.html"']

    # The URL remains usable end to end. (Real S3 echoes the signed
    # `response-content-disposition` override as the response Content-Disposition
    # header; moto does not implement the echo, so only the URL shape is asserted
    # here.)
    response = requests.get(presigned_response.url, timeout=10)
    assert response.status_code == 200
    assert response.text == file_text


def test_get_download_presigned_url_non_ascii_filename_disposition(s3_artifact_root, tmp_path):
    # Non-ASCII filenames cannot be carried in the plain quoted `filename=` parameter;
    # RFC 5987's `filename*=UTF-8''` form is used so browsers restore the original name.
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    file_name = "modèle-final.txt"
    file_path = tmp_path / file_name
    file_path.write_text("bonjour")
    repo.log_artifact(file_path)

    presigned_response = repo.get_download_presigned_url(file_name)
    query = urllib.parse.parse_qs(urllib.parse.urlparse(presigned_response.url).query)
    assert query.get("response-content-disposition") == [
        "attachment; filename*=UTF-8''mod%C3%A8le-final.txt"
    ]

    response = requests.get(presigned_response.url, timeout=10)
    assert response.status_code == 200


def test_get_download_presigned_url_missing_artifact(s3_artifact_root):
    # A missing artifact must surface as RESOURCE_DOES_NOT_EXIST (HTTP 404), not
    # INTERNAL_ERROR (500): `head_object` is a HEAD request with no error body, so
    # botocore reports the bare HTTP status ("404") rather than "NoSuchKey".
    repo = get_artifact_repository(posixpath.join(s3_artifact_root, "some/path"))

    with pytest.raises(MlflowException, match="Not Found") as exc_info:
        repo.get_download_presigned_url("does-not-exist.pkl")
    assert exc_info.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_get_download_presigned_url_with_bucket_owner_signs_query(
    s3_artifact_root, tmp_path, monkeypatch
):
    # When an expected bucket owner is configured, botocore would normally serialize it as a
    # required `x-amz-expected-bucket-owner` request header and sign it, leaving the owner value
    # out of the URL. A top-level browser navigation cannot attach that header, so the URL would
    # be unusable. The `before-sign.s3.GetObject` hook moves the owner into the signed query
    # instead. This test verifies the resulting URL shape.
    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))

    file_name = "owner_test.txt"
    file_path = tmp_path / file_name
    file_text = "owner-scoped download"
    file_path.write_text(file_text)
    repo.log_artifact(file_path)

    presigned_response = repo.get_download_presigned_url(file_name)
    query = urllib.parse.parse_qs(urllib.parse.urlparse(presigned_response.url).query)

    # The owner is carried in the SigV4-signed query, not a header the browser cannot send.
    assert query.get("x-amz-expected-bucket-owner") == ["123456789012"]
    # `host` is the only signed header, so a plain browser navigation matches the signature.
    assert query.get("X-Amz-SignedHeaders") == ["host"]
    # The response carries no headers for the client to attach.
    assert presigned_response.headers == {}

    # The URL remains usable end to end.
    response = requests.get(presigned_response.url, timeout=10)
    assert response.status_code == 200
    assert response.text == file_text


def test_get_download_presigned_url_head_object_pins_owner(s3_artifact_root, monkeypatch):
    # The owner-hoisting hook must not weaken the existing owner check: the metadata lookup must
    # still send `ExpectedBucketOwner` to `head_object`, and the presign call must still pass it.
    monkeypatch.setenv("MLFLOW_S3_EXPECTED_BUCKET_OWNER", "123456789012")
    repo = S3ArtifactRepository(posixpath.join(s3_artifact_root, "some/path"))

    mock_s3 = mock.Mock()
    mock_s3.head_object.return_value = {"ContentLength": 42}
    mock_s3.generate_presigned_url.return_value = "https://example.com/presigned"

    with mock.patch.object(repo, "_get_s3_client", return_value=mock_s3):
        repo.get_download_presigned_url("model.pkl")

    head_kwargs = mock_s3.head_object.call_args[1]
    assert head_kwargs["ExpectedBucketOwner"] == "123456789012"

    presign_params = mock_s3.generate_presigned_url.call_args[1]["Params"]
    assert presign_params["ExpectedBucketOwner"] == "123456789012"
