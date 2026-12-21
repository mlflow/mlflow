import os
import posixpath
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import pytest
from requests import HTTPError

from mlflow.entities.multipart_upload import (
    CreateMultipartUploadResponse,
    MultipartUploadCredential,
    MultipartUploadPart,
)
from mlflow.entities.presigned_download import PresignedDownloadUrlResponse
from mlflow.environment_variables import (
    MLFLOW_TRACKING_CLIENT_CERT_PATH,
    MLFLOW_TRACKING_INSECURE_TLS,
    MLFLOW_TRACKING_PASSWORD,
    MLFLOW_TRACKING_SERVER_CERT_PATH,
    MLFLOW_TRACKING_TOKEN,
    MLFLOW_TRACKING_USERNAME,
)
from mlflow.exceptions import MlflowException
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
from mlflow.store.artifact.http_artifact_repo import HttpArtifactRepository
from mlflow.store.artifact.mlflow_artifacts_repo import MlflowArtifactsRepository
from mlflow.utils.credentials import get_default_host_creds
from mlflow.utils.request_utils import cloud_storage_http_request
from mlflow.utils.rest_utils import MlflowHostCreds
from mlflow.utils.server_info import (
    SERVER_INFO_ARTIFACTS_PRESIGNED_ONLY,
    SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED,
    SERVER_INFO_MULTIPART_UPLOADS_ENABLED,
    ServerInfoRequestError,
    ServerInfoResponse,
)


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_artifact_uri_factory(scheme):
    repo = get_artifact_repository(f"{scheme}://test.com")
    assert isinstance(repo, HttpArtifactRepository)


def test_canonical_http_artifact_uri_discovers_server_capabilities(monkeypatch):
    monkeypatch.delenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", raising=False)
    monkeypatch.delenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", raising=False)
    repo = HttpArtifactRepository(
        "https://artifacts.example.com/mlflow/api/2.0/mlflow-artifacts/artifacts/run-id"
    )
    response = ServerInfoResponse(
        status_code=200,
        data={
            SERVER_INFO_MULTIPART_UPLOADS_ENABLED: True,
            SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED: True,
            SERVER_INFO_ARTIFACTS_PRESIGNED_ONLY: True,
        },
    )

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.fetch_server_info", return_value=response
    ) as mock_fetch_server_info:
        assert repo._is_multipart_upload_enabled() is True
        assert repo._is_multipart_download_enabled() is True
        assert repo._is_artifacts_presigned_only() is True

    host_creds = mock_fetch_server_info.call_args.args[0]
    assert host_creds.host == "https://artifacts.example.com/mlflow"
    mock_fetch_server_info.assert_called_once()


def test_server_capabilities_fetch_failure_is_not_cached():
    repo = HttpArtifactRepository(
        "https://artifacts.example.com/api/2.0/mlflow-artifacts/artifacts/run-id"
    )
    response = ServerInfoResponse(
        status_code=200, data={SERVER_INFO_ARTIFACTS_PRESIGNED_ONLY: True}
    )

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.fetch_server_info",
        side_effect=[ServerInfoRequestError("Read timed out"), response],
    ) as mock_fetch_server_info:
        assert repo._is_artifacts_presigned_only() is False
        assert repo._is_artifacts_presigned_only() is True
        assert repo._is_artifacts_presigned_only() is True

    assert mock_fetch_server_info.call_count == 2


def test_server_capabilities_non_200_response_is_cached():
    repo = HttpArtifactRepository(
        "https://artifacts.example.com/api/2.0/mlflow-artifacts/artifacts/run-id"
    )

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.fetch_server_info",
        return_value=ServerInfoResponse(status_code=404, text="Not Found"),
    ) as mock_fetch_server_info:
        assert repo._is_artifacts_presigned_only() is False
        assert repo._is_artifacts_presigned_only() is False

    mock_fetch_server_info.assert_called_once()


@pytest.mark.parametrize("presigned_only", [True, False])
@pytest.mark.parametrize("override", [None, "false"])
@pytest.mark.parametrize("contents", [b"", b"small artifact"])
def test_upload_presigned_only_takes_precedence_over_optional_multipart_flags(
    monkeypatch, tmp_path, presigned_only, override, contents
):
    if override is None:
        monkeypatch.delenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", override)
    repo = HttpArtifactRepository(
        "https://artifacts.example/api/2.0/mlflow-artifacts/artifacts/run"
    )
    repo._server_capabilities = {
        SERVER_INFO_ARTIFACTS_PRESIGNED_ONLY: presigned_only,
        SERVER_INFO_MULTIPART_UPLOADS_ENABLED: False,
    }
    source = tmp_path / "artifact.txt"
    source.write_bytes(contents)

    with (
        mock.patch.object(repo, "_try_multipart_upload") as multipart,
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.http_request",
            return_value=MockResponse({}, 200),
        ) as proxy,
    ):
        repo.log_artifact(source, "subdir")

    if presigned_only:
        multipart.assert_called_once_with(source, "subdir")
        proxy.assert_not_called()
    else:
        multipart.assert_not_called()
        proxy.assert_called_once()
        assert proxy.call_args.args[1:3] == ("/subdir/artifact.txt", "PUT")


def test_non_artifact_http_uri_does_not_probe_server_info(monkeypatch):
    monkeypatch.delenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", raising=False)
    repo = HttpArtifactRepository("https://example.com/files")

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.fetch_server_info"
    ) as mock_fetch_server_info:
        assert repo._is_multipart_upload_enabled() is False

    mock_fetch_server_info.assert_not_called()


def test_non_artifact_http_uri_ignores_forced_multipart_download(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "true")
    repo = HttpArtifactRepository("https://example.com/files")

    with (
        mock.patch.object(repo, "_get_presigned_download_url") as mock_get_presigned,
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.http_request",
            return_value=MockStreamResponse("data", 200),
        ) as mock_http_request,
    ):
        repo._download_file("artifact.txt", str(tmp_path / "artifact.txt"))

    mock_get_presigned.assert_not_called()
    mock_http_request.assert_called_once_with(repo._host_creds, "/artifact.txt", "GET", stream=True)


class MockResponse:
    def __init__(self, data, status_code):
        self.data = data
        self.status_code = status_code

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception("request failed")


class MockStreamResponse(MockResponse):
    def iter_content(self, chunk_size):
        yield self.data.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class FileObjectMatcher:
    def __init__(self, name, mode):
        self.name = name
        self.mode = mode

    def __eq__(self, other):
        return self.name == other.name and self.mode == other.mode


@pytest.fixture
def http_artifact_repo(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "false")
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    artifact_uri = "http://test.com/api/2.0/mlflow-artifacts/artifacts"
    repo = HttpArtifactRepository(artifact_uri)
    repo._server_capabilities = {}
    return repo


@pytest.fixture
def mlflow_artifact_repo_for_download():
    """MlflowArtifactsRepository with same effective URI as http_artifact_repo.

    For multipart download tests.
    """
    repo = MlflowArtifactsRepository(
        artifact_uri="mlflow-artifacts:/",
        tracking_uri="http://test.com",
    )
    repo._server_capabilities = {}
    return repo


@pytest.mark.parametrize(
    ("filename", "expected_mime_type"),
    [
        ("c.txt", "text/plain"),
        ("c.pkl", "application/octet-stream"),
        ("MLmodel", "text/plain"),
    ],
)
@pytest.mark.parametrize("artifact_path", [None, "dir"])
def test_log_artifact(
    http_artifact_repo,
    tmp_path,
    artifact_path,
    filename,
    expected_mime_type,
    monkeypatch,
):
    file_path = tmp_path.joinpath(filename)
    file_path.write_text("0")

    def assert_called_log_artifact(mock_http_request):
        paths = (artifact_path, file_path.name) if artifact_path else (file_path.name,)
        mock_http_request.assert_called_once_with(
            http_artifact_repo._host_creds,
            posixpath.join("/", *paths),
            "PUT",
            data=FileObjectMatcher(str(file_path), "rb"),
            extra_headers={"Content-Type": expected_mime_type},
        )

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse({}, 200),
    ) as mock_put:
        http_artifact_repo.log_artifact(file_path, artifact_path)
        assert_called_log_artifact(mock_put)

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse({}, 400),
    ):
        with pytest.raises(Exception, match="request failed"):
            http_artifact_repo.log_artifact(file_path, artifact_path)

    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "true")
    monkeypatch.setenv("MLFLOW_MULTIPART_UPLOAD_MINIMUM_FILE_SIZE", "1")
    with mock.patch.object(
        http_artifact_repo, "_try_multipart_upload", return_value=200
    ) as mock_mpu:
        http_artifact_repo.log_artifact(file_path, artifact_path)
        mock_mpu.assert_called_once()

    # assert reverted to normal upload when mpu is not supported
    # mock that create_multipart_upload will returns a 400 error with appropriate message
    with (
        mock.patch.object(
            http_artifact_repo,
            "create_multipart_upload",
            side_effect=HTTPError(
                response=MockResponse(
                    data={
                        "message": "Multipart upload is not supported for the current "
                        "artifact repository"
                    },
                    status_code=501,
                )
            ),
        ),
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.http_request",
            return_value=MockResponse({}, 200),
        ) as mock_put,
    ):
        http_artifact_repo.log_artifact(file_path, artifact_path)
        assert_called_log_artifact(mock_put)

    # assert if mpu is triggered but the uploads failed, mpu is aborted and exception is raised
    with (
        mock.patch("requests.put", side_effect=Exception("MPU_UPLOAD_FAILS")),
        mock.patch.object(
            http_artifact_repo,
            "create_multipart_upload",
            return_value=CreateMultipartUploadResponse(
                upload_id="upload_id",
                credentials=[MultipartUploadCredential(url="url", part_number=1, headers={})],
            ),
        ),
        mock.patch.object(
            http_artifact_repo,
            "abort_multipart_upload",
            return_value=None,
        ) as mock_abort,
    ):
        with pytest.raises(Exception, match="MPU_UPLOAD_FAILS"):
            http_artifact_repo.log_artifact(file_path, artifact_path)
        mock_abort.assert_called_once()


def test_log_artifact_skips_size_check_when_multipart_disabled(http_artifact_repo, tmp_path):
    file_path = tmp_path.joinpath("small.txt")
    file_path.write_text("0")

    with (
        mock.patch.object(http_artifact_repo, "_is_multipart_upload_enabled", return_value=False),
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.os.path.getsize",
            side_effect=AssertionError("getsize should not be called"),
        ),
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.http_request",
            return_value=MockResponse({}, 200),
        ) as mock_put,
    ):
        http_artifact_repo.log_artifact(file_path)

    mock_put.assert_called_once()


def test_empty_file_uses_one_multipart_upload_part(http_artifact_repo, tmp_path):
    file_path = tmp_path / "empty.bin"
    file_path.write_bytes(b"")
    credential = MultipartUploadCredential(url="url", part_number=1, headers={})

    with (
        mock.patch.object(http_artifact_repo, "_is_multipart_upload_enabled", return_value=True),
        mock.patch.object(http_artifact_repo, "_is_artifacts_presigned_only", return_value=True),
        mock.patch.object(
            http_artifact_repo,
            "create_multipart_upload",
            return_value=CreateMultipartUploadResponse(
                upload_id="upload_id", credentials=[credential]
            ),
        ) as mock_create,
        mock.patch.object(
            http_artifact_repo,
            "_upload_part",
            return_value=MultipartUploadPart(part_number=1, etag="etag"),
        ) as mock_upload_part,
        mock.patch.object(http_artifact_repo, "complete_multipart_upload") as mock_complete,
    ):
        http_artifact_repo.log_artifact(file_path)

    mock_create.assert_called_once_with(file_path, 1, None)
    mock_upload_part.assert_called_once_with(
        credential=credential,
        local_file=file_path,
        size=mock.ANY,
        start_byte=0,
    )
    mock_complete.assert_called_once()


@pytest.mark.parametrize(
    ("ignore_tls", "expected_verify"),
    [
        (None, True),
        ("true", False),
        ("false", True),
    ],
)
def test_upload_part_honors_s3_ignore_tls(tmp_path, monkeypatch, ignore_tls, expected_verify):
    if ignore_tls is not None:
        monkeypatch.setenv("MLFLOW_S3_IGNORE_TLS", ignore_tls)
    local_file = tmp_path.joinpath("data.bin")
    local_file.write_bytes(b"hello world")
    credential = MultipartUploadCredential(url="https://host/part", part_number=1, headers={})
    with (
        mock.patch("requests.put", return_value=mock.Mock(headers={"ETag": "etag"})) as mock_put,
        mock.patch("mlflow.store.artifact.http_artifact_repo.augmented_raise_for_status"),
    ):
        HttpArtifactRepository._upload_part(credential, str(local_file), size=5, start_byte=0)
    mock_put.assert_called_once()
    assert mock_put.call_args.kwargs.get("verify") is expected_verify


@pytest.mark.parametrize("artifact_path", [None, "dir"])
def test_log_artifacts(http_artifact_repo, tmp_path, artifact_path):
    tmp_path_a = tmp_path.joinpath("a.txt")
    d = tmp_path.joinpath("dir")
    d.mkdir()
    tmp_path_b = d.joinpath("b.txt")
    tmp_path_a.write_text("0")
    tmp_path_b.write_text("1")

    with mock.patch.object(http_artifact_repo, "log_artifact") as mock_log_artifact:
        http_artifact_repo.log_artifacts(tmp_path, artifact_path)
        mock_log_artifact.assert_has_calls(
            [
                mock.call(str(tmp_path_a), artifact_path),
                mock.call(
                    str(tmp_path_b),
                    posixpath.join(artifact_path, "dir") if artifact_path else "dir",
                ),
            ],
        )

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse({}, 400),
    ):
        with pytest.raises(Exception, match="request failed"):
            http_artifact_repo.log_artifacts(tmp_path, artifact_path)


def test_list_artifacts(http_artifact_repo):
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse({}, 200),
    ) as mock_get:
        assert http_artifact_repo.list_artifacts() == []
        endpoint = "/mlflow-artifacts/artifacts"
        url, _ = http_artifact_repo.artifact_uri.split(endpoint, maxsplit=1)
        mock_get.assert_called_once_with(
            get_default_host_creds(url),
            endpoint,
            "GET",
            params={"path": ""},
        )

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse(
            {
                "files": [
                    {"path": "1.txt", "is_dir": False, "file_size": 1},
                    {"path": "dir", "is_dir": True},
                ]
            },
            200,
        ),
    ):
        assert [a.path for a in http_artifact_repo.list_artifacts()] == ["1.txt", "dir"]

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse(
            {
                "files": [
                    {"path": "1.txt", "is_dir": False, "file_size": 1},
                    {"path": "dir", "is_dir": True},
                ]
            },
            200,
        ),
    ):
        assert [a.path for a in http_artifact_repo.list_artifacts(path="path")] == [
            "path/1.txt",
            "path/dir",
        ]

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse({}, 400),
    ):
        with pytest.raises(Exception, match="request failed"):
            http_artifact_repo.list_artifacts()

    # Tests below test listing a single file, note that the list_artifacts API should
    # return an empty list if the the path references a single file.
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse(
            {
                "files": [
                    {"path": "1.txt", "is_dir": False, "file_size": 1},
                ]
            },
            200,
        ),
    ):
        assert [a.path for a in http_artifact_repo.list_artifacts(path="1.txt")] == []

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse(
            {
                "files": [
                    {"path": "1.txt", "is_dir": False, "file_size": 1},
                ]
            },
            200,
        ),
    ):
        assert [a.path for a in http_artifact_repo.list_artifacts(path="path/1.txt/1.txt")] == []


@pytest.mark.parametrize(
    ("path", "listings", "expected"),
    [
        # A directory holding a single file with the same name
        ("0", {"0": [("0", False)], "": [("0", True)]}, ["0/0"]),
        ("a/0", {"a/0": [("0", False)], "a": [("0", True)]}, ["a/0/0"]),
        # A file listed as itself
        ("0", {"0": [("0", False)], "": [("0", False)]}, []),
        ("a/0", {"a/0": [("0", False)], "a": [("0", False)]}, []),
    ],
)
def test_list_artifacts_single_file_named_like_directory(
    http_artifact_repo, path, listings, expected
):
    def mock_http_request(host_creds, endpoint, method, params):
        files = [{"path": name, "is_dir": is_dir} for name, is_dir in listings[params["path"]]]
        return MockResponse({"files": files}, 200)

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request", side_effect=mock_http_request
    ) as mock_request:
        assert [a.path for a in http_artifact_repo.list_artifacts(path=path)] == expected
        assert mock_request.call_count == 2


@pytest.mark.parametrize("path", ["/tmp/path", "../../path", "%2E%2E%2Fpath"])
def test_list_artifacts_malicious_path(http_artifact_repo, path):
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse(
            {
                "files": [
                    {"path": path, "is_dir": False, "file_size": 1},
                ]
            },
            200,
        ),
    ):
        with pytest.raises(MlflowException, match="Invalid path"):
            http_artifact_repo.list_artifacts()


def read_file(path):
    with open(path) as f:
        return f.read()


@pytest.mark.parametrize("remote_file_path", ["a.txt", "dir/b.xtx"])
def test_download_file(http_artifact_repo, tmp_path, remote_file_path):
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockStreamResponse("data", 200),
    ) as mock_get:
        file_path = tmp_path.joinpath(posixpath.basename(remote_file_path))
        http_artifact_repo._download_file(remote_file_path, file_path)
        mock_get.assert_called_once_with(
            http_artifact_repo._host_creds,
            posixpath.join("/", remote_file_path),
            "GET",
            stream=True,
        )
        assert file_path.read_text() == "data"

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockStreamResponse("data", 400),
    ):
        with pytest.raises(Exception, match="request failed"):
            http_artifact_repo._download_file(remote_file_path, tmp_path)


def test_download_artifacts(http_artifact_repo, tmp_path):
    # This test simulates downloading artifacts in the following structure:
    # ---------
    # - a.txt
    # - dir
    #   - b.txt
    # ---------
    def http_request(_host_creds, endpoint, _method, **kwargs):
        # Responses for list_artifacts
        if params := kwargs.get("params"):
            if params.get("path") == "":
                return MockResponse(
                    {
                        "files": [
                            {"path": "a.txt", "is_dir": False, "file_size": 1},
                            {"path": "dir", "is_dir": True},
                        ]
                    },
                    200,
                )
            elif params.get("path") == "dir":
                return MockResponse(
                    {
                        "files": [
                            {"path": "b.txt", "is_dir": False, "file_size": 1},
                        ]
                    },
                    200,
                )
            elif params.get("path") == "dir/b.txt":
                return MockResponse(
                    {"files": []},
                    200,
                )
            else:
                Exception("Unreachable")

        # Responses for _download_file
        if endpoint == "/a.txt":
            return MockStreamResponse("data_a", 200)
        elif endpoint == "/dir/b.txt":
            return MockStreamResponse("data_b", 200)
        else:
            raise Exception("Unreachable")

    with mock.patch("mlflow.store.artifact.http_artifact_repo.http_request", http_request):
        # Download a directory
        http_artifact_repo.download_artifacts("", tmp_path)
        paths = [os.path.join(root, f) for root, _, files in os.walk(tmp_path) for f in files]
        assert [os.path.relpath(p, tmp_path) for p in paths] == [
            "a.txt",
            os.path.join("dir", "b.txt"),
        ]
        assert read_file(paths[0]) == "data_a"
        assert read_file(paths[1]) == "data_b"

        # Download a single file
        shutil.rmtree(tmp_path)
        os.makedirs(tmp_path)
        http_artifact_repo.download_artifacts("dir/b.txt", tmp_path)
        paths = [os.path.join(root, f) for root, _, files in os.walk(tmp_path) for f in files]
        assert [os.path.relpath(p, tmp_path) for p in paths] == [
            os.path.join("dir", "b.txt"),
        ]
        assert read_file(paths[0]) == "data_b"


def test_default_host_creds(monkeypatch):
    artifact_uri = "https://test.com"
    username = "user"
    password = "pass"
    token = "token"
    ignore_tls_verification = False
    client_cert_path = "client_cert_path"
    server_cert_path = "server_cert_path"

    expected_host_creds = MlflowHostCreds(
        host=artifact_uri,
        username=username,
        password=password,
        token=token,
        ignore_tls_verification=ignore_tls_verification,
        client_cert_path=client_cert_path,
        server_cert_path=server_cert_path,
    )

    repo = HttpArtifactRepository(artifact_uri)

    monkeypatch.setenv(MLFLOW_TRACKING_USERNAME.name, username)
    monkeypatch.setenv(MLFLOW_TRACKING_PASSWORD.name, password)
    monkeypatch.setenv(MLFLOW_TRACKING_TOKEN.name, token)
    monkeypatch.setenv(MLFLOW_TRACKING_INSECURE_TLS.name, str(ignore_tls_verification))
    monkeypatch.setenv(MLFLOW_TRACKING_CLIENT_CERT_PATH.name, client_cert_path)
    monkeypatch.setenv(MLFLOW_TRACKING_SERVER_CERT_PATH.name, server_cert_path)
    assert repo._host_creds == expected_host_creds


@pytest.mark.parametrize("remote_file_path", ["a.txt", "dir/b.txt", None])
def test_delete_artifacts(http_artifact_repo, remote_file_path):
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockStreamResponse("data", 200),
    ) as mock_get:
        http_artifact_repo.delete_artifacts(remote_file_path)
        mock_get.assert_called_once_with(
            http_artifact_repo._host_creds,
            posixpath.join("/", remote_file_path or ""),
            "DELETE",
            stream=True,
        )


@pytest.mark.parametrize(
    ("operation", "expected_endpoint"),
    [
        (lambda repo, f: repo.log_artifact(f, "cv#1"), "/cv%231/a%23b.txt"),
        (lambda repo, f: repo._download_file("cv#1/a?b.txt", f), "/cv%231/a%3Fb.txt"),
        (lambda repo, f: repo.delete_artifacts("cv#1/a?b.txt"), "/cv%231/a%3Fb.txt"),
        (
            lambda repo, f: repo._get_presigned_download_url("cv#1/a?b.txt"),
            "/mlflow-artifacts/presigned/cv%231/a%3Fb.txt",
        ),
        (
            lambda repo, f: repo.create_multipart_upload(f, 1, "cv#1"),
            "/mlflow-artifacts/mpu/create/cv%231",
        ),
    ],
)
def test_endpoints_quote_artifact_paths(http_artifact_repo, tmp_path, operation, expected_endpoint):
    local_file = tmp_path / "a#b.txt"
    local_file.write_text("data")
    response = MockStreamResponse("data", 200)
    response.json = lambda: {"url": "https://example.com", "upload_id": "id", "credentials": []}
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request", return_value=response
    ) as mock_request:
        operation(http_artifact_repo, str(local_file))
    assert mock_request.call_args.args[1] == expected_endpoint


def test_create_multipart_upload(http_artifact_repo, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "true")
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse(
            {
                "upload_id": "upload_id",
                "credentials": [
                    {
                        "url": "/some/url",
                        "part_number": 1,
                        "headers": {},
                    }
                ],
            },
            200,
        ),
    ):
        response = http_artifact_repo.create_multipart_upload("", 1)
        assert response.upload_id == "upload_id"
        assert len(response.credentials) == 1
        assert response.credentials[0].url == "/some/url"


def test_complete_multipart_upload(http_artifact_repo, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "true")
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse({}, 200),
    ) as mock_post:
        http_artifact_repo.complete_multipart_upload(
            local_file="local_file",
            upload_id="upload_id",
            parts=[
                MultipartUploadPart(part_number=1, etag="etag1"),
                MultipartUploadPart(part_number=2, etag="etag2"),
            ],
            artifact_path="artifact/path",
        )
        endpoint = "/mlflow-artifacts"
        url, _ = http_artifact_repo.artifact_uri.split(endpoint, maxsplit=1)
        mock_post.assert_called_once_with(
            get_default_host_creds(url),
            "/mlflow-artifacts/mpu/complete/artifact/path",
            "POST",
            json={
                "path": "local_file",
                "upload_id": "upload_id",
                "parts": [
                    {"part_number": 1, "etag": "etag1", "url": None},
                    {"part_number": 2, "etag": "etag2", "url": None},
                ],
            },
        )


def test_abort_multipart_upload(http_artifact_repo, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "true")
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse({}, 200),
    ) as mock_post:
        http_artifact_repo.abort_multipart_upload(
            local_file="local_file",
            upload_id="upload_id",
            artifact_path="artifact/path",
        )
        endpoint = "/mlflow-artifacts"
        url, _ = http_artifact_repo.artifact_uri.split(endpoint, maxsplit=1)
        mock_post.assert_called_once_with(
            get_default_host_creds(url),
            "/mlflow-artifacts/mpu/abort/artifact/path",
            "POST",
            json={
                "path": "local_file",
                "upload_id": "upload_id",
            },
        )


@pytest.mark.parametrize("operation", ["create", "complete", "abort"])
def test_multipart_control_requests_send_only_the_filename(http_artifact_repo, tmp_path, operation):
    local_file = tmp_path / "artifact.txt"
    response = {"upload_id": "upload_id", "credentials": []} if operation == "create" else {}
    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse(response, 200),
    ) as mock_request:
        if operation == "create":
            http_artifact_repo.create_multipart_upload(local_file, num_parts=1)
        elif operation == "complete":
            http_artifact_repo.complete_multipart_upload(local_file, "upload_id", parts=[])
        else:
            http_artifact_repo.abort_multipart_upload(local_file, "upload_id")

    mock_request.assert_called_once()
    # Local file paths are not artifact paths and the server rejects absolute paths.
    assert mock_request.call_args.kwargs["json"]["path"] == "artifact.txt"
    assert f"/mpu/{operation}" in mock_request.call_args.args[1]


# Tests for multipart download functionality


def test_download_file_multipart_for_large_files(
    mlflow_artifact_repo_for_download, tmp_path, monkeypatch
):
    """Test that multipart download is used when presigned URL is available.

    Uses MlflowArtifactsRepository.
    """
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "true")

    remote_file_path = "large_file.bin"
    presigned_url = "https://s3.amazonaws.com/bucket/large_file.bin?signature=abc"
    file_size = 2000

    with (
        mock.patch.object(
            mlflow_artifact_repo_for_download,
            "_get_presigned_download_url",
            return_value=PresignedDownloadUrlResponse(
                url=presigned_url, headers={}, file_size=file_size
            ),
        ) as mock_get_presigned,
        mock.patch.object(
            mlflow_artifact_repo_for_download, "_multipart_download"
        ) as mock_multipart_download,
    ):
        file_path = tmp_path / "large_file.bin"
        mlflow_artifact_repo_for_download._download_file(remote_file_path, str(file_path))

        mock_get_presigned.assert_called_once_with(remote_file_path)
        mock_multipart_download.assert_called_once()
        call_args = mock_multipart_download.call_args
        assert call_args.kwargs["presigned_response"].url == presigned_url
        assert call_args.kwargs["file_size"] == file_size


def test_download_file_small_file_uses_multipart(
    mlflow_artifact_repo_for_download, tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "true")

    remote_file_path = "small_file.txt"
    presigned_url = "https://s3.amazonaws.com/bucket/small_file.txt?signature=abc"
    file_size = 100

    with (
        mock.patch.object(
            mlflow_artifact_repo_for_download,
            "_get_presigned_download_url",
            return_value=PresignedDownloadUrlResponse(
                url=presigned_url, headers={}, file_size=file_size
            ),
        ),
        mock.patch.object(
            mlflow_artifact_repo_for_download, "_multipart_download"
        ) as mock_multipart_download,
    ):
        file_path = tmp_path / "small_file.txt"
        mlflow_artifact_repo_for_download._download_file(remote_file_path, str(file_path))

        mock_multipart_download.assert_called_once()
        assert mock_multipart_download.call_args.kwargs["file_size"] == file_size


def test_download_file_multipart_success_does_not_call_proxy_download(
    mlflow_artifact_repo_for_download, tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "true")

    remote_file_path = "file.bin"
    presigned_url = "https://s3.amazonaws.com/bucket/file.bin?signature=abc"
    file_size = 500

    with (
        mock.patch.object(
            mlflow_artifact_repo_for_download,
            "_get_presigned_download_url",
            return_value=PresignedDownloadUrlResponse(
                url=presigned_url, headers={}, file_size=file_size
            ),
        ),
        mock.patch.object(mlflow_artifact_repo_for_download, "_multipart_download"),
        mock.patch("mlflow.store.artifact.http_artifact_repo.http_request") as mock_proxy_download,
    ):
        file_path = tmp_path / "file.bin"
        mlflow_artifact_repo_for_download._download_file(remote_file_path, str(file_path))

        mock_proxy_download.assert_not_called()


def test_download_file_fallback_when_presigned_not_supported(
    mlflow_artifact_repo_for_download, tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "true")

    remote_file_path = "test.txt"

    mock_response = mock.MagicMock()
    mock_response.status_code = 501  # Not Implemented
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json.return_value = {
        "message": "Presigned URL download is not supported for the current artifact repository"
    }

    with (
        mock.patch.object(
            mlflow_artifact_repo_for_download,
            "_get_presigned_download_url",
            side_effect=HTTPError(response=mock_response),
        ),
        mock.patch.object(
            mlflow_artifact_repo_for_download,
            "_is_artifacts_presigned_only",
            return_value=False,
        ),
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.http_request",
            return_value=MockStreamResponse("data", 200),
        ) as mock_http_request,
    ):
        file_path = tmp_path / "test.txt"
        mlflow_artifact_repo_for_download._download_file(remote_file_path, str(file_path))

        mock_http_request.assert_called_once_with(
            mlflow_artifact_repo_for_download._host_creds,
            posixpath.join("/", remote_file_path),
            "GET",
            stream=True,
        )


@pytest.mark.parametrize("presigned_only", [True, False])
@pytest.mark.parametrize("storage_status", [200, 403])
@pytest.mark.parametrize("ignore_tls", [False, True])
def test_download_without_file_size_uses_storage(
    mlflow_artifact_repo_for_download,
    tmp_path,
    monkeypatch,
    presigned_only,
    storage_status,
    ignore_tls,
):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", str(not presigned_only).lower())
    monkeypatch.setenv("MLFLOW_S3_IGNORE_TLS", str(ignore_tls).lower())
    payload = b"artifact bytes without a known size"
    received_headers = []

    class StorageHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            received_headers.append(self.headers)
            self.send_response(storage_status)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), StorageHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="presigned-storage")
    thread.start()
    response = PresignedDownloadUrlResponse(
        url=f"http://127.0.0.1:{server.server_port}/signed-artifact",
        headers={"x-storage-token": "signed-token"},
    )
    repo = mlflow_artifact_repo_for_download
    repo._server_capabilities = {SERVER_INFO_ARTIFACTS_PRESIGNED_ONLY: presigned_only}
    try:
        with (
            mock.patch.object(repo, "_get_presigned_download_url", return_value=response) as sign,
            mock.patch("mlflow.store.artifact.http_artifact_repo.http_request") as proxy,
            mock.patch(
                "mlflow.utils.file_utils.cloud_storage_http_request",
                wraps=cloud_storage_http_request,
            ) as storage_request,
        ):
            destination = tmp_path / "artifact.bin"
            if storage_status == 200:
                repo._download_file("artifact.bin", str(destination))
                assert destination.read_bytes() == payload
            else:
                with pytest.raises(HTTPError, match="403"):
                    repo._download_file("artifact.bin", str(destination))
                assert not destination.exists()

        sign.assert_called_once_with("artifact.bin")
        proxy.assert_not_called()
        storage_request.assert_called_once_with(
            "get", response.url, stream=True, headers=response.headers, verify=not ignore_tls
        )
        assert len(received_headers) == 1
        assert received_headers[0]["x-storage-token"] == "signed-token"
        assert "Authorization" not in received_headers[0]
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _presigned_not_implemented_error():
    mock_response = mock.MagicMock()
    mock_response.status_code = 501
    mock_response.headers = {"Content-Type": "application/json"}
    return HTTPError(response=mock_response)


def test_download_file_falls_back_when_auto_detected_presigned_download_is_not_implemented(
    mlflow_artifact_repo_for_download, tmp_path, monkeypatch
):
    # The server advertises multipart downloads via /server-info, but cannot sign a URL
    # (e.g. GCS/Azure credentials without signing permission) and responds with 501.
    monkeypatch.delenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", raising=False)
    mlflow_artifact_repo_for_download._server_capabilities = None
    server_info = mock.Mock(
        status_code=200,
        data={SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED: True},
    )

    with (
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.fetch_server_info",
            return_value=server_info,
        ) as mock_fetch_server_info,
        mock.patch.object(
            mlflow_artifact_repo_for_download,
            "_get_presigned_download_url",
            side_effect=_presigned_not_implemented_error(),
        ) as mock_get_presigned,
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.http_request",
            return_value=MockStreamResponse("data", 200),
        ) as mock_http_request,
    ):
        mlflow_artifact_repo_for_download._download_file("a.txt", str(tmp_path / "a.txt"))

    mock_get_presigned.assert_called_once_with("a.txt")
    mock_fetch_server_info.assert_called_once()
    mock_http_request.assert_called_once()
    assert (tmp_path / "a.txt").read_text() == "data"


def test_download_file_raises_on_other_auto_detected_presigned_download_errors(
    mlflow_artifact_repo_for_download, tmp_path, monkeypatch
):
    monkeypatch.delenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", raising=False)
    mlflow_artifact_repo_for_download._server_capabilities = None
    server_info = mock.Mock(
        status_code=200,
        data={SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED: True},
    )
    error_response = mock.MagicMock(status_code=500)

    with (
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.fetch_server_info",
            return_value=server_info,
        ),
        mock.patch.object(
            mlflow_artifact_repo_for_download,
            "_get_presigned_download_url",
            side_effect=HTTPError("500 Server Error", response=error_response),
        ),
        pytest.raises(HTTPError, match="500 Server Error"),
    ):
        mlflow_artifact_repo_for_download._download_file("a.txt", str(tmp_path / "a.txt"))


def test_download_file_multipart_disabled_uses_proxy(
    mlflow_artifact_repo_for_download, tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")

    remote_file_path = "test.txt"

    with (
        mock.patch.object(
            mlflow_artifact_repo_for_download, "_get_presigned_download_url"
        ) as mock_get_presigned,
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.http_request",
            return_value=MockStreamResponse("data", 200),
        ) as mock_http_request,
    ):
        file_path = tmp_path / "test.txt"
        mlflow_artifact_repo_for_download._download_file(remote_file_path, str(file_path))

        mock_get_presigned.assert_not_called()
        mock_http_request.assert_called_once()


def test_multipart_download_creates_chunks(http_artifact_repo, tmp_path, monkeypatch):
    chunk_size = 100
    monkeypatch.setenv("MLFLOW_MULTIPART_DOWNLOAD_CHUNK_SIZE", str(chunk_size))

    remote_file_path = "large_file.bin"
    presigned_url = "https://s3.amazonaws.com/bucket/large_file.bin"
    file_size = 250  # Will create 3 chunks: 0-99, 100-199, 200-249
    headers = {"x-amz-header": "value"}

    presigned_response = PresignedDownloadUrlResponse(
        url=presigned_url, headers=headers, file_size=file_size
    )

    download_chunk_calls = []

    def mock_download_chunk(**kwargs):
        download_chunk_calls.append((kwargs["range_start"], kwargs["range_end"]))

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.download_chunk",
        side_effect=mock_download_chunk,
    ):
        file_path = tmp_path / "large_file.bin"
        http_artifact_repo._multipart_download(
            presigned_response=presigned_response,
            remote_file_path=remote_file_path,
            local_path=str(file_path),
            file_size=file_size,
            chunk_size=chunk_size,
        )

    # Should have downloaded 3 chunks
    assert len(download_chunk_calls) == 3
    # Sort by range_start to verify ranges
    sorted_calls = sorted(download_chunk_calls, key=lambda x: x[0])
    assert sorted_calls[0] == (0, 99)
    assert sorted_calls[1] == (100, 199)
    assert sorted_calls[2] == (200, 249)


@pytest.mark.parametrize(
    ("ignore_tls", "expected_verify"),
    [
        (None, True),
        ("true", False),
        ("false", True),
    ],
)
def test_multipart_download_honors_s3_ignore_tls(
    http_artifact_repo, tmp_path, monkeypatch, ignore_tls, expected_verify
):
    if ignore_tls is not None:
        monkeypatch.setenv("MLFLOW_S3_IGNORE_TLS", ignore_tls)
    presigned_response = PresignedDownloadUrlResponse(
        url="https://s3.amazonaws.com/bucket/large_file.bin", headers={}, file_size=100
    )
    with mock.patch("mlflow.store.artifact.http_artifact_repo.download_chunk") as mock_download:
        file_path = tmp_path / "large_file.bin"
        http_artifact_repo._multipart_download(
            presigned_response=presigned_response,
            remote_file_path="large_file.bin",
            local_path=str(file_path),
            file_size=100,
            chunk_size=100,
        )
    mock_download.assert_called_once()
    assert mock_download.call_args.kwargs.get("verify") is expected_verify


def test_multipart_download_includes_chunk_errors_when_retries_exhausted(
    http_artifact_repo, tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR", "0")
    presigned_response = PresignedDownloadUrlResponse(
        url="https://s3.amazonaws.com/bucket/large_file.bin", headers={}, file_size=200
    )
    disk_full = OSError(28, "No space left on device")

    def mock_download_chunk(**kwargs):
        if kwargs["range_start"] == 100:
            raise disk_full

    file_path = tmp_path / "large_file.bin"
    with (
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.download_chunk",
            side_effect=mock_download_chunk,
        ) as mock_download,
        mock.patch.object(
            http_artifact_repo, "_get_presigned_download_url", return_value=presigned_response
        ) as mock_get_presigned,
        pytest.raises(
            MlflowException,
            match=r"chunk 1: OSError: \[Errno 28\] No space left on device",
        ) as exc_info,
    ):
        http_artifact_repo._multipart_download(
            presigned_response=presigned_response,
            remote_file_path="large_file.bin",
            local_path=str(file_path),
            file_size=200,
            chunk_size=100,
        )

    assert exc_info.value.__cause__ is disk_full
    assert mock_download.call_count == 3
    mock_get_presigned.assert_called_once()
    assert not file_path.exists()


@pytest.mark.parametrize("num_chunks", [2, 5, 6, 300])
def test_multipart_download_limits_and_sorts_chunk_errors(
    http_artifact_repo, tmp_path, monkeypatch, num_chunks
):
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR", "0")
    file_size = num_chunks * 100
    presigned_response = PresignedDownloadUrlResponse(
        url="https://s3.amazonaws.com/bucket/large_file.bin", headers={}, file_size=file_size
    )
    errors = [OSError(f"chunk {i} failed") for i in range(num_chunks)]

    def fail_chunk(**kwargs):
        raise errors[kwargs["range_start"] // 100]

    file_path = tmp_path / "large_file.bin"
    with (
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.download_chunk", side_effect=fail_chunk
        ) as mock_download,
        mock.patch(
            "mlflow.store.artifact.http_artifact_repo.as_completed",
            side_effect=lambda futures: sorted(
                futures, key=lambda future: futures[future].index, reverse=True
            ),
        ) as mock_as_completed,
        mock.patch.object(
            http_artifact_repo, "_get_presigned_download_url", return_value=presigned_response
        ) as mock_get_presigned,
        pytest.raises(MlflowException, match="after all retries exhausted") as exc_info,
    ):
        http_artifact_repo._multipart_download(
            presigned_response, "large_file.bin", str(file_path), file_size, 100
        )

    details = str(exc_info.value).split("Last error per chunk:\n")[1].splitlines()
    assert details[:5] == [
        f"- chunk {i}: OSError: chunk {i} failed" for i in range(min(num_chunks, 5))
    ]
    assert details[5:] == ([f"- ... and {num_chunks - 5} more chunk(s)"] if num_chunks > 5 else [])
    assert exc_info.value.__cause__ is errors[0]
    # `download_chunk` runs in worker threads, where `call_count += 1` can lose increments.
    # `call_args_list.append` is atomic, so its length is reliable.
    assert len(mock_download.call_args_list) == 2 * num_chunks
    assert mock_as_completed.call_count == 2
    mock_get_presigned.assert_called_once()
    assert not file_path.exists()


def test_get_presigned_download_url(http_artifact_repo):
    remote_file_path = "artifacts/model.pkl"
    expected_url = "https://s3.amazonaws.com/bucket/model.pkl?signature=abc"
    expected_headers = {"x-amz-header": "value"}
    expected_file_size = 12345

    with mock.patch(
        "mlflow.store.artifact.http_artifact_repo.http_request",
        return_value=MockResponse(
            {
                "url": expected_url,
                "headers": expected_headers,
                "file_size": expected_file_size,
            },
            200,
        ),
    ) as mock_request:
        response = http_artifact_repo._get_presigned_download_url(remote_file_path)

        assert response.url == expected_url
        assert response.headers == expected_headers
        assert response.file_size == expected_file_size

        # Verify correct endpoint was called (presigned is at API 2.0)
        endpoint = "/mlflow-artifacts"
        url, _ = http_artifact_repo.artifact_uri.split(endpoint, maxsplit=1)
        mock_request.assert_called_once_with(
            get_default_host_creds(url),
            f"/mlflow-artifacts/presigned/{remote_file_path}",
            "GET",
        )
