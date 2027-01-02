import pytest

from mlflow.environment_variables import MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES
from mlflow.exceptions import MlflowException
from mlflow.server.constants import (
    ARTIFACT_ROOT_ENV_VAR,
    ARTIFACTS_DESTINATION_ENV_VAR,
    SERVE_ARTIFACTS_ENV_VAR,
)
from mlflow.store.artifact.host_policy import (
    _SERVER_ARTIFACT_ROOT_ENV_VAR,
    _SERVER_ARTIFACTS_DESTINATION_ENV_VAR,
    _SERVER_SERVE_ARTIFACTS_ENV_VAR,
    enforce_server_artifact_uri_host_policy,
    host_addressed_uri_targets,
    rejected_host_addressed_scheme,
)


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("s3://bucket/path", None),
        ("file:///tmp/mlruns", None),
        ("/tmp/mlruns", None),
        ("mlflow-artifacts:/experiments/1", None),
        # An empty authority resolves against the tracking server itself, like the form above.
        ("mlflow-artifacts:///experiments/1", None),
        # A port with no host is an authority, so it is a (never trusted) target, not "self".
        ("mlflow-artifacts://:5000/experiments/1", {("http", "", 5000)}),
        ("ftp://host/pub", {("ftp", "host", 21)}),
        ("ftp://user:pw@HOST:2121/pub", {("ftp", "host", 2121)}),
        ("sftp://host/data", {("sftp", "host", 22)}),
        ("hdfs://namenode:8020/mlflow", {("hdfs", "namenode", 8020)}),
        ("hdfs://namenode/mlflow", {("hdfs", "namenode", None)}),
        ("viewfs://namenode:8020/mlflow", {("hdfs", "namenode", 8020)}),
        ("http://host/api", {("http", "host", 80)}),
        ("http://host:80/api", {("http", "host", 80)}),
        ("https://host/api", {("http", "host", 443)}),
        ("mlflow-artifacts://host:5000/exp", {("http", "host", 5000)}),
        ("mlflow-artifacts://host/exp", {("http", "host", 80), ("http", "host", 443)}),
        ("ftp:///pub", {("ftp", "", 21)}),
        ("hdfs:///mlflow", {("hdfs", "", None)}),
        (
            "r2://bucket@acct.r2.cloudflarestorage.com/x",
            {("r2", "acct.r2.cloudflarestorage.com", 443)},
        ),
        (
            "b2://bucket@s3.us-west-004.backblazeb2.com/x",
            {("b2", "s3.us-west-004.backblazeb2.com", 443)},
        ),
        ("abfss://fs@acct.dfs.core.windows.net/x", {("abfss", "acct.dfs.core.windows.net", 443)}),
        ("wasbs://container@acct.blob.core.windows.net/x", None),
        ("s3://bucket/x", None),
    ],
)
def test_host_addressed_uri_targets(uri, expected):
    assert host_addressed_uri_targets(uri) == expected


@pytest.mark.parametrize(
    "uri",
    [
        "http://evil.example\\@trusted.example:5000/api",
        "http://trusted.example:5000 /api",
        "http://trusted.example:notaport/api",
    ],
)
def test_malformed_authority_is_never_trusted(monkeypatch, uri):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, "http://trusted.example:5000/root")
    assert {t[0] for t in host_addressed_uri_targets(uri)} == {"malformed"}
    assert rejected_host_addressed_scheme(uri) == "http"


@pytest.mark.parametrize(
    ("trusted", "uri"),
    [
        ("hdfs://namenode:8020/mlflow", "hdfs://NAMENODE:8020/other"),
        ("hdfs://namenode:8020/mlflow", "viewfs://namenode:8020/other"),
        ("hdfs:///mlflow", "hdfs:///other"),
        ("http://artifacts/root", "http://artifacts:80/root/x"),
        ("https://artifacts/root", "https://artifacts:443/root/x"),
        (
            "mlflow-artifacts://artifacts:5000",
            "http://artifacts:5000/api/2.0/mlflow-artifacts/artifacts/x",
        ),
        ("sftp://svc@sftp-host/data", "sftp://other@sftp-host:22/data/x"),
        # A portless `mlflow-artifacts://host` resolves to the tracking transport's port, so it
        # matches the configured root on either well-known HTTP port and vice versa.
        ("http://artifacts/root", "mlflow-artifacts://artifacts/root/x"),
        ("https://artifacts/root", "mlflow-artifacts://artifacts/root/x"),
        ("mlflow-artifacts://artifacts", "http://artifacts/api/2.0/mlflow-artifacts/artifacts/x"),
        ("mlflow-artifacts://artifacts", "https://artifacts/api/2.0/mlflow-artifacts/artifacts/x"),
        ("mlflow-artifacts://artifacts", "mlflow-artifacts://ARTIFACTS/x"),
        (
            "r2://mlflow@acct.r2.cloudflarestorage.com/root",
            "r2://other@acct.r2.cloudflarestorage.com/x",
        ),
        ("abfss://fs@acct.dfs.core.windows.net/root", "abfss://other@acct.dfs.core.windows.net/x"),
    ],
)
def test_locations_on_trusted_hosts_are_accepted(monkeypatch, trusted, uri):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, trusted)
    assert rejected_host_addressed_scheme(uri) is None


@pytest.mark.parametrize(
    ("trusted", "uri", "scheme"),
    [
        ("hdfs://namenode:8020/mlflow", "hdfs://other:8020/x", "hdfs"),
        ("hdfs://namenode:8020/mlflow", "hdfs://namenode:9000/x", "hdfs"),
        ("hdfs://namenode:8020/mlflow", "hdfs://namenode/x", "hdfs"),
        ("hdfs://namenode:8020/mlflow", "ftp://namenode:8020/x", "ftp"),
        ("hdfs://namenode:8020/mlflow", "ftp:///pub", "ftp"),
        ("https://artifacts/root", "http://artifacts/root/x", "http"),
        ("http://artifacts/root", "http://artifacts:8080/root/x", "http"),
        ("mlflow-artifacts:/", "mlflow-artifacts://other:5000/x", "mlflow-artifacts"),
        ("mlflow-artifacts://artifacts:5000", "mlflow-artifacts://artifacts/x", "mlflow-artifacts"),
        ("mlflow-artifacts://artifacts", "http://artifacts:5000/x", "http"),
        ("http://artifacts/root", "mlflow-artifacts://other/root/x", "mlflow-artifacts"),
        ("r2://mlflow@acct.r2.cloudflarestorage.com/root", "r2://mlflow@evil.example/x", "r2"),
        ("b2://mlflow@s3.us-west-004.backblazeb2.com/root", "b2://mlflow@evil.example/x", "b2"),
        ("abfss://fs@acct.dfs.core.windows.net/root", "abfss://fs@acct.evil.example/x", "abfss"),
        # The trusted name appears only as userinfo; the host actually contacted is `evil.example`.
        ("http://trusted.example/root", "http://trusted.example@evil.example/root", "http"),
        (
            "r2://mlflow@acct.r2.cloudflarestorage.com/root",
            "r2://acct.r2.cloudflarestorage.com@evil.example/x",
            "r2",
        ),
    ],
)
def test_locations_on_other_hosts_are_rejected(monkeypatch, trusted, uri, scheme):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, trusted)
    assert rejected_host_addressed_scheme(uri) == scheme


def test_artifacts_destination_host_is_trusted(monkeypatch):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, "mlflow-artifacts:/")
    monkeypatch.setenv(_SERVER_ARTIFACTS_DESTINATION_ENV_VAR, "hdfs://namenode:8020/mlflow")
    assert rejected_host_addressed_scheme("hdfs://namenode:8020/mlflow/1/run") is None
    assert rejected_host_addressed_scheme("hdfs://other:8020/mlflow") == "hdfs"


def test_allowed_schemes_env_var_is_case_insensitive(monkeypatch):
    monkeypatch.setenv(MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES.name, "HDFS, sftp")
    assert rejected_host_addressed_scheme("hdfs://other/x") is None
    assert rejected_host_addressed_scheme("sftp://other/x") is None
    assert rejected_host_addressed_scheme("ftp://other/x") == "ftp"


def test_marker_env_vars_match_server_constants():
    # The policy cannot import `mlflow.server.constants`; a rename there must not silently turn
    # the registry-level enforcement or `TracingClient`'s in-server artifact resolution off.
    assert _SERVER_ARTIFACT_ROOT_ENV_VAR == ARTIFACT_ROOT_ENV_VAR
    assert _SERVER_ARTIFACTS_DESTINATION_ENV_VAR == ARTIFACTS_DESTINATION_ENV_VAR
    assert _SERVER_SERVE_ARTIFACTS_ENV_VAR == SERVE_ARTIFACTS_ENV_VAR


def test_enforcement_only_applies_in_tracking_server_processes(monkeypatch):
    monkeypatch.delenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, raising=False)
    enforce_server_artifact_uri_host_policy("ftp://other/x")

    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, "./mlruns")
    with pytest.raises(MlflowException, match="does not connect to artifact location"):
        enforce_server_artifact_uri_host_policy("ftp://other/x")
    enforce_server_artifact_uri_host_policy("s3://bucket/x")


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr("mlflow.store.artifact.host_policy.is_windows", lambda: True)
    monkeypatch.setattr("mlflow.utils.file_utils.is_windows", lambda: True)


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("\\\\FileServer\\share\\mlruns", {("unc", "fileserver", None)}),
        ("//fileserver/share/mlruns", {("unc", "fileserver", None)}),
        ("\\/fileserver\\share", {("unc", "fileserver", None)}),
        ("file://fileserver/share/mlruns", {("unc", "fileserver", None)}),
        ("file:////fileserver/share/mlruns", {("unc", "fileserver", None)}),
        ("file://localhost.example.com/share", {("unc", "localhost.example.com", None)}),
        ("\\\\\\share\\mlruns", {("malformed", "", None)}),
        (r"\\?\UNC\FileServer\share", {("unc", "fileserver", None)}),
        (r"\\?\unc\fileserver\share/0", {("unc", "fileserver", None)}),
        (r"\\?\UNC\fileserver\..\example.com\share", {("malformed", "?", None)}),
        ("//?/UNC/fileserver/../example.com/share", {("malformed", "?", None)}),
        (r"\\?\UNC\\example.com\share", {("malformed", "", None)}),
        (r"\\?\UNC", {("malformed", "", None)}),
        (r"\\?\C:\mlruns", {("malformed", "?", None)}),
        ("\\\\.\\pipe\\name", {("malformed", ".", None)}),
        ("\\??\\UNC\\fileserver\\share", {("malformed", "??", None)}),
        ("/??/UNC/fileserver/share", {("malformed", "??", None)}),
        ("file:///%3F%3F/UNC/fileserver/share", {("malformed", "??", None)}),
        ("file:///a/../%3F%3F/UNC/fileserver/share", {("malformed", "??", None)}),
        ("/a/..//??/UNC/fileserver/share", {("malformed", "??", None)}),
        (r"\.\??\UNC\fileserver\share", {("malformed", "??", None)}),
        ("C:\\mlruns", None),
        ("C:/mlruns", None),
        ("file:///C:/mlruns", None),
        ("\\mlruns", None),
        ("/mlruns", None),
        ("mlruns", None),
    ],
)
def test_windows_unc_paths_are_host_addressed(windows, uri, expected):
    assert host_addressed_uri_targets(uri) == expected


@pytest.mark.parametrize(
    "uri", ["\\\\fileserver\\share\\mlruns", "//fileserver/share/mlruns", "file:////fileserver/x"]
)
def test_unc_like_paths_are_local_outside_windows(monkeypatch, uri):
    monkeypatch.setattr("mlflow.store.artifact.host_policy.is_windows", lambda: False)
    assert host_addressed_uri_targets(uri) is None
    assert rejected_host_addressed_scheme(uri) is None


@pytest.mark.parametrize(
    "uri",
    [
        "\\\\FILESERVER\\share\\mlruns\\1",
        "//fileserver/share/mlruns/1",
        "file://fileserver/share/mlruns/1",
        "\\\\fileserver\\other-share\\x",
    ],
)
def test_unc_paths_on_trusted_host_are_accepted(windows, monkeypatch, uri):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, "\\\\fileserver\\share\\mlruns")
    assert rejected_host_addressed_scheme(uri) is None


@pytest.mark.parametrize(
    "uri",
    [
        "\\\\fileserver.example.com\\share\\mlruns",
        "\\\\example.com\\fileserver\\share",
        "//example.com/share/mlruns",
        "file://example.com/share/mlruns",
        "file:////example.com/share/mlruns",
        "\\\\?\\UNC\\example.com\\share\\mlruns",
        "\\\\?\\UNC\\fileserver\\..\\example.com\\share",
        "\\??\\UNC\\fileserver\\share\\mlruns",
        "file:///%3F%3F/UNC/example.com/share",
    ],
)
def test_unc_paths_on_other_hosts_are_rejected(windows, monkeypatch, uri):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, "\\\\fileserver\\share\\mlruns")
    assert rejected_host_addressed_scheme(uri) == "unc"


@pytest.mark.parametrize(
    "env_var", [_SERVER_ARTIFACT_ROOT_ENV_VAR, _SERVER_ARTIFACTS_DESTINATION_ENV_VAR]
)
@pytest.mark.parametrize(
    ("root", "uri"),
    [
        (r"\\?\UNC\fileserver\share", r"\\?\UNC\example.com\share"),
        (r"\\.\UNC\fileserver\share", r"\\.\UNC\example.com\share"),
        (r"\??\UNC\fileserver\share", r"\??\UNC\example.com\share"),
        (r"\\?\C:\mlruns", r"\\?\UNC\example.com\share"),
    ],
)
def test_device_path_root_does_not_trust_other_hosts(windows, monkeypatch, env_var, root, uri):
    monkeypatch.setenv(env_var, root)
    assert rejected_host_addressed_scheme(uri) == "unc"


@pytest.mark.parametrize("root", [r"\\fileserver\share", r"\\?\UNC\fileserver\share"])
@pytest.mark.parametrize("uri", [r"\\fileserver\share/0", r"\\?\UNC\fileserver\share/0"])
def test_extended_length_unc_path_matches_plain_unc_path(windows, monkeypatch, root, uri):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, root)
    assert rejected_host_addressed_scheme(uri) is None


@pytest.mark.parametrize(
    "root", ["\\\\fileserver\\share\\mlruns", "\\\\fileserver\\share\\mlruns/"]
)
def test_escaped_unc_root_is_accepted(windows, monkeypatch, root):
    # Databases created before the default experiment's location was bound as a parameter store it
    # with every backslash doubled.
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, root)
    escaped = r"\\\\fileserver\\share\\mlruns"
    assert rejected_host_addressed_scheme(f"{escaped}/0") is None
    assert rejected_host_addressed_scheme(f"{escaped}/0/abc/artifacts") is None
    assert rejected_host_addressed_scheme(f"{escaped}-other/0") == "unc"
    assert rejected_host_addressed_scheme(f"{escaped}/../../../example.com/share") == "unc"
    assert rejected_host_addressed_scheme(rf"{escaped}/0\..\..\example.com") == "unc"
    assert rejected_host_addressed_scheme(r"\\\\example.com\\share\\mlruns/0") == "unc"


@pytest.mark.parametrize("root", ["./mlruns", "mlruns", "file:mlruns"])
def test_relative_root_trusts_unc_working_directory(windows, monkeypatch, root):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, root)
    # Restore `os.getcwd` before a failure propagates, because pytest calls it to report one.
    with monkeypatch.context() as m:
        m.setattr("mlflow.store.artifact.host_policy.os.getcwd", lambda: r"\\fileserver\share\work")
        assert rejected_host_addressed_scheme("artifact-data") is None
        assert rejected_host_addressed_scheme("file:////fileserver/share/work/mlruns/0") is None
        assert rejected_host_addressed_scheme("file:////example.com/share/work/mlruns/0") == "unc"


@pytest.mark.parametrize(
    ("cwd", "expected"), [(r"\\example.com\share\work", "unc"), (r"C:\work", None)]
)
@pytest.mark.parametrize("uri", ["artifact-data", "file:artifact-data", r"\artifact-data"])
def test_relative_path_is_classified_by_working_directory(windows, monkeypatch, uri, cwd, expected):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, r"C:\mlruns")
    with monkeypatch.context() as m:
        m.setattr("mlflow.store.artifact.host_policy.os.getcwd", lambda: cwd)
        assert rejected_host_addressed_scheme(uri) == expected
        assert rejected_host_addressed_scheme(r"C:\mlruns\0") is None


def test_unc_paths_rejected_with_local_artifact_root(windows, monkeypatch):
    monkeypatch.setenv(_SERVER_ARTIFACT_ROOT_ENV_VAR, "C:\\mlruns")
    assert rejected_host_addressed_scheme("C:\\other\\mlruns") is None
    assert rejected_host_addressed_scheme("\\\\example.com\\share") == "unc"
    with pytest.raises(MlflowException, match="does not connect to artifact location"):
        enforce_server_artifact_uri_host_policy("//example.com/share/1/abc/artifacts")


def test_unc_paths_allowed_by_env_var(windows, monkeypatch):
    monkeypatch.setenv(MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES.name, "UNC")
    assert rejected_host_addressed_scheme("\\\\example.com\\share") is None
    assert rejected_host_addressed_scheme("ftp://example.com/x") == "ftp"
