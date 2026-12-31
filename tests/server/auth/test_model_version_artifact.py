import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import urlsplit

import boto3
import pytest
import requests
from moto.server import ThreadedMotoServer

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.environment_variables import MLFLOW_ALLOW_FILE_STORE, MLFLOW_FLASK_SERVER_SECRET_KEY
from mlflow.exceptions import MlflowException
from mlflow.server import auth as auth_module
from mlflow.server.constants import ARTIFACT_ROOT_ENV_VAR
from mlflow.store._unity_catalog.registry.rest_store import UcModelRegistryStore
from mlflow.store._unity_catalog.registry.uc_oss_rest_store import UnityCatalogOssStore
from mlflow.store.model_registry.file_store import FileStore
from mlflow.store.model_registry.rest_store import RestStore
from mlflow.store.model_registry.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore as SqlAlchemyTrackingStore
from mlflow.utils.file_utils import local_file_uri_to_path

from tests.server.auth.auth_test_utils import (
    ADMIN_PASSWORD,
    ADMIN_USERNAME,
    User,
    create_user,
    grant_role_permission,
)
from tests.server.auth.test_auth import _isolate_auth_config
from tests.tracking.integration_test_utils import _init_server

ADMIN = (ADMIN_USERNAME, ADMIN_PASSWORD)
EXTERNAL = "s3://external/dir"
PROXY = "/api/2.0/mlflow-artifacts/artifacts"


@contextmanager
def _auth_server(tmp_path, artifact_root, extra_env=None):
    extra_env = _isolate_auth_config(
        {"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini", **(extra_env or {})},
        tmp_path,
    )
    extra_env[MLFLOW_FLASK_SERVER_SECRET_KEY.name] = "my-secret-key"
    with _init_server(
        backend_uri=f"sqlite:///{tmp_path.joinpath('mlflow.db').as_posix()}",
        root_artifact_uri=artifact_root,
        extra_env=extra_env,
        app="mlflow.server.auth:create_app",
        server_type="flask",
    ) as url:
        yield url


def _request(url, user, version, path="MLmodel", presigned=False):
    params = {"name": version.name, "version": version.version, "path": path}
    if presigned:
        params["presigned"] = "true"
    return requests.get(f"{url}/model-versions/get-artifact", params=params, auth=user)


def _stream(url, user, version, path="MLmodel"):
    """The streamed content, or the status code when the server doesn't return any."""
    response = _request(url, user, version, path)
    return response.text if response.status_code == 200 else response.status_code


def _presigned(url, user, version, path="MLmodel"):
    """The content behind the presigned URL, or the status code when there is none."""
    response = _request(url, user, version, path, presigned=True)
    if response.status_code != 200:
        return response.status_code
    signed = requests.get(response.json()["url"], headers=response.json().get("headers"))
    return signed.text if signed.status_code == 200 else signed.status_code


def _both(url, user, version, path="MLmodel"):
    return _stream(url, user, version, path), _presigned(url, user, version, path)


@pytest.fixture(scope="module")
def s3_server(tmp_path_factory):
    """
    A server whose artifacts are on S3, with registered models "model" and "copies", and users:

    owner:   has everything in the experiments "shared" and "private"
    reader:  can only read registered models
    member:  can also read the experiment "shared"
    denied:  like `member`, but is denied logged models
    """
    tmp_path = tmp_path_factory.mktemp("s3_server")
    moto_server = ThreadedMotoServer(port=0)
    moto_server.start()
    with pytest.MonkeyPatch.context() as monkeypatch:
        endpoint = f"http://127.0.0.1:{moto_server._server.server_port}"
        env = {
            "AWS_ACCESS_KEY_ID": "test",
            "AWS_SECRET_ACCESS_KEY": "test",
            "AWS_DEFAULT_REGION": "us-east-1",
            "MLFLOW_S3_ENDPOINT_URL": endpoint,
        }
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        s3 = boto3.client("s3", endpoint_url=endpoint)

        def put(uri, body):
            bucket, key = uri.removeprefix("s3://").split("/", 1)
            s3.put_object(Bucket=bucket, Key=key, Body=body.encode())

        for bucket in ("root", "external"):
            s3.create_bucket(Bucket=bucket)
        put(f"{EXTERNAL}/MLmodel", "external")

        try:
            with _auth_server(tmp_path, "s3://root/experiments", env) as url:
                yield _create_versions(url, tmp_path, monkeypatch, put)
        finally:
            moto_server.stop()
            mlflow.set_tracking_uri(None)


def _create_versions(url, tmp_path, monkeypatch, put):
    client = MlflowClient(url)
    owner, reader, member, denied = (create_user(url) for _ in range(4))

    def log_model(experiment_id, name, run_id):
        model = client.create_logged_model(experiment_id, name=name, source_run_id=run_id)
        put(f"{model.artifact_location}/MLmodel", name)
        return model

    with User(*owner, monkeypatch):
        shared, private = (client.create_experiment(name) for name in ("shared", "private"))
        run, private_run = (client.create_run(e).info for e in (shared, private))
        put(f"{run.artifact_uri}/dir/MLmodel", "run file")
        put(f"{private_run.artifact_uri}/dir/MLmodel", "private run file")
        put(f"{run.artifact_uri}/my model/MLmodel", "decoded path")
        put(f"{run.artifact_uri}/my%20model/MLmodel", "literal path")
        put(f"{run.artifact_uri}-other/MLmodel", "sibling")
        encoded_root = run.artifact_uri.replace(f"/{shared}/", f"/%3{shared}/")
        put(f"{encoded_root}/MLmodel", "encoded alias")

        model = log_model(shared, "logged", run.run_id)
        no_run_model = log_model(shared, "no run", None)
        # In the shared experiment, but produced by the private run, and the other way around
        model_of_private_run = log_model(shared, "of private run", private_run.run_id)
        private_model_of_run = log_model(private, "private_model", run.run_id)
        private_model = log_model(private, "private", private_run.run_id)
        # A run folder and a logged model with the same name
        same_name = log_model(shared, "same_name", run.run_id)
        put(f"{run.artifact_uri}/same_name/both", "run copy")
        put(f"{same_name.artifact_location}/both", "model copy")
        put(f"{run.artifact_uri}/same_name/run_only", "run only")
        put(f"{same_name.artifact_location}/model_only", "model only")

        client.create_registered_model("model")
        client.create_registered_model("copies")
        run_id = run.run_id
        model_id = model.model_id

        def create(source, run_id=None, model_id=None):
            return client.create_model_version("model", source, run_id, model_id=model_id)

        versions = {
            "run path": create(f"{run.artifact_uri}/dir", run_id),
            "runs:/ folder": create(f"runs:/{run_id}/dir", run_id),
            "runs:/ root": create(f"runs:/{run_id}", run_id),
            "runs:/ logged model": create(f"runs:/{run_id}/logged", run_id),
            "runs:/ same name": create(f"runs:/{run_id}/same_name", run_id),
            "runs:/ encoded": create(f"runs:/{run_id}/my%20model", run_id),
            "runs:/ decoded": create(f"runs:/{run_id}/my model", run_id),
            "runs:/ private model": create(f"runs:/{run_id}/private_model", run_id),
            "models:/ ID": create(f"models:/{model_id}", run_id, model_id=model_id),
            "models:/ ID, no run": create(
                f"models:/{no_run_model.model_id}", model_id=no_run_model.model_id
            ),
            "logged model path": create(model.artifact_location, model_id=model_id),
            "logged model path, no run": create(
                no_run_model.artifact_location, model_id=no_run_model.model_id
            ),
            "external": create(EXTERNAL),
            "external, with run": create(EXTERNAL, run_id),
            "sibling of run root": create(f"{run.artifact_uri}-other", run_id),
            "encoded alias of run root": create(encoded_root, run_id),
            "private model, with run": create(private_model_of_run.artifact_location, run_id),
            "logged model path, other run": create(model.artifact_location, private_run.run_id),
            "model of other run, same experiment": create(
                model_of_private_run.artifact_location, run_id
            ),
        }
        for name in ("run path", "runs:/ folder", "models:/ ID", "models:/ ID, no run"):
            source = f"models:/model/{versions[name].version}"
            versions[f"copy of {name}"] = client.copy_model_version(source, "copies")
        source = f"models:/copies/{versions['copy of models:/ ID'].version}"
        versions["copy of a copy"] = client.copy_model_version(source, "copies")

    # Sources the API refuses today, but which an older server may have stored
    store = SqlAlchemyStore(f"sqlite:///{tmp_path.joinpath('mlflow.db').as_posix()}")
    for name, source in {
        "runs:/ of another run": f"runs:/{private_run.run_id}/dir",
        "runs:/ with a host": f"runs://profile@databricks/{run_id}/dir",
        "empty source": "",
    }.items():
        versions[name] = store.create_model_version("model", source, run_id)

    for user in (reader, member, denied):
        for name in ("model", "copies"):
            grant_role_permission(url, user[0], "registered_model", name, "READ")
    for user in (member, denied):
        grant_role_permission(url, user[0], "experiment", shared, "READ")
    grant_role_permission(url, denied[0], "logged_model", "*", "DENY")

    return SimpleNamespace(
        put=put,
        url=url,
        backend_uri=store.db_uri,
        shared=shared,
        private=private,
        client=client,
        users={"owner": owner, "reader": reader, "member": member, "denied": denied},
        versions=versions,
        run=run,
        private_run=private_run,
        model_of_private_run=model_of_private_run,
        private_model=private_model,
    )


@pytest.mark.parametrize("user", ["owner", "reader"])
@pytest.mark.parametrize(
    ("version", "content"),
    [
        ("run path", "run file"),
        ("runs:/ folder", "run file"),
        ("models:/ ID", "logged"),
        ("models:/ ID, no run", "no run"),
        ("logged model path", "logged"),
        ("copy of run path", "run file"),
        ("copy of runs:/ folder", "run file"),
        ("copy of models:/ ID", "logged"),
        ("copy of a copy", "logged"),
    ],
)
def test_versions_from_runs_and_logged_models_download(s3_server, user, version, content):
    result = _both(s3_server.url, s3_server.users[user], s3_server.versions[version])
    assert result == (content, content)


@pytest.mark.parametrize("user", ["owner", "reader"])
@pytest.mark.parametrize(
    "version",
    [
        "external",
        "external, with run",
        "sibling of run root",
        "encoded alias of run root",
        "private model, with run",
        "logged model path, other run",
        "model of other run, same experiment",
        "logged model path, no run",
        "copy of models:/ ID, no run",
        "runs:/ of another run",
        "runs:/ with a host",
        "empty source",
    ],
)
def test_versions_outside_recorded_run_and_model_are_refused(s3_server, user, version):
    result = _both(s3_server.url, s3_server.users[user], s3_server.versions[version])
    assert result == (403, 403)


@pytest.mark.parametrize("user", ["owner", "reader"])
@pytest.mark.parametrize(
    ("version", "path", "streamed", "presigned"),
    [
        # Signing decodes the path and reads only the run's folder
        ("runs:/ encoded", "MLmodel", "literal path", "decoded path"),
        ("runs:/ decoded", "MLmodel", "decoded path", "decoded path"),
        ("runs:/ logged model", "MLmodel", "logged", 404),
        ("runs:/ root", "logged/MLmodel", "logged", 404),
        ("runs:/ root", "dir/MLmodel", "run file", "run file"),
        # The copy that is streamed depends on how much of the path is in the source
        ("runs:/ same name", "both", "run copy", "run copy"),
        ("runs:/ root", "same_name/both", "model copy", "run copy"),
        ("runs:/ same name", "run_only", "run only", "run only"),
        ("runs:/ root", "same_name/run_only", "run only", "run only"),
        ("runs:/ same name", "model_only", "model only", 404),
        ("runs:/ root", "same_name/model_only", "model only", 404),
        # A logged model in another experiment is not part of the run
        ("runs:/ private model", "MLmodel", 404, 404),
        ("runs:/ root", "private_model/MLmodel", 404, 404),
    ],
)
def test_runs_source_resolution(s3_server, user, version, path, streamed, presigned):
    result = _both(s3_server.url, s3_server.users[user], s3_server.versions[version], path)
    assert result == (streamed, presigned)


@pytest.mark.parametrize(
    ("version", "path", "expected"),
    [
        # Registering this version required READ on the logged model
        ("models:/ ID", "MLmodel", ("logged", "logged")),
        ("logged model path", "MLmodel", (403, 403)),
        ("copy of models:/ ID", "MLmodel", (403, 403)),
        ("run path", "MLmodel", ("run file", "run file")),
        # Only the run's own files are left of a `runs:/` source
        ("runs:/ same name", "both", ("run copy", "run copy")),
        ("runs:/ root", "same_name/both", ("run copy", "run copy")),
        ("runs:/ same name", "model_only", (404, 404)),
        ("runs:/ root", "same_name/model_only", (404, 404)),
    ],
)
def test_logged_model_denial_applies_to_versions(s3_server, version, path, expected):
    denied = s3_server.users["denied"]
    assert _both(s3_server.url, denied, s3_server.versions[version], path) == expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [("logged model path", (403, 403)), ("runs:/ logged model", (404, 404))],
)
def test_logged_model_denial_applies_to_own_versions(s3_server, monkeypatch, version, expected):
    client = s3_server.client
    denied = s3_server.users["denied"]
    model_id = s3_server.versions["models:/ ID"].source.removeprefix("models:/")
    source = s3_server.versions[version].source
    name = f"own {expected[0]}"
    with User(*denied, monkeypatch):
        client.create_registered_model(name)
        own_version = client.create_model_version(name, source, s3_server.run.run_id)
        with pytest.raises(MlflowException, match="Permission denied"):
            client.create_model_version(name, source, model_id=model_id)
    assert _both(s3_server.url, denied, own_version) == expected


@pytest.fixture(scope="module")
def purged_run(s3_server):
    """A run permanently deleted with `mlflow gc`: two of its models, and versions recording it."""
    client = s3_server.client
    with pytest.MonkeyPatch.context() as monkeypatch, User(*s3_server.users["owner"], monkeypatch):
        run = client.create_run(s3_server.shared).info
        run_id = run.run_id
        s3_server.put(f"{run.artifact_uri}/dir/MLmodel", "purged run file")
        model = client.create_logged_model(s3_server.shared, name="kept", source_run_id=run_id)
        s3_server.put(f"{model.artifact_location}/MLmodel", "kept model")
        private_model = client.create_logged_model(s3_server.private, source_run_id=run_id)
        missing_model = model.artifact_location.replace(model.model_id, f"m-{'0' * 32}")
        s3_server.put(f"{missing_model}/MLmodel", "missing model")

        def create(source, model_id=None):
            return client.create_model_version("model", source, run_id, model_id=model_id)

        by_id = create(f"models:/{model.model_id}", model.model_id)
        versions = {
            "logged model path": create(model.artifact_location, model.model_id),
            "promoted copy": client.copy_model_version(f"models:/model/{by_id.version}", "copies"),
            "model of other run": create(s3_server.model_of_private_run.artifact_location),
            "missing model": create(missing_model),
            "run path": create(f"{run.artifact_uri}/dir"),
            "runs:/ folder": create(f"runs:/{run_id}/dir"),
            "runs:/ logged model": create(f"runs:/{run_id}/other"),
        }
        client.delete_run(run_id)
    uri = s3_server.backend_uri
    gc = [sys.executable, "-m", "mlflow", "gc", "--backend-store-uri", uri, "--tracking-uri", uri]
    subprocess.check_call([*gc, "--run-ids", run_id])
    with pytest.raises(MlflowException, match="not found"):
        SqlAlchemyTrackingStore(uri, "s3://root").get_run(run_id)
    return SimpleNamespace(model=model, private_model=private_model, versions=versions)


@pytest.mark.parametrize(
    ("user", "version", "expected"),
    [
        ("reader", "logged model path", "kept model"),
        ("reader", "promoted copy", "kept model"),
        ("denied", "logged model path", 403),
        ("denied", "promoted copy", 403),
        ("reader", "model of other run", 403),
        ("reader", "missing model", 403),
        ("reader", "run path", 403),
        ("reader", "runs:/ folder", 403),
        ("reader", "runs:/ logged model", 403),
    ],
)
def test_versions_of_purged_run(s3_server, purged_run, user, version, expected):
    result = _both(s3_server.url, s3_server.users[user], purged_run.versions[version])
    assert result == (expected, expected)


def test_registration_with_model_of_purged_run(s3_server, purged_run, monkeypatch):
    # The caller can read the model, but not the run's other model
    client = s3_server.client
    model = purged_run.model
    member = s3_server.users["member"]
    with User(*member, monkeypatch):
        client.create_registered_model("purged run")
        version = client.create_model_version(
            "purged run", model.artifact_location, model_id=model.model_id
        )
        with pytest.raises(MlflowException, match="Permission denied"):
            client.create_model_version(
                "purged run", purged_run.private_model.artifact_location, model_id=model.model_id
            )
    assert _both(s3_server.url, member, version) == ("kept model", "kept model")


def test_admin_downloads_external_source(s3_server):
    result = _both(s3_server.url, ADMIN, s3_server.versions["external"])
    assert result == ("external", "external")


def test_missing_version_is_not_found(s3_server):
    version = SimpleNamespace(name="model", version="999")
    assert _both(s3_server.url, s3_server.users["reader"], version) == (404, 404)


@pytest.mark.parametrize(
    ("source", "allowed"),
    [
        ("{private_run.artifact_uri}/dir", False),
        # Another logged model of that run
        ("{private_model.artifact_location}", False),
        ("{model_of_private_run.artifact_location}", True),
        ("models:/{model_of_private_run.model_id}", True),
        ("{run.artifact_uri}/dir", True),
        (EXTERNAL, True),
    ],
)
def test_registration_requires_read_on_run_taken_from_model(
    s3_server, monkeypatch, request, source, allowed
):
    # The caller can read the model, but not the run it came from
    name = f"registration {request.node.callspec.indices['source']}"
    model_id = s3_server.model_of_private_run.model_id
    source = source.format(**vars(s3_server))
    with User(*s3_server.users["member"], monkeypatch):
        s3_server.client.create_registered_model(name)
        if allowed:
            s3_server.client.create_model_version(name, source, model_id=model_id)
        else:
            with pytest.raises(MlflowException, match="Permission denied"):
                s3_server.client.create_model_version(name, source, model_id=model_id)


def test_versions_of_deleted_logged_model_download(tmp_path, monkeypatch):
    with _auth_server(tmp_path, tmp_path.joinpath("artifacts").as_uri()) as url:
        client = MlflowClient(url)
        owner = create_user(url)
        tmp_path.joinpath("MLmodel").write_text("logged")
        with User(*owner, monkeypatch):
            experiment_id = client.create_experiment("experiment")
            run_id = client.create_run(experiment_id).info.run_id
            model = client.create_logged_model(experiment_id, source_run_id=run_id)
            client.log_model_artifact(model.model_id, str(tmp_path / "MLmodel"))
            client.create_registered_model("model")
            by_id = client.create_model_version(
                "model", f"models:/{model.model_id}", run_id, model_id=model.model_id
            )
            encoded = client.create_model_version(
                "model", model.artifact_location.replace("/m-", "/%6D-"), model_id=model.model_id
            )
            copy = client.copy_model_version("models:/model/1", "copies")
            client.delete_logged_model(model.model_id)
        versions = (by_id, encoded, copy)
        assert [_stream(url, owner, version) for version in versions] == ["logged"] * 3


def test_run_folder_linked_outside_the_run_is_refused(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.joinpath("MLmodel").write_text("outside")
    with _auth_server(tmp_path, tmp_path.joinpath("artifacts").as_uri()) as url:
        client = MlflowClient(url)
        owner = create_user(url)
        with User(*owner, monkeypatch):
            run = client.create_run(client.create_experiment("experiment")).info
            client.log_artifact(run.run_id, str(outside / "MLmodel"), "dir")
            Path(local_file_uri_to_path(run.artifact_uri), "linked").symlink_to(outside)
            client.create_registered_model("model")
            folder, linked = (
                client.create_model_version("model", f"runs:/{run.run_id}/{path}", run.run_id)
                for path in ("dir", "linked")
            )
        assert _stream(url, owner, folder) == "outside"
        assert _stream(url, owner, linked) == 403


def test_versions_download_with_proxied_artifacts(tmp_path, monkeypatch):
    env = {
        "_MLFLOW_SERVER_SERVE_ARTIFACTS": "true",
        "_MLFLOW_SERVER_ARTIFACT_DESTINATION": str(tmp_path / "artifacts"),
    }
    tmp_path.joinpath("MLmodel").write_text("content")
    with _auth_server(tmp_path, "mlflow-artifacts:/", env) as url:
        client = MlflowClient(url)
        owner = create_user(url)
        # Uploads through the server need the tracking URI
        monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
        with User(*owner, monkeypatch):
            experiment_id = client.create_experiment("experiment")
            run = client.create_run(experiment_id).info
            client.log_artifact(run.run_id, str(tmp_path / "MLmodel"), "dir")
            model = client.create_logged_model(experiment_id, source_run_id=run.run_id)
            client.log_model_artifact(model.model_id, str(tmp_path / "MLmodel"))
            client.create_registered_model("model")
            versions = [
                client.create_model_version("model", f"{run.artifact_uri}/dir", run.run_id),
                client.create_model_version(
                    "model", f"models:/{model.model_id}", run.run_id, model_id=model.model_id
                ),
            ]
            versions.append(client.copy_model_version("models:/model/2", "copies"))
        assert [_stream(url, owner, version) for version in versions] == ["content"] * 3


def test_proxied_object_keys_are_compared_as_written(s3_server, tmp_path, monkeypatch):
    env = {
        "_MLFLOW_SERVER_SERVE_ARTIFACTS": "true",
        "_MLFLOW_SERVER_ARTIFACT_DESTINATION": "s3://root/proxied",
    }
    with _auth_server(tmp_path, "mlflow-artifacts://mlflow.example:5000/", env) as url:
        client = MlflowClient(url)
        owner = create_user(url)
        with User(*owner, monkeypatch):
            run = client.create_run(client.create_experiment("experiment")).info
            client.create_registered_model("model")
            contents = {
                f"{run.artifact_uri}/dir": "in the run",
                f"{run.artifact_uri}/dir".replace("/artifacts", "//artifacts"): "other key",
                f"{run.artifact_uri}/dir".replace("/artifacts", "/artif%61cts"): "other key",
            }
            for source, content in contents.items():
                s3_server.put(f"s3://root/proxied{urlsplit(source).path}/MLmodel", content)
            other_host_case = f"{run.artifact_uri}/dir".replace("mlflow.example", "MLflow.example")
            versions = [
                client.create_model_version("model", source, run.run_id)
                for source in (*contents, other_host_case)
            ]
        in_the_run = ("in the run", "in the run")
        assert [_both(url, owner, version) for version in versions] == [
            in_the_run,
            (403, 403),
            (403, 403),
            in_the_run,
        ]


def test_runs_source_with_untrusted_artifact_host_is_refused(s3_server, tmp_path, monkeypatch):
    env = {
        "_MLFLOW_SERVER_SERVE_ARTIFACTS": "true",
        "_MLFLOW_SERVER_ARTIFACT_DESTINATION": "s3://root/proxied",
    }
    with _auth_server(tmp_path, "mlflow-artifacts://mlflow.example:5000/", env) as url:
        client = MlflowClient(url)
        owner, reader, denied = (create_user(url) for _ in range(3))
        with User(*owner, monkeypatch):
            run = client.create_run(client.create_experiment("experiment")).info
            client.create_registered_model("model")
            version = client.create_model_version("model", f"runs:/{run.run_id}/dir", run.run_id)
        for username, _ in (reader, denied):
            grant_role_permission(url, username, "registered_model", "model", "READ")
        grant_role_permission(url, denied[0], "logged_model", "*", "DENY")
        artifact_path = urlsplit(run.artifact_uri).path
        s3_server.put(f"s3://root/proxied{artifact_path}/dir/MLmodel", "content")

        assert (_presigned(url, reader, version), _stream(url, denied, version)) == ("content",) * 2

        # The API refuses this location today, but an older server may have stored it
        other_root = f"mlflow-artifacts://other.example:5000{artifact_path}"
        with closing(sqlite3.connect(tmp_path / "mlflow.db")) as connection, connection:
            connection.execute("UPDATE runs SET artifact_uri = ?", (other_root,))
        for user in (reader, denied):
            for presigned in (False, True):
                response = _request(url, user, version, presigned=presigned)
                assert response.status_code == 400
                assert "does not connect to artifact location" in response.json()["message"]


@contextmanager
def _validator_stores(registry_store, *, model=None, not_denied=True):
    run = SimpleNamespace(
        info=SimpleNamespace(run_id="run", experiment_id="1", artifact_uri="s3://root/run")
    )
    tracking_store = mock.Mock()
    tracking_store.get_run.return_value = run
    tracking_store.get_logged_model.return_value = model
    with (
        mock.patch.object(auth_module, "_get_tracking_store", return_value=tracking_store),
        mock.patch.object(auth_module, "_get_model_registry_store", return_value=registry_store),
        mock.patch.object(auth_module, "authorize", return_value=not_denied),
        mock.patch.object(
            auth_module, "authenticate_request", return_value=SimpleNamespace(username="user")
        ),
    ):
        yield


@pytest.fixture(params=["sql", "file"])
def registry_store(request, tmp_path, monkeypatch):
    if request.param == "sql":
        return SqlAlchemyStore(f"sqlite:///{tmp_path.joinpath('registry.db').as_posix()}")
    monkeypatch.setenv(MLFLOW_ALLOW_FILE_STORE.name, "true")
    return FileStore(str(tmp_path / "registry"))


@pytest.mark.parametrize("swap", ["before", "during", "after"])
@pytest.mark.parametrize("source", ["s3://root/run/{}", "runs:/run/{}", "models:/source {}/1"])
def test_renamed_model_never_serves_another_versions_location(registry_store, source, swap):
    for name in ("a", "b"):
        registry_store.create_registered_model(f"source {name}")
        registry_store.create_model_version(f"source {name}", f"s3://root/run/{name}", "run")
        registry_store.create_registered_model(name)
        registry_store.create_model_version(name, source.format(name), "run", description=name)

    def swap_names():
        for old, new in (("a", "tmp"), ("b", "a"), ("tmp", "b")):
            registry_store.rename_registered_model(old, new)

    fetch_method = (
        "_get_sql_model_version"
        if isinstance(registry_store, SqlAlchemyStore)
        else "_fetch_file_model_version_if_exists"
    )
    fetch, read = (
        getattr(registry_store, m) for m in (fetch_method, "_get_model_version_and_location")
    )
    served = []

    def fetch_then_swap(*args, **kwargs):
        version = fetch(*args, **kwargs)
        if swap == "during" and not served:
            served.append(None)
            swap_names()
        return version

    def read_with_swap(name, version):
        if swap == "before":
            swap_names()
        result = read(name, version)
        if swap == "after":
            swap_names()
        served.append(result[0].description)
        return result

    with (
        _validator_stores(registry_store),
        mock.patch.object(registry_store, fetch_method, side_effect=fetch_then_swap),
        mock.patch.object(
            registry_store, "_get_model_version_and_location", side_effect=read_with_swap
        ),
    ):
        uri = auth_module._authorized_model_version_uri("a", "1", presigned=False)

    assert served[-1] == ("b" if swap == "before" else "a")
    assert uri.endswith(f"/{served[-1]}")


@pytest.mark.parametrize("store_class", [RestStore, UcModelRegistryStore, UnityCatalogOssStore])
@pytest.mark.parametrize(
    ("source", "model_id", "expected", "expected_if_denied"),
    [
        ("s3://root/run/dir", None, "s3://root/run/dir", "s3://root/run/dir"),
        ("runs:/run/dir", None, "runs:/run/dir", "s3://root/run/dir"),
        ("s3://models/m/dir", "m", "s3://models/m/dir", "s3://models/m/dir"),
        ("models:/m", None, "s3://models/m", "s3://models/m"),
        # Outside the recorded model, but inside the recorded run
        ("s3://root/run/dir", "m", "s3://root/run/dir", "s3://root/run/dir"),
        ("runs:/run/dir", "m", "runs:/run/dir", "s3://root/run/dir"),
        ("s3://external/dir", None, None, None),
        ("s3://external/dir", "m", None, None),
        ("runs:/other/dir", None, None, None),
        ("runs:/run/../dir", None, None, None),
        # Resolving a copy would need a second lookup by name
        ("models:/other/1", None, None, None),
        ("models:/other/1", "m", None, None),
        (None, None, None, None),
    ],
)
def test_store_without_single_record_read_uses_version_source(
    store_class, source, model_id, expected, expected_if_denied
):
    store = mock.Mock(spec=store_class)
    store.get_model_version.return_value = ModelVersion(
        "model", "1", 1, source=source, run_id="run", model_id=model_id
    )
    store._get_model_version_and_location.side_effect = lambda name, version: (
        store_class._get_model_version_and_location(store, name, version)
    )
    model = SimpleNamespace(
        artifact_location="s3://models/m", experiment_id="1", source_run_id="run"
    )
    for not_denied, uri in ((True, expected), (False, expected_if_denied)):
        with _validator_stores(store, model=model, not_denied=not_denied):
            assert auth_module._authorized_model_version_uri("model", "1", False) == uri
    store.get_model_version_download_uri.assert_not_called()


def test_registry_failure_is_not_reported_as_a_refusal():
    store = mock.Mock()
    store._get_model_version_and_location.side_effect = MlflowException("unavailable")
    with _validator_stores(store), pytest.raises(MlflowException, match="unavailable"):
        auth_module._authorized_model_version_uri("model", "1", presigned=False)


@pytest.mark.parametrize(
    ("uri", "root", "expected"),
    [
        ("s3://bucket/run", "s3://bucket/run", True),
        ("s3://bucket/run/dir", "s3://bucket/run/", True),
        ("s3://bucket/run-other", "s3://bucket/run", False),
        ("s3://bucket/r%75n/dir", "s3://bucket/run", False),
        ("s3://bucket//run/dir", "s3://bucket/run", False),
        ("s3://Bucket/run/dir", "s3://bucket/run", False),
        ("gs://bucket/run/dir", "s3://bucket/run", False),
        ("s3://bucket/run/../other", "s3://bucket/run", False),
        ("s3://bucket/run/%2e%2e/other", "s3://bucket/run", False),
        ("s3://bucket/run/%252e%252e/other", "s3://bucket/run", False),
        ("s3://bucket/run", "s3://bucket/", False),
        ("/tmp/run/dir", "file:///tmp/run", True),
        ("/tmp/run/../other", "/tmp/run", False),
        ("/bucket/run/dir", "s3://bucket/run", False),
        ("s3://tmp/run/dir", "/tmp/run", False),
        ("mlflow-artifacts:/1/run/dir", "mlflow-artifacts:/1/run", True),
        ("mlflow-artifacts:/1//run/dir", "mlflow-artifacts:/1/run", False),
        ("mlflow-artifacts:/1/r%75n/dir", "mlflow-artifacts:/1/run", False),
        ("mlflow-artifacts://HOST/1/run/dir", "mlflow-artifacts://host/1/run", True),
        (f"http://HOST{PROXY}/1/run/dir", f"http://host{PROXY}/1/run", True),
        (f"http://other{PROXY}/1/run/dir", f"http://host{PROXY}/1/run", False),
        ("mlflow-artifacts:/1/run-other", "mlflow-artifacts:/1/run", False),
        ("mlflow-artifacts:/1/run%2Fother", "mlflow-artifacts:/1/run", False),
        ("mlflow-artifacts:/1/run/../other", "mlflow-artifacts:/1/run", False),
        ("mlflow-artifacts:/1/run/%252e%252e%252fother", "mlflow-artifacts:/1/run", False),
        ("mlflow-artifacts:/1/run", "mlflow-artifacts:/", False),
        ("/1/run/dir", "mlflow-artifacts:/1/run", False),
    ],
)
def test_is_uri_within_artifact_root(uri, root, expected):
    assert auth_module._is_uri_within_artifact_root(uri, root) is expected


@pytest.mark.parametrize(
    ("uri", "root"),
    [
        ("//example.com/share/x", "file:///C:/mlruns/1"),
        ("file:////example.com/share/x", "file:///C:/mlruns/1"),
        ("file:///C:/mlruns/1/x", "//example.com/share"),
    ],
)
def test_untrusted_unc_path_is_not_resolved(monkeypatch, uri, root):
    monkeypatch.setenv(ARTIFACT_ROOT_ENV_VAR, "file:///C:/mlruns")
    monkeypatch.setattr("mlflow.store.artifact.host_policy.is_windows", lambda: True)
    monkeypatch.setattr("mlflow.utils.file_utils.is_windows", lambda: True)
    with mock.patch.object(auth_module.pathlib.Path, "resolve") as mock_resolve:
        assert not auth_module._is_uri_within_artifact_root(uri, root)
    mock_resolve.assert_not_called()
