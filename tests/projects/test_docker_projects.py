import os
import shutil
import tarfile
from pathlib import Path
from unittest import mock

import docker
import pytest

import mlflow
from mlflow import MlflowClient
from mlflow.entities import ViewType
from mlflow.environment_variables import MLFLOW_TRACKING_URI
from mlflow.exceptions import MlflowException
from mlflow.legacy_databricks_cli.configure.provider import DatabricksConfig
from mlflow.projects import ExecutionException, _project_spec
from mlflow.projects.backend.local import _get_docker_command
from mlflow.projects.docker import (
    _GENERATED_DOCKERFILE_NAME,
    _PROJECT_TAR_ARCHIVE_NAME,
    _create_docker_build_ctx,
    _get_docker_image_uri,
)
from mlflow.store.tracking import file_store
from mlflow.utils.file_utils import path_to_local_sqlite_uri
from mlflow.utils.mlflow_tags import (
    MLFLOW_DOCKER_IMAGE_ID,
    MLFLOW_DOCKER_IMAGE_URI,
    MLFLOW_PROJECT_BACKEND,
    MLFLOW_PROJECT_ENV,
)

from tests.projects.utils import (
    TEST_DOCKER_PROJECT_DIR,
    docker_example_base_image,  # noqa: F401
)


def _build_uri(base_uri, subdirectory):
    if subdirectory != "":
        return f"{base_uri}#{subdirectory}"
    return base_uri


@pytest.mark.parametrize("use_start_run", ["0", "1"])
def test_docker_project_execution(use_start_run, docker_example_base_image):
    expected_params = {"use_start_run": use_start_run}
    submitted_run = mlflow.projects.run(
        TEST_DOCKER_PROJECT_DIR,
        experiment_id=file_store.FileStore.DEFAULT_EXPERIMENT_ID,
        parameters=expected_params,
        entry_point="test_tracking",
        build_image=True,
        docker_args={"memory": "1g", "privileged": True},
    )
    # Validate run contents in the FileStore
    run_id = submitted_run.run_id
    mlflow_service = MlflowClient()
    runs = mlflow_service.search_runs(
        [file_store.FileStore.DEFAULT_EXPERIMENT_ID], run_view_type=ViewType.ACTIVE_ONLY
    )
    assert len(runs) == 1
    store_run_id = runs[0].info.run_id
    assert run_id == store_run_id
    run = mlflow_service.get_run(run_id)
    assert run.data.params == expected_params
    assert run.data.metrics == {"some_key": 3}
    exact_expected_tags = {
        MLFLOW_PROJECT_ENV: "docker",
        MLFLOW_PROJECT_BACKEND: "local",
    }
    approx_expected_tags = {
        MLFLOW_DOCKER_IMAGE_URI: "docker-example",
        MLFLOW_DOCKER_IMAGE_ID: "sha256:",
    }
    run_tags = run.data.tags
    for k, v in exact_expected_tags.items():
        assert run_tags[k] == v
    for k, v in approx_expected_tags.items():
        assert run_tags[k].startswith(v)
    artifacts = mlflow_service.list_artifacts(run_id=run_id)
    assert len(artifacts) == 1
    docker_cmd = submitted_run.command_proc.args[2]
    assert "--memory 1g" in docker_cmd
    assert "--privileged" in docker_cmd


def test_docker_project_execution_async_docker_args(
    docker_example_base_image,
):
    submitted_run = mlflow.projects.run(
        TEST_DOCKER_PROJECT_DIR,
        experiment_id=file_store.FileStore.DEFAULT_EXPERIMENT_ID,
        parameters={"use_start_run": "0"},
        entry_point="test_tracking",
        docker_args={"memory": "1g", "privileged": True},
        synchronous=False,
    )
    submitted_run.wait()

    args = submitted_run.command_proc.args
    assert len([a for a in args if a == "--docker-args"]) == 2
    first_idx = args.index("--docker-args")
    second_idx = args.index("--docker-args", first_idx + 1)
    assert args[first_idx + 1] == "memory=1g"
    assert args[second_idx + 1] == "privileged"


@pytest.mark.parametrize(
    ("tracking_uri", "expected_command_segment"),
    [
        (None, "-e MLFLOW_TRACKING_URI=/mlflow/tmp/mlruns"),
        ("http://some-tracking-uri", "-e MLFLOW_TRACKING_URI=http://some-tracking-uri"),
        ("databricks://some-profile", "-e MLFLOW_TRACKING_URI=databricks "),
    ],
)
def test_docker_project_tracking_uri_propagation(
    tmp_path,
    tracking_uri,
    expected_command_segment,
    docker_example_base_image,
):
    pytest.skip("FileStore is no longer supported.")
    mock_provider = mock.MagicMock()
    mock_provider.get_config.return_value = DatabricksConfig.from_password(
        "host", "user", "pass", insecure=True
    )
    # Create and mock local tracking directory
    local_tracking_dir = os.path.join(tmp_path, "mlruns")
    if tracking_uri is None:
        tracking_uri = local_tracking_dir
    old_uri = mlflow.get_tracking_uri()
    with (
        mock.patch(
            "mlflow.utils.databricks_utils.ProfileConfigProvider", return_value=mock_provider
        ),
        mock.patch(
            "mlflow.tracking._tracking_service.utils._get_store",
            return_value=file_store.FileStore(local_tracking_dir),
        ),
    ):
        try:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.projects.run(
                TEST_DOCKER_PROJECT_DIR,
                experiment_id=file_store.FileStore.DEFAULT_EXPERIMENT_ID,
            )
        finally:
            mlflow.set_tracking_uri(old_uri)


def test_docker_uri_mode_validation(docker_example_base_image):
    with pytest.raises(ExecutionException, match="When running on Databricks"):
        mlflow.projects.run(TEST_DOCKER_PROJECT_DIR, backend="databricks", backend_config={})


def test_docker_image_uri_with_git():
    with mock.patch("mlflow.projects.docker.get_git_commit") as get_git_commit_mock:
        get_git_commit_mock.return_value = "1234567890"
        image_uri = _get_docker_image_uri("my_project", "my_workdir")
        assert image_uri == "my_project:1234567"
        get_git_commit_mock.assert_called_with("my_workdir")


def test_docker_image_uri_no_git():
    with mock.patch("mlflow.projects.docker.get_git_commit", return_value=None) as mock_commit:
        image_uri = _get_docker_image_uri("my_project", "my_workdir")
        assert image_uri == "my_project"
        mock_commit.assert_called_with("my_workdir")


def test_docker_valid_project_backend_local():
    work_dir = "./examples/docker"
    project = _project_spec.load_project(work_dir)
    mlflow.projects.docker.validate_docker_env(project)


def test_docker_invalid_project_backend_local():
    work_dir = "./examples/docker"
    project = _project_spec.load_project(work_dir)
    project.name = None
    with pytest.raises(ExecutionException, match="Project name in MLProject must be specified"):
        mlflow.projects.docker.validate_docker_env(project)


@pytest.mark.parametrize(
    ("artifact_uri", "host_artifact_uri", "container_artifact_uri", "should_mount"),
    [
        ("/tmp/mlruns/artifacts", "/tmp/mlruns/artifacts", "/tmp/mlruns/artifacts", True),
        ("s3://my_bucket", None, None, False),
        ("file:///tmp/mlruns/artifacts", "/tmp/mlruns/artifacts", "/tmp/mlruns/artifacts", True),
        ("./mlruns", os.path.abspath("./mlruns"), "/mlflow/projects/code/mlruns", True),
    ],
)
def test_docker_mount_local_artifact_uri(
    artifact_uri, host_artifact_uri, container_artifact_uri, should_mount
):
    active_run = mock.MagicMock()
    run_info = mock.MagicMock()
    run_info.run_id = "fake_run_id"
    run_info.experiment_id = "fake_experiment_id"
    run_info.artifact_uri = artifact_uri
    active_run.info = run_info
    image = mock.MagicMock()
    image.tags = ["image:tag"]

    docker_command = _get_docker_command(image, active_run)

    docker_volume_expected = f"-v {host_artifact_uri}:{container_artifact_uri}"
    assert (docker_volume_expected in " ".join(docker_command)) == should_mount


@pytest.mark.parametrize("dirname", ["a+b", "a%2Bb", "a#b"])
def test_docker_sqlite_tracking_cmd_and_envs_preserves_literal_path(tmp_path, dirname):
    db_path = tmp_path / dirname / "mlflow.db"
    cmds, envs = mlflow.projects.docker.get_docker_tracking_cmd_and_envs(
        path_to_local_sqlite_uri(db_path)
    )
    assert cmds == ["-v", f"{db_path}:/mlflow/tmp/mlruns"]
    assert envs == {MLFLOW_TRACKING_URI.name: "sqlite:////mlflow/tmp/mlruns"}


def test_docker_databricks_tracking_cmd_and_envs():
    mock_provider = mock.MagicMock()
    mock_provider.get_config.return_value = DatabricksConfig.from_password(
        "host", "user", "pass", insecure=True
    )
    with mock.patch(
        "mlflow.utils.databricks_utils.ProfileConfigProvider", return_value=mock_provider
    ):
        cmds, envs = mlflow.projects.docker.get_docker_tracking_cmd_and_envs(
            "databricks://some-profile"
        )
        assert envs == {
            "DATABRICKS_HOST": "host",
            "DATABRICKS_USERNAME": "user",
            "DATABRICKS_PASSWORD": "pass",
            "DATABRICKS_INSECURE": "True",
            MLFLOW_TRACKING_URI.name: "databricks",
        }
        assert cmds == []


@pytest.mark.parametrize(
    ("volumes", "environment", "os_environ", "expected"),
    [
        ([], ["VAR1"], {"VAR1": "value1"}, [("-e", "VAR1=value1")]),
        ([], ["VAR1"], {}, ["should_crash", ("-e", "VAR1=value1")]),
        ([], ["VAR1"], {"OTHER_VAR": "value1"}, ["should_crash", ("-e", "VAR1=value1")]),
        (
            [],
            ["VAR1", ["VAR2", "value2"]],
            {"VAR1": "value1"},
            [("-e", "VAR1=value1"), ("-e", "VAR2=value2")],
        ),
        ([], [["VAR2", "value2"]], {"VAR1": "value1"}, [("-e", "VAR2=value2")]),
        (
            ["/path:/path"],
            ["VAR1"],
            {"VAR1": "value1"},
            [("-e", "VAR1=value1"), ("-v", "/path:/path")],
        ),
        (
            ["/path:/path"],
            [["VAR2", "value2"]],
            {"VAR1": "value1"},
            [("-e", "VAR2=value2"), ("-v", "/path:/path")],
        ),
    ],
)
def test_docker_user_specified_env_vars(volumes, environment, expected, os_environ, monkeypatch):
    active_run = mock.MagicMock()
    run_info = mock.MagicMock()
    run_info.run_id = "fake_run_id"
    run_info.experiment_id = "fake_experiment_id"
    run_info.artifact_uri = "/tmp/mlruns/artifacts"
    active_run.info = run_info
    image = mock.MagicMock()
    image.tags = ["image:tag"]

    for name, value in os_environ.items():
        monkeypatch.setenv(name, value)
    if "should_crash" in expected:
        expected.remove("should_crash")
        with pytest.raises(MlflowException, match="This project expects"):
            _get_docker_command(image, active_run, None, volumes, environment)
    else:
        docker_command = _get_docker_command(image, active_run, None, volumes, environment)
        for exp_type, expected in expected:
            assert expected in docker_command
            assert docker_command[docker_command.index(expected) - 1] == exp_type


@pytest.mark.parametrize("docker_args", [{}, {"ARG": "VAL"}, {"ARG1": "VAL1", "ARG2": "VAL2"}])
def test_docker_run_args(docker_args):
    active_run = mock.MagicMock()
    run_info = mock.MagicMock()
    run_info.run_id = "fake_run_id"
    run_info.experiment_id = "fake_experiment_id"
    run_info.artifact_uri = "/tmp/mlruns/artifacts"
    active_run.info = run_info
    image = mock.MagicMock()
    image.tags = ["image:tag"]

    docker_command = _get_docker_command(image, active_run, docker_args, None, None)

    for flag, value in docker_args.items():
        assert docker_command[docker_command.index(value) - 1] == f"--{flag}"


def test_docker_build_image_local(tmp_path):
    client = docker.from_env()
    dockerfile = tmp_path.joinpath("Dockerfile")
    dockerfile.write_text(
        """
FROM python:3.10
RUN pip --version
"""
    )
    client.images.build(path=str(tmp_path), dockerfile=str(dockerfile), tag="my-python:latest")
    tmp_path.joinpath("MLproject").write_text(
        """
name: test
docker_env:
  image: my-python
entry_points:
  main:
    command: python --version
"""
    )
    submitted_run = mlflow.projects.run(str(tmp_path))
    run = mlflow.get_run(submitted_run.run_id)
    assert run.data.tags[MLFLOW_DOCKER_IMAGE_URI] == "my-python"


def test_docker_build_image_remote(tmp_path):
    tmp_path.joinpath("MLproject").write_text(
        """
name: test
docker_env:
  image: python:3.9
entry_points:
  main:
    command: python --version
"""
    )
    submitted_run = mlflow.projects.run(str(tmp_path))
    run = mlflow.get_run(submitted_run.run_id)
    assert run.data.tags[MLFLOW_DOCKER_IMAGE_URI] == "python:3.9"


def _list_build_ctx_files(work_dir: Path) -> set[str]:
    build_ctx_path = _create_docker_build_ctx(str(work_dir), "FROM python:3.10\n")
    try:
        with tarfile.open(build_ctx_path) as tar:
            return {
                Path(m.name).relative_to(_PROJECT_TAR_ARCHIVE_NAME).as_posix()
                for m in tar.getmembers()
                if m.isfile()
            }
    finally:
        os.remove(build_ctx_path)


def _create_files(root: Path, rel_paths: list[str]) -> None:
    for rel_path in rel_paths:
        path = root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def test_docker_build_ctx_respects_dockerignore(tmp_path):
    _create_files(
        tmp_path,
        [
            "MLproject",
            "train.py",
            "secrets.env",
            "model.pkl",
            "keep.pkl",
            "data/train.csv",
            "data/keep.csv",
            "build/out.o",
            "src/util.py",
            "src/cache/blob",
            ".git/config",
        ],
    )
    tmp_path.joinpath(".dockerignore").write_text(
        "# comment\nsecrets.env\n*.pkl\n!keep.pkl\ndata\n!data/keep.csv\nbuild/\n**/cache\n.git\n"
    )

    assert _list_build_ctx_files(tmp_path) == {
        ".dockerignore",
        _GENERATED_DOCKERFILE_NAME,
        "MLproject",
        "train.py",
        "keep.pkl",
        "data/keep.csv",
        "src/util.py",
    }


def test_docker_build_ctx_dockerignore_does_not_follow_symlinks(tmp_path):
    _create_files(tmp_path, ["MLproject", "secrets.env", "private/key"])
    tmp_path.joinpath("link.env").symlink_to("secrets.env")
    tmp_path.joinpath("alias").symlink_to("private", target_is_directory=True)
    tmp_path.joinpath(".dockerignore").write_text("secrets.env\nprivate\n")

    build_ctx_path = _create_docker_build_ctx(str(tmp_path), "FROM python:3.10\n")
    try:
        with tarfile.open(build_ctx_path) as tar:
            members = {
                Path(m.name).relative_to(_PROJECT_TAR_ARCHIVE_NAME).as_posix(): m
                for m in tar.getmembers()
                if m.name != _PROJECT_TAR_ARCHIVE_NAME
            }
    finally:
        os.remove(build_ctx_path)

    assert set(members) == {
        ".dockerignore",
        _GENERATED_DOCKERFILE_NAME,
        "MLproject",
        "link.env",
        "alias",
    }
    assert members["link.env"].issym()
    assert members["link.env"].linkname == "secrets.env"
    assert members["alias"].issym()
    assert members["alias"].linkname == "private"


def test_docker_build_ctx_dockerignore_copies_external_symlink_targets(tmp_path):
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    _create_files(project, ["MLproject", "model.pkl"])
    outside.joinpath("shared").mkdir(parents=True)
    outside.joinpath("ext.txt").write_text("external content")
    outside.joinpath("shared", "lib.py").write_text("x = 1")
    project.joinpath("ext.txt").symlink_to(outside / "ext.txt")
    project.joinpath("shared").symlink_to(outside / "shared", target_is_directory=True)
    project.joinpath(".dockerignore").write_text("*.pkl\n")

    build_ctx_path = _create_docker_build_ctx(str(project), "FROM python:3.10\n")
    try:
        with tarfile.open(build_ctx_path) as tar:
            members = {
                Path(m.name).relative_to(_PROJECT_TAR_ARCHIVE_NAME).as_posix(): m
                for m in tar.getmembers()
                if m.name != _PROJECT_TAR_ARCHIVE_NAME
            }
            ext_content = tar.extractfile(members["ext.txt"]).read()
    finally:
        os.remove(build_ctx_path)

    assert set(members) == {
        ".dockerignore",
        _GENERATED_DOCKERFILE_NAME,
        "MLproject",
        "ext.txt",
        "shared",
        "shared/lib.py",
    }
    assert members["ext.txt"].isfile()
    assert ext_content == b"external content"
    assert members["shared"].isdir()
    assert members["shared/lib.py"].isfile()


def test_docker_build_ctx_dockerignore_applies_to_external_symlinked_dirs(tmp_path):
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    _create_files(project, ["MLproject"])
    _create_files(
        outside,
        [
            "lib.py",
            "model.pkl",
            "secrets.env",
            "data/keep.csv",
            "data/drop.csv",
            "nested/cache/blob",
            "nested/util.py",
        ],
    )
    project.joinpath("shared").symlink_to(outside, target_is_directory=True)
    project.joinpath(".dockerignore").write_text(
        "**/*.pkl\nshared/secrets.env\nshared/data\n!shared/data/keep.csv\n**/cache\n"
    )

    assert _list_build_ctx_files(project) == {
        ".dockerignore",
        _GENERATED_DOCKERFILE_NAME,
        "MLproject",
        "shared/lib.py",
        "shared/data/keep.csv",
        "shared/nested/util.py",
    }


def test_docker_build_ctx_dockerignore_makes_absolute_in_project_links_relative(tmp_path):
    _create_files(tmp_path, ["MLproject", "model.pkl", "sub/.keep"])
    tmp_path.joinpath("real").mkdir()
    tmp_path.joinpath("real", "data.csv").write_text("row1")
    tmp_path.joinpath("data.csv").symlink_to(tmp_path / "real" / "data.csv")
    tmp_path.joinpath("sub", "data.csv").symlink_to(tmp_path / "real" / "data.csv")
    tmp_path.joinpath("alias").symlink_to(tmp_path / "real", target_is_directory=True)
    tmp_path.joinpath(".dockerignore").write_text("*.pkl\n")

    build_ctx_path = _create_docker_build_ctx(str(tmp_path), "FROM python:3.10\n")
    try:
        with tarfile.open(build_ctx_path) as tar:
            links = {
                Path(m.name).relative_to(_PROJECT_TAR_ARCHIVE_NAME).as_posix(): m.linkname
                for m in tar.getmembers()
                if m.issym()
            }
    finally:
        os.remove(build_ctx_path)

    assert links == {
        "data.csv": os.path.join("real", "data.csv"),
        "sub/data.csv": os.path.join("..", "real", "data.csv"),
        "alias": "real",
    }


def test_docker_build_ctx_dockerignore_preserves_directory_modes(tmp_path):
    _create_files(tmp_path, ["MLproject", "outputs/.keep", "data/keep.csv", "data/drop.csv"])
    for dirname in ["outputs", "data"]:
        tmp_path.joinpath(dirname).chmod(0o777)
    tmp_path.joinpath(".dockerignore").write_text("data\n!data/keep.csv\n")

    build_ctx_path = _create_docker_build_ctx(str(tmp_path), "FROM python:3.10\n")
    try:
        with tarfile.open(build_ctx_path) as tar:
            modes = {
                Path(m.name).relative_to(_PROJECT_TAR_ARCHIVE_NAME).as_posix(): m.mode
                for m in tar.getmembers()
                if m.isdir()
            }
    finally:
        os.remove(build_ctx_path)

    assert modes["outputs"] == 0o777
    assert modes["data"] == 0o777


def test_docker_build_ctx_dockerignore_with_bom(tmp_path):
    _create_files(tmp_path, ["MLproject", "secrets.env"])
    tmp_path.joinpath(".dockerignore").write_bytes(b"\xef\xbb\xbfsecrets.env\n")

    assert _list_build_ctx_files(tmp_path) == {
        ".dockerignore",
        _GENERATED_DOCKERFILE_NAME,
        "MLproject",
    }


@pytest.mark.parametrize(
    ("dockerignore", "expected"),
    [
        (".dockerignore\n", {".env", "MLproject"}),
        ("/.dockerignore\n", {".env", "MLproject"}),
        (".*\n", {"MLproject"}),
        (".*\n!.dockerignore\n", {".dockerignore", "MLproject"}),
        (".env\n", {".dockerignore", "MLproject"}),
    ],
)
def test_docker_build_ctx_dockerignore_can_exclude_itself(tmp_path, dockerignore, expected):
    _create_files(tmp_path, ["MLproject", ".env"])
    tmp_path.joinpath(".dockerignore").write_text(dockerignore)

    assert _list_build_ctx_files(tmp_path) == {*expected, _GENERATED_DOCKERFILE_NAME}


def test_docker_build_ctx_does_not_write_dockerfile_through_symlink(tmp_path):
    project = tmp_path / "project"
    _create_files(project, ["MLproject"])
    host_file = tmp_path / "host.txt"
    host_file.write_text("host content")

    def copy_with_link(work_dir, dst_path):
        # Simulates a case-insensitive filesystem, where a link named e.g.
        # `dockerfile.mlflow-autogenerated` resolves to the generated Dockerfile's path.
        shutil.copytree(work_dir, dst_path)
        os.symlink(host_file, os.path.join(dst_path, _GENERATED_DOCKERFILE_NAME))

    with mock.patch("mlflow.projects.docker._copy_project_dir", side_effect=copy_with_link):
        build_ctx_path = _create_docker_build_ctx(str(project), "FROM python:3.10\n")
    try:
        with tarfile.open(build_ctx_path) as tar:
            member = tar.getmember(f"{_PROJECT_TAR_ARCHIVE_NAME}/{_GENERATED_DOCKERFILE_NAME}")
            assert member.isfile()
            assert tar.extractfile(member).read() == b"FROM python:3.10\n"
    finally:
        os.remove(build_ctx_path)

    assert host_file.read_text() == "host content"


def test_docker_build_ctx_without_dockerignore_copies_everything(tmp_path):
    files = ["MLproject", "train.py", "data/train.csv", ".git/config"]
    _create_files(tmp_path, files)

    assert _list_build_ctx_files(tmp_path) == {*files, _GENERATED_DOCKERFILE_NAME}
