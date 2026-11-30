from unittest import mock

import git
import pytest

from mlflow.tracking.context.git_context import GitRunContext
from mlflow.utils.mlflow_tags import (
    MLFLOW_GIT_BRANCH,
    MLFLOW_GIT_COMMIT,
    MLFLOW_GIT_REPO_URL,
)
from mlflow.utils.os import is_windows

MOCK_SCRIPT_NAME = "/path/to/script.py"
MOCK_COMMIT_HASH = "commit-hash"
MOCK_BRANCH_NAME = "feature/test"
MOCK_REPO_URL = "git@github.com:mlflow/mlflow.git"


@pytest.fixture(autouse=True)
def disable_git_run_context():
    # Overrides the fixture of the same name in tests/conftest.py so that these tests exercise
    # the real git resolution.
    return


@pytest.fixture
def patch_script_name():
    patch_sys_argv = mock.patch("sys.argv", [MOCK_SCRIPT_NAME])
    patch_os_path_isfile = mock.patch("os.path.isfile", return_value=False)
    with patch_sys_argv, patch_os_path_isfile:
        yield


@pytest.fixture
def patch_git_repo():
    mock_repo = mock.Mock()
    mock_repo.head.commit.hexsha = MOCK_COMMIT_HASH
    mock_repo.active_branch.name = MOCK_BRANCH_NAME
    mock_repo.ignored.return_value = []
    mock_remote = mock.Mock()
    mock_remote.url = MOCK_REPO_URL
    mock_repo.remotes = [mock_remote]
    with mock.patch("git.Repo", return_value=mock_repo):
        yield mock_repo


def test_git_run_context_in_context_true(patch_script_name, patch_git_repo):
    assert GitRunContext().in_context()


def test_git_run_context_in_context_false(patch_script_name):
    with mock.patch("git.Repo", side_effect=git.InvalidGitRepositoryError):
        assert not GitRunContext().in_context()


def test_git_run_context_tags(patch_script_name, patch_git_repo):
    assert GitRunContext().tags() == {
        MLFLOW_GIT_COMMIT: MOCK_COMMIT_HASH,
        MLFLOW_GIT_BRANCH: MOCK_BRANCH_NAME,
        MLFLOW_GIT_REPO_URL: MOCK_REPO_URL,
    }


def test_git_run_context_tags_omits_missing_fields(patch_script_name):
    mock_repo = mock.Mock()
    mock_repo.head.commit.hexsha = MOCK_COMMIT_HASH
    mock_repo.active_branch.name = MOCK_BRANCH_NAME
    mock_repo.ignored.return_value = []
    mock_repo.remotes = []
    with mock.patch("git.Repo", return_value=mock_repo):
        assert GitRunContext().tags() == {
            MLFLOW_GIT_COMMIT: MOCK_COMMIT_HASH,
            MLFLOW_GIT_BRANCH: MOCK_BRANCH_NAME,
        }


def test_git_run_context_caching(patch_script_name):
    with mock.patch("git.Repo") as mock_repo:
        context = GitRunContext()
        context.in_context()
        context.tags()
        assert mock_repo.call_count == 3
        context.in_context()
        context.tags()
        assert mock_repo.call_count == 3


def _init_git_repo(path, branch="main", remote_url=MOCK_REPO_URL):
    repo = git.Repo.init(path, initial_branch=branch)
    path.joinpath(".gitignore").write_text(".venv/\n")
    repo.index.add([".gitignore"])
    repo.index.commit("init")
    repo.create_remote("origin", remote_url)
    return repo


@pytest.fixture
def git_repo(tmp_path):
    repo = _init_git_repo(tmp_path)
    launcher = tmp_path / ".venv" / "bin" / "log-run"
    launcher.parent.mkdir(parents=True)
    launcher.touch()
    return repo


def test_git_run_context_falls_back_to_cwd_for_ignored_main_file(git_repo, monkeypatch):
    repo_dir = git_repo.working_tree_dir
    monkeypatch.chdir(repo_dir)
    monkeypatch.setattr("sys.argv", [f"{repo_dir}/.venv/bin/log-run"])
    assert GitRunContext().tags() == {
        MLFLOW_GIT_COMMIT: git_repo.head.commit.hexsha,
        MLFLOW_GIT_BRANCH: "main",
        MLFLOW_GIT_REPO_URL: MOCK_REPO_URL,
    }


def test_git_run_context_falls_back_to_cwd_for_main_file_outside_repo(
    git_repo, tmp_path_factory, monkeypatch
):
    launcher = tmp_path_factory.mktemp("outside") / "log-run"
    launcher.touch()
    monkeypatch.chdir(git_repo.working_tree_dir)
    monkeypatch.setattr("sys.argv", [str(launcher)])
    assert GitRunContext().tags()[MLFLOW_GIT_COMMIT] == git_repo.head.commit.hexsha


def test_git_run_context_not_in_context_when_main_file_and_cwd_are_ignored(git_repo, monkeypatch):
    bin_dir = f"{git_repo.working_tree_dir}/.venv/bin"
    monkeypatch.chdir(bin_dir)
    monkeypatch.setattr("sys.argv", [f"{bin_dir}/log-run"])
    assert not GitRunContext().in_context()


def test_git_run_context_prefers_main_file_repo_over_cwd(git_repo, tmp_path_factory, monkeypatch):
    other_dir = tmp_path_factory.mktemp("other")
    other_repo = _init_git_repo(
        other_dir, branch="other", remote_url="https://example.com/other.git"
    )
    script = other_dir / "script.py"
    script.touch()
    monkeypatch.chdir(git_repo.working_tree_dir)
    monkeypatch.setattr("sys.argv", [str(script)])
    assert GitRunContext().tags() == {
        MLFLOW_GIT_COMMIT: other_repo.head.commit.hexsha,
        MLFLOW_GIT_BRANCH: "other",
        MLFLOW_GIT_REPO_URL: "https://example.com/other.git",
    }


@pytest.mark.skipif(
    is_windows(),
    reason="ntpath.realpath, which GitPython calls to resolve HEAD, always calls os.getcwd()",
)
def test_git_run_context_does_not_need_cwd_when_main_file_resolves(git_repo, monkeypatch):
    script = git_repo.working_tree_dir + "/script.py"
    open(script, "w").close()
    monkeypatch.setattr("sys.argv", [script])
    with mock.patch("os.getcwd", side_effect=FileNotFoundError) as mock_getcwd:
        assert GitRunContext().tags()[MLFLOW_GIT_COMMIT] == git_repo.head.commit.hexsha
    mock_getcwd.assert_not_called()


def test_git_run_context_not_in_context_when_main_file_ignored_and_cwd_deleted(
    git_repo, monkeypatch
):
    monkeypatch.setattr("sys.argv", [f"{git_repo.working_tree_dir}/.venv/bin/log-run"])
    with mock.patch("os.getcwd", side_effect=FileNotFoundError):
        assert not GitRunContext().in_context()


def test_git_run_context_uses_cwd_for_python_c(git_repo, monkeypatch):
    monkeypatch.chdir(git_repo.working_tree_dir)
    monkeypatch.setattr("sys.argv", ["-c"])
    assert GitRunContext().tags()[MLFLOW_GIT_COMMIT] == git_repo.head.commit.hexsha


def test_git_run_context_not_in_context_for_interactive_repl(git_repo, monkeypatch):
    monkeypatch.chdir(git_repo.working_tree_dir)
    monkeypatch.setattr("sys.argv", [""])
    assert not GitRunContext().in_context()
