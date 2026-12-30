import logging
import os

from mlflow.tracking.context.abstract_context import RunContextProvider
from mlflow.tracking.context.default_context import _get_main_file
from mlflow.utils.git_utils import get_git_branch, get_git_commit, get_git_repo_url
from mlflow.utils.mlflow_tags import (
    MLFLOW_GIT_BRANCH,
    MLFLOW_GIT_COMMIT,
    MLFLOW_GIT_REPO_URL,
)

_logger = logging.getLogger(__name__)


def _resolve_git_info_for_path(path):
    if commit := get_git_commit(path):
        return {
            MLFLOW_GIT_COMMIT: commit,
            MLFLOW_GIT_BRANCH: get_git_branch(path),
            MLFLOW_GIT_REPO_URL: get_git_repo_url(path),
        }
    return {}


def _resolve_git_info():
    main_file = _get_main_file()
    if main_file is None:
        return {}
    if git_info := _resolve_git_info_for_path(main_file):
        return git_info
    # Fall back to the working directory when the main file is git-ignored or outside a
    # repository, e.g. a console-script launcher in `.venv/bin` started with `uv run <script>`.
    try:
        cwd = os.getcwd()
    except FileNotFoundError:
        return {}
    return _resolve_git_info_for_path(cwd)


class GitRunContext(RunContextProvider):
    def __init__(self):
        self._cache = {}

    @property
    def _git_info(self):
        if "git_info" not in self._cache:
            self._cache["git_info"] = _resolve_git_info()
        return self._cache["git_info"]

    def in_context(self):
        return self._git_info.get(MLFLOW_GIT_COMMIT) is not None

    def tags(self):
        return {k: v for k, v in self._git_info.items() if v is not None}
