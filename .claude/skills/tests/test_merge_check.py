import importlib.util
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "merge-check/scripts/merge.py"


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv("GITHUB_REPOSITORY", "mlflow/mlflow")
    spec = importlib.util.spec_from_file_location("merge_check", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("reviewed_head", "revoked"), [("old", False), ("current", True)])
def test_approval_is_scoped_to_commit(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, reviewed_head: str, revoked: bool
) -> None:
    copilot = {"login": cli.COPILOT}
    reviews = [
        {"user": {"login": "mlflow-review[bot]"}, "commit_id": "current", "state": "APPROVED"},
        {
            "user": copilot,
            "commit_id": "current",
            "state": "COMMENTED",
            "body": "### 🟢 Approval recommended",
        },
        {"user": copilot, "commit_id": reviewed_head, "state": "CHANGES_REQUESTED"},
    ]
    gh = Mock(return_value=json.dumps([reviews]))
    monkeypatch.setattr(cli, "gh", gh)

    assert cli.missing_approvals(123, "current") == ([cli.COPILOT] if revoked else [])
    gh.assert_called_once_with(
        "api", "--paginate", "--slurp", "repos/mlflow/mlflow/pulls/123/reviews?per_page=100"
    )


def test_candidate_survives_base_advance(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PR_NUMBERS", "123")
    pr = {
        "number": 123,
        "isCrossRepository": True,
        "baseRefName": "master",
        "baseRefOid": "base",
        "headRefOid": "head",
        "title": "Title",
        "body": "Body",
    }
    candidate = cli.candidate(pr)
    assert candidate is not None
    assert cli.candidate(pr | {"baseRefOid": "new-base"}) == candidate
    assert cli.candidate(pr | {"headRefOid": "new-head"}) != candidate
    assert cli.candidate(pr | {"baseRefName": "release"}) != candidate
