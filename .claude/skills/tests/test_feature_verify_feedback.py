import importlib.util
import json
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".claude/skills/feature-verify/scripts/feedback.py"
REPO = "mlflow/mlflow"
SINCE = "2026-11-01T00:00:00Z"
MARKER = {"head": "a" * 40, "verdict": "fail", "features": ["run-tags"]}
REPORT = {
    "id": 11,
    "html_url": "https://github.com/mlflow/mlflow/pull/7#issuecomment-11",
    "issue_url": "https://api.github.com/repos/mlflow/mlflow/issues/7",
    "user": {"login": "author"},
    "created_at": "2026-11-02T00:00:00Z",
    "body": f"### Feature verification\n\n<!-- feature-verify-report:v1 {json.dumps(MARKER)} -->",
}
OTHER = {**REPORT, "id": 12, "body": "LGTM"}
REACTIONS = [
    {"content": "+1", "user": {"login": "maintainer"}},
    {"content": "-1", "user": {"login": "writer"}},
    {"content": "-1", "user": {"login": "reader"}},
    {"content": "+1", "user": {"login": "author"}},
    {"content": "heart", "user": {"login": "maintainer"}},
]
REPLIES = [
    {
        "user": {"login": "writer"},
        "created_at": "2026-11-01T12:00:00Z",
        "body": "/verification old",
    },
    {
        "user": {"login": "writer"},
        "created_at": "2026-11-03T00:00:00Z",
        "body": "/verification no UI",
    },
    {"user": {"login": "reader"}, "created_at": "2026-11-03T00:00:00Z", "body": "/verification x"},
    {"user": {"login": "maintainer"}, "created_at": "2026-11-03T00:00:00Z", "body": "thanks"},
]
ROLES = {"maintainer": "maintain", "writer": "write", "reader": "read", "author": "write"}


@pytest.fixture(scope="module")
def feedback() -> ModuleType:
    spec = importlib.util.spec_from_file_location("feedback", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_api(path: str) -> list[Any]:
    if path.startswith(f"repos/{REPO}/issues/comments?"):
        return [REPORT, OTHER]
    if path == f"repos/{REPO}/issues/comments/11/reactions":
        return REACTIONS
    if path.startswith(f"repos/{REPO}/issues/7/comments?since={REPORT['created_at']}"):
        return REPLIES
    raise AssertionError(path)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (REPORT["body"], MARKER),
        ("no marker", None),
        ("<!-- feature-verify-report:v1 {broken -->", None),
    ],
)
def test_parse_marker(feedback: ModuleType, body: str, expected: dict[str, Any] | None) -> None:
    assert feedback.parse_marker(body) == expected


def test_collect_counts_only_writers_and_keeps_their_latest_reason(feedback: ModuleType) -> None:
    with (
        mock.patch.object(feedback, "gh_api", side_effect=fake_api),
        mock.patch.object(feedback, "role", side_effect=lambda _repo, login: ROLES[login]),
    ):
        result = feedback.collect(REPO, SINCE)
    assert result == [
        {
            "comment_id": "11",
            "created_at": REPORT["created_at"],
            "url": REPORT["html_url"],
            "pr": 7,
            "author": "author",
            "head": "a" * 40,
            "report_verdict": "fail",
            "features": ["run-tags"],
            "up": ["maintainer"],
            "down": ["writer"],
            "reasons": {"writer": "no UI"},
        }
    ]


def test_log_updates_the_existing_run(feedback: ModuleType) -> None:
    item = {
        "comment_id": "11",
        "url": "u",
        "pr": 7,
        "author": "author",
        "head": "h",
        "report_verdict": "fail",
        "features": ["run-tags"],
        "up": ["maintainer"],
        "down": [],
        "reasons": {},
    }
    client = mock.MagicMock()
    client.search_runs.return_value = [mock.Mock(info=mock.Mock(run_id="r1"))]
    feedback.log(client, [item], "5")
    client.search_runs.assert_called_once_with(
        ["5"], filter_string="tags.comment_id = '11'", max_results=1
    )
    client.create_run.assert_not_called()
    client.set_tag.assert_any_call("r1", "up_voters", "maintainer")
    client.log_metric.assert_any_call("r1", "up_votes", 1)
    client.log_metric.assert_any_call("r1", "down_votes", 0)


def test_log_creates_a_run_for_a_new_report(feedback: ModuleType) -> None:
    client = mock.MagicMock()
    client.search_runs.return_value = []
    client.create_run.return_value = mock.Mock(info=mock.Mock(run_id="r2"))
    item = {
        "comment_id": "12",
        "url": "u",
        "pr": 8,
        "author": "a",
        "head": "h",
        "report_verdict": "pass",
        "features": [],
        "up": [],
        "down": [],
        "reasons": {},
    }
    feedback.log(client, [item], "5")
    client.create_run.assert_called_once_with("5", run_name="pr-8-12")
    client.set_terminated.assert_called_once_with("r2")
    client.set_tag.assert_any_call("r2", "comment_id", "12")


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        ("gh: Not Found (HTTP 404)", "none"),
        ("gh: Forbidden (HTTP 403)", subprocess.CalledProcessError),
        ("gh: Server Error (HTTP 500)", subprocess.CalledProcessError),
    ],
)
def test_role_treats_only_a_missing_account_as_roleless(
    feedback: ModuleType, stderr: str, expected: str | type[Exception]
) -> None:
    # role() caches its result, so each case needs its own login.
    login = f"ghost-{stderr[-3:]}"
    error = subprocess.CalledProcessError(1, ["gh"], stderr=stderr)
    with mock.patch.object(feedback.subprocess, "check_output", side_effect=error):
        if isinstance(expected, str):
            assert feedback.role(REPO, login) == expected
        else:
            with pytest.raises(expected):
                feedback.role(REPO, login)


def test_collect_attaches_a_reply_only_to_the_report_it_follows(
    feedback: ModuleType,
) -> None:
    later_report = {
        **REPORT,
        "id": 13,
        "created_at": "2026-11-04T00:00:00Z",
        "html_url": "https://github.com/mlflow/mlflow/pull/7#issuecomment-13",
    }
    down = [{"content": "-1", "user": {"login": "writer"}}]
    replies = [
        {
            "user": {"login": "writer"},
            "created_at": "2026-11-05T00:00:00Z",
            "body": "/verification B",
        },
    ]

    def api(path: str) -> list[Any]:
        if path.startswith(f"repos/{REPO}/issues/comments?"):
            return [REPORT, later_report]
        if path in (
            f"repos/{REPO}/issues/comments/11/reactions",
            f"repos/{REPO}/issues/comments/13/reactions",
        ):
            return down
        if path.startswith(f"repos/{REPO}/issues/7/comments?since={REPORT['created_at']}"):
            return replies
        if path.startswith(f"repos/{REPO}/issues/7/comments?since={later_report['created_at']}"):
            return replies
        raise AssertionError(path)

    with (
        mock.patch.object(feedback, "gh_api", side_effect=api),
        mock.patch.object(feedback, "role", side_effect=lambda _repo, login: ROLES[login]),
    ):
        result = feedback.collect(REPO, SINCE)
    by_id = {item["comment_id"]: item for item in result}
    assert by_id["11"]["reasons"] == {}
    assert by_id["13"]["reasons"] == {"writer": "B"}


def test_log_truncates_long_reasons_to_parseable_json(feedback: ModuleType) -> None:
    item = {
        "comment_id": "11",
        "created_at": REPORT["created_at"],
        "url": "u",
        "pr": 7,
        "author": "author",
        "head": "h",
        "report_verdict": "fail",
        "features": [],
        "up": [],
        "down": ["writer"],
        "reasons": {"writer": "x" * 900},
    }
    client = mock.MagicMock()
    client.search_runs.return_value = [mock.Mock(info=mock.Mock(run_id="r1"))]
    feedback.log(client, [item], "5")
    written = next(
        call.args[2] for call in client.set_tag.call_args_list if call.args[1] == "down_reasons"
    )
    assert len(written) <= 8000
    assert json.loads(written) == {"writer": "x" * 500}


def test_reasons_tag_counts_real_characters(feedback: ModuleType) -> None:
    dumped = feedback.reasons_tag({"a": "理由" * 300, "b": "x" * 900})
    assert len(dumped) <= 8000
    assert json.loads(dumped) == {"a": "理由" * 250, "b": "x" * 500}


def test_reasons_tag_drops_the_longest_when_it_still_overflows(feedback: ModuleType) -> None:
    dumped = feedback.reasons_tag({f"voter{i}": "y" * 500 for i in range(20)})
    assert len(dumped) <= 8000
    kept = json.loads(dumped)
    assert len(kept) < 20
    assert all(reason == "y" * 500 for reason in kept.values())
