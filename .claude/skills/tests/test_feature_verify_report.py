import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / ".claude/skills/feature-verify/scripts"
HEAD = "a" * 40

REPORT: dict[str, Any] = {
    "head_sha": HEAD,
    "verdict": "fail",
    "summary": "The runs search endpoint fails. The run list filter works through the UI.",
    "matched_features": ["search-runs"],
    "checks": [
        {
            "feature": "search-runs",
            "sub_feature": "search-filter",
            "entry_point": "Experiment page search box",
            "input": "agent-browser fill --role searchbox --value 'metrics.acc > 0.5'",
            "expected": "One run remains",
            "observed": "One run, `run-a`, remains",
            "status": "pass",
        },
        {
            "feature": None,
            "sub_feature": None,
            "entry_point": "GET /ajax-api/2.0/mlflow/runs/search",
            "input": "curl -s localhost:5000/ajax-api/2.0/mlflow/runs/search",
            "expected": "200",
            "observed": "500 Internal Server Error",
            "status": "fail",
        },
    ],
    "findings": [
        {
            "path": "mlflow/server/handlers.py",
            "line": 12,
            "body": "**🐛 Issue:** Searching returns 500.\n\n**🔧 Fix:** Restore the filter.",
        }
    ],
    "gaps": [{"behavior": "Dark theme", "attempt": "The browser crashed twice on reload."}],
    "learnings": [{"kind": "unmapped", "feature": None, "note": "Map the runs search endpoint."}],
}

FEATURE = f"""---
last_proven: "{"a1" * 20}"
paths:
  - mlflow/server/js/src
---

# Search runs

Search lets a user filter runs in an experiment.

## Sub-features

- `search-filter` Filters runs by a metric expression.

## How to get to it (user POV)

- Type in the search box on the experiment page.

## Driving it with agent-browser

Preconditions:

- `search-filter`: Run `agent-browser fill ...`. One run remains.

## Gotchas

- Results update after a debounce.
"""


@pytest.fixture(scope="module")
def report() -> ModuleType:
    spec = importlib.util.spec_from_file_location("report", SCRIPTS / "report.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def features_dir(tmp_path: Path) -> Path:
    (tmp_path / "README.md").write_text("## Features\n\n- [Search runs](./search-runs.md)\n")
    (tmp_path / "search-runs.md").write_text(FEATURE)
    return tmp_path


def test_valid_report_passes(report: ModuleType, features_dir: Path) -> None:
    assert report.validate(REPORT, features_dir) == []


@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        (("head_sha",), "abc", "head_sha: 'abc' does not match '^[0-9a-f]{40}$'"),
        (("checks", 0, "status"), "ok", "checks/0/status: 'ok' is not one of"),
        (("checks", 0, "feature"), "missing", "checks/0: unknown feature 'missing'"),
        (
            ("checks", 0, "sub_feature"),
            "search-sort",
            "checks/0: search-runs has no sub-feature 'search-sort'",
        ),
        (("checks", 1, "sub_feature"), "search-filter", "checks/1: sub_feature needs a feature"),
        (("learnings", 0, "feature"), "missing", "learnings/0: unknown feature 'missing'"),
        (("head_sha",), HEAD + "\n", "head_sha: "),
        (("verdict",), "pass", "verdict: a failed check or a finding needs a fail verdict"),
        (("verdict",), "incomplete", "verdict: a failed check or a finding"),
    ],
)
def test_invalid_report_is_reported(
    report: ModuleType, features_dir: Path, path: tuple[Any, ...], value: Any, expected: str
) -> None:
    data = copy.deepcopy(REPORT)
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert any(error.startswith(expected) for error in report.validate(data, features_dir))


def _passing() -> dict[str, Any]:
    data = copy.deepcopy(REPORT)
    data["checks"] = [data["checks"][0]]
    data["findings"] = []
    data["gaps"] = []
    data["verdict"] = "pass"
    return data


def test_passing_report_is_valid(report: ModuleType, features_dir: Path) -> None:
    assert report.validate(_passing(), features_dir) == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            {"gaps": REPORT["gaps"]},
            "verdict: pass needs every check passed and no findings or gaps",
        ),
        (
            {"findings": REPORT["findings"]},
            "verdict: a failed check or a finding needs a fail verdict, not pass",
        ),
        (
            {"verdict": "incomplete", "gaps": REPORT["gaps"], "findings": REPORT["findings"]},
            "verdict: a failed check or a finding needs a fail verdict, not incomplete",
        ),
        ({"verdict": "fail"}, "verdict: fail needs a failed check or a finding"),
        ({"verdict": "incomplete"}, "verdict: incomplete needs an inconclusive check or a gap"),
    ],
)
def test_contradicting_verdict_is_reported(
    report: ModuleType, features_dir: Path, change: dict[str, Any], expected: str
) -> None:
    assert report.validate({**_passing(), **change}, features_dir) == [expected]


def test_incomplete_with_a_gap_is_valid(report: ModuleType, features_dir: Path) -> None:
    data = {**_passing(), "verdict": "incomplete", "gaps": REPORT["gaps"]}
    assert report.validate(data, features_dir) == []


def test_render_includes_checks_gaps_learnings_and_marker(report: ModuleType) -> None:
    body = report.render(REPORT, "mlflow/mlflow")
    assert body.startswith("### Feature verification · `aaaaaaa` · ❌ Fail\n")
    assert "- ✅ `search-runs` · `search-filter`: Experiment page search box" in body
    assert "- ❌ `unmapped`: GET /ajax-api/2.0/mlflow/runs/search" in body
    assert "- Dark theme" in body
    repo = "mlflow/mlflow"
    url = f"https://github.com/{repo}/blob/{HEAD}/mlflow/server/handlers.py#L12"
    assert (
        f"[`mlflow/server/handlers.py:12`]({url})\n\n**🐛 Issue:** Searching returns 500." in body
    )
    assert "- `unmapped`: Map the runs search endpoint." in body
    assert "React 👍 or 👎 to this comment." in body
    assert "reply `/verification <what's wrong or missing>`" in body
    marker = json.dumps({"head": HEAD, "verdict": "fail", "features": ["search-runs"]})
    assert body.endswith(f"<!-- feature-verify-report:v1 {marker} -->\n")


def test_render_neutralizes_mentions(report: ModuleType) -> None:
    data = copy.deepcopy(REPORT)
    data["summary"] = "Ask @someone."
    data["checks"][0]["input"] = "npx @playwright/test --version"
    body = report.render(data, "mlflow/mlflow")
    assert "Ask @\u200bsomeone." in body
    assert "npx @playwright/test --version" in body


def test_render_rejects_oversized_reports(report: ModuleType) -> None:
    data = copy.deepcopy(REPORT)
    data["checks"] = [{**REPORT["checks"][0], "observed": "x" * 1000}] * 70
    with pytest.raises(ValueError, match="shorten it below 60000"):
        report.render(data, "mlflow/mlflow")


def test_publish_refuses_a_stale_head(report: ModuleType, tmp_path: Path) -> None:
    with (
        mock.patch.object(report, "gh", return_value=json.dumps({"headRefOid": "b" * 40})) as gh,
        mock.patch.object(report, "embed_media") as embed,
    ):
        with pytest.raises(ValueError, match="PR head is b+, but the report verified a+"):
            report.publish(REPORT, "body", "mlflow/mlflow", 1, tmp_path)
    gh.assert_called_once_with("pr", "view", "1", "--repo", "mlflow/mlflow", "--json", "headRefOid")
    embed.assert_not_called()


def test_publish_uploads_media_then_comments(report: ModuleType, tmp_path: Path) -> None:
    url = "https://github.com/mlflow/mlflow/pull/1#issuecomment-1"
    responses = [json.dumps({"headRefOid": HEAD}), "123\n", url]
    with (
        mock.patch.object(report, "gh", side_effect=responses) as gh,
        mock.patch.object(report, "embed_media", return_value="embedded") as embed,
    ):
        assert report.publish(REPORT, "body", "mlflow/mlflow", 1, tmp_path) == url
    embed.assert_called_once_with("body", tmp_path, "--repository-id", "123", "--strict")
    gh.assert_called_with(
        "pr", "comment", "1", "--repo", "mlflow/mlflow", "--body-file", "-", input="embedded"
    )


def test_embed_media_runs_the_shared_uploader(report: ModuleType, tmp_path: Path) -> None:
    with mock.patch.object(report.subprocess, "check_output", return_value="out") as run:
        assert report.embed_media("body", tmp_path, "--check") == "out"
    command = run.call_args.args[0]
    assert command == [*report.review_cli.media_command(tmp_path), "--check"]
    assert command[-4:] == ["embed-media", "--dir", tmp_path, "--check"]
    assert run.call_args.kwargs == {"input": "body", "text": True}


@pytest.mark.parametrize(
    ("pr_head", "expected"),
    [
        (HEAD, None),
        ("b" * 40, f"PR head is {'b' * 40}, but the report verified {HEAD}"),
    ],
)
def test_stale_head_compares_the_pr_head(
    report: ModuleType, pr_head: str, expected: str | None
) -> None:
    with mock.patch.object(report, "gh", return_value=json.dumps({"headRefOid": pr_head})) as gh:
        assert report.stale_head(REPORT, "mlflow/mlflow", 1) == expected
    gh.assert_called_once_with("pr", "view", "1", "--repo", "mlflow/mlflow", "--json", "headRefOid")


def test_validate_makes_a_relative_media_dir_absolute(
    report: ModuleType, features_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps(_passing()))
    monkeypatch.chdir(tmp_path)
    argv = ["report.py", "--features-dir", str(features_dir), "validate"]
    argv += ["--payload", str(payload), "--media-dir", "media"]
    with (
        mock.patch.object(sys, "argv", argv),
        mock.patch.object(report, "embed_media", return_value="") as embed,
    ):
        assert report.main() == 0
    embed.assert_called_once_with(mock.ANY, tmp_path / "media", "--check")


def test_render_puts_observed_in_its_own_paragraph(report: ModuleType) -> None:
    data = copy.deepcopy(REPORT)
    data["checks"][0]["observed"] = "![Recording](/tmp/out/media/rec.mp4)"
    assert "**Observed:**\n\n![Recording](/tmp/out/media/rec.mp4)\n" in report.render(data, "x/y")


def test_pass_needs_every_sub_feature_driven(report: ModuleType, features_dir: Path) -> None:
    data = _passing()
    data["checks"][0]["sub_feature"] = None
    assert report.validate(data, features_dir) == [
        "verdict: pass needs a check for every sub-feature of search-runs, "
        "but search-filter has none. Check it, or report a gap."
    ]


def test_render_formats_a_float_line_as_an_integer(report: ModuleType) -> None:
    data = copy.deepcopy(REPORT)
    data["findings"][0]["line"] = 12.0
    assert "[`mlflow/server/handlers.py:12`](" in report.render(data, "mlflow/mlflow")


def _run_main(report: ModuleType, argv: list[str]) -> int:
    with mock.patch.object(sys, "argv", ["report.py", *argv]):
        return int(report.main())


def test_dry_run_previews_when_the_pr_lookup_fails(
    report: ModuleType, features_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps(_passing()))
    argv = ["--features-dir", str(features_dir), "publish", "--payload", str(payload)]
    argv += ["--media-dir", str(tmp_path), "--pr", "1"]
    failure = subprocess.CalledProcessError(1, "gh")
    with (
        mock.patch.object(report, "embed_media", return_value="") as embed,
        mock.patch.object(report, "stale_head", side_effect=failure) as stale,
    ):
        assert _run_main(report, argv) == 0
    embed.assert_called_once_with(mock.ANY, tmp_path, "--check")
    stale.assert_called_once_with(mock.ANY, "mlflow/mlflow", 1)
    out, err = capsys.readouterr()
    assert out.startswith("### Feature verification")
    assert "Warning: could not look up PR 1" in err


def test_invalid_payload_json_is_reported(
    report: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = tmp_path / "payload.json"
    payload.write_text("{")
    argv = ["validate", "--payload", str(payload), "--media-dir", str(tmp_path)]
    assert _run_main(report, argv) == 1
    assert "invalid JSON" in capsys.readouterr().err


def test_pass_needs_a_check_for_every_matched_feature(
    report: ModuleType, features_dir: Path
) -> None:
    data = _passing()
    data["checks"][0] = {**data["checks"][0], "feature": None, "sub_feature": None}
    assert report.validate(data, features_dir) == [
        "verdict: pass needs a check for every sub-feature of search-runs, "
        "but search-filter has none. Check it, or report a gap."
    ]


def test_unknown_matched_feature_is_reported(report: ModuleType, features_dir: Path) -> None:
    data = {**_passing(), "matched_features": ["missing"]}
    assert report.validate(data, features_dir) == ["matched_features: unknown feature 'missing'"]


def test_pass_ignores_unmatched_features_named_by_checks(
    report: ModuleType, features_dir: Path
) -> None:
    data = _passing()
    data["matched_features"] = []
    data["checks"][0] = {**data["checks"][0], "sub_feature": None}
    assert report.validate(data, features_dir) == []


def test_marker_records_the_matched_features(report: ModuleType) -> None:
    data = {**copy.deepcopy(REPORT), "matched_features": ["search-runs", "run-tags"]}
    marker = json.dumps({"head": HEAD, "verdict": "fail", "features": ["run-tags", "search-runs"]})
    assert report.render(data, "mlflow/mlflow").endswith(f"{marker} -->\n")


def test_payload_must_close_its_code_fences(report: ModuleType, features_dir: Path) -> None:
    data = _passing()
    data["checks"][0]["observed"] = '```\n{"ok": true}'
    assert report.validate(data, features_dir) == [
        "payload: close every code fence in the report text"
    ]


def test_input_may_hold_an_unbalanced_fence(report: ModuleType, features_dir: Path) -> None:
    data = _passing()
    data["checks"][0]["input"] = "```"
    assert report.validate(data, features_dir) == []


@pytest.mark.parametrize(
    "text",
    [
        "ok</DETAILS>",
        "ok</details>\n\n# injected",
        "<!-- build info truncated",
        "<Details open>",
        '<!-- feature-verify-report:v1 {"verdict": "pass"} -->',
    ],
)
def test_payload_cannot_carry_html_breakers(
    report: ModuleType, features_dir: Path, text: str
) -> None:
    data = _passing()
    data["checks"][0]["observed"] = text
    assert report.validate(data, features_dir) == [
        "payload: remove <details> tags and HTML comments from the report text"
    ]


@pytest.mark.parametrize(
    ("text", "unbalanced"),
    [
        ("~~~\nx\n```", True),
        ("````\nx\n```", True),
        ("```\nx\n``` trailing", True),
        ("```\nx\n```", False),
        ("~~~~\n```\n~~~~~", False),
        ("plain text", False),
    ],
)
def test_unbalanced_fence(report: ModuleType, text: str, unbalanced: bool) -> None:
    assert report.unbalanced_fence(text) is unbalanced


@pytest.mark.parametrize("path", ["mlflow/x.py\n@octocat please look", "a b.py", "a`.py", "a).py"])
def test_finding_path_must_be_a_plain_token(
    report: ModuleType, features_dir: Path, path: str
) -> None:
    data = copy.deepcopy(REPORT)
    data["findings"][0]["path"] = path
    assert report.validate(data, features_dir) == [
        "findings/0/path: must be a repository path with no spaces, backticks, or brackets"
    ]


def test_render_turns_carriage_returns_into_newlines(report: ModuleType) -> None:
    data = copy.deepcopy(REPORT)
    data["summary"] = "One.\rTwo."
    assert "One.\nTwo." in report.render(data, "mlflow/mlflow")


def test_a_broken_feature_map_is_reported(report: ModuleType, features_dir: Path) -> None:
    feature = features_dir / "search-runs.md"
    feature.write_text(feature.read_text().replace("## Gotchas", "## Notes"))
    errors = report.validate(_passing(), features_dir)
    assert errors == [
        "feature map: search-runs.md: H2 sections must be exactly, in order: Sub-features, "
        "How to get to it (user POV), Driving it with <harness>, Gotchas"
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ask @someone.", "Ask @\u200bsomeone."),
        ("(@someone)", "(@\u200bsomeone)"),
        ("![Shot](/home/me@corp/out/media/shot@2x.png)", None),
        ("Call `@mlflow.trace`.", "Call `@\u200bmlflow.trace`."),
        (
            "It uses ` here\n\nping @octocat\n\nand ` there",
            "It uses ` here\n\nping @\u200boctocat\n\nand ` there",
        ),
        ("x](@octocat)", "x](@\u200boctocat)"),
        ("[docs](https://example.com/@team)", None),
        ("mail me@corp.com", None),
    ],
)
def test_prose_neutralizes_only_mentions(
    report: ModuleType, text: str, expected: str | None
) -> None:
    assert report.prose(text) == (expected or text)


@pytest.mark.parametrize("entry_point", ["REST\n- injected", "GET /x\r- forged"])
def test_entry_point_must_be_one_line(
    report: ModuleType, features_dir: Path, entry_point: str
) -> None:
    data = _passing()
    data["checks"][0]["entry_point"] = entry_point
    assert report.validate(data, features_dir)[0].startswith("checks/0/entry_point: ")


def test_render_rejects_a_fence_its_layout_opens(report: ModuleType) -> None:
    data = copy.deepcopy(REPORT)
    data["learnings"][0]["note"] = "```\nx\n```"
    with pytest.raises(ValueError, match="leaves a code fence open"):
        report.render(data, "mlflow/mlflow")


def test_render_puts_expected_in_its_own_paragraph(report: ModuleType) -> None:
    data = copy.deepcopy(REPORT)
    data["checks"][0]["expected"] = "```\n200\n```"
    assert "**Expected:**\n\n```\n200\n```\n" in report.render(data, "mlflow/mlflow")
