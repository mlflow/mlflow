import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest import mock

import jsonschema  # type: ignore[import-untyped]
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "risky-paths/scripts"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"risky_paths_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load_script("check")
# evaluate.py runs `import check`; bind it to this copy instead of whatever is on sys.path.
with mock.patch.dict(sys.modules, {"check": check}):
    evaluate = load_script("evaluate")
log_result = load_script("log_result")

RESULT = {
    "inventory": [{"surface": "route", "check": "1", "result": "finding", "reason": "no entry"}],
    "flag": True,
    "impact": "high",
    "summary": "One route has no permission check.",
    "findings": [
        {
            "path": "mlflow/server/handlers.py",
            "line": 10,
            "check": "1",
            "impact": "high",
            "title": "No permission check",
            "evidence": "The handler is not in the table.",
        }
    ],
}


def test_schema_accepts_a_result_and_rejects_extra_fields() -> None:
    schema = check.schema()
    assert "$schema" not in schema
    jsonschema.validate(RESULT, schema)
    with pytest.raises(jsonschema.ValidationError, match="Additional properties"):
        jsonschema.validate({**RESULT, "verdict": "flag"}, schema)


def test_run_keeps_the_cost_of_a_run_with_no_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stdout = '{"subtype": "error_max_budget_usd", "total_cost_usd": 3.02}'
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=stdout, stderr=""),
    )
    with pytest.raises(check.NoResult, match="error_max_budget_usd") as e:
        check.run(tmp_path / "pr.json", tmp_path / "pr.diff", tmp_path, "model-x")
    assert e.value.cost_usd == 3.02


def test_trace_fields_hold_counts_but_no_finding_text() -> None:
    pr = {"number": 7, "html_url": "https://example.test/pull/7", "head": {"sha": "abc"}}
    tags, attributes = log_result.trace_fields(
        pr, {"result": RESULT, "cost_usd": 0.5}, "model-x", dry_run=True
    )
    assert tags == {
        "pr_number": "7",
        "pr_url": "https://example.test/pull/7",
        "head_sha": "abc",
        "model": "model-x",
        "mode": "shadow",
        "dry_run": "true",
        "source": "review-workflow",
    }
    assert attributes == {
        "flag": "true",
        "impact": "high",
        "findings": "1",
        "inventory": "1",
        "cost_usd": "0.5",
    }


def row(
    expected: bool, impact: str, flagged: bool, matched: bool, failed: bool = False
) -> dict[str, object]:
    return {
        "expected": expected,
        "impact": impact,
        "flagged": flagged,
        "matched": matched,
        "failed": failed,
        "cost_usd": 0.25,
    }


def test_summarize_counts_only_matched_positives_as_true_positives() -> None:
    metrics = evaluate.summarize([
        row(True, "high", True, True),
        # Flagged for a different issue: not a true positive and not a false positive.
        row(True, "critical", True, False),
        row(True, "medium", False, False),
        row(False, "none", True, False),
        row(False, "none", False, False),
    ])
    assert metrics == {
        "precision": 0.5,
        "recall": pytest.approx(1 / 3),
        "f1": pytest.approx(0.4),
        "high_impact_recall": 0.5,
        "recall_any_flag": pytest.approx(2 / 3),
        "flagged_wrong_issue": 1.0,
        "false_positives": 1.0,
        "failed_runs": 0.0,
        "cost_usd": 1.25,
        "pull_requests": 5.0,
    }


def test_summarize_counts_a_failed_run_as_a_miss() -> None:
    metrics = evaluate.summarize([
        row(True, "high", True, True),
        row(True, "high", False, False, failed=True),
        row(False, "none", False, False, failed=True),
    ])
    assert metrics["recall"] == 0.5
    assert metrics["high_impact_recall"] == 0.5
    assert metrics["false_positives"] == 0.0
    assert metrics["flagged_wrong_issue"] == 0.0
    assert metrics["failed_runs"] == 2.0
    assert metrics["pull_requests"] == 3.0


def test_summarize_handles_an_empty_set() -> None:
    assert evaluate.summarize([])["f1"] == 0.0


def test_score_records_a_judge_failure_as_a_failed_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> bool:
        raise TimeoutError("judge timed out")

    monkeypatch.setattr(evaluate, "judge", fail)
    outputs = {"flag": True, "findings": RESULT["findings"], "cost_usd": 0.5}
    expectations = {"flag": True, "impact": "high", "findings": ["No permission check"]}
    assert evaluate.score(outputs, expectations, "model-x", "") == {
        "expected": True,
        "impact": "high",
        "flagged": True,
        "matched": False,
        "failed": True,
        "cost_usd": 0.5,
    }


def test_summarize_keeps_a_failed_judge_out_of_flagged_wrong_issue() -> None:
    metrics = evaluate.summarize([row(True, "high", True, False, failed=True)])
    assert metrics["flagged_wrong_issue"] == 0.0
    assert metrics["failed_runs"] == 1.0


def test_score_keeps_the_spend_of_a_judge_with_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = '{"subtype": "error_max_structured_output_retries", "total_cost_usd": 0.4}'
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: mock.Mock(stdout=stub))
    outputs = {"flag": True, "findings": RESULT["findings"], "cost_usd": 0.5}
    expectations = {"flag": True, "impact": "high", "findings": ["No permission check"]}
    assert evaluate.score(outputs, expectations, "model-x", "") == {
        "expected": True,
        "impact": "high",
        "flagged": True,
        "matched": False,
        "failed": True,
        "cost_usd": pytest.approx(0.9),
    }


def test_score_adds_the_judge_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluate, "judge", lambda *args: (True, 0.25))
    outputs = {"flag": True, "findings": RESULT["findings"], "cost_usd": 0.5}
    expectations = {"flag": True, "impact": "high", "findings": ["No permission check"]}
    row = evaluate.score(outputs, expectations, "model-x", "")
    assert row["matched"] is True
    assert row["cost_usd"] == 0.75


def test_score_skips_the_judge_for_a_clean_pull_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluate, "judge", lambda *args: pytest.fail("judge was called"))
    outputs = {"flag": True, "findings": RESULT["findings"], "cost_usd": 0.5}
    row = evaluate.score(outputs, {"flag": False}, "model-x", "")
    assert row["flagged"] is True
    assert row["matched"] is False
    assert row["failed"] is False
