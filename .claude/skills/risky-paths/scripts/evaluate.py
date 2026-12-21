"""Evaluate the risky-paths skill on a labelled set of merged pull requests.

The labelled set is an MLflow evaluation dataset; nothing about it lives in this repository.
Each record has:

    inputs:       {pr_number, merge_commit, title, body}
    expectations: {flag, impact, findings}   # findings: what a correct result must report

For each record this rebuilds the pull request from a local clone (the tree at the merge commit
and its diff), runs the same check as the review workflow, and scores the result. It logs one
MLflow run with a trace per pull request and these metrics: precision, recall, f1,
high_impact_recall, recall_any_flag, flagged_wrong_issue, false_positives, failed_runs, and
cost_usd. See README.md in this skill for the definitions. In short:

- A true positive is an expected pull request with a reported finding that matches an expected
  one. precision = true positives / (true positives + flagged clean pull requests).
- An expected pull request flagged for a different issue is not a true positive and not a false
  positive, because the finding may be a real issue that nobody reported. It is counted on its
  own as flagged_wrong_issue.
- A pull request whose check fails (budget, timeout, no result) counts as a miss, so it never
  drops out of the metrics.

    uv run --no-project --with 'mlflow[databricks]' --with pyyaml \
        python .claude/skills/risky-paths/scripts/evaluate.py \
        --dataset <catalog.schema.table> --experiment-id <id> --model <model>
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import check

JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["match", "reason"],
    "properties": {"match": {"type": "boolean"}, "reason": {"type": "string"}},
}
JUDGE_PROMPT = """A reviewer reported findings on a pull request. Decide whether at least one
reported finding is the same problem as one of the expected findings: the same weakness in the
same code path (same handler, function, or feature). A finding about a different weakness or a
different code path is not a match, even in the same file.

Expected findings:
{expected}

Reported findings:
{reported}"""


@dataclass
class PreparedPR:
    pr_json: Path
    diff: Path
    checkout: Path


def prepare(repo: Path, inputs: dict[str, Any], root: Path) -> PreparedPR:
    """Rebuild the pull request under root: pr.json, pr.diff, and the tree with the PR applied."""
    commit = inputs["merge_commit"]
    checkout = root / "pr"
    checkout.mkdir()
    archive = subprocess.Popen(["git", "-C", repo, "archive", commit], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", checkout], stdin=archive.stdout, check=True)
    if archive.wait() != 0:
        raise RuntimeError(f"git archive failed for {commit}")
    raw = subprocess.run(
        ["git", "-C", repo, "diff", f"{commit}^", commit], check=True, capture_output=True
    ).stdout
    masked = subprocess.run(
        [check.REPO_ROOT / ".claude/scripts/mask-diff.sh"],
        input=raw,
        check=True,
        capture_output=True,
    ).stdout
    (root / "pr.diff").write_bytes(masked)
    pr = {"number": inputs["pr_number"], "title": inputs["title"], "body": inputs["body"]}
    (root / "pr.json").write_text(json.dumps(pr))
    return PreparedPR(pr_json=root / "pr.json", diff=root / "pr.diff", checkout=checkout)


def judge(
    result: dict[str, Any], expected: list[Any], model: str, claude_args: str
) -> tuple[bool, float | None]:
    """Whether a reported finding matches an expected one, and the judge call's cost."""
    prompt = JUDGE_PROMPT.format(
        expected=json.dumps(expected, indent=1), reported=json.dumps(result["findings"], indent=1)
    )
    cmd = [
        "claude", "--model", model, "--tools", "", "--print", "--output-format", "json",
        "--json-schema", json.dumps(JUDGE_SCHEMA), *shlex.split(claude_args), prompt,
    ]  # fmt: skip
    out = subprocess.run(
        cmd, capture_output=True, text=True, timeout=300, cwd=tempfile.gettempdir()
    )
    doc = json.loads(out.stdout)
    if (verdict := doc.get("structured_output")) is None:
        raise check.NoResult(doc.get("subtype"), doc.get("total_cost_usd"))
    return bool(verdict["match"]), doc.get("total_cost_usd")


def score(
    outputs: dict[str, Any], expectations: dict[str, Any], judge_model: str, claude_args: str
) -> dict[str, Any]:
    """One summarize row; a failed check or judge is a failed, unmatched row."""
    failed = "error" in outputs
    flagged = bool(outputs["flag"])
    matched = False
    cost = outputs.get("cost_usd")
    if flagged and expectations["flag"]:
        try:
            matched, judge_cost = judge(outputs, expectations["findings"], judge_model, claude_args)
        except Exception as e:
            failed = True
            # A judge call that ends without a verdict still spent money.
            judge_cost = getattr(e, "cost_usd", None)
        if judge_cost is not None:
            cost = (cost or 0.0) + judge_cost
    return {
        "expected": bool(expectations["flag"]),
        "impact": expectations.get("impact", "none"),
        "flagged": flagged,
        "matched": matched,
        "failed": failed,
        "cost_usd": cost,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    """rows: {expected, impact, flagged, matched, failed, cost_usd}; a failed row is unflagged."""
    positives = [r for r in rows if r["expected"]]
    high = [r for r in positives if r["impact"] in ("high", "critical")]
    tp = sum(r["matched"] for r in positives)
    fp = sum(r["flagged"] for r in rows if not r["expected"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / len(positives) if positives else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "high_impact_recall": sum(r["matched"] for r in high) / len(high) if high else 0.0,
        "recall_any_flag": sum(r["flagged"] for r in positives) / len(positives)
        if positives
        else 0.0,
        # Not a false positive: the finding may be a real issue that nobody reported.
        "flagged_wrong_issue": float(
            sum(r["flagged"] and not r["matched"] and not r["failed"] for r in positives)
        ),
        "false_positives": float(fp),
        "failed_runs": float(sum(r["failed"] for r in rows)),
        "cost_usd": sum(r["cost_usd"] or 0.0 for r in rows),
        "pull_requests": float(len(rows)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="evaluation dataset name")
    ap.add_argument("--experiment-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort")
    ap.add_argument("--judge-model", help="defaults to --model")
    ap.add_argument(
        "--repo", type=Path, default=check.REPO_ROOT, help="clone with the merge commits"
    )
    ap.add_argument("--claude-args", default="", help="extra arguments for the claude CLI")
    ap.add_argument("--run-name")
    args = ap.parse_args()

    import mlflow
    from mlflow.genai.datasets import get_dataset
    from mlflow.genai.scorers import scorer

    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(experiment_id=args.experiment_id)
    # The trace check calls predict_fn once more on the first record: a full, unbilled review.
    os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"
    rows: list[dict[str, Any]] = []

    @mlflow.trace
    def predict_fn(pr_number: int, merge_commit: str, title: str, body: str) -> dict[str, Any]:
        inputs = {
            "pr_number": pr_number,
            "merge_commit": merge_commit,
            "title": title,
            "body": body,
        }
        try:
            with tempfile.TemporaryDirectory(prefix="pr-") as tmp:
                pr = prepare(args.repo, inputs, Path(tmp))
                out = check.run(
                    pr.pr_json, pr.diff, pr.checkout, args.model, args.effort, args.claude_args
                )
        except Exception as e:
            # Score the failure as a miss instead of dropping the pull request from the metrics.
            cost = getattr(e, "cost_usd", None)
            return {"flag": False, "findings": [], "error": str(e), "cost_usd": cost}
        return {**out["result"], "cost_usd": out["cost_usd"]}

    @scorer
    def correct(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
        """An expected finding is reported, or a clean pull request is not flagged."""
        row = score(outputs, expectations, args.judge_model or args.model, args.claude_args)
        rows.append(row)
        if row["failed"]:
            return False
        return row["matched"] if expectations["flag"] else not row["flagged"]

    @scorer
    def flagged(outputs: dict[str, Any]) -> bool:
        return bool(outputs["flag"])

    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({"dataset": args.dataset, "model": args.model, "effort": args.effort})
        dataset = get_dataset(name=args.dataset)
        mlflow.genai.evaluate(data=dataset, predict_fn=predict_fn, scorers=[correct, flagged])
        if len(rows) != (total := len(dataset.to_df())):
            raise RuntimeError(f"Scored {len(rows)} of {total} pull requests")
        metrics = summarize(rows)
        mlflow.log_metrics(metrics)
    sys.stdout.write(json.dumps(metrics, indent=1) + "\n")


if __name__ == "__main__":
    main()
