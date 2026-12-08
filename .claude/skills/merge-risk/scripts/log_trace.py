"""Write the merge-risk verdict to an MLflow trace.

Consumes the agent's verdict.json and signals.json plus the PR metadata, and
logs one structured trace for the weekly calibration pass. Needs
DATABRICKS_HOST, DATABRICKS_TOKEN, and MERGE_RISK_MLFLOW_EXPERIMENT_ID;
without them it prints a reason and exits 0 so the review never fails.
"""

import argparse
import json
import os
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pr-json", required=True)
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    if not (
        os.environ.get("DATABRICKS_TOKEN")
        and os.environ.get("DATABRICKS_HOST")
        and os.environ.get("MERGE_RISK_MLFLOW_EXPERIMENT_ID")
    ):
        sys.stdout.write("trace skipped: credentials or experiment not configured\n")
        return
    import mlflow

    mlflow.set_tracking_uri("databricks")
    client = mlflow.tracking.MlflowClient()
    # Prime the UC trace location: without set_experiment, start_trace returns
    # a workspace-scoped id that assessments cannot resolve.
    exp_id = os.environ["MERGE_RISK_MLFLOW_EXPERIMENT_ID"]
    mlflow.set_experiment(client.get_experiment(exp_id).name)
    with open(args.pr_json) as f:
        pr = json.load(f)
    with open(args.verdict) as f:
        verdict = json.load(f)
    with open(args.signals) as f:
        signals = json.load(f)
    t = client.start_trace(
        name=f"merge-risk-pr-{pr['number']}",
        experiment_id=exp_id,
        tags={
            "pr_number": str(pr["number"]),
            "pr_url": pr.get("html_url", ""),
            "author": signals.get("author") or "unknown",
            "author_type": signals.get("author_type") or "unknown",
            "head_sha": pr["head"]["sha"],
            "model": args.model,
            "rubric": "v3",
            "source": "review-workflow",
        },
        attributes={
            "small_change": str(verdict["small_change"]).lower(),
            "borderline": str(bool(verdict.get("borderline"))).lower(),
            "score": str(verdict.get("score", "")),
            "alignment": verdict.get("alignment", "unknown"),
            "impact": verdict.get("impact", "unknown"),
            "rollback": verdict.get("rollback", "unknown"),
            "error_detection": verdict.get("error_detection", "unknown"),
            "rationale": verdict["rationale"][:1000],
            "floors_hit": ",".join(signals.get("floors_hit", [])) or "none",
            "surfaces_touched": ",".join(signals.get("surfaces_touched", [])),
            "product_areas": ",".join(signals.get("product_areas", [])),
            "changed_files": str(signals.get("changed_files", "")),
            "changed_lines": str(signals.get("changed_lines", "")),
        },
    )
    # start_trace returns a NoOpSpan instead of raising when span creation fails.
    if isinstance(t, mlflow.entities.NoOpSpan):
        sys.stdout.write("trace skipped: span creation was a no-op\n")
        return
    client.end_trace(t.trace_id, status="OK")
    # Assessments (later phases) need UC-form ids; anything else would fail at
    # feedback time, so report it as unusable.
    if not (t.trace_id and t.trace_id.startswith("trace:/")):
        sys.stdout.write(f"trace id is not UC-form, feedback will not work: {t.trace_id}\n")
        return
    sys.stdout.write(f"trace written: {t.trace_id}\n")


if __name__ == "__main__":
    main()
