"""Write the risky-paths result to an MLflow trace.

Consumes the file check.py wrote plus the PR metadata, and logs one trace. The result goes to
the trace only: the workflow log is public, so this prints a status line and nothing else. Needs
DATABRICKS_HOST, DATABRICKS_TOKEN, and RISKY_PATHS_MLFLOW_EXPERIMENT_ID; without them it prints
a reason and exits 0 so the review never fails.
"""

import argparse
import json
import os
import sys
from typing import Any


def trace_fields(
    pr: dict[str, Any], check: dict[str, Any], model: str, dry_run: bool
) -> tuple[dict[str, str], dict[str, str]]:
    result = check["result"]
    tags = {
        "pr_number": str(pr["number"]),
        "pr_url": pr.get("html_url", ""),
        "head_sha": pr["head"]["sha"],
        "model": model,
        "mode": "shadow",
        "dry_run": str(dry_run).lower(),
        "source": "review-workflow",
    }
    attributes = {
        "flag": str(result["flag"]).lower(),
        "impact": result["impact"],
        "findings": str(len(result["findings"])),
        "inventory": str(len(result["inventory"])),
        "cost_usd": str(check.get("cost_usd") or ""),
    }
    return tags, attributes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pr-json", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not (
        os.environ.get("DATABRICKS_TOKEN")
        and os.environ.get("DATABRICKS_HOST")
        and os.environ.get("RISKY_PATHS_MLFLOW_EXPERIMENT_ID")
    ):
        sys.stdout.write("trace skipped: credentials or experiment not configured\n")
        return
    import mlflow

    mlflow.set_tracking_uri("databricks")
    client = mlflow.tracking.MlflowClient()
    # Prime the UC trace location: without set_experiment, start_trace returns
    # a workspace-scoped id.
    exp_id = os.environ["RISKY_PATHS_MLFLOW_EXPERIMENT_ID"]
    mlflow.set_experiment(client.get_experiment(exp_id).name)
    with open(args.pr_json) as f:
        pr = json.load(f)
    with open(args.result) as f:
        check = json.load(f)
    tags, attributes = trace_fields(pr, check, args.model, args.dry_run)
    span = client.start_trace(
        name=f"risky-paths-pr-{pr['number']}",
        experiment_id=exp_id,
        inputs={"pr_number": pr["number"], "head_sha": pr["head"]["sha"]},
        tags=tags,
        attributes=attributes,
    )
    # start_trace returns a NoOpSpan instead of raising when span creation fails.
    if isinstance(span, mlflow.entities.NoOpSpan):
        sys.stdout.write("trace skipped: span creation was a no-op\n")
        return
    client.end_trace(span.trace_id, outputs=check["result"], status="OK")
    sys.stdout.write("trace written\n")


if __name__ == "__main__":
    main()
