#!/usr/bin/env python
"""Dev-only e2e seeding for `mlflow judge align` on e2-dogfood.

NOT part of the shipped CLI and NOT collected by pytest. This script
SYNTHESIZES traces and simulated HUMAN feedback on purpose — the only place
fake data is allowed (the `mlflow judge *` CLI has no seed/demo/simulate
flags by design).

Requires env: MLFLOW_TRACKING_URI=databricks, DATABRICKS_HOST,
DATABRICKS_TOKEN, MLFLOW_DISABLE_TELEMETRY=true.

Usage:
  python dev/judge_align_e2e.py seed [--count 30]
  python dev/judge_align_e2e.py label --experiment-id ID --name correctness
  python dev/judge_align_e2e.py status --experiment-id ID --name correctness
"""

from __future__ import annotations

import argparse
import time

import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType
from mlflow.genai.utils.trace_utils import (
    extract_request_from_trace,
    extract_response_from_trace,
)

JUDGE_NAME = "correctness"

# (question, expected answer). Every 3rd trace deliberately answers wrong so
# the judge has real disagreements to align on.
QA = [
    ("What is 2+2?", "4"),
    ("What is the capital of France?", "Paris"),
    ("What is 7*6?", "42"),
    ("What color is the sky on a clear day?", "blue"),
    ("What is 10-3?", "7"),
    ("What is the largest planet in the solar system?", "Jupiter"),
    ("How many days are in a week?", "7"),
    ("What is 3 squared?", "9"),
    ("What ocean is on the east coast of the USA?", "Atlantic"),
    ("What is 15 divided by 3?", "5"),
    ("What is the chemical symbol for water?", "H2O"),
    ("What is 100 minus 45?", "55"),
    ("How many continents are there?", "7"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is 9+8?", "17"),
    ("What gas do plants absorb from the air?", "carbon dioxide"),
    ("What is 5 times 5?", "25"),
    ("What is the smallest prime number?", "2"),
    ("What is 12*11?", "132"),
    ("What is the capital of Italy?", "Rome"),
    ("What is 20 percent of 50?", "10"),
    ("What is the boiling point of water in Celsius?", "100"),
    ("What is 8 squared?", "64"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What is 6*7?", "42"),
    ("What is the capital of Spain?", "Madrid"),
    ("What is 14 minus 6?", "8"),
    ("How many hours are in a day?", "24"),
    ("What is 11*11?", "121"),
    ("What is the capital of Germany?", "Berlin"),
]


@mlflow.trace
def answer(question: str, reply: str) -> str:
    """Fake 'model' that returns a canned reply for the given question."""
    return reply


def _expected(question: str) -> str:
    return dict(QA)[question]


def seed(count: int) -> None:
    from databricks.sdk import WorkspaceClient

    user = WorkspaceClient().current_user.me().user_name
    experiment_name = f"/Users/{user}/judge-align-e2e-{int(time.time())}"
    experiment_id = mlflow.set_experiment(experiment_name).experiment_id
    print(f"experiment_id={experiment_id}")
    print(f"experiment_name={experiment_name}")
    for i, (question, expected) in enumerate(QA[:count]):
        # every 3rd answer is wrong on purpose
        reply = "definitely not " + expected if i % 3 == 0 else expected
        answer(question, reply)
    print(f"seeded {min(count, len(QA))} traces")


def label(experiment_id: str, name: str) -> None:
    """Simulate reviewers: HUMAN feedback named `name` = answer correctness."""
    traces = mlflow.search_traces(experiment_ids=[experiment_id], return_type="list")
    labeled = 0
    for trace in traces:
        request = extract_request_from_trace(trace) or ""
        question = next(q for q, _ in QA if q in request)
        response = extract_response_from_trace(trace) or ""
        expected = _expected(question)
        # deterministic reviewer rule: correct answer -> True, else False
        value = expected.lower() in response.lower()
        mlflow.log_feedback(
            trace_id=trace.info.trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="dev-e2e-simulator"
            ),
            rationale="automated e2e label: answer matches expected",
        )
        labeled += 1
    print(f"labeled {labeled} traces with HUMAN feedback named {name!r}")


def status(experiment_id: str, name: str) -> None:
    traces = mlflow.search_traces(experiment_ids=[experiment_id], return_type="list")
    labeled = sum(
        1
        for t in traces
        if any(
            a.name.lower().strip() == name.lower().strip()
            and a.source.source_type == AssessmentSourceType.HUMAN
            for a in (t.info.assessments or [])
        )
    )
    print(f"traces={len(traces)} labeled={labeled}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_seed = sub.add_parser("seed")
    p_seed.add_argument("--count", type=int, default=30)
    p_label = sub.add_parser("label")
    p_label.add_argument("--experiment-id", required=True)
    p_label.add_argument("--name", default=JUDGE_NAME)
    p_status = sub.add_parser("status")
    p_status.add_argument("--experiment-id", required=True)
    p_status.add_argument("--name", default=JUDGE_NAME)
    args = parser.parse_args()
    if args.cmd == "seed":
        seed(args.count)
    elif args.cmd == "label":
        label(args.experiment_id, args.name)
    else:
        status(args.experiment_id, args.name)


if __name__ == "__main__":
    main()
