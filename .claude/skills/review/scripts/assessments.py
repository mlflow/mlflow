# /// script
# requires-python = ">=3.12"
# dependencies = ["mlflow-tracing>=3.18", "opentelemetry-sdk<1.43", "opentelemetry-api<1.43"]
# ///
"""Attach the publisher's actual outcome to the completed review trace."""

import argparse
import json
import logging
from pathlib import Path

import mlflow
from mlflow.entities import AssessmentSource


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-record", type=Path, required=True)
    parser.add_argument("--posting-result", type=Path, required=True)
    args = parser.parse_args()
    review = json.loads(args.review_record.read_text())
    if not review.get("trace_id") or not args.posting_result.exists():
        return
    outcome = json.loads(args.posting_result.read_text())
    source = AssessmentSource(source_type="CODE", source_id="mlflow-review")
    try:
        for name in ("approved", "comments_posted"):
            mlflow.log_feedback(
                trace_id=review["trace_id"], name=name, value=outcome[name], source=source
            )
    except Exception:
        logging.exception("Could not record the posting outcome; the GitHub review is retained")


if __name__ == "__main__":
    main()
