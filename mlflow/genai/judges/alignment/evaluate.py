"""Orchestration for `mlflow judge evaluate` (see mlflow/cli/judge.py)."""

from __future__ import annotations

import logging
import time
from typing import Any

from mlflow.entities import Metric
from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.entities.trace import Trace
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.alignment.metrics import summarize
from mlflow.genai.judges.alignment.state import load_split
from mlflow.genai.scorers.registry import get_scorer
from mlflow.tracing.fluent import search_traces
from mlflow.tracking import MlflowClient
from mlflow.tracking.fluent import set_experiment

_logger = logging.getLogger(__name__)


def _human_label(trace: Trace, judge_name: str) -> Any:
    """Value of the first HUMAN-source assessment named like the judge, or None.

    "true"/"false" strings from Databricks ReviewApp categorical bool schemas
    are coerced to bool so they compare equal to bool judge outputs.
    """
    target = judge_name.lower().strip()
    for assessment in trace.info.assessments or []:
        if (
            assessment.name.lower().strip() == target
            and assessment.source.source_type == AssessmentSourceType.HUMAN
        ):
            value = assessment.feedback.value if assessment.feedback else None
            if isinstance(value, str) and value.lower() in ("true", "false"):
                return value.lower() == "true"
            return value
    return None


def load_labeled_traces(experiment_id: str, judge_name: str) -> list[Trace]:
    """Traces in the experiment that carry a human label for the judge."""
    traces = search_traces(experiment_ids=[experiment_id], return_type="list")
    labeled = [t for t in traces if _human_label(t, judge_name) is not None]
    if not labeled:
        raise MlflowException(
            f"No HUMAN-source feedback named '{judge_name}' found on any trace in "
            f"experiment {experiment_id}. Label traces in the review app first.",
        )
    return labeled


def _ensure_active_experiment(experiment_id: str) -> None:
    """Make the experiment the active one.

    Registered MemAlign judges fetch their episodic-memory traces by plain
    trace ID, which on Databricks resolves only against the ACTIVE
    experiment's trace destination. Without this, the judge runs with 0/N
    memory.
    """
    experiment = MlflowClient().get_experiment(experiment_id)
    set_experiment(experiment_name=experiment.name)


def evaluate_judge(
    experiment_id: str,
    name: str,
    split: str = "all",
    repeats: int = 5,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Run a registered judge over human-labeled traces and summarize agreement.

    Returns the summary dict from :py:func:`mlflow.genai.judges.alignment.metrics.summarize`
    and logs an MLflow run with params/metrics/summary artifact in the experiment.
    """
    judge = get_scorer(name=name, experiment_id=experiment_id)
    _ensure_active_experiment(experiment_id)
    labeled = load_labeled_traces(experiment_id, name)

    if split != "all":
        split_map = load_split(experiment_id, name)
        if split_map is None:
            _logger.warning(f"No persisted split for judge '{name}'; falling back to all traces.")
        else:
            wanted = set(split_map.get(split, []))
            labeled = [t for t in labeled if t.info.trace_id in wanted]
            if not labeled:
                raise MlflowException(
                    f"The '{split}' split contains no human-labeled traces for judge '{name}'."
                )

    human = [_human_label(t, name) for t in labeled]
    repeat_outputs = []
    for _ in range(repeats):
        values = []
        for t in labeled:
            out = judge(trace=t)
            values.append(getattr(out, "value", out))
        repeat_outputs.append(values)

    summary = summarize(human, repeat_outputs, confidence=confidence, seed=seed)
    _log_run(experiment_id, name, split, repeats, confidence, seed, summary)
    return summary


def _log_run(
    experiment_id: str,
    name: str,
    split: str,
    repeats: int,
    confidence: float,
    seed: int,
    summary: dict[str, Any],
) -> str:
    client = MlflowClient()
    run = client.create_run(
        experiment_id,
        tags={
            "mlflow.runName": f"judge evaluate {name}",
            "mlflow.judgeEvaluate.name": name,
        },
    )
    run_id = run.info.run_id
    params = {
        "judge_name": name,
        "split": split,
        "repeats": repeats,
        "confidence": confidence,
        "seed": seed,
        "n_traces": summary["n_traces"],
    }
    for key, value in params.items():
        client.log_param(run_id, key, value)
    metrics = {
        "agreement_mean": summary["agreement_mean"],
        "agreement_ci_low": summary["agreement_ci_t"][0],
        "agreement_ci_high": summary["agreement_ci_t"][1],
        "pooled_agreement": summary["pooled"]["agreement"],
        "self_consistency": summary["self_consistency"],
    }
    if summary["pooled"].get("kappa") is not None:
        metrics["pooled_kappa"] = summary["pooled"]["kappa"]
    if summary["pooled"].get("mae") is not None:
        metrics["pooled_mae"] = summary["pooled"]["mae"]
    client.log_batch(
        run_id,
        metrics=[Metric(k, float(v), int(time.time() * 1000), 0) for k, v in metrics.items()],
    )
    client.log_dict(run_id, summary, "judge_evaluate_summary.json")
    client.set_terminated(run_id)
    return run_id
