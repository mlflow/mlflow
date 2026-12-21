"""Orchestration for `mlflow scorers evaluate` (see mlflow/cli/scorers.py)."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from mlflow.entities import Metric
from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.entities.trace import Trace
from mlflow.environment_variables import MLFLOW_GENAI_EVAL_MAX_WORKERS
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.alignment.metrics import summarize
from mlflow.genai.judges.alignment.state import load_split
from mlflow.genai.scorers.registry import get_scorer
from mlflow.tracing.fluent import search_traces
from mlflow.tracking import MlflowClient
from mlflow.tracking.fluent import set_experiment

_logger = logging.getLogger(__name__)


def _human_label(trace: Trace, judge_name: str) -> Any:
    """Value of the first HUMAN-source assessment named like the scorer, or None.

    "true"/"false" strings from Databricks ReviewApp categorical bool schemas
    are coerced to bool so they compare equal to bool scorer outputs.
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


def _judge_values(judge, traces: list[Trace]) -> list[Any]:
    """Call the scorer on every trace in parallel (MLFLOW_GENAI_EVAL_MAX_WORKERS
    threads, default 10), preserving input order. A failed call becomes None so
    one bad LLM response cannot kill a multi-hour run.
    """
    if not traces:
        return []

    def _one(trace):
        try:
            out = judge(trace=trace)
            return getattr(out, "value", out)
        except Exception:
            return None

    workers = min(len(traces), max(1, MLFLOW_GENAI_EVAL_MAX_WORKERS.get()))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ScorerCall") as executor:
        return list(executor.map(_one, traces))


def load_labeled_traces(experiment_id: str, judge_name: str) -> list[Trace]:
    """Traces in the experiment that carry a human label for the scorer."""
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
    """Run a registered scorer over human-labeled traces and summarize agreement.

    Returns the summary dict from :py:func:`mlflow.genai.judges.alignment.metrics.summarize`
    and logs an MLflow run with params/metrics/summary artifact in the experiment.
    """
    judge = get_scorer(name=name, experiment_id=experiment_id)
    _ensure_active_experiment(experiment_id)
    labeled = load_labeled_traces(experiment_id, name)

    if split != "all":
        split_map = load_split(experiment_id, name)
        if split_map is None:
            _logger.warning(f"No persisted split for scorer '{name}'; falling back to all traces.")
        else:
            wanted = set(split_map.get(split, []))
            labeled = [t for t in labeled if t.info.trace_id in wanted]
            if not labeled:
                raise MlflowException(
                    f"The '{split}' split contains no human-labeled traces for scorer '{name}'."
                )

    human = [_human_label(t, name) for t in labeled]
    repeat_outputs = []
    scorer_errors = 0
    for _ in range(repeats):
        values = _judge_values(judge, labeled)
        scorer_errors += values.count(None)
        repeat_outputs.append(values)

    total_calls = repeats * len(labeled)
    if scorer_errors * 2 > total_calls or scorer_errors == total_calls:
        raise MlflowException(
            f"{scorer_errors} of {total_calls} scorer calls failed while evaluating "
            f"'{name}'; the scorer model endpoint is likely broken."
        )
    # metrics skip traces whose scorer value is None in any repeat
    keep = [i for i in range(len(labeled)) if all(ro[i] is not None for ro in repeat_outputs)]
    if not keep:
        raise MlflowException(
            f"all traces had at least one failed scorer call while evaluating '{name}'."
        )
    human = [human[i] for i in keep]
    repeat_outputs = [[ro[i] for i in keep] for ro in repeat_outputs]

    summary = summarize(human, repeat_outputs, confidence=confidence, seed=seed)
    summary["scorer_errors"] = scorer_errors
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
            "mlflow.runName": f"scorer evaluate {name}",
            "mlflow.scorerEvaluate.name": name,
        },
    )
    run_id = run.info.run_id
    params = {
        "scorer_name": name,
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
        "scorer_errors": float(summary.get("scorer_errors", 0)),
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
    client.log_dict(run_id, summary, "scorer_evaluate_summary.json")
    client.set_terminated(run_id)
    return run_id
