"""Evaluation of registered judges against human feedback."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from mlflow.cli.genai_eval_utils import extract_assessments_from_results
from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.environment_variables import MLFLOW_GENAI_EVAL_MAX_WORKERS
from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation.comparison.significance_tests import _bootstrap_mean_ci
from mlflow.genai.scorers.registry import get_scorer


def _human_label(trace, judge_name):
    # Kept temporarily for the existing align implementation; removed in the align rewrite.
    for assessment in trace.info.assessments or []:
        if (
            assessment.name.lower().strip() == judge_name.lower().strip()
            and assessment.source.source_type == AssessmentSourceType.HUMAN
        ):
            value = assessment.feedback.value if assessment.feedback else None
            if isinstance(value, str) and value.lower() in ("true", "false"):
                return value.lower() == "true"
            return value
    return None


def _judge_values(judge, traces):
    # Kept temporarily for the existing align implementation; removed in the align rewrite.
    def call(trace):
        try:
            out = judge(trace=trace)
            return getattr(out, "value", out)
        except Exception:
            return None

    workers = min(len(traces), max(1, MLFLOW_GENAI_EVAL_MAX_WORKERS.get()))
    if not workers:
        return []
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ScorerCall") as executor:
        return list(executor.map(call, traces))


def _ensure_active_experiment(experiment_id):
    from mlflow.tracking.fluent import set_experiment

    set_experiment(experiment_id=experiment_id)


def _label(trace, name):
    from mlflow.genai.judges.optimizers.dspy_utils import (
        _resolve_assessment_conflicts,
        _sanitize_assessment_name,
    )

    assessments = _resolve_assessment_conflicts([
        a
        for a in trace.info.assessments or []
        if _sanitize_assessment_name(a.name) == _sanitize_assessment_name(name)
        and a.source.source_type == AssessmentSourceType.HUMAN
        and a.feedback
        and a.feedback.value is not None
    ])
    return assessments[0].feedback.value if assessments else None


def _summarize(human, outputs, numeric):
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        cohen_kappa_score,
        mean_absolute_error,
        precision_recall_fscore_support,
    )

    paired = [(human[trace_id], values) for trace_id, values in outputs.items() if values]
    if not paired:
        raise MlflowException.invalid_parameter_value("No successful scorer assessments found.")

    trace_agreement = np.array([
        accuracy_score([label == value for value in values], [True] * len(values))
        for label, values in paired
    ])
    agreement = float(trace_agreement.mean())
    interval = (
        (agreement, agreement)
        if np.all(trace_agreement == trace_agreement[0])
        else _bootstrap_mean_ci(trace_agreement, 0.95)
    )
    labels = [label for label, values in paired for _ in values]
    predictions = [value for _, values in paired for value in values]
    summary = {
        "n_traces": len(paired),
        "agreement": agreement,
        "agreement_ci": interval,
        "self_consistency": float(
            np.mean([Counter(values).most_common(1)[0][1] / len(values) for _, values in paired])
        ),
    }
    if numeric:
        summary["mae"] = float(mean_absolute_error(labels, predictions))
    else:
        if len({type(value) for value in labels + predictions}) > 1:
            raise MlflowException.invalid_parameter_value(
                "Human feedback and scorer results must have the same value type."
            )
        classes = sorted(set(labels) | set(predictions))
        kappa = cohen_kappa_score(labels, predictions) if len(classes) > 1 else None
        summary["kappa"] = float(kappa) if kappa is not None and np.isfinite(kappa) else None
        precision, recall, _, _ = precision_recall_fscore_support(
            labels, predictions, labels=classes, zero_division=0
        )
        summary["per_class"] = {
            str(label): {"precision": float(p), "recall": float(r)}
            for label, p, r in zip(classes, precision, recall)
        }
    return summary


def _evaluate_traces(judge, traces, repeats=1):
    from mlflow.genai import evaluate

    human = {t.info.trace_id: _label(t, judge.name) for t in traces}
    human = {trace_id: label for trace_id, label in human.items() if label is not None}
    traces = [t for t in traces if t.info.trace_id in human]
    if not traces:
        raise MlflowException.invalid_parameter_value(
            f"No human feedback named '{judge.name}' found on the traces."
        )
    outputs = {trace_id: [] for trace_id in human}
    for _ in range(repeats):
        result = evaluate(data=traces, scorers=[judge])
        if result.result_df is None:
            raise MlflowException("Evaluation did not return per-row results.")
        for row in extract_assessments_from_results(result.result_df, result.run_id):
            for assessment in row.assessments:
                if (
                    row.trace_id in outputs
                    and assessment.name == judge.name
                    and assessment.error is None
                    and assessment.result is not None
                ):
                    outputs[row.trace_id].append(assessment.result)
    summary = _summarize(human, outputs, judge.feedback_value_type in (int, float))
    summary["n_repeats"] = repeats
    return summary


def evaluate_judge(experiment_id, name, repeats=5):
    from mlflow.tracing.fluent import search_traces
    from mlflow.tracking.fluent import set_experiment

    if repeats < 1:
        raise MlflowException.invalid_parameter_value("Repeats must be at least 1.")
    set_experiment(experiment_id=experiment_id)
    judge = get_scorer(name=name, experiment_id=experiment_id)
    traces = search_traces(
        locations=[experiment_id],
        filter_string=f"feedback.`{name}` IS NOT NULL",
        max_results=1000,
        return_type="list",
    )
    return _evaluate_traces(judge, traces, repeats)
