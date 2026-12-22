"""Align and evaluate registered judges against human feedback."""

import math
from collections import Counter
from types import ModuleType
from typing import Any, Literal, get_args, get_origin

import numpy as np

from mlflow.cli.genai_eval_utils import extract_assessments_from_results
from mlflow.entities import Trace
from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.exceptions import MlflowException
from mlflow.genai import label_schemas, review_queues
from mlflow.genai.databricks import review_queues as databricks_review_queues
from mlflow.genai.evaluation import evaluate
from mlflow.genai.evaluation.comparison.significance_tests import _bootstrap_mean_ci
from mlflow.genai.judges.base import Judge
from mlflow.genai.scorers.registry import get_scorer
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracing.fluent import search_traces
from mlflow.tracking import get_tracking_uri
from mlflow.tracking.fluent import set_experiment
from mlflow.utils import get_results_from_paginated_fn
from mlflow.utils.uri import is_databricks_uri


def _review_input(value_type: Any, inputs: ModuleType) -> Any:
    options = list(get_args(value_type)) if get_origin(value_type) is Literal else []
    if value_type is bool:
        if inputs is databricks_review_queues:
            return inputs.InputPassFail()
        return inputs.InputPassFail(positive_label="Pass", negative_label="Fail")
    if value_type in (int, float):
        return inputs.InputNumeric()
    return inputs.InputCategorical(options=options) if options else inputs.InputText()


def _queue_traces_for_review(
    experiment_id: str, name: str, traces: list[Trace], value_type: Any
) -> str:
    queue_name = f"align-{name}"
    trace_ids = [trace.info.trace_id for trace in traces]
    missing = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)

    if is_databricks_uri(get_tracking_uri()):
        input_type = _review_input(value_type, databricks_review_queues)
        try:
            question = databricks_review_queues.get_review_question(experiment_id, title=name)
        except MlflowException as e:
            if e.error_code != missing:
                raise
            question = databricks_review_queues.create_review_question(
                experiment_id, title=name, type="FEEDBACK", input=input_type
            )
        queues = get_results_from_paginated_fn(
            lambda limit, token: databricks_review_queues.list_review_queues(
                experiment_id, max_results=limit, page_token=token
            ),
            100,
        )
        queue = next((q for q in queues if q.display_name == queue_name), None)
        if queue is None:
            queue = databricks_review_queues.create_review_queue(
                experiment_id, queue_name, question_ids=[question.question_id]
            )
        databricks_review_queues.add_review_queue_items(
            experiment_id, queue.queue_id, trace_ids=trace_ids
        )
        return queue.url

    input_type = _review_input(value_type, label_schemas)
    try:
        schema = label_schemas.get_label_schema(name=name, experiment_id=experiment_id)
    except MlflowException as e:
        if e.error_code != missing:
            raise
        schema = label_schemas.create_label_schema(
            name=name, type="feedback", input=input_type, experiment_id=experiment_id
        )
    try:
        queue = review_queues.get_review_queue(name=queue_name, experiment_id=experiment_id)
    except MlflowException as e:
        if e.error_code != missing:
            raise
        queue = review_queues.create_review_queue(
            queue_name,
            queue_type="custom",
            schema_ids=[schema.schema_id],
            experiment_id=experiment_id,
        )
    review_queues.add_items_to_review_queue(queue.queue_id, item_ids=trace_ids)
    return (
        f"review queue {queue_name!r} ({queue.queue_id}); "
        f"open the Review tab of experiment {experiment_id}"
    )


def _label(trace: Trace, name: str) -> Any:
    # DSPy is optional and only needed when resolving judge feedback.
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


def _summarize(
    human: dict[str, Any], outputs: dict[str, list[Any]], numeric: bool
) -> dict[str, Any]:
    # scikit-learn is optional and only needed to calculate agreement statistics.
    from sklearn.metrics import (
        cohen_kappa_score,
        mean_absolute_error,
        precision_recall_fscore_support,
    )

    paired = [(human[trace_id], values) for trace_id, values in outputs.items() if values]
    if not paired:
        raise MlflowException.invalid_parameter_value("No successful scorer assessments found.")

    trace_agreement = np.array([
        sum(label == value for value in values) / len(values) for label, values in paired
    ])
    agreement = float(trace_agreement.mean())
    interval = (
        (agreement, agreement)
        if np.all(trace_agreement == trace_agreement[0])
        else _bootstrap_mean_ci(trace_agreement, 0.95)
    )
    labels = [label for label, values in paired for _ in values]
    predictions = [value for _, values in paired for value in values]
    consistency = [
        Counter(values).most_common(1)[0][1] / len(values)
        for _, values in paired
        if len(values) >= 2
    ]
    summary = {
        "n_traces": len(paired),
        "agreement": agreement,
        "agreement_ci": interval,
        "self_consistency": float(np.mean(consistency)) if consistency else None,
    }
    if numeric:
        summary["mae"] = float(mean_absolute_error(labels, predictions))
    else:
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


def _evaluate_traces(judge: Judge, traces: list[Trace], repeats: int = 1) -> dict[str, Any]:
    human = {t.info.trace_id: label for t in traces if (label := _label(t, judge.name)) is not None}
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
            if row.trace_id in outputs:
                outputs[row.trace_id].extend(
                    a.result
                    for a in row.assessments
                    if a.name == judge.name and a.error is None and a.result is not None
                )
    return _summarize(human, outputs, judge.feedback_value_type in (int, float)) | {
        "n_repeats": repeats
    }


def align_judge(
    *,
    experiment_id: str,
    name: str,
    optimizer: Literal["memalign", "gepa", "simba"] = "memalign",
    model: str | None = None,
    max_traces: int = 50,
    filter_string: str | None = None,
    test_fraction: float = 0.3,
    seed: int = 0,
) -> dict[str, Any]:
    """Align a registered judge using human feedback on traces.

    Args:
        experiment_id: Experiment containing the judge and traces.
        name: Name of the registered judge.
        optimizer: Alignment optimizer to use.
        model: Optional model for the optimizer.
        max_traces: Maximum number of traces to search.
        filter_string: Optional trace search filter.
        test_fraction: Fraction of labeled traces held out for testing.
        seed: Random seed for the train/test split.
    """
    if max_traces < 2:
        raise MlflowException.invalid_parameter_value("max_traces must be at least 2.")
    if not 0 < test_fraction < 1:
        raise MlflowException.invalid_parameter_value("test_fraction must be between 0 and 1.")

    # scikit-learn is optional and only needed when splitting traces.
    from sklearn.model_selection import train_test_split

    # Judge optimizers depend on the optional DSPy package.
    from mlflow.genai.judges.optimizers import (
        GEPAAlignmentOptimizer,
        MemAlignOptimizer,
        SIMBAAlignmentOptimizer,
    )

    optimizers = {
        "memalign": (MemAlignOptimizer, "reflection_lm"),
        "gepa": (GEPAAlignmentOptimizer, "model"),
        "simba": (SIMBAAlignmentOptimizer, "model"),
    }
    set_experiment(experiment_id=experiment_id)
    judge = get_scorer(name=name, experiment_id=experiment_id)
    if not isinstance(judge, Judge):
        raise MlflowException.invalid_parameter_value(f"Scorer {name!r} is not a judge.")
    traces = search_traces(
        locations=[experiment_id],
        filter_string=filter_string,
        max_results=max_traces,
        return_type="list",
    )
    if not traces:
        raise MlflowException.invalid_parameter_value("No traces found for alignment.")
    labeled = sorted(
        (t for t in traces if _label(t, name) is not None), key=lambda t: t.info.trace_id
    )
    optimizer_class, model_key = optimizers[optimizer]
    min_train = (
        optimizer_class.get_min_traces_required()
        if hasattr(optimizer_class, "get_min_traces_required")
        else 1
    )
    if len(labeled) - math.ceil(test_fraction * len(labeled)) < min_train:
        queue = _queue_traces_for_review(experiment_id, name, traces, judge.feedback_value_type)
        return {
            "status": "awaiting_labels",
            "message": f"{len(labeled)} human-labeled traces found. Review: {queue}; then rerun.",
        }
    train, test = train_test_split(labeled, test_size=test_fraction, random_state=seed)
    kwargs = {model_key: model} if model is not None else {}
    aligned = judge.align(train, optimizer_class(**kwargs))
    baseline = _evaluate_traces(judge, test)
    candidate = _evaluate_traces(aligned, test)
    if candidate["agreement"] >= baseline["agreement"]:
        aligned.register(name=name, experiment_id=experiment_id)
        message = f"Registered aligned scorer {name!r} as a new version."
    else:
        message = f"Baseline scorer {name!r} was kept; aligned test agreement decreased."
    return {"status": "aligned", "baseline": baseline, "aligned": candidate, "message": message}


def evaluate_judge(*, experiment_id: str, name: str, repeats: int = 5) -> dict[str, Any]:
    """Measure a registered judge's agreement with human feedback.

    Args:
        experiment_id: Experiment containing the judge and traces.
        name: Name of the registered judge.
        repeats: Number of times to evaluate each trace.
    """
    if repeats < 1:
        raise MlflowException.invalid_parameter_value("repeats must be at least 1.")
    set_experiment(experiment_id=experiment_id)
    judge = get_scorer(name=name, experiment_id=experiment_id)
    traces = search_traces(
        locations=[experiment_id],
        filter_string=f"feedback.`{name}` IS NOT NULL",
        return_type="list",
    )
    return _evaluate_traces(judge, traces, repeats)
