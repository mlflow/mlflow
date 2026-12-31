"""Align and evaluate registered scorers against human feedback."""

import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, UnionType
from typing import Any, Literal, Union, get_args, get_origin

import numpy as np

from mlflow.cli.genai_eval_utils import extract_assessments_from_results
from mlflow.entities import Trace
from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.environment_variables import MLFLOW_SEARCH_TRACES_MAX_THREADS
from mlflow.exceptions import MlflowException
from mlflow.genai import label_schemas, review_queues
from mlflow.genai.databricks import review_queues as db_review_queues
from mlflow.genai.evaluation import evaluate
from mlflow.genai.evaluation.comparison.paired_comparison import _compare_paired_values
from mlflow.genai.evaluation.comparison.significance_tests import _bootstrap_mean_ci
from mlflow.genai.judges.base import Judge
from mlflow.genai.review_queues.validation import MAX_ITEM_IDS_PER_ADD_REQUEST
from mlflow.genai.scorers.registry import get_scorer
from mlflow.protos.databricks_pb2 import (
    ALREADY_EXISTS,
    INVALID_PARAMETER_VALUE,
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
)
from mlflow.store.entities import PagedList
from mlflow.store.tracking import SEARCH_TRACES_DEFAULT_MAX_RESULTS
from mlflow.tracing.fluent import search_traces
from mlflow.tracking import MlflowClient, get_tracking_uri
from mlflow.tracking.fluent import set_experiment
from mlflow.utils import get_results_from_paginated_fn
from mlflow.utils.annotations import experimental
from mlflow.utils.thread_utils import map_with_context
from mlflow.utils.uri import is_databricks_uri

# Fewer test traces make the baseline-vs-aligned comparison too noisy to register on.
_MIN_TEST_TRACES = 10
_SIGNIFICANCE_LEVEL = 0.05


def _review_input(value_type: Any, inputs: ModuleType) -> Any:
    if get_origin(value_type) in (Union, UnionType):
        non_none = [arg for arg in get_args(value_type) if arg is not type(None)]
        if len(non_none) == 1:
            value_type = non_none[0]
    options = get_args(value_type) if get_origin(value_type) is Literal else ()
    if options and all(type(option) in (int, float) for option in options):
        return inputs.InputNumeric(min_value=min(options), max_value=max(options))
    if value_type is bool:
        return inputs.InputPassFail(positive_label="Pass", negative_label="Fail")
    if value_type in (int, float):
        return inputs.InputNumeric()
    return (
        inputs.InputCategorical(options=list(map(str, options))) if options else inputs.InputText()
    )


def _queue_traces_for_review(
    experiment_id: str, scorer_name: str, traces: list[Trace], value_type: Any
) -> str:
    queue_name = f"align-{scorer_name}"
    trace_ids = [trace.info.trace_id for trace in traces]
    missing = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)

    if is_databricks_uri(get_tracking_uri()):
        input_type = _review_input(value_type, db_review_queues)

        def titled_questions() -> list[db_review_queues.ReviewQuestion]:
            questions = get_results_from_paginated_fn(
                lambda limit, token: db_review_queues.list_review_questions(
                    experiment_id, max_results=limit, page_token=token
                ),
                100,
            )
            # Titles aren't unique, so parallel runs can each create one. Every run keeps the
            # oldest, which is the same question for all of them.
            return sorted(
                (q for q in questions if q.title == scorer_name),
                key=lambda q: (q.create_time_ms or 0, q.question_id),
            )

        def find_queue() -> db_review_queues.ReviewQueue | None:
            queues = get_results_from_paginated_fn(
                lambda limit, token: db_review_queues.list_review_queues(
                    experiment_id, max_results=limit, page_token=token
                ),
                100,
            )
            return next((q for q in queues if q.display_name == queue_name), None)

        if not (questions := titled_questions()):
            created = db_review_queues.create_review_question(
                experiment_id, title=scorer_name, type="FEEDBACK", input=input_type
            )
            # A parallel run may have created one too. Every run uses the oldest, and a spare
            # duplicate is left in place: deleting it could race with a run that already uses it.
            questions = titled_questions() or [created]
        question = questions[0]
        if (queue := find_queue()) is None:
            try:
                queue = db_review_queues.create_review_queue(
                    experiment_id, queue_name, question_ids=[question.question_id]
                )
            except MlflowException as e:
                # A parallel run created the queue after the search above.
                if (
                    e.error_code != ErrorCode.Name(ALREADY_EXISTS)
                    or (queue := find_queue()) is None
                ):
                    raise
        db_review_queues.add_review_queue_items(experiment_id, queue.queue_id, trace_ids=trace_ids)
        return queue.url

    input_type = _review_input(value_type, label_schemas)
    exists = ErrorCode.Name(RESOURCE_ALREADY_EXISTS)
    try:
        schema = label_schemas.get_label_schema(name=scorer_name, experiment_id=experiment_id)
    except MlflowException as e:
        if e.error_code != missing:
            raise
        try:
            schema = label_schemas.create_label_schema(
                name=scorer_name, type="feedback", input=input_type, experiment_id=experiment_id
            )
        except MlflowException as create_error:
            # A parallel run created the schema after the lookup above; reuse it.
            if create_error.error_code != exists:
                raise
            schema = label_schemas.get_label_schema(name=scorer_name, experiment_id=experiment_id)
    try:
        queue = review_queues.get_review_queue(name=queue_name, experiment_id=experiment_id)
    except MlflowException as e:
        if e.error_code != missing:
            raise
        try:
            queue = review_queues.create_review_queue(
                queue_name,
                queue_type="custom",
                schema_ids=[schema.schema_id],
                experiment_id=experiment_id,
            )
        except MlflowException as create_error:
            # A parallel run created the queue after the lookup above; reuse it.
            if create_error.error_code != exists:
                raise
            queue = review_queues.get_review_queue(name=queue_name, experiment_id=experiment_id)
    for start in range(0, len(trace_ids), MAX_ITEM_IDS_PER_ADD_REQUEST):
        review_queues.add_items_to_review_queue(
            queue.queue_id, item_ids=trace_ids[start : start + MAX_ITEM_IDS_PER_ADD_REQUEST]
        )
    return (
        f"review queue {queue_name!r} ({queue.queue_id}); "
        f"open the Review tab of experiment {experiment_id}"
    )


def _get_scorer(*, experiment_id: str, scorer_name: str) -> Judge:
    scorer = get_scorer(name=scorer_name, experiment_id=experiment_id)
    if not isinstance(scorer, Judge):
        raise MlflowException.invalid_parameter_value(
            f"Scorer {scorer_name!r} is not an LLM scorer."
        )
    if scorer.is_session_level_scorer:
        raise MlflowException.invalid_parameter_value(
            f"Scorer {scorer_name!r} is a session-level scorer, which is not supported."
        )
    value_type = scorer.feedback_value_type
    if value_type in (list, dict) or get_origin(value_type) in (list, dict):
        raise MlflowException.invalid_parameter_value(
            "Scorers with list or dict feedback values are not supported."
        )
    return scorer


def _labeled_traces(
    *,
    experiment_id: str,
    scorer_name: str,
    filter_string: str | None = None,
    max_traces: int | None = None,
) -> list[Trace]:
    client = MlflowClient()
    feedback_filter = f"feedback.`{scorer_name}` IS NOT NULL"
    if filter_string:
        feedback_filter = f"{feedback_filter} AND {filter_string}"
    filters = [feedback_filter, filter_string]  # fallback is used once the server rejects the first

    def page(size: int, token: str | None) -> PagedList[Trace]:
        def search(f: str | None) -> PagedList[Trace]:
            return client.search_traces(
                locations=[experiment_id],
                filter_string=f,
                # The fallback search also matches unlabeled traces, so it skips their spans.
                include_spans=len(filters) == 2,
                # The server filter returns only labeled traces, so fetch just the requested size.
                max_results=size if len(filters) == 2 else SEARCH_TRACES_DEFAULT_MAX_RESULTS,
                page_token=token,
            )

        try:
            result = search(filters[0])
        except MlflowException as e:
            # Databricks experiments without UC trace storage reject `feedback.` filters. The
            # `_label` check below already drops unlabeled traces, so search without the clause.
            if e.error_code != ErrorCode.Name(INVALID_PARAMETER_VALUE) or len(filters) == 1:
                raise
            filters.pop(0)
            result = search(filters[0])
        labeled = [t for t in result if _label(t, scorer_name) is not None][:size]
        if len(filters) == 1:
            # Load the spans in parallel, like `TracingClient.search_traces`; the order is kept.
            with ThreadPoolExecutor(
                max_workers=MLFLOW_SEARCH_TRACES_MAX_THREADS.get(),
                thread_name_prefix="MlflowScorerAlignmentTraceLoad",
            ) as pool:
                labeled = list(
                    map_with_context(
                        pool, lambda t: client.get_trace(t.info.trace_id, display=False), labeled
                    )
                )
        return PagedList(labeled, result.token)

    return get_results_from_paginated_fn(page, SEARCH_TRACES_DEFAULT_MAX_RESULTS, max_traces)


def _label(trace: Trace, scorer_name: str) -> Any:
    # DSPy is optional and only needed when resolving scorer feedback.
    from mlflow.genai.judges.optimizers.dspy_utils import (
        _resolve_assessment_conflicts,
        _sanitize_assessment_name,
    )

    assessments = _resolve_assessment_conflicts([
        a
        for a in trace.info.assessments or []
        if _sanitize_assessment_name(a.name) == _sanitize_assessment_name(scorer_name)
        and a.source.source_type == AssessmentSourceType.HUMAN
        and a.feedback
        and a.feedback.value is not None
    ])
    return assessments[0].feedback.value if assessments else None


def _summarize(
    human: dict[str, Any], outputs: dict[str, list[Any]], numeric: bool
) -> tuple[dict[str, Any], dict[str, float]]:
    # scikit-learn is optional and only needed to calculate agreement statistics.
    from sklearn.metrics import (
        cohen_kappa_score,
        mean_absolute_error,
        precision_recall_fscore_support,
    )

    paired = [(trace_id, human[trace_id], values) for trace_id, values in outputs.items() if values]
    if not numeric:
        paired = [
            (trace_id, str(label).lower().strip(), [str(v).lower().strip() for v in values])
            for trace_id, label, values in paired
        ]

    trace_agreement = np.array([
        sum(label == value for value in values) / len(values) for _, label, values in paired
    ])
    agreement = float(trace_agreement.mean())
    interval = (
        (agreement, agreement)
        if np.all(trace_agreement == trace_agreement[0])
        else _bootstrap_mean_ci(trace_agreement, 0.95)
    )
    labels = [label for _, label, values in paired for _ in values]
    predictions = [value for _, _, values in paired for value in values]
    consistency = [
        Counter(values).most_common(1)[0][1] / len(values)
        for _, _, values in paired
        if len(values) >= 2
    ]
    # Per-trace values that the paired comparison works on: the error for numeric scorers.
    trace_values = (
        [float(np.mean([abs(label - value) for value in values])) for _, label, values in paired]
        if numeric
        else trace_agreement.tolist()
    )
    per_trace = {trace_id: value for (trace_id, _, _), value in zip(paired, trace_values)}
    summary = {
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
    return summary, per_trace


def _evaluate_traces(
    scorer: Judge, traces: list[Trace], repeats: int = 1, *, allow_unscored: bool = False
) -> tuple[dict[str, Any], dict[str, float]]:
    human = {
        t.info.trace_id: label for t in traces if (label := _label(t, scorer.name)) is not None
    }
    traces = [t for t in traces if t.info.trace_id in human]
    if not traces:
        raise MlflowException.invalid_parameter_value(
            f"No human feedback named '{scorer.name}' found on the traces."
        )
    outputs = {trace_id: [] for trace_id in human}
    n_errored = 0
    for _ in range(repeats):
        result = evaluate(data=traces, scorers=[scorer])
        if result.result_df is None:
            raise MlflowException("Evaluation did not return per-row results.")
        for row in extract_assessments_from_results(result.result_df, result.run_id):
            if row.trace_id not in outputs:
                continue
            for assessment in row.assessments:
                if assessment.name == scorer.name:
                    if assessment.error:
                        n_errored += 1
                    elif assessment.result is not None:
                        outputs[row.trace_id].append(assessment.result)
    if not any(outputs.values()):
        if not allow_unscored:
            raise MlflowException.invalid_parameter_value(
                f"No successful scorer assessments found: {len(human)} labeled, "
                f"0 scored, {n_errored} errored, {len(human) * repeats - n_errored} with no "
                "result read back."
            )
        return {
            "n_repeats": repeats,
            "n_labeled": len(human),
            "n_scored": 0,
            "n_errored": n_errored,
        }, {}
    numeric = isinstance(
        _review_input(scorer.feedback_value_type, label_schemas), label_schemas.InputNumeric
    )
    summary, per_trace = _summarize(human, outputs, numeric)
    return summary | {
        "n_repeats": repeats,
        "n_labeled": len(human),
        "n_scored": sum(map(len, outputs.values())),
        "n_errored": n_errored,
    }, per_trace


def _is_test_trace(*, trace_id: str, seed: int, test_fraction: float) -> bool:
    # Hashing rather than shuffling keeps a trace on the same side when more labels arrive.
    bucket = int(hashlib.sha256(f"{seed}:{trace_id}".encode()).hexdigest(), 16) % 10_000
    return bucket < test_fraction * 10_000


@experimental(version="3.20.0")
def align_scorer(
    *,
    experiment_id: str,
    scorer_name: str,
    optimizer: Literal["memalign", "gepa", "simba"] = "memalign",
    model: str | None = None,
    embedding_model: str | None = None,
    max_traces: int = 50,
    filter_string: str | None = None,
    test_fraction: float = 0.3,
    seed: int = 0,
) -> dict[str, Any]:
    """Align a registered scorer using human feedback on traces.

    Args:
        experiment_id: Experiment containing the scorer and traces.
        scorer_name: Name of the registered scorer.
        optimizer: Alignment optimizer to use.
        model: Optional model for the optimizer.
        embedding_model: Optional embedding model URI for MemAlign.
        max_traces: Maximum number of recent traces to consider for review.
        filter_string: Optional trace search filter.
        test_fraction: Fraction of labeled traces held out for testing.
        seed: Seed for the train/test split; keep it fixed across reruns so traces stay on
            the same side.
    """
    if max_traces < 2:
        raise MlflowException.invalid_parameter_value("max_traces must be at least 2.")
    if not 0 < test_fraction < 1:
        raise MlflowException.invalid_parameter_value("test_fraction must be between 0 and 1.")
    if embedding_model is not None and optimizer != "memalign":
        raise MlflowException.invalid_parameter_value(
            "embedding_model is only supported by the memalign optimizer."
        )
    set_experiment(experiment_id=experiment_id)
    scorer = _get_scorer(experiment_id=experiment_id, scorer_name=scorer_name)

    # Alignment optimizers depend on the optional DSPy package.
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
    labeled = sorted(
        _labeled_traces(
            experiment_id=experiment_id, scorer_name=scorer_name, filter_string=filter_string
        ),
        key=lambda trace: trace.info.trace_id,
    )
    optimizer_class, model_key = optimizers[optimizer]
    min_train = getattr(optimizer_class, "get_min_traces_required", lambda: 1)()
    test = [
        trace
        for trace in labeled
        if _is_test_trace(trace_id=trace.info.trace_id, seed=seed, test_fraction=test_fraction)
    ]
    test_ids = {trace.info.trace_id for trace in test}
    train = [trace for trace in labeled if trace.info.trace_id not in test_ids]
    if len(train) < min_train or len(test) < _MIN_TEST_TRACES:
        traces = search_traces(
            locations=[experiment_id],
            filter_string=filter_string,
            max_results=max_traces,
            include_spans=False,
            return_type="list",
        )
        if not traces:
            raise MlflowException.invalid_parameter_value(
                f"No traces found in experiment {experiment_id!r}."
            )
        labeled_ids = {trace.info.trace_id for trace in labeled}
        if pending := [trace for trace in traces if trace.info.trace_id not in labeled_ids]:
            queue = _queue_traces_for_review(
                experiment_id, scorer_name, pending, scorer.feedback_value_type
            )
            message = f"Review: {queue}; then rerun."
        elif len(traces) < max_traces:
            # Every trace in the experiment is labeled, so raising --max-traces cannot help.
            message = (
                "All matching traces are labeled; label more traces or adjust --test-fraction."
            )
        else:
            message = (
                f"No unlabeled traces among the newest {max_traces}; "
                "raise --max-traces to look further back."
            )
        return {
            "status": "awaiting_labels",
            "message": (
                f"{len(labeled)} labeled traces found; need {min_train} train and "
                f"{_MIN_TEST_TRACES} test traces. {message}"
            ),
        }
    kwargs = {model_key: model} if model is not None else {}
    if embedding_model is not None:
        kwargs["embedding_model"] = embedding_model
    aligned = scorer.align(train, optimizer_class(**kwargs))
    baseline, baseline_values = _evaluate_traces(scorer, test)
    candidate, candidate_values = _evaluate_traces(aligned, test, allow_unscored=True)
    p_value = None
    if aligned.model_dump() == scorer.model_dump():
        message = f"Baseline scorer {scorer_name!r} was kept; alignment did not change it."
    elif candidate["n_errored"] > baseline["n_errored"]:
        message = (
            f"Baseline scorer {scorer_name!r} was kept; aligned scorer errored on more test traces."
        )
    else:
        # Numeric scorers are compared on absolute error, where lower is better.
        numeric = "mae" in baseline
        trace_ids = sorted(baseline_values.keys() & candidate_values.keys())
        comparison = _compare_paired_values(
            scorer_name,
            np.array([baseline_values[trace_id] for trace_id in trace_ids], dtype=float),
            np.array([candidate_values[trace_id] for trace_id in trace_ids], dtype=float),
            value_type="numeric" if numeric else "binary",
            greater_is_better=not numeric,
        )
        p_value = comparison.p_value
        if (
            comparison.status == "ok"
            and comparison.p_value < _SIGNIFICANCE_LEVEL
            and (comparison.diff < 0 if numeric else comparison.diff > 0)
        ):
            aligned.register(name=scorer_name, experiment_id=experiment_id)
            message = f"Registered aligned scorer {scorer_name!r} as a new version."
        else:
            message = (
                f"Baseline scorer {scorer_name!r} was kept; aligned scorer was not significantly "
                f"better on {comparison.n_paired} test traces."
            )
    return {
        "status": "aligned",
        "baseline": baseline,
        "aligned": candidate,
        "message": message,
        "p_value": p_value,
    }


@experimental(version="3.20.0")
def evaluate_scorer(
    *, experiment_id: str, scorer_name: str, repeats: int = 5, max_traces: int = 50
) -> dict[str, Any]:
    """Measure a registered scorer's agreement with human feedback.

    Args:
        experiment_id: Experiment containing the scorer and traces.
        scorer_name: Name of the registered scorer.
        repeats: Number of times to evaluate each trace.
        max_traces: Maximum number of human-labeled traces to evaluate.

    The scored and errored counts represent scorer calls, including repeats.
    """
    if repeats < 1:
        raise MlflowException.invalid_parameter_value("repeats must be at least 1.")
    if max_traces < 1:
        raise MlflowException.invalid_parameter_value("max_traces must be at least 1.")
    set_experiment(experiment_id=experiment_id)
    scorer = _get_scorer(experiment_id=experiment_id, scorer_name=scorer_name)
    traces = _labeled_traces(
        experiment_id=experiment_id, scorer_name=scorer_name, max_traces=max_traces
    )
    return _evaluate_traces(scorer, traces, repeats)[0]
