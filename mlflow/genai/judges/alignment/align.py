"""Align a registered judge with human feedback."""

import math
from typing import get_args

from mlflow.exceptions import MlflowException
from mlflow.genai.judges.alignment.evaluate import _evaluate_traces, _label
from mlflow.genai.scorers.registry import get_scorer
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracing.fluent import search_traces
from mlflow.tracking import get_tracking_uri
from mlflow.tracking.fluent import set_experiment
from mlflow.utils import get_results_from_paginated_fn
from mlflow.utils.uri import is_databricks_uri


def _queue_traces_for_review(experiment_id, name, traces, value_type, categories):
    options = list(get_args(value_type)) or categories
    queue_name = f"align-{name}"
    trace_ids = [trace.info.trace_id for trace in traces]
    missing = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)

    if is_databricks_uri(get_tracking_uri()):
        from mlflow.genai.databricks import review_queues as rq

        input_type = (
            rq.InputPassFail()
            if value_type is bool
            else rq.InputNumeric()
            if value_type in (int, float)
            else rq.InputCategorical(options=options)
            if options
            else rq.InputText()
        )
        try:
            question = rq.get_review_question(experiment_id, title=name)
        except MlflowException as e:
            if e.error_code != missing:
                raise
            question = rq.create_review_question(
                experiment_id, title=name, type="FEEDBACK", input=input_type
            )
        if (
            question.type != "FEEDBACK"
            or not isinstance(question.input, type(input_type))
            or (isinstance(input_type, rq.InputCategorical) and question.input.options != options)
        ):
            raise MlflowException.invalid_parameter_value(
                f"Review question {name!r} has an incompatible type or input."
            )
        queues = get_results_from_paginated_fn(
            lambda limit, token: rq.list_review_queues(
                experiment_id, max_results=limit, page_token=token
            ),
            100,
        )
        matches = [q for q in queues if q.display_name == queue_name]
        if len(matches) > 1:
            raise MlflowException.invalid_parameter_value(
                f"Multiple review queues named {queue_name!r} exist in experiment {experiment_id}."
            )
        if matches:
            queue = matches[0]
            questions = rq.resolve_effective_review_questions(experiment_id, queue.queue_id)
            ids = [q.question_id for q in questions]
            if question.question_id not in ids:
                rq.update_review_queue(
                    experiment_id, queue.queue_id, question_ids=[*ids, question.question_id]
                )
        else:
            queue = rq.create_review_queue(
                experiment_id, queue_name, question_ids=[question.question_id]
            )
        rq.add_review_queue_items(experiment_id, queue.queue_id, trace_ids=trace_ids)
        return queue.url

    from mlflow.genai import label_schemas, review_queues

    input_type = (
        label_schemas.InputPassFail(positive_label="Pass", negative_label="Fail")
        if value_type is bool
        else label_schemas.InputNumeric()
        if value_type in (int, float)
        else label_schemas.InputCategorical(options=options)
        if options
        else label_schemas.InputText()
    )
    try:
        schema = label_schemas.get_label_schema(name=name, experiment_id=experiment_id)
    except MlflowException as e:
        if e.error_code != missing:
            raise
        schema = label_schemas.create_label_schema(
            name=name, type="feedback", input=input_type, experiment_id=experiment_id
        )
    if (
        schema.type != "feedback"
        or not isinstance(schema.input, type(input_type))
        or (
            isinstance(input_type, label_schemas.InputCategorical)
            and schema.input.options != options
        )
    ):
        raise MlflowException.invalid_parameter_value(
            f"Review question {name!r} has an incompatible type or input."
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
    if schema.schema_id not in queue.schema_ids:
        review_queues.update_review_queue(
            queue.queue_id, schema_ids=[*queue.schema_ids, schema.schema_id]
        )
    review_queues.add_items_to_review_queue(queue.queue_id, item_ids=trace_ids)
    return (
        f"review queue {queue_name!r} ({queue.queue_id}); "
        f"open the Review tab of experiment {experiment_id}"
    )


def align_judge(
    experiment_id,
    name,
    optimizer="memalign",
    model=None,
    max_traces=50,
    filter_string=None,
    test_fraction=0.3,
    seed=0,
    categories=None,
):
    from sklearn.model_selection import train_test_split

    from mlflow.genai.judges.base import Judge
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
    if optimizer not in optimizers or not 0 < test_fraction < 1 or max_traces < 2:
        raise MlflowException.invalid_parameter_value(
            "Invalid optimizer, test fraction or trace limit."
        )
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
        queue = _queue_traces_for_review(
            experiment_id, name, traces, judge.feedback_value_type, categories
        )
        return {
            "status": "awaiting_labels",
            "message": f"{len(labeled)} human-labeled traces found. Review: {queue}; then rerun.",
        }
    train, test = train_test_split(labeled, test_size=test_fraction, random_state=seed)
    kwargs = {model_key: model} if model is not None else {}
    aligned = judge.align(train, optimizer_class(**kwargs))
    baseline = _evaluate_traces(judge, test)
    candidate = _evaluate_traces(aligned, test)
    if baseline.pop("_trace_ids") != candidate.pop("_trace_ids"):
        raise MlflowException.invalid_parameter_value(
            "Baseline and aligned judges did not score the same test traces; "
            "no scorer was registered."
        )
    if candidate["agreement"] >= baseline["agreement"]:
        aligned.register(name=name, experiment_id=experiment_id)
        message = f"Registered aligned scorer {name!r} as a new version."
    else:
        message = f"Baseline scorer {name!r} was kept; aligned test agreement decreased."
    return {
        "status": "aligned",
        "baseline": baseline,
        "aligned": candidate,
        "message": message,
    }
