"""Generate the metrics logged into MLflow."""

import collections
import logging
from typing import Collection

import numpy as np

from mlflow.entities.assessment import Feedback
from mlflow.genai.evaluation.entities import EvalResult, ScorerStat
from mlflow.genai.judges.builtin import CategoricalRating
from mlflow.genai.scorers.base import AggregationFunc, Scorer
from mlflow.utils.validation import (
    MAX_ENTITY_KEY_LENGTH,
    path_not_unique,
    validate_param_and_metric_name,
)

_logger = logging.getLogger(__name__)


def _is_valid_metric_key(key: str) -> bool:
    return (
        len(key) <= MAX_ENTITY_KEY_LENGTH
        and validate_param_and_metric_name(key)
        and not path_not_unique(key)
    )


_AGGREGATE_FUNCTIONS = {
    "min": np.min,
    "max": np.max,
    "mean": np.mean,
    "median": np.median,
    "variance": np.var,
    "p90": lambda x: np.percentile(x, 90) if x else None,
}


def is_named_after_other_scorer(
    feedback: Feedback, producer: str, scorer_names: Collection[str]
) -> bool:
    """
    Whether the scorer ``producer`` named ``feedback`` after another scorer of the evaluation.
    ``<scorer>/<aggregation>`` belongs to the scorer with that name, so such feedback is left out.
    """
    return feedback.name != producer and feedback.name in scorer_names


def compute_aggregated_metrics(
    eval_results: list[EvalResult],
    scorers: list[Scorer],
    extra_aggregations: dict[str, list[str]] | None = None,
    scorer_stats: dict[str, ScorerStat] | None = None,
) -> dict[str, float]:
    """
    Generates the aggregated per-run metrics from the evaluation result for each row.

    Args:
        eval_results: List of EvalResult objects
        scorers: List of scorers
        extra_aggregations: Aggregations to compute by scorer name, on top of the scorer's own
            ``aggregations``.
        scorer_stats: Invocation stats by scorer name. Logged as ``<scorer>/error_count`` for
            scorers that failed at least once.

    A feedback with no value and no error, or with the ``unknown`` rating that built-in judges
    give when the answer is neither yes nor no, means the scorer declined to judge. It is left out
    of the aggregations and counted as ``<name>/unevaluable_count``, so a run where a scorer judged
    fewer items does not look the same as one where it judged them all. Like the aggregations, the
    count is per feedback: a scorer that returns one feedback per retrieved chunk counts chunks.
    ``unknown`` is matched for any scorer, so a custom scorer that returns ``unknown`` as a real
    label (for example a language detector) has those rows counted too; they were never part of
    the aggregations either.

    Returns:
        Dictionary of aggregated metrics (metric name -> aggregated value)
    """
    scorer_names = {scorer.name for scorer in scorers}
    # Collect assessment values in a flat dictionary
    assessment_values: dict[str, list[float]] = collections.defaultdict(list)
    unevaluable_counts: collections.Counter[str] = collections.Counter()
    excluded_feedback: set[tuple[str, str]] = set()
    for eval_result in eval_results:
        producers = {
            id(feedback): scorer_name for feedback, scorer_name in eval_result.feedback_scorer_names
        }
        for assessment in eval_result.assessments:
            if isinstance(assessment, Feedback):
                producer = producers.get(id(assessment), assessment.name)
                if is_named_after_other_scorer(assessment, producer, scorer_names):
                    excluded_feedback.add((assessment.name, producer))
                    continue
                if _is_unevaluable(assessment):
                    unevaluable_counts[assessment.name] += 1
                    continue
                value = _cast_assessment_value_to_float(assessment)
                if value is not None:  # Exclude None from aggregation
                    assessment_values[assessment.name].append(value)

    for name, producer in sorted(excluded_feedback):
        _logger.warning(
            f"Scorer {producer!r} returned feedback named {name!r}, which is also the name of "
            f"another scorer. The '{name}/...' metrics only include feedback from scorer "
            f"{name!r}. Rename the feedback to aggregate it separately."
        )

    extra_aggregations = extra_aggregations or {}
    # List all aggregations to compute for each scorer
    scorer_aggregations = {}
    for scorer in scorers:
        # Default to computing the mean only
        aggregations = list(scorer.aggregations) if scorer.aggregations is not None else ["mean"]
        aggregations += [
            agg for agg in extra_aggregations.get(scorer.name, []) if agg not in aggregations
        ]
        scorer_aggregations[scorer.name] = aggregations

    # Compute aggregates
    result = {}
    for name, values in assessment_values.items():
        if not values:
            continue

        # Compute aggregations for the scorer, defaulting to just ["mean"]
        aggregations_to_compute = _aggregations_for(name, scorer_aggregations)
        aggregation_results = _compute_aggregations(values, aggregations_to_compute)

        # Each aggregation should be logged as a separate metric
        for agg_name, agg_value in aggregation_results.items():
            result[f"{name}/{agg_name}"] = agg_value

    # Count failures per scorer invocation (a row, or a session for session-level scorers), the
    # same count as the failure summary. A custom aggregation named "error_count" takes precedence.
    for name, stat in (scorer_stats or {}).items():
        if not stat.has_failures:
            continue
        key = f"{name}/error_count"
        if not _is_valid_metric_key(key):
            _logger.warning("Skipping scorer error count with invalid metric key %r.", key)
            continue
        result.setdefault(key, stat.failure_count)

    # Count feedback each scorer declined to judge. A scorer with a custom aggregation named
    # "unevaluable_count" owns the key, so the built-in count is never logged under it, even on a
    # run where no feedback had a value and the custom aggregation did not run.
    for name, count in unevaluable_counts.items():
        if any(
            not isinstance(agg, str) and getattr(agg, "__name__", None) == "unevaluable_count"
            for agg in _aggregations_for(name, scorer_aggregations)
        ):
            continue
        key = f"{name}/unevaluable_count"
        if not _is_valid_metric_key(key):
            _logger.warning("Skipping scorer unevaluable count with invalid metric key %r.", key)
            continue
        result.setdefault(key, count)

    return result


def _aggregations_for(
    name: str, scorer_aggregations: dict[str, list[str | AggregationFunc]]
) -> list[str | AggregationFunc]:
    """The aggregations of the scorer that returned feedback ``name``, defaulting to the mean."""
    # Match the scorer by its exact name first, since scorer names may contain "/";
    # otherwise strip the namespace prefix from the returned assessment name.
    scorer_name = name if name in scorer_aggregations else name.split("/", 1)[-1]
    return scorer_aggregations.get(scorer_name, ["mean"])


def _is_unevaluable(assessment: Feedback) -> bool:
    """Whether the scorer declined to judge: no value and no error, or an ``unknown`` rating."""
    if assessment.error is not None:
        return False
    value = assessment.value
    return value is None or (
        isinstance(value, str) and value.strip().lower() == CategoricalRating.UNKNOWN
    )


def _cast_assessment_value_to_float(assessment: Feedback) -> float | None:
    """Cast the value of an assessment to a float."""
    if isinstance(assessment.value, (int, float, bool, np.number, np.bool_)):
        return float(assessment.value)
    elif (
        isinstance(assessment.value, str)
        and CategoricalRating(assessment.value.lower()) != CategoricalRating.UNKNOWN
    ):
        return float(assessment.value.lower() == CategoricalRating.YES)
    elif assessment.value is not None:
        from mlflow.agent.hint import maybe_warn_agent

        maybe_warn_agent(
            "non-aggregatable-scorer-output",
            f"Scorer {assessment.name!r} returned a value of type "
            f"{type(assessment.value).__name__!r}, which is not included in aggregated metrics; "
            "return a boolean, number, or 'yes'/'no' instead.",
        )


def _compute_aggregations(
    scores: list[float], aggregations: list[str | AggregationFunc]
) -> dict[str, float]:
    """Compute aggregate statistics for a list of scores based on specified aggregations.

    Args:
        scores: List of numeric scores to aggregate
        aggregations: List of aggregation types to compute (e.g. ["min", "max", "mean"])

    Returns:
        Dictionary mapping aggregation names to computed values
    """
    results = {}
    for aggregation in aggregations:
        # Aggregations specified as strings, e.g., "mean"
        if isinstance(aggregation, str):
            if aggregation not in _AGGREGATE_FUNCTIONS:
                raise ValueError(f"Invalid aggregation: {aggregation}")
            results[aggregation] = _AGGREGATE_FUNCTIONS[aggregation](scores)
        # Aggregations specified as a custom function.
        else:
            try:
                results[aggregation.__name__] = aggregation(scores)
            except Exception as e:
                _logger.error(f"Error computing aggregation {aggregation} due to: {e}")
                continue

    return results
