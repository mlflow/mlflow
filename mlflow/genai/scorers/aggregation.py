"""Generate the metrics logged into MLflow."""

import collections
import logging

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


_AGGREGATE_FUNCTIONS = {
    "min": np.min,
    "max": np.max,
    "mean": np.mean,
    "median": np.median,
    "variance": np.var,
    "p90": lambda x: np.percentile(x, 90) if x else None,
}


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

    A feedback with no value and no error means the scorer declined to judge the row (for
    example, a numeric check on a non-numeric answer). It is left out of the aggregations and
    counted as ``<name>/unevaluable_count``, so a run where a scorer judged fewer rows does not
    look the same as one where it judged them all.

    Returns:
        Dictionary of aggregated metrics (metric name -> aggregated value)
    """
    # Collect assessment values in a flat dictionary
    assessment_values: dict[str, list[float]] = collections.defaultdict(list)
    unevaluable_counts: collections.Counter[str] = collections.Counter()
    for eval_result in eval_results:
        for assessment in eval_result.assessments:
            if isinstance(assessment, Feedback):
                if assessment.value is None and assessment.error is None:
                    unevaluable_counts[assessment.name] += 1
                    continue
                value = _cast_assessment_value_to_float(assessment)
                if value is not None:  # Exclude None from aggregation
                    assessment_values[assessment.name].append(value)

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

        # Match the scorer by its exact name first, since scorer names may contain "/";
        # otherwise strip the namespace prefix from the returned assessment name.
        scorer_name = name if name in scorer_aggregations else name.split("/", 1)[-1]

        # Compute aggregations for the scorer, defaulting to just ["mean"]
        aggregations_to_compute = scorer_aggregations.get(scorer_name, ["mean"])
        aggregation_results = _compute_aggregations(values, aggregations_to_compute)

        # Each aggregation should be logged as a separate metric
        for agg_name, agg_value in aggregation_results.items():
            result[f"{name}/{agg_name}"] = agg_value

    # Count rows each scorer declined to judge. A custom aggregation of the same name takes
    # precedence.
    for name, count in unevaluable_counts.items():
        _set_count_metric(result, f"{name}/unevaluable_count", count)

    # Count failures per scorer invocation (a row, or a session for session-level scorers), the
    # same count as the failure summary. A custom aggregation named "error_count" takes precedence.
    for name, stat in (scorer_stats or {}).items():
        if not stat.has_failures:
            continue
        _set_count_metric(result, f"{name}/error_count", stat.failure_count)

    return result


def _set_count_metric(result: dict[str, float], key: str, count: int) -> None:
    if (
        len(key) > MAX_ENTITY_KEY_LENGTH
        or not validate_param_and_metric_name(key)
        or path_not_unique(key)
    ):
        _logger.warning("Skipping scorer count with invalid metric key %r.", key)
        return
    result.setdefault(key, count)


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
