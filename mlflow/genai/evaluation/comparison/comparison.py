"""Public API of the paired comparison of two GenAI evaluation runs."""

import dataclasses
import logging

from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation.comparison.entities import ComparisonResult
from mlflow.genai.evaluation.comparison.paired_comparison import _compare_paired_values
from mlflow.genai.evaluation.comparison.utils import (
    _attribute_predict_errors,
    _attribute_scorer_failures,
    _count_unpaired_predict_errors,
    _is_pass_fail,
    _load_eval_rows,
    _log_comparison,
    _mean_feedback_value,
    _pair_rows,
    _scorer_names,
    _warn_scorer_errors,
    _warn_scorers_in_one_run,
    _warn_unpaired_rows,
)
from mlflow.telemetry.events import CompareEvaluationsEvent
from mlflow.telemetry.track import record_usage_event
from mlflow.utils.annotations import experimental

_logger = logging.getLogger(__name__)


@experimental(version="3.18.0")
@record_usage_event(CompareEvaluationsEvent)
def compare_evaluations(
    candidate_run_id: str,
    baseline_run_id: str,
    *,
    greater_is_better: dict[str, bool] | None = None,
    confidence_level: float = 0.95,
    log_results: bool = False,
) -> ComparisonResult:
    """
    Compare two :py:func:`mlflow.genai.evaluate` runs with paired statistical tests.

    Rows of the two runs are paired on the evaluation request ID of their traces, falling
    back to a stable hash of the row inputs. Rows that cannot be paired are reported in the
    result and excluded from the statistics. Several feedbacks of one name on a trace (e.g.
    from a scorer returning a list of feedbacks) are averaged per trace, as
    :py:func:`mlflow.genai.evaluate` averages them into ``<scorer>/mean``. As in that metric,
    feedback named after a scorer other than the one that produced it is left out. Each scorer that
    produced feedback in both runs, valid or errored, is then compared over the paired rows,
    with the test chosen from the paired values rather than from the type the scorer returned:

    - **Every paired value is 0 or 1** (booleans, yes/no ratings, but also ``int(x > 0.5)``
      or ``1.0``/``0.0`` scorers): McNemar's test, exact when there are fewer than 25
      discordant pairs and chi-square with continuity correction otherwise.
    - **Otherwise** (including pass/fail scorers whose per-trace averages are fractional):
      Wilcoxon signed-rank test, exact up to 50 non-zero differences and with the normal
      approximation above, with the paired t-test reported alongside as ``t_test_p_value``.

    Every scorer also gets the mean paired difference (candidate - baseline), a bias-corrected
    and accelerated (BCa) bootstrap confidence interval of that difference (fixed seed, so
    results are reproducible), Cohen's d_z effect size and the numbers of tied and non-zero
    differences. A scorer with
    fewer than six paired values, the smallest sample at which a result can be significant at
    0.05, is reported with status ``"insufficient_pairs"``, and a warning is logged for
    scorers with fewer than ten. Paired rows on which a scorer errored in either run are
    excluded from that scorer's statistics and counted in ``n_baseline_errors`` and
    ``n_candidate_errors``. A row on which a scorer raised counts as an error of each
    feedback name that the scorer returns on other rows of either run, matched on the scorer
    definition or, for a registered scorer, on its name across versions. A row for which
    ``predict_fn`` raised is not scored, so it counts as an error of every scorer, even if
    the row cannot be paired, e.g. because it has no trace. Since errors
    are often not random (e.g. judge timeouts on long inputs), such a scorer is reported with
    status ``"scorer_errors"``, even when all of its feedback errored, and a warning is logged.
    Scorers with feedback in only one run are not compared, and a warning lists them. If no
    scorer produced feedback in both runs, a warning is logged and the result has no scorers.

    No correction for multiple comparisons is applied across scorers.

    Args:
        candidate_run_id: ID of the evaluation run being assessed.
        baseline_run_id: ID of the evaluation run to compare against.
        greater_is_better: Per-scorer direction overrides, keyed by scorer name. Scorers not
            listed are assumed to be better when higher. Only affects
            ``ComparisonResult.assert_improved()``; ``diff`` is always
            candidate - baseline.
        confidence_level: Confidence level of the bootstrap confidence interval.
        log_results: If True, log the comparison to the candidate run: metrics
            ``compare/<baseline_short_id>/<scorer>/{diff,ci_low,ci_high,p_value,effect_size,
            n_paired}``, plus ``compare/<baseline_short_id>/<scorer>/{n_baseline_errors,
            n_candidate_errors}`` for scorers with status ``"scorer_errors"``, and one
            ``compare/<baseline_short_id>.json`` artifact containing the full baseline run ID.
            ``<baseline_short_id>`` is the first 8 characters of the baseline run ID. Off by
            default, since every compared scorer adds up to eight metrics to the run.

    Returns:
        A :py:class:`ComparisonResult <mlflow.genai.evaluation.comparison.ComparisonResult>`.

    Example:

    .. code-block:: python

        import mlflow

        baseline = mlflow.genai.evaluate(data=data, predict_fn=agent_v1, scorers=scorers)
        candidate = mlflow.genai.evaluate(data=data, predict_fn=agent_v2, scorers=scorers)

        result = mlflow.genai.compare_evaluations(
            candidate_run_id=candidate.run_id,
            baseline_run_id=baseline.run_id,
        )
        print(result.summary())
        result.assert_improved(scorers=["correctness"], alpha=0.05)
    """
    if candidate_run_id == baseline_run_id:
        raise MlflowException.invalid_parameter_value(
            "`candidate_run_id` and `baseline_run_id` must be different runs."
        )
    if not 0 < confidence_level < 1:
        raise MlflowException.invalid_parameter_value(
            f"`confidence_level` must be between 0 and 1, got {confidence_level}."
        )
    import numpy as np

    greater_is_better = greater_is_better or {}

    baseline_rows, n_baseline_predict_errors = _load_eval_rows(baseline_run_id)
    candidate_rows, n_candidate_predict_errors = _load_eval_rows(candidate_run_id)
    _attribute_scorer_failures([*baseline_rows, *candidate_rows])
    _attribute_predict_errors(baseline_rows, candidate_rows)
    pairing = _pair_rows(baseline_rows, candidate_rows)
    _warn_unpaired_rows(pairing)
    n_unpaired_baseline_errors, n_unpaired_candidate_errors = _count_unpaired_predict_errors(
        pairing, n_baseline_predict_errors, n_candidate_predict_errors
    )

    baseline_scorers = _scorer_names(baseline_rows)
    candidate_scorers = _scorer_names(candidate_rows)
    # A run whose predictions all failed without a trace has no rows to take the scorers from.
    if n_baseline_predict_errors and not baseline_scorers:
        baseline_scorers = candidate_scorers
    elif n_candidate_predict_errors and not candidate_scorers:
        candidate_scorers = baseline_scorers
    common_scorers = sorted(baseline_scorers & candidate_scorers)
    if not common_scorers:
        _logger.warning(
            "No scorers were compared because the baseline and candidate runs have no scorer "
            "with feedback in common. Scorers with feedback in the baseline run: "
            f"{sorted(baseline_scorers)}. Scorers with feedback in the candidate run: "
            f"{sorted(candidate_scorers)}."
        )
    else:
        _warn_scorers_in_one_run(baseline_scorers, candidate_scorers)

    paired_rows = [
        {
            "baseline_trace_id": pair.baseline.trace_id,
            "candidate_trace_id": pair.candidate.trace_id,
            "paired_on": pair.paired_on,
            "scores": {},
        }
        for pair in pairing.pairs
    ]
    comparisons = {}
    for name in common_scorers:
        baseline_values = []
        candidate_values = []
        n_baseline_errors = n_unpaired_baseline_errors
        n_candidate_errors = n_unpaired_candidate_errors
        pass_fail = True
        for pair, paired_row in zip(pairing.pairs, paired_rows):
            baseline_feedbacks = pair.baseline.feedbacks.get(name, [])
            candidate_feedbacks = pair.candidate.feedbacks.get(name, [])
            baseline_value = _mean_feedback_value(baseline_feedbacks)
            candidate_value = _mean_feedback_value(candidate_feedbacks)
            if baseline_value is None or candidate_value is None:
                # A row with errored feedback only counts as an error when no feedback of the
                # scorer on the trace has a value.
                if baseline_value is None and name in pair.baseline.errored_scorers:
                    n_baseline_errors += 1
                if candidate_value is None and name in pair.candidate.errored_scorers:
                    n_candidate_errors += 1
                continue
            pass_fail = pass_fail and all(
                _is_pass_fail(feedback) for feedback in (*baseline_feedbacks, *candidate_feedbacks)
            )
            baseline_values.append(baseline_value)
            candidate_values.append(candidate_value)
            paired_row["scores"][name] = {
                "baseline": baseline_value,
                "candidate": candidate_value,
                "delta": candidate_value - baseline_value,
            }

        comparison = _compare_paired_values(
            name,
            np.array(baseline_values, dtype=float),
            np.array(candidate_values, dtype=float),
            value_type="binary" if pass_fail else "numeric",
            greater_is_better=greater_is_better.get(name, True),
            confidence_level=confidence_level,
        )
        if n_baseline_errors or n_candidate_errors:
            comparison = dataclasses.replace(
                comparison,
                status="scorer_errors",
                n_baseline_errors=n_baseline_errors,
                n_candidate_errors=n_candidate_errors,
            )
        comparisons[name] = comparison
    _warn_scorer_errors(comparisons)

    result = ComparisonResult(
        candidate_run_id=candidate_run_id,
        baseline_run_id=baseline_run_id,
        scorers=comparisons,
        paired_rows=paired_rows,
        unpaired_baseline_trace_ids=[row.trace_id for row in pairing.unpaired_baseline],
        unpaired_candidate_trace_ids=[row.trace_id for row in pairing.unpaired_candidate],
    )
    if log_results:
        _log_comparison(result)
    return result
