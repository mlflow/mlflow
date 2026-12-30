import inspect
import itertools
import uuid
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
from scipy import stats

import mlflow
from mlflow.entities.assessment import Feedback
from mlflow.entities.trace_state import TraceState
from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation.comparison import ComparisonResult, ScorerComparison
from mlflow.genai.evaluation.comparison.paired_comparison import _compare_paired_values
from mlflow.genai.evaluation.comparison.utils import _comparison_key
from mlflow.genai.evaluation.context import NoneContext, _set_context
from mlflow.genai.scorers import scorer
from mlflow.genai.scorers.base import SCORER_BACKEND_TRACKING
from mlflow.genai.scorers.scorer_utils import get_scorer_definition_digest
from mlflow.tracking.client import MlflowClient

_COMPARISON_PACKAGE = "mlflow.genai.evaluation.comparison"


@pytest.fixture(autouse=True)
def reset_context():
    # `mlflow.genai.evaluate` leaves its run ID on the evaluation context of the calling thread.
    yield
    _set_context(NoneContext())


@scorer
def score(outputs) -> float:
    return outputs["score"]


@scorer
def passed(outputs) -> bool:
    return outputs["passed"]


@scorer
def rating(outputs) -> str:
    return "yes" if outputs["passed"] else "no"


@scorer
def failing(outputs) -> float:
    raise ValueError("scorer failed")


@scorer
def flaky(outputs) -> float:
    if outputs.get("error"):
        raise TimeoutError("judge timed out")
    return outputs["score"]


@scorer
def partly_errored(outputs) -> list[Feedback]:
    # Same-name feedback on one trace of which only some errored.
    feedbacks = [Feedback(name="partly_errored", value=outputs["score"])]
    if outputs.get("partial_error"):
        feedbacks.append(Feedback(name="partly_errored", error=TimeoutError("judge timed out")))
    return feedbacks


@scorer
def returns_error(outputs) -> Feedback:
    # Returns errored feedback rather than raising, so it is logged without the `SCORER_ERROR` code.
    if outputs.get("error"):
        return Feedback(name="returns_error", error=TimeoutError("judge timed out"))
    return Feedback(name="returns_error", value=outputs["score"])


@scorer
def multi(outputs) -> list[Feedback]:
    # Returns feedback under names other than the scorer name.
    if outputs.get("error"):
        raise TimeoutError("judge timed out")
    return [
        Feedback(name="clarity", value=outputs["score"]),
        Feedback(name="safety", value=outputs["passed"]),
    ]


@scorer(name="multi")
def multi_down(outputs) -> list[Feedback]:
    # A new definition of `multi` that fails on every row, so its digest matches no valid feedback.
    raise RuntimeError("judge endpoint returned 500")


@scorer(name="failing")
def not_failing(outputs) -> float:
    return outputs["score"]


@scorer
def passed_int(outputs) -> int:
    return int(outputs["passed"])


@scorer
def passed_float(outputs) -> float:
    return 1.0 if outputs["passed"] else 0.0


@scorer
def mixed(outputs) -> bool | float:
    # One boolean among fractional values.
    return True if outputs["score"] >= 0.9 else outputs["score"]


@scorer
def votes(outputs) -> list[Feedback]:
    # Two pass/fail feedbacks per trace, whose per-trace average can be 0.5.
    return [Feedback(name="votes", value=True), Feedback(name="votes", value=outputs["passed"])]


@scorer
def duplicated(outputs) -> list[Feedback]:
    # Two feedbacks of the same name on one trace.
    return [
        Feedback(name="duplicated", value=outputs["score"]),
        Feedback(name="duplicated", value=outputs["score"] + 0.2),
    ]


@scorer(name="split")
def split_single(outputs) -> float:
    return outputs["score"]


@scorer
def split(outputs) -> list[Feedback]:
    # One feedback per retrieved chunk.
    return [Feedback(name="split", value=v) for v in outputs["chunks"]]


def _rows(scores: list[float], passes: list[bool] | None = None) -> list[dict[str, Any]]:
    passes = passes or [s > 0.5 for s in scores]
    return [
        {"inputs": {"question": f"question {i}"}, "outputs": {"score": s, "passed": p}}
        for i, (s, p) in enumerate(zip(scores, passes))
    ]


def _evaluate(data: list[dict[str, Any]], scorers=(score, passed)) -> str:
    return mlflow.genai.evaluate(data=data, scorers=list(scorers)).run_id


def _binary_pairs(improved: int, regressed: int, ties: int) -> tuple[np.ndarray, np.ndarray]:
    baseline = np.array([0.0] * improved + [1.0] * regressed + [1.0] * ties)
    candidate = np.array([1.0] * improved + [0.0] * regressed + [1.0] * ties)
    return baseline, candidate


def test_comparison_key():
    run_id = "0123456789abcdef0123456789abcdef"
    assert _comparison_key(run_id) == "compare/01234567"
    assert _comparison_key(run_id, "score", "p_value") == "compare/01234567/score/p_value"


def test_numeric_comparison_matches_scipy_and_detects_known_effect():
    rng = np.random.default_rng(1)
    baseline = rng.normal(0.6, 0.2, size=80)
    candidate = baseline + 0.1 + rng.normal(0, 0.1, size=80)
    deltas = candidate - baseline

    result = _compare_paired_values("score", baseline, candidate, value_type="numeric")

    assert result.status == "ok"
    assert result.value_type == "numeric"
    assert result.method == "wilcoxon_asymptotic"
    assert result.n_paired == 80
    assert result.n_nonzero == 80
    assert result.diff == pytest.approx(deltas.mean())
    assert result.baseline_mean == pytest.approx(baseline.mean())
    assert result.candidate_mean == pytest.approx(candidate.mean())
    assert result.p_value == pytest.approx(
        stats.wilcoxon(candidate, baseline, method="approx").pvalue
    )
    assert result.t_test_p_value == pytest.approx(stats.ttest_rel(candidate, baseline).pvalue)
    assert result.effect_size == pytest.approx(deltas.mean() / deltas.std(ddof=1))
    assert result.ties == 0
    assert result.p_value < 0.001
    # The interval covers the true effect and excludes zero. It should also be close to the
    # normal-theory interval of the mean at this sample size.
    assert 0 < result.ci_low < 0.1 < result.ci_high
    t_low, t_high = stats.t.interval(0.95, df=79, loc=deltas.mean(), scale=stats.sem(deltas))
    assert result.ci_low == pytest.approx(t_low, abs=0.005)
    assert result.ci_high == pytest.approx(t_high, abs=0.005)


def _scipy_bootstrap_ci(deltas: np.ndarray, method: str, confidence_level: float = 0.95):
    seed_kwarg = "rng" if "rng" in inspect.signature(stats.bootstrap).parameters else "random_state"
    return stats.bootstrap(
        (deltas,),
        np.mean,
        method=method,
        confidence_level=confidence_level,
        n_resamples=10_000,
        **{seed_kwarg: np.random.default_rng(0)},
    ).confidence_interval


def test_bootstrap_interval_is_bca():
    rng = np.random.default_rng(4)
    baseline = rng.uniform(0, 1, size=30)
    # Skewed deltas, where BCa and percentile intervals differ.
    candidate = baseline + rng.exponential(0.2, size=30)
    deltas = candidate - baseline

    result = _compare_paired_values("score", baseline, candidate, value_type="numeric")

    bca = _scipy_bootstrap_ci(deltas, "BCa")
    percentile = _scipy_bootstrap_ci(deltas, "percentile")
    assert (result.ci_low, result.ci_high) == pytest.approx((bca.low, bca.high))
    assert (result.ci_low, result.ci_high) != pytest.approx((percentile.low, percentile.high))


def test_bootstrap_falls_back_to_percentile_when_bca_is_degenerate():
    rng = np.random.default_rng(5)
    baseline = rng.uniform(0, 1, size=20)
    candidate = baseline + rng.normal(0.1, 0.1, size=20)
    deltas = candidate - baseline
    real_bootstrap = stats.bootstrap

    def degenerate_bca(*args, method, **kwargs):
        if method == "BCa":
            return SimpleNamespace(confidence_interval=SimpleNamespace(low=np.nan, high=np.nan))
        return real_bootstrap(*args, method=method, **kwargs)

    with (
        mock.patch("scipy.stats.bootstrap", side_effect=degenerate_bca) as mock_bootstrap,
        mock.patch(f"{_COMPARISON_PACKAGE}.significance_tests._logger.warning") as mock_warning,
    ):
        result = _compare_paired_values("score", baseline, candidate, value_type="numeric")

    assert [call.kwargs["method"] for call in mock_bootstrap.call_args_list] == [
        "BCa",
        "percentile",
    ]
    mock_warning.assert_called_once()
    assert "percentile bootstrap interval instead" in mock_warning.call_args[0][0]
    percentile = _scipy_bootstrap_ci(deltas, "percentile")
    assert (result.ci_low, result.ci_high) == pytest.approx((percentile.low, percentile.high))


def test_bootstrap_interval_is_reproducible_and_widens_with_confidence_level():
    rng = np.random.default_rng(2)
    baseline = rng.normal(0.5, 0.2, size=40)
    candidate = baseline + rng.normal(0.05, 0.1, size=40)

    first = _compare_paired_values("score", baseline, candidate, value_type="numeric")
    second = _compare_paired_values("score", baseline, candidate, value_type="numeric")
    wide = _compare_paired_values(
        "score", baseline, candidate, value_type="numeric", confidence_level=0.99
    )

    assert (first.ci_low, first.ci_high) == (second.ci_low, second.ci_high)
    assert wide.ci_low < first.ci_low < first.ci_high < wide.ci_high


@pytest.mark.parametrize(
    ("improved", "regressed", "ties", "expected_method"),
    [
        (12, 2, 26, "mcnemar_exact"),
        (3, 3, 10, "mcnemar_exact"),
        (40, 10, 50, "mcnemar_chi2"),
        (15, 10, 0, "mcnemar_chi2"),
    ],
)
def test_binary_comparison_matches_scipy(
    improved: int, regressed: int, ties: int, expected_method: str
):
    baseline, candidate = _binary_pairs(improved, regressed, ties)
    n = improved + regressed + ties

    result = _compare_paired_values("passed", baseline, candidate, value_type="binary")

    if expected_method == "mcnemar_exact":
        expected_p_value = stats.binomtest(improved, improved + regressed, 0.5).pvalue
    else:
        statistic = (abs(improved - regressed) - 1) ** 2 / (improved + regressed)
        expected_p_value = stats.chi2.sf(statistic, df=1)
    assert result.value_type == "binary"
    assert result.method == expected_method
    assert result.p_value == pytest.approx(expected_p_value)
    assert result.t_test_p_value is None
    assert result.diff == pytest.approx((improved - regressed) / n)
    assert result.ties == ties
    assert result.n_nonzero == improved + regressed
    assert result.n_paired == n
    assert result.ci_low <= result.diff <= result.ci_high


@pytest.mark.parametrize("seed", range(5))
def test_null_comparison_does_not_reject(seed: int):
    # A/A: both runs draw each row's score from the same distribution.
    rng = np.random.default_rng(seed)
    quality = rng.uniform(0.2, 0.9, size=100)
    baseline = quality + rng.normal(0, 0.1, size=100)
    candidate = quality + rng.normal(0, 0.1, size=100)
    baseline_pass = (rng.uniform(size=100) < quality).astype(float)
    candidate_pass = (rng.uniform(size=100) < quality).astype(float)

    numeric = _compare_paired_values("score", baseline, candidate, value_type="numeric")
    binary = _compare_paired_values("passed", baseline_pass, candidate_pass, value_type="binary")

    for comparison in (numeric, binary):
        assert comparison.p_value > 0.05
        assert comparison.ci_low < 0 < comparison.ci_high
    assert numeric.t_test_p_value > 0.05
    result = ComparisonResult("candidate", "baseline", {"score": numeric, "passed": binary})
    with pytest.raises(AssertionError, match="did not significantly improve"):
        result.assert_improved()


@pytest.mark.parametrize("values", [[1.0, 0.0, 1.0, 1.0, 0.0, 1.0], [0.2, 0.9, 0.4, 0.4, 0.7, 0.1]])
def test_identical_values_are_all_ties(values: list[float]):
    values = np.array(values)

    result = _compare_paired_values("s", values, values.copy(), value_type="numeric")

    assert result.status == "ok"
    assert result.diff == 0
    assert result.ties == 6
    assert result.n_nonzero == 0
    assert result.p_value == 1.0
    assert (result.ci_low, result.ci_high) == (0.0, 0.0)
    assert np.isnan(result.effect_size)


@pytest.mark.parametrize(("n", "expected_p_value"), [(6, 2 / 2**6), (10, 2 / 2**10)])
def test_constant_nonzero_deltas(n: int, expected_p_value: float):
    baseline = np.arange(n, dtype=float)
    candidate = baseline + 0.5

    comparison = _compare_paired_values("score", baseline, candidate, value_type="numeric")

    assert comparison.status == "ok"
    assert comparison.method == "wilcoxon_exact"
    assert comparison.diff == 0.5
    assert comparison.ties == 0
    assert comparison.n_nonzero == n
    assert (comparison.ci_low, comparison.ci_high) == (0.5, 0.5)
    # The t statistic and d_z divide by a zero standard deviation.
    assert np.isnan(comparison.t_test_p_value)
    assert np.isnan(comparison.effect_size)
    # All n differences share one sign, so the exact two-sided p-value is 2 / 2**n.
    assert comparison.p_value == pytest.approx(expected_p_value)
    assert comparison.p_value == pytest.approx(
        stats.wilcoxon(candidate, baseline, method="exact").pvalue
    )

    result = ComparisonResult("candidate", "baseline", {"score": comparison})
    result.assert_improved(["score"])
    if expected_p_value > 0.01:
        with pytest.raises(AssertionError, match="score: diff=\\+0.5"):
            result.assert_improved(["score"], alpha=0.01)


def test_zero_deltas_are_dropped_by_the_signed_rank_test_and_reported():
    deltas = np.array([0.0, 0.0, 0.1, 0.2, -0.1, 0.3, 0.2, 0.1, 0.0, 0.4])
    baseline = np.linspace(0.1, 0.9, len(deltas))

    comparison = _compare_paired_values("score", baseline, baseline + deltas, value_type="numeric")

    assert comparison.method == "wilcoxon_exact"
    assert comparison.n_paired == 10
    assert comparison.ties == 3
    assert comparison.n_nonzero == 7
    # Zero differences are dropped by the test (zero_method="wilcox") but not by the mean.
    # 4 of the 2**7 sign assignments are at least as extreme in each direction.
    assert comparison.p_value == pytest.approx(8 / 2**7)
    assert comparison.diff == pytest.approx(deltas.mean())


def test_exact_signed_rank_p_value_accounts_for_tied_magnitudes():
    baseline = np.array([3.0] * 10)
    candidate = np.array([4.0] * 5 + [2.0] * 2 + [5.0] * 3)

    comparison = _compare_paired_values("score", baseline, candidate, value_type="numeric")

    assert comparison.method == "wilcoxon_exact"
    # The magnitudes have ranks 4 (x7) and 9 (x3) and the negative ranks sum to 8, so a tail is
    # the sign assignments with at most two negative rank-4 values: 1 + 7 + 21 = 29. The untied
    # ranks 1..10 would give 25 / 2**9 = 0.049.
    assert comparison.p_value == pytest.approx(2 * 29 / 2**10)
    result = ComparisonResult("candidate", "baseline", {"score": comparison})
    with pytest.raises(AssertionError, match="did not significantly improve"):
        result.assert_improved(["score"], alpha=0.05)


@pytest.mark.parametrize("n", [6, 9, 12])
@pytest.mark.parametrize("max_magnitude", [1, 2, 4])
def test_exact_signed_rank_p_value_matches_enumeration(n: int, max_magnitude: int):
    rng = np.random.default_rng(n)
    deltas = rng.integers(1, max_magnitude + 1, size=n) * rng.choice([-1.0, 1.0], size=n)
    baseline = np.full(n, 10.0)

    comparison = _compare_paired_values("score", baseline, baseline + deltas, value_type="numeric")

    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    ranks = stats.rankdata(np.abs(deltas))
    null = np.abs(signs @ ranks)
    observed = abs(np.sign(deltas) @ ranks)
    assert comparison.p_value == pytest.approx(np.mean(null >= observed))


@pytest.mark.parametrize("n", [9, 10])
def test_exact_signed_rank_p_value_is_nan_for_nan_scores(n: int):
    baseline = np.full(n, 3.0)
    candidate = np.array([np.nan] + [4.0] * (n - 1))

    comparison = _compare_paired_values("score", baseline, candidate, value_type="numeric")

    assert comparison.method == "wilcoxon_exact"
    assert np.isnan(comparison.p_value)
    result = ComparisonResult("candidate", "baseline", {"score": comparison})
    with pytest.raises(AssertionError, match="did not significantly improve"):
        result.assert_improved(["score"])


@pytest.mark.parametrize("scale", [1.0, 1e-20, 1e20])
def test_deltas_of_floating_point_noise_are_ties(scale: float):
    # mean(0.1, 0.2) is 0.15000000000000002, not 0.15.
    baseline = np.array([0.15] * 6 + [0.5] * 4) * scale
    candidate = np.array([(0.1 + 0.2) / 2] * 6 + [0.7] * 4) * scale
    assert (candidate[:6] != baseline[:6]).all()

    comparison = _compare_paired_values("score", baseline, candidate, value_type="numeric")

    assert comparison.ties == 6
    assert comparison.n_nonzero == 4
    assert comparison.p_value == pytest.approx(stats.wilcoxon([0.2] * 4, method="exact").pvalue)
    assert comparison.diff == pytest.approx(0.08 * scale)


def test_t_test_counts_floating_point_noise_as_ties():
    baseline = np.array([1.0] * 10)
    candidate = np.array([1.0 + 5e-10] * 6 + [1.0 + 2e-9] * 4)

    comparison = _compare_paired_values("score", baseline, candidate, value_type="numeric")

    assert comparison.ties == 6
    deltas = np.array([0.0] * 6 + [2e-9] * 4)
    expected = stats.ttest_1samp(deltas, popmean=0.0).pvalue  # spellchecker: disable-line
    assert comparison.t_test_p_value == pytest.approx(expected, rel=1e-6)
    assert comparison.t_test_p_value != pytest.approx(
        stats.ttest_rel(candidate, baseline).pvalue, rel=1e-2
    )


def test_deltas_of_floating_point_noise_only_are_all_ties():
    baseline = np.array([0.15, 0.3, 0.45, 0.6, 0.75, 0.9])
    candidate = baseline * (1 + 1e-15)
    assert (candidate != baseline).all()

    comparison = _compare_paired_values("score", baseline, candidate, value_type="numeric")

    assert comparison.ties == 6
    assert comparison.n_nonzero == 0
    assert comparison.p_value == 1.0
    assert comparison.t_test_p_value == 1.0
    assert comparison.diff == 0
    assert (comparison.ci_low, comparison.ci_high) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("n_nonzero", "expected_method"), [(50, "wilcoxon_exact"), (51, "wilcoxon_asymptotic")]
)
def test_signed_rank_method_is_pinned_on_the_number_of_nonzero_deltas(
    n_nonzero: int, expected_method: str
):
    rng = np.random.default_rng(6)
    deltas = np.concatenate([rng.normal(0.05, 0.1, size=n_nonzero), np.zeros(5)])
    baseline = rng.uniform(size=len(deltas))

    comparison = _compare_paired_values("score", baseline, baseline + deltas, value_type="numeric")

    assert comparison.method == expected_method
    assert comparison.n_nonzero == n_nonzero
    scipy_method = "exact" if expected_method == "wilcoxon_exact" else "approx"
    assert comparison.p_value == pytest.approx(
        stats.wilcoxon(deltas[deltas != 0], method=scipy_method).pvalue
    )


@pytest.mark.parametrize("n", [0, 1, 5])
def test_insufficient_pairs(n: int):
    values = np.arange(n, dtype=float)

    with mock.patch(f"{_COMPARISON_PACKAGE}.paired_comparison._logger.warning") as mock_warning:
        result = _compare_paired_values("score", values, values + 1, value_type="numeric")

    assert result == ScorerComparison(scorer="score", status="insufficient_pairs", n_paired=n)
    mock_warning.assert_not_called()


def test_scorer_comparison_error_counts_do_not_shift_positional_arguments():
    comparison = ScorerComparison("latency", "ok", 10, False, "numeric")

    assert comparison.greater_is_better is False
    assert comparison.value_type == "numeric"
    assert comparison.n_baseline_errors == 0
    assert comparison.n_candidate_errors == 0
    # The error counts keep their place next to `n_paired` in `summary()`.
    fields = list(ScorerComparison.__dataclass_fields__)
    assert fields[2:5] == ["n_paired", "n_baseline_errors", "n_candidate_errors"]


@pytest.mark.parametrize("n", [6, 9, 10, 20])
def test_small_samples_warn(n: int):
    values = np.arange(n, dtype=float)

    with mock.patch(f"{_COMPARISON_PACKAGE}.paired_comparison._logger.warning") as mock_warning:
        result = _compare_paired_values("score", values, values + 1, value_type="numeric")

    assert result.status == "ok"
    assert result.n_paired == n
    if n < 10:
        mock_warning.assert_called_once()
        assert f"'score' has only {n} paired rows" in mock_warning.call_args[0][0]
    else:
        mock_warning.assert_not_called()


def test_compare_evaluations_dispatches_on_value_type():
    baseline_scores = [0.1, 0.3, 0.4, 0.2, 0.6, 0.7, 0.3, 0.2]
    candidate_scores = [0.6, 0.7, 0.9, 0.8, 0.7, 0.9, 0.6, 0.4]
    scorers = (score, passed, rating)
    baseline_run_id = _evaluate(_rows(baseline_scores), scorers)
    candidate_run_id = _evaluate(_rows(candidate_scores), scorers)

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert result.candidate_run_id == candidate_run_id
    assert result.baseline_run_id == baseline_run_id
    assert list(result.scorers) == ["passed", "rating", "score"]
    assert result.unpaired_baseline_trace_ids == []
    assert result.unpaired_candidate_trace_ids == []
    assert len(result.paired_rows) == 8

    numeric = result.scorers["score"]
    assert numeric.value_type == "numeric"
    assert numeric.method == "wilcoxon_exact"
    assert numeric.n_paired == 8
    assert numeric.diff == pytest.approx(np.mean(candidate_scores) - np.mean(baseline_scores))
    assert numeric.p_value == pytest.approx(
        stats.wilcoxon(candidate_scores, baseline_scores, method="exact").pvalue
    )
    assert numeric.t_test_p_value == pytest.approx(
        stats.ttest_rel(candidate_scores, baseline_scores).pvalue
    )

    # 5 rows flip from fail to pass, none regress.
    for name in ("passed", "rating"):
        binary = result.scorers[name]
        assert binary.value_type == "binary"
        assert binary.method == "mcnemar_exact"
        assert binary.diff == pytest.approx(5 / 8)
        assert binary.ties == 3
        assert binary.p_value == pytest.approx(stats.binomtest(5, 5, 0.5).pvalue)
        assert binary.t_test_p_value is None

    summary = result.summary()
    assert summary["scorer"].tolist() == ["passed", "rating", "score"]
    assert summary.set_index("scorer").loc["score", "n_paired"] == 8
    assert {"diff", "ci_low", "ci_high", "p_value", "effect_size", "ties", "n_nonzero"} <= set(
        summary.columns
    )


def test_compare_evaluations_reports_unmatched_rows_and_intersects_scorers():
    rows = _rows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    extra_row = {"inputs": {"question": "candidate only"}, "outputs": {"score": 1.0}}
    baseline_run_id = _evaluate(rows, scorers=[score, passed])
    candidate_run_id = _evaluate([*rows[:6], extra_row], scorers=[score])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    assert list(result.scorers) == ["score"]
    assert result.scorers["score"].n_paired == 6
    assert result.scorers["score"].ties == 6
    assert len(result.paired_rows) == 6
    assert len(result.unpaired_baseline_trace_ids) == 2
    assert len(result.unpaired_candidate_trace_ids) == 1
    paired_trace_ids = {row["candidate_trace_id"] for row in result.paired_rows}
    assert paired_trace_ids.isdisjoint(result.unpaired_candidate_trace_ids)
    assert all(row["scores"]["score"]["delta"] == 0 for row in result.paired_rows)


def test_compare_evaluations_warns_about_no_match_and_duplicate_rows_separately():
    rows = _rows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.3, 0.2, 0.4])
    extra_row = {"inputs": {"question": "candidate only"}, "outputs": {"score": 1.0}}
    # Two identical rows in the baseline run share both pairing keys.
    baseline_run_id = _evaluate([*rows, rows[0]], scorers=[score])
    candidate_run_id = _evaluate([*rows, extra_row], scorers=[score])

    with mock.patch(f"{_COMPARISON_PACKAGE}.utils._logger.warning") as mock_warning:
        result = mlflow.genai.compare_evaluations(
            candidate_run_id, baseline_run_id, log_results=False
        )

    assert result.scorers["score"].n_paired == 11
    assert len(result.unpaired_baseline_trace_ids) == 2
    assert len(result.unpaired_candidate_trace_ids) == 2
    mock_warning.assert_called_once()
    message = mock_warning.call_args[0][0]
    assert "2 baseline row(s) and 2 candidate row(s) could not be paired" in message
    # The candidate copy of the duplicated row and the extra row have no match.
    assert "2 row(s) have no match in the other run" in message
    assert "2 row(s) share their eval request ID or inputs with another row" in message
    assert "memory address" not in message


def test_compare_evaluations_warns_when_inputs_hash_by_memory_address():
    class Query:
        def __init__(self, text: str):
            self.text = text

    def predict_fn(query: Query) -> dict[str, float]:
        return {"score": len(query.text) / 100}

    # Each run builds its own objects, as separate processes would. The first run's objects are
    # kept alive so that the second run's objects cannot reuse their addresses.
    datasets = []

    def run() -> str:
        datasets.append([{"inputs": {"query": Query(f"question {i}")}} for i in range(6)])
        return mlflow.genai.evaluate(
            data=datasets[-1], predict_fn=predict_fn, scorers=[score]
        ).run_id

    baseline_run_id = run()
    candidate_run_id = run()

    with mock.patch(f"{_COMPARISON_PACKAGE}.utils._logger.warning") as mock_warning:
        result = mlflow.genai.compare_evaluations(
            candidate_run_id, baseline_run_id, log_results=False
        )

    assert result.paired_rows == []
    assert len(result.unpaired_baseline_trace_ids) == 6
    assert len(result.unpaired_candidate_trace_ids) == 6
    assert result.scorers["score"].status == "insufficient_pairs"
    mock_warning.assert_called_once()
    message = mock_warning.call_args[0][0]
    assert "12 row(s) have no match in the other run" in message
    assert (
        "12 of the unmatched row(s) have inputs that were serialized by their memory address"
        in (message)
    )


def test_compare_evaluations_pairs_on_inputs_when_request_ids_differ():
    # `predict_fn` runs get a fresh eval request ID per row, so rows pair on the inputs hash.
    data = [{"inputs": {"question": f"question {i}"}} for i in range(10)]

    def run(offset: float) -> str:
        def predict_fn(question: str) -> dict[str, float]:
            return {"score": int(question.split()[-1]) / 10 + offset}

        return mlflow.genai.evaluate(data=data, predict_fn=predict_fn, scorers=[score]).run_id

    baseline_run_id = run(0.0)
    candidate_run_id = run(0.25)

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    assert {row["paired_on"] for row in result.paired_rows} == {"inputs_hash"}
    assert result.unpaired_baseline_trace_ids == []
    assert result.unpaired_candidate_trace_ids == []
    assert result.scorers["score"].n_paired == 10
    assert result.scorers["score"].diff == pytest.approx(0.25)
    assert [row["scores"]["score"]["delta"] for row in result.paired_rows] == pytest.approx(
        [0.25] * 10
    )


@pytest.mark.parametrize(
    ("baseline_values", "candidate_values", "expected_binary"),
    [
        ([0.0, 1.0, 1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0, 1.0, 1.0], True),
        # One fractional value is enough for the signed-rank path.
        ([0.0, 1.0, 1.0, 0.0, 1.0, 0.5], [1.0, 1.0, 0.0, 1.0, 1.0, 1.0], False),
        ([0.2, 0.4, 0.1, 0.9, 0.3, 0.5], [0.4, 0.6, 0.3, 1.0, 0.5, 0.6], False),
    ],
)
def test_binary_dispatch_is_decided_from_the_values(
    baseline_values: list[float], candidate_values: list[float], expected_binary: bool
):
    result = _compare_paired_values(
        "s", np.array(baseline_values), np.array(candidate_values), value_type="numeric"
    )

    assert result.method.startswith("mcnemar") is expected_binary
    assert (result.t_test_p_value is None) is expected_binary


def test_compare_evaluations_dispatches_on_values_not_feedback_type():
    scores = [0.1, 0.3, 0.4, 0.2, 0.6, 0.7, 0.3, 0.2, 0.9, 0.8]
    scorers = (passed, passed_int, passed_float, mixed, votes)
    baseline_run_id = _evaluate(_rows(scores), scorers)
    candidate_run_id = _evaluate(_rows([min(s + 0.3, 1.0) for s in scores]), scorers)

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    # 0/1 integers and 1.0/0.0 floats are tested like booleans.
    for name in ("passed_int", "passed_float"):
        assert result.scorers[name].value_type == "numeric"
        assert result.scorers[name].method == "mcnemar_exact"
        assert result.scorers[name].p_value == result.scorers["passed"].p_value
    assert result.scorers["passed"].value_type == "binary"
    assert result.scorers["passed"].method == "mcnemar_exact"
    # One boolean among fractional values does not make the scorer binary.
    assert result.scorers["mixed"].value_type == "numeric"
    assert result.scorers["mixed"].method == "wilcoxon_exact"
    # Pass/fail feedback whose per-trace average is fractional takes the signed-rank path.
    assert result.scorers["votes"].value_type == "binary"
    assert result.scorers["votes"].method == "wilcoxon_exact"
    assert {row["scores"]["votes"]["baseline"] for row in result.paired_rows} == {0.5, 1.0}


def test_compare_evaluations_averages_same_name_feedbacks_per_trace():
    baseline_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.3, 0.2, 0.4, 0.5]
    candidate_scores = [s + 0.3 for s in baseline_scores]
    baseline_run_id = _evaluate(_rows(baseline_scores), scorers=[duplicated])
    candidate_run_id = _evaluate(_rows(candidate_scores), scorers=[duplicated])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    comparison = result.scorers["duplicated"]
    assert comparison.n_paired == 10
    assert comparison.diff == pytest.approx(0.3)
    # Each row's value is the mean of its two feedbacks, which is what `evaluate` logs the
    # mean of.
    assert sorted(row["scores"]["duplicated"]["baseline"] for row in result.paired_rows) == (
        pytest.approx(sorted(s + 0.1 for s in baseline_scores))
    )
    client = MlflowClient()
    assert comparison.baseline_mean == pytest.approx(
        client.get_run(baseline_run_id).data.metrics["duplicated/mean"]
    )
    assert comparison.candidate_mean == pytest.approx(
        client.get_run(candidate_run_id).data.metrics["duplicated/mean"]
    )


@pytest.mark.parametrize("session_level", [None, "relevance", "rubric"])
def test_compare_evaluations_excludes_feedback_named_after_another_scorer(session_level):
    traces = []
    for i in range(10):
        with mlflow.start_span(f"request_{i}") as span:
            span.set_inputs({"i": i})
            mlflow.update_current_trace(metadata={"mlflow.trace.session": f"session_{i}"})
        traces.append(mlflow.get_trace(span.trace_id))

    def make_scorer(name, values):
        if name == session_level:

            @scorer(name=name)
            def fn(session):
                return values()

        else:

            @scorer(name=name)
            def fn(trace):
                return values()

        return fn

    def evaluate(relevance: float, subscore: float) -> str:
        def rubric_feedback():
            return [
                Feedback(name="relevance", value=subscore),
                Feedback(name="relevance", error=TimeoutError("judge timed out")),
                Feedback(name="clarity", value=subscore),
            ]

        return _evaluate(
            traces,
            scorers=[
                make_scorer("relevance", lambda: relevance),
                make_scorer("rubric", rubric_feedback),
            ],
        )

    # The scorer regresses while the subscore that another scorer names after it improves.
    baseline_run_id = evaluate(relevance=0.6, subscore=0.2)
    candidate_run_id = evaluate(relevance=0.5, subscore=0.9)

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert set(result.scorers) == {"relevance", "clarity"}
    comparison = result.scorers["relevance"]
    assert comparison.status == "ok"
    assert comparison.n_paired == 10
    client = MlflowClient()
    for run_id, mean, expected in [
        (baseline_run_id, comparison.baseline_mean, 0.6),
        (candidate_run_id, comparison.candidate_mean, 0.5),
    ]:
        assert mean == pytest.approx(expected)
        assert client.get_run(run_id).data.metrics["relevance/mean"] == pytest.approx(expected)
    with pytest.raises(AssertionError, match="relevance"):
        result.assert_improved(["relevance"])
    result.assert_improved(["clarity"])


@pytest.mark.parametrize("n_overrides", [1, 2])
def test_compare_evaluations_excludes_overrides_of_feedback_named_after_another_scorer(
    n_overrides,
):
    def evaluate(relevance: float, subscore: float) -> str:
        @scorer(name="relevance")
        def relevance_scorer(outputs):
            return relevance

        @scorer
        def rubric(outputs):
            return Feedback(name="relevance", value=subscore)

        return _evaluate(_rows([0.0] * 10), scorers=[relevance_scorer, rubric])

    baseline_run_id = evaluate(relevance=0.6, subscore=0.2)
    candidate_run_id = evaluate(relevance=0.5, subscore=0.9)
    for trace in mlflow.search_traces(run_id=candidate_run_id, return_type="list"):
        [subscore] = [a for a in trace.info.assessments if a.value == 0.9]
        assessment_id = subscore.assessment_id
        for _ in range(n_overrides):
            assessment_id = mlflow.override_feedback(
                trace_id=trace.info.trace_id, assessment_id=assessment_id, value=1.0
            ).assessment_id

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    comparison = result.scorers["relevance"]
    assert comparison.n_paired == 10
    assert comparison.baseline_mean == pytest.approx(0.6)
    assert comparison.candidate_mean == pytest.approx(0.5)
    with pytest.raises(AssertionError, match="relevance"):
        result.assert_improved(["relevance"])


def test_compare_evaluations_counts_noise_in_per_trace_means_as_ties():
    baseline_run_id = _evaluate(_rows([0.15] * 6 + [0.5] * 4), scorers=[split_single])
    # The per-trace mean of 0.1 and 0.2 is 0.15000000000000002, which is 0.15 up to noise.
    data = [
        {"inputs": {"question": f"question {i}"}, "outputs": {"chunks": chunks}}
        for i, chunks in enumerate([[0.1, 0.2]] * 6 + [[0.7]] * 4)
    ]
    candidate_run_id = _evaluate(data, scorers=[split])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    comparison = result.scorers["split"]
    assert comparison.n_paired == 10
    assert comparison.ties == 6
    assert comparison.n_nonzero == 4
    assert comparison.p_value == pytest.approx(2 / 2**4)


def test_compare_evaluations_excludes_unrelated_feedback_on_the_same_traces():
    trace_ids = []
    for i in range(10):
        with mlflow.start_span(f"request_{i}") as span:
            span.set_inputs({"i": i})
            span.set_outputs({"answer": i})
        trace_ids.append(span.trace_id)
    traces = [mlflow.get_trace(trace_id) for trace_id in trace_ids]

    @scorer(name="passes")
    def baseline_passes(trace) -> bool:
        return False

    @scorer(name="passes")
    def candidate_passes(trace) -> bool:
        return True

    baseline_run_id = _evaluate(traces, scorers=[baseline_passes])
    candidate_run_id = _evaluate(traces, scorers=[candidate_passes])
    mlflow.log_feedback(trace_id=trace_ids[0], name="mlflow.trace_analysis", value="Saved analysis")

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    assert list(result.scorers) == ["passes"]
    comparison = result.scorers["passes"]
    assert comparison.n_paired == 10
    assert comparison.method == "mcnemar_exact"
    assert comparison.baseline_mean == 0.0
    assert comparison.candidate_mean == 1.0


def test_compare_evaluations_insufficient_pairs():
    baseline_run_id = _evaluate(_rows([0.1, 0.2, 0.3]))
    candidate_run_id = _evaluate(_rows([0.9]))

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=True)

    comparison = result.scorers["score"]
    assert comparison.status == "insufficient_pairs"
    assert comparison.n_paired == 1
    assert comparison.p_value is None
    assert len(result.unpaired_baseline_trace_ids) == 2
    with pytest.raises(AssertionError, match="insufficient_pairs"):
        result.assert_improved(["score"])
    # Only the pair count is logged when there are no statistics.
    prefix = _comparison_key(baseline_run_id, "score")
    metrics = MlflowClient().get_run(candidate_run_id).data.metrics
    assert {k: v for k, v in metrics.items() if k.startswith(prefix)} == {f"{prefix}/n_paired": 1}


def test_compare_evaluations_logs_results_to_candidate_run():
    baseline_scores = [0.1, 0.3, 0.4, 0.2, 0.6, 0.7]
    candidate_scores = [0.6, 0.7, 0.9, 0.8, 0.7, 0.8]
    baseline_run_id = _evaluate(_rows(baseline_scores))
    candidate_run_id = _evaluate(_rows(candidate_scores))

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=True)

    short_id = baseline_run_id[:8]
    metrics = MlflowClient().get_run(candidate_run_id).data.metrics
    for name, comparison in result.scorers.items():
        for stat in ("diff", "ci_low", "ci_high", "p_value", "effect_size", "n_paired"):
            assert metrics[f"compare/{short_id}/{name}/{stat}"] == pytest.approx(
                getattr(comparison, stat)
            )
    baseline_metrics = MlflowClient().get_run(baseline_run_id).data.metrics
    assert not any(key.startswith("compare/") for key in baseline_metrics)

    artifact = mlflow.artifacts.load_dict(f"runs:/{candidate_run_id}/compare/{short_id}.json")
    assert artifact == {"baseline_run_id": baseline_run_id}
    assert sorted(row["scores"]["score"]["delta"] for row in result.paired_rows) == (
        pytest.approx(sorted(c - b for c, b in zip(candidate_scores, baseline_scores)))
    )
    assert {row["paired_on"] for row in result.paired_rows} == {"eval_request_id"}
    tags = MlflowClient().get_run(candidate_run_id).data.tags
    assert not any(key.startswith("mlflow.compare") for key in tags)


def test_compare_evaluations_keeps_results_of_multiple_baselines():
    first_baseline_run_id = _evaluate(_rows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))
    second_baseline_run_id = _evaluate(_rows([0.5, 0.5, 0.6, 0.9, 0.85, 1.0]))
    candidate_run_id = _evaluate(_rows([0.6, 0.7, 0.8, 0.9, 1.0, 1.1]))

    first = mlflow.genai.compare_evaluations(
        candidate_run_id, first_baseline_run_id, log_results=True
    )
    second = mlflow.genai.compare_evaluations(
        candidate_run_id, second_baseline_run_id, log_results=True
    )

    metrics = MlflowClient().get_run(candidate_run_id).data.metrics
    first_key = _comparison_key(first_baseline_run_id, "score", "diff")
    second_key = _comparison_key(second_baseline_run_id, "score", "diff")
    assert first_key != second_key
    assert metrics[first_key] == pytest.approx(first.scorers["score"].diff) == pytest.approx(0.5)
    assert metrics[second_key] == pytest.approx(second.scorers["score"].diff)
    assert metrics[second_key] == pytest.approx(0.125)
    for baseline_run_id in (first_baseline_run_id, second_baseline_run_id):
        artifact = mlflow.artifacts.load_dict(
            f"runs:/{candidate_run_id}/{_comparison_key(baseline_run_id)}.json"
        )
        assert artifact["baseline_run_id"] == baseline_run_id


def test_compare_evaluations_does_not_log_when_disabled():
    baseline_run_id = _evaluate(_rows([0.1, 0.2, 0.3]))
    candidate_run_id = _evaluate(_rows([0.4, 0.6, 0.8]))

    mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    client = MlflowClient()
    metrics = client.get_run(candidate_run_id).data.metrics
    assert not any(key.startswith("compare/") for key in metrics)
    assert client.list_artifacts(candidate_run_id, "compare") == []


def test_assert_improved():
    rng = np.random.default_rng(3)
    baseline = rng.normal(0.5, 0.1, size=50)
    improved = _compare_paired_values(
        "improved", baseline, baseline + 0.1 + rng.normal(0, 0.05, size=50), value_type="numeric"
    )
    regressed = _compare_paired_values(
        "regressed", baseline, baseline - 0.1 + rng.normal(0, 0.05, size=50), value_type="numeric"
    )
    noise = _compare_paired_values(
        "noise", baseline, baseline + rng.normal(0, 0.05, size=50), value_type="numeric"
    )
    latency = _compare_paired_values(
        "latency", baseline, baseline - 0.1, value_type="numeric", greater_is_better=False
    )
    result = ComparisonResult(
        candidate_run_id="candidate",
        baseline_run_id="baseline",
        scorers={c.scorer: c for c in (improved, regressed, noise, latency)},
    )

    result.assert_improved(["improved"])
    result.assert_improved(["improved", "latency"], alpha=0.01)
    with pytest.raises(AssertionError, match="regressed: diff=-0"):
        result.assert_improved(["improved", "regressed"])
    with pytest.raises(AssertionError, match="noise: diff="):
        result.assert_improved(["noise"])
    with pytest.raises(AssertionError, match="did not significantly improve") as exc_info:
        result.assert_improved()
    assert "- improved:" not in str(exc_info.value)
    assert "- latency:" not in str(exc_info.value)
    # A significant p-value is not enough at a stricter alpha.
    with pytest.raises(AssertionError, match="improved: diff="):
        result.assert_improved(["improved"], alpha=1e-30)
    with pytest.raises(MlflowException, match="were not compared"):
        result.assert_improved(["missing"])


@pytest.mark.parametrize("greater_is_better", [True, False])
@pytest.mark.parametrize(
    ("n_worse", "method"), [(20, "wilcoxon_exact"), (60, "wilcoxon_asymptotic")]
)
def test_assert_improved_rejects_significance_in_the_worse_direction(
    n_worse: int, method: str, greater_is_better: bool
):
    # One large improvement outweighs many small regressions in the mean, but not in the ranks.
    sign = 1 if greater_is_better else -1
    baseline = np.full(n_worse + 1, 5.0)
    candidate = baseline + sign * np.array([4.0] + [-0.03] * n_worse)

    def compare(candidate: np.ndarray, baseline: np.ndarray) -> ComparisonResult:
        comparison = _compare_paired_values(
            "score",
            baseline,
            candidate,
            value_type="numeric",
            greater_is_better=greater_is_better,
        )
        paired_rows = [
            {"scores": {"score": {"baseline": b, "candidate": c, "delta": c - b}}}
            for b, c in zip(baseline, candidate)
        ]
        # A row without a value for the scorer is ignored.
        paired_rows.append({"scores": {}})
        return ComparisonResult("candidate", "baseline", {"score": comparison}, paired_rows)

    result = compare(candidate, baseline)
    assert result.scorers["score"].method == method
    assert sign * result.scorers["score"].diff > 0
    assert result.scorers["score"].p_value < 0.05
    with pytest.raises(AssertionError, match="significant in the worse direction"):
        result.assert_improved()

    # The ranks favor the reverse comparison, but its mean got worse.
    with pytest.raises(AssertionError, match="score: diff="):
        compare(baseline, candidate).assert_improved()

    # Many small improvements plus a large one agree in both the mean and the ranks.
    compare(baseline + sign * np.abs(candidate - baseline), baseline).assert_improved()


def test_compare_evaluations_assert_improved_rejects_mean_driven_by_one_row():
    baseline_run_id = _evaluate(_rows([0.0] + [0.8] * 20), scorers=[score])
    candidate_run_id = _evaluate(_rows([0.9] + [0.77] * 20), scorers=[score])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert result.scorers["score"].diff > 0
    assert result.scorers["score"].p_value < 0.001
    with pytest.raises(AssertionError, match="significant in the worse direction"):
        result.assert_improved()


def test_assert_improved_raises_when_no_scorers_were_compared():
    result = ComparisonResult("candidate", "baseline", scorers={})

    with pytest.raises(AssertionError, match="No scorers were compared"):
        result.assert_improved()
    with pytest.raises(MlflowException, match="were not compared"):
        result.assert_improved(["missing"])


def test_assert_improved_rejects_an_empty_scorer_list():
    comparison = _compare_paired_values(
        "score", np.arange(20, dtype=float), np.arange(20, dtype=float) + 1, value_type="numeric"
    )
    result = ComparisonResult("candidate", "baseline", scorers={"score": comparison})

    with pytest.raises(MlflowException, match="must not be empty") as exc_info:
        result.assert_improved(scorers=[])

    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"
    result.assert_improved()
    result.assert_improved(scorers=None)


@pytest.mark.parametrize(
    ("candidate_scorers", "expected_candidate_scorers"),
    [
        # Errored feedback counts as feedback, but the baseline run has no `failing` scorer.
        ([failing], ["failing"]),
        ([passed], ["passed"]),
    ],
)
def test_compare_evaluations_warns_when_no_scorers_in_common(
    candidate_scorers, expected_candidate_scorers: list[str]
):
    rows = _rows([0.1, 0.2, 0.3])
    baseline_run_id = _evaluate(rows, scorers=[score])
    candidate_run_id = _evaluate(rows, scorers=candidate_scorers)

    with mock.patch(f"{_COMPARISON_PACKAGE}.comparison._logger.warning") as mock_warning:
        result = mlflow.genai.compare_evaluations(
            candidate_run_id, baseline_run_id, log_results=False
        )

    assert result.scorers == {}
    assert len(result.paired_rows) == 3
    mock_warning.assert_called_once()
    message = mock_warning.call_args[0][0]
    assert "No scorers were compared" in message
    assert "baseline run: ['score']" in message
    assert f"candidate run: {expected_candidate_scorers}" in message
    with pytest.raises(AssertionError, match="No scorers were compared"):
        result.assert_improved()


def test_compare_evaluations_reports_scorer_errors():
    baseline_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.5]
    baseline_rows = _rows(baseline_scores)
    candidate_rows = _rows([s + 0.1 for s in baseline_scores])
    # Row 9 errors in both runs.
    for i in (0, 9):
        baseline_rows[i]["outputs"]["error"] = True
    for i in (7, 8, 9):
        candidate_rows[i]["outputs"]["error"] = True
    baseline_run_id = _evaluate(baseline_rows, scorers=[score, flaky, not_failing])
    candidate_run_id = _evaluate(candidate_rows, scorers=[score, flaky, failing])

    with mock.patch(f"{_COMPARISON_PACKAGE}.utils._logger.warning") as mock_warning:
        result = mlflow.genai.compare_evaluations(
            candidate_run_id, baseline_run_id, log_results=True
        )

    assert list(result.scorers) == ["failing", "flaky", "score"]
    assert result.scorers["score"].status == "ok"
    assert result.scorers["score"].n_baseline_errors == 0
    assert result.scorers["score"].n_candidate_errors == 0

    partial = result.scorers["flaky"]
    assert partial.status == "scorer_errors"
    assert partial.n_paired == 6
    assert partial.n_baseline_errors == 2
    assert partial.n_candidate_errors == 3
    # The statistics are still computed over the rows without errors.
    assert partial.diff == pytest.approx(0.1)
    assert partial.p_value is not None

    # A scorer whose feedback all errored in one run is kept rather than dropped.
    all_errored = result.scorers["failing"]
    assert all_errored.status == "scorer_errors"
    assert all_errored.n_paired == 0
    assert all_errored.n_baseline_errors == 0
    assert all_errored.n_candidate_errors == 10
    assert all_errored.p_value is None

    summary = result.summary().set_index("scorer")
    assert summary.loc["flaky", "n_candidate_errors"] == 3
    mock_warning.assert_called_once()
    message = mock_warning.call_args[0][0]
    assert "'failing' (0 baseline and 10 candidate row(s))" in message
    assert "'flaky' (2 baseline and 3 candidate row(s))" in message
    assert "'score'" not in message

    result.assert_improved(["score"])
    with pytest.raises(AssertionError, match="did not significantly improve") as exc_info:
        result.assert_improved()
    failures = str(exc_info.value)
    assert "flaky: scorer_errors (n_paired=6, n_baseline_errors=2, n_candidate_errors=3)" in (
        failures
    )
    assert "failing: scorer_errors (n_paired=0, n_baseline_errors=0, n_candidate_errors=10)" in (
        failures
    )
    assert "- score:" not in failures

    # The error counts are logged next to the statistics of the scorers with errors only.
    metrics = MlflowClient().get_run(candidate_run_id).data.metrics
    flaky_prefix = _comparison_key(baseline_run_id, "flaky")
    assert metrics[f"{flaky_prefix}/n_baseline_errors"] == 2
    assert metrics[f"{flaky_prefix}/n_candidate_errors"] == 3
    assert metrics[f"{flaky_prefix}/p_value"] == pytest.approx(partial.p_value)
    failing_prefix = _comparison_key(baseline_run_id, "failing")
    assert metrics[f"{failing_prefix}/n_baseline_errors"] == 0
    assert metrics[f"{failing_prefix}/n_candidate_errors"] == 10
    score_prefix = _comparison_key(baseline_run_id, "score")
    assert f"{score_prefix}/n_baseline_errors" not in metrics
    assert f"{score_prefix}/n_candidate_errors" not in metrics


def test_compare_evaluations_ignores_errors_on_partly_valid_or_unpaired_rows():
    baseline_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    baseline_rows = _rows(baseline_scores)
    candidate_rows = _rows([s + 0.1 for s in baseline_scores])
    # A baseline row with no match in the candidate run, on which `flaky` errors.
    baseline_rows.append({
        "inputs": {"question": "unpaired question"},
        "outputs": {"score": 0.5, "passed": True, "error": True},
    })
    # One of the two `partly_errored` feedbacks on these traces errors, the other has a value.
    for i in (0, 3):
        candidate_rows[i]["outputs"]["partial_error"] = True
    baseline_run_id = _evaluate(baseline_rows, scorers=[flaky, partly_errored])
    candidate_run_id = _evaluate(candidate_rows, scorers=[flaky, partly_errored])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    assert len(result.unpaired_baseline_trace_ids) == 1
    for name in ("flaky", "partly_errored"):
        comparison = result.scorers[name]
        assert comparison.status == "ok"
        assert comparison.n_paired == 8
        assert comparison.n_baseline_errors == 0
        assert comparison.n_candidate_errors == 0
        assert comparison.diff == pytest.approx(0.1)
    result.assert_improved(alpha=0.05)


@pytest.mark.parametrize("candidate_error_rows", [(7, 8, 9), tuple(range(10))])
def test_compare_evaluations_counts_errored_feedback_returned_by_scorer(candidate_error_rows):
    baseline_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.5]
    baseline_rows = _rows(baseline_scores)
    candidate_rows = _rows([s + 0.1 for s in baseline_scores])
    baseline_rows[0]["outputs"]["error"] = True
    for i in candidate_error_rows:
        candidate_rows[i]["outputs"]["error"] = True
    baseline_run_id = _evaluate(baseline_rows, scorers=[returns_error])
    candidate_run_id = _evaluate(candidate_rows, scorers=[returns_error])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    comparison = result.scorers["returns_error"]
    assert comparison.status == "scorer_errors"
    assert comparison.n_baseline_errors == 1
    assert comparison.n_candidate_errors == len(candidate_error_rows)
    assert comparison.n_paired == 10 - len({0, *candidate_error_rows})


@pytest.mark.parametrize("candidate_error_rows", [(7, 8, 9), tuple(range(10))])
def test_compare_evaluations_counts_scorer_failures_under_returned_feedback_names(
    candidate_error_rows,
):
    baseline_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.5]
    baseline_rows = _rows(baseline_scores)
    candidate_rows = _rows([s + 0.1 for s in baseline_scores])
    baseline_rows[0]["outputs"]["error"] = True
    for i in candidate_error_rows:
        candidate_rows[i]["outputs"]["error"] = True
    baseline_run_id = _evaluate(baseline_rows, scorers=[multi])
    candidate_run_id = _evaluate(candidate_rows, scorers=[multi])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id, log_results=False)

    # The failures are counted under the feedback names rather than as a separate `multi`.
    assert list(result.scorers) == ["clarity", "safety"]
    for comparison in result.scorers.values():
        assert comparison.status == "scorer_errors"
        assert comparison.n_baseline_errors == 1
        assert comparison.n_candidate_errors == len(candidate_error_rows)
        assert comparison.n_paired == 10 - len({0, *candidate_error_rows})
    with pytest.raises(AssertionError, match="did not significantly improve"):
        result.assert_improved()


def test_compare_evaluations_warns_about_scorers_in_only_one_run():
    rows = _rows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.5])
    baseline_run_id = _evaluate(rows, scorers=[score, multi])
    # An unregistered `multi` whose definition changed fails on every candidate row, so its
    # failures can't be matched to the `clarity` and `safety` feedback of the baseline run.
    candidate_run_id = _evaluate(rows, scorers=[score, multi_down])

    with mock.patch(f"{_COMPARISON_PACKAGE}.utils._logger.warning") as mock_warning:
        result = mlflow.genai.compare_evaluations(
            candidate_run_id, baseline_run_id, log_results=False
        )

    assert list(result.scorers) == ["score"]
    mock_warning.assert_called_once()
    message = mock_warning.call_args[0][0]
    assert "Scorers with feedback in only one run are not compared" in message
    assert "Baseline run only: ['clarity', 'safety']" in message
    assert "Candidate run only: ['multi']" in message


def test_compare_evaluations_matches_failures_of_a_registered_scorer_across_versions():
    @scorer(name="registered_multi")
    def version_1(outputs) -> list[Feedback]:
        return [
            Feedback(name="clarity", value=outputs["score"]),
            Feedback(name="safety", value=outputs["passed"]),
        ]

    @scorer(name="registered_multi")
    def version_2(outputs) -> list[Feedback]:
        raise RuntimeError("judge endpoint returned 500")

    for version, registered_scorer in enumerate([version_1, version_2], start=1):
        registered_scorer._set_registration_metadata(
            backend=SCORER_BACKEND_TRACKING,
            experiment_id=None,
            sampling_config=None,
            scorer_version=version,
        )
    # The versions differ in definition, so only the registered name links them.
    assert get_scorer_definition_digest(version_1) != get_scorer_definition_digest(version_2)
    rows = _rows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.5])
    baseline_run_id = _evaluate(rows, scorers=[score, version_1])
    candidate_run_id = _evaluate(rows, scorers=[score, version_2])

    with mock.patch(f"{_COMPARISON_PACKAGE}.utils._logger.warning") as mock_warning:
        result = mlflow.genai.compare_evaluations(
            candidate_run_id, baseline_run_id, log_results=False
        )

    assert list(result.scorers) == ["clarity", "safety", "score"]
    for name in ("clarity", "safety"):
        comparison = result.scorers[name]
        assert comparison.status == "scorer_errors"
        assert comparison.n_paired == 0
        assert comparison.n_baseline_errors == 0
        assert comparison.n_candidate_errors == 10
    messages = [call.args[0] for call in mock_warning.call_args_list]
    assert not any("only one run" in message for message in messages)
    with pytest.raises(AssertionError, match="did not significantly improve"):
        result.assert_improved()


def test_compare_evaluations_greater_is_better_override():
    baseline_run_id = _evaluate(_rows([0.5, 0.6, 0.7, 0.8, 0.9, 0.7, 0.6, 0.8]))
    candidate_run_id = _evaluate(_rows([0.1, 0.2, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3]))

    result = mlflow.genai.compare_evaluations(
        candidate_run_id,
        baseline_run_id,
        greater_is_better={"score": False},
        log_results=False,
    )

    assert result.scorers["score"].greater_is_better is False
    assert result.scorers["passed"].greater_is_better is True
    assert result.scorers["score"].diff < 0
    result.assert_improved(["score"])
    with pytest.raises(AssertionError, match="passed: diff="):
        result.assert_improved(["passed"])


def test_compare_evaluations_rejects_invalid_arguments():
    with pytest.raises(MlflowException, match="must be different runs"):
        mlflow.genai.compare_evaluations("run", "run")
    with pytest.raises(MlflowException, match="`confidence_level` must be between 0 and 1"):
        mlflow.genai.compare_evaluations("candidate", "baseline", confidence_level=95)


class RateLimitError(Exception):
    pass


@mlflow.trace
def _traced_model_call(i: int) -> dict[str, float]:
    return {"score": i / 20}


def _evaluate_predict_fn(predict_fn, scorers=(score,)) -> str:
    data = [{"inputs": {"i": i}} for i in range(10)]
    return mlflow.genai.evaluate(data=data, predict_fn=predict_fn, scorers=list(scorers)).run_id


def _raise_before_output(i: int) -> dict[str, float]:
    if i >= 7:
        raise TimeoutError("context too long")
    return {"score": i / 20 + 0.1}


def _raise_after_traced_call(i: int) -> dict[str, float]:
    # The trace ends successfully before the error, so its state is OK.
    output = _traced_model_call(i)
    if i >= 7:
        raise ValueError("cannot parse the response")
    return {"score": output["score"] + 0.1}


def _raise_rate_limit_error(i: int) -> dict[str, float]:
    # Fails on every retry, which leaves one trace per attempt.
    if i >= 7:
        raise RateLimitError("429")
    return {"score": i / 20 + 0.1}


@pytest.mark.parametrize(
    "predict_fn", [_raise_before_output, _raise_after_traced_call, _raise_rate_limit_error]
)
def test_compare_evaluations_counts_predict_errors_as_errors_of_each_scorer(
    predict_fn, monkeypatch
):
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_RETRIES", "1")
    baseline_run_id = _evaluate_predict_fn(_traced_model_call, [score, not_failing])
    candidate_run_id = _evaluate_predict_fn(predict_fn, [score, not_failing])

    with mock.patch(f"{_COMPARISON_PACKAGE}.utils._logger.warning") as mock_warning:
        result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert list(result.scorers) == ["failing", "score"]
    for comparison in result.scorers.values():
        assert comparison.status == "scorer_errors"
        assert comparison.n_paired == 7
        assert comparison.n_baseline_errors == 0
        assert comparison.n_candidate_errors == 3
    assert result.unpaired_baseline_trace_ids == []
    assert result.unpaired_candidate_trace_ids == []
    mock_warning.assert_called_once()
    assert "'score' (0 baseline and 3 candidate row(s))" in mock_warning.call_args[0][0]
    with pytest.raises(AssertionError, match="n_candidate_errors=3"):
        result.assert_improved(["score"])


@pytest.mark.parametrize("first_failed_row", [0, 7])
def test_compare_evaluations_counts_predict_errors_on_rows_with_other_feedback(
    first_failed_row, monkeypatch
):
    # The validation calls `predict_fn` once and rejects one that fails on the first row.
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")

    @mlflow.trace
    def predict_fn(i: int) -> dict[str, float]:
        if i >= first_failed_row:
            raise TimeoutError("context too long")
        return {"score": i / 20 + 0.1}

    baseline_run_id = _evaluate_predict_fn(_traced_model_call, [score, not_failing])
    candidate_run_id = _evaluate_predict_fn(predict_fn, [score, not_failing])
    for trace in mlflow.search_traces(run_id=candidate_run_id, return_type="list"):
        if trace.info.state == TraceState.ERROR:
            mlflow.log_feedback(trace_id=trace.info.trace_id, name="score", value=1.0)

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert list(result.scorers) == ["failing", "score"]
    for comparison in result.scorers.values():
        assert comparison.status == "scorer_errors"
        assert comparison.n_paired == first_failed_row
        assert comparison.n_candidate_errors == 10 - first_failed_row


def _raise_before_traced_call(i: int) -> dict[str, float]:
    # `evaluate` does not trace a `predict_fn` that does its own tracing, so the row has no trace.
    if i >= 7:
        raise ValueError("input too long")
    return {"score": _traced_model_call(i)["score"] + 0.1}


@mlflow.trace
def _traced_retrieval(i: int) -> str:
    return f"context {i}"


@mlflow.trace
def _traced_generation(context: str) -> dict[str, float]:
    return {"score": int(context.split()[-1]) / 20}


def _retrieve_and_generate(i: int) -> dict[str, float]:
    return _traced_generation(_traced_retrieval(i))


def _raise_between_traced_calls(i: int) -> dict[str, float]:
    # A failed row keeps the retrieval trace, whose inputs differ from those of the generation
    # trace that the other run scores.
    context = _traced_retrieval(i)
    if i >= 7:
        raise ValueError("context too long")
    return {"score": _traced_generation(context)["score"] + 0.1}


@pytest.mark.parametrize("failed_run", ["baseline", "candidate"])
@pytest.mark.parametrize(
    ("failing_predict_fn", "other_predict_fn", "n_unpaired_failed_rows"),
    [
        (_raise_before_traced_call, _traced_model_call, 0),
        (_raise_between_traced_calls, _retrieve_and_generate, 3),
    ],
)
def test_compare_evaluations_counts_predict_errors_of_unpaired_rows(
    failing_predict_fn, other_predict_fn, n_unpaired_failed_rows, failed_run
):
    failed_run_id = _evaluate_predict_fn(failing_predict_fn, [score, not_failing])
    other_run_id = _evaluate_predict_fn(other_predict_fn, [score, not_failing])
    baseline_run_id, candidate_run_id = (
        (failed_run_id, other_run_id) if failed_run == "baseline" else (other_run_id, failed_run_id)
    )
    other_run = "candidate" if failed_run == "baseline" else "baseline"

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert list(result.scorers) == ["failing", "score"]
    for comparison in result.scorers.values():
        assert comparison.status == "scorer_errors"
        assert comparison.n_paired == 7
        assert getattr(comparison, f"n_{failed_run}_errors") == 3
        assert getattr(comparison, f"n_{other_run}_errors") == 0
    assert len(getattr(result, f"unpaired_{failed_run}_trace_ids")) == n_unpaired_failed_rows
    assert len(getattr(result, f"unpaired_{other_run}_trace_ids")) == 3
    with pytest.raises(AssertionError, match=f"n_{failed_run}_errors=3"):
        result.assert_improved(["score"])


def _raise_on_row_8_inside_trace(i: int) -> dict[str, float]:
    if i == 8:
        raise TimeoutError("context too long")
    return {"score": i / 20}


def _raise_on_row_8_after_traced_call(i: int) -> dict[str, float]:
    output = _traced_model_call(i)
    if i == 8:
        raise ValueError("cannot parse the response")
    return output


@pytest.mark.parametrize(
    "predict_fn", [_raise_on_row_8_inside_trace, _raise_on_row_8_after_traced_call]
)
def test_compare_evaluations_does_not_count_rows_without_feedback_as_predict_errors(predict_fn):
    @scorer
    def skips_odd(inputs, outputs) -> float | None:
        return outputs["score"] if inputs["i"] % 2 == 0 else None

    baseline_run_id = _evaluate_predict_fn(_traced_model_call, [skips_odd])
    candidate_run_id = _evaluate_predict_fn(predict_fn, [skips_odd])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert result.scorers["skips_odd"].status == "scorer_errors"
    assert result.scorers["skips_odd"].n_candidate_errors == 1


def _raise_on_row_9_before_traced_call(i: int) -> dict[str, float]:
    if i == 9:
        raise ValueError("input too long")
    return {"score": _traced_model_call(i)["score"] + 0.1}


def _raise_on_row_9_after_traced_call(i: int) -> dict[str, float]:
    output = _traced_model_call(i)
    if i == 9:
        raise ValueError("cannot parse the response")
    return {"score": output["score"] + 0.1}


def _row_index(trace) -> int:
    return trace.data._get_root_span().inputs["i"]


@pytest.mark.parametrize(
    "predict_fn", [_raise_on_row_9_before_traced_call, _raise_on_row_9_after_traced_call]
)
def test_compare_evaluations_keeps_human_feedback_when_predict_fn_raised_outside_its_trace(
    predict_fn,
):
    # Without scorers, no row has feedback from the run, and no trace has the `ERROR` state.
    baseline_run_id = _evaluate_predict_fn(_traced_model_call, scorers=[])
    candidate_run_id = _evaluate_predict_fn(predict_fn, scorers=[])
    for run_id, offset in ((baseline_run_id, 0.0), (candidate_run_id, 0.1)):
        for trace in mlflow.search_traces(run_id=run_id, return_type="list"):
            if (i := _row_index(trace)) != 9:
                mlflow.log_feedback(
                    trace_id=trace.info.trace_id, name="human", value=i / 20 + offset
                )

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    comparison = result.scorers["human"]
    assert comparison.status == "scorer_errors"
    assert comparison.n_paired == 9
    assert comparison.n_baseline_errors == 0
    assert comparison.n_candidate_errors == 1
    assert comparison.diff == pytest.approx(0.1)


@pytest.mark.parametrize(
    "predict_fn", [_raise_on_row_9_before_traced_call, _raise_on_row_9_after_traced_call]
)
def test_compare_evaluations_keeps_overridden_feedback_when_predict_fn_raised_outside_its_trace(
    predict_fn,
):
    baseline_run_id = _evaluate_predict_fn(_traced_model_call)
    candidate_run_id = _evaluate_predict_fn(predict_fn)
    overridden_trace_ids = set()
    for trace in mlflow.search_traces(run_id=candidate_run_id, return_type="list"):
        if _row_index(trace) < 2:
            feedback = next(a for a in trace.info.assessments if a.name == "score")
            mlflow.override_feedback(
                trace_id=trace.info.trace_id, assessment_id=feedback.assessment_id, value=1.0
            )
            overridden_trace_ids.add(trace.info.trace_id)

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    comparison = result.scorers["score"]
    assert comparison.status == "scorer_errors"
    assert comparison.n_paired == 9
    assert comparison.n_candidate_errors == 1
    overridden_scores = [
        row["scores"]["score"]["candidate"]
        for row in result.paired_rows
        if row["candidate_trace_id"] in overridden_trace_ids
    ]
    assert overridden_scores == [1.0, 1.0]


@pytest.mark.parametrize("failed_run", ["baseline", "candidate"])
@pytest.mark.parametrize("traced", [True, False])
def test_compare_evaluations_reports_scorers_when_every_prediction_failed(
    failed_run, traced, monkeypatch
):
    # The validation calls `predict_fn` once and rejects one that fails on the first row.
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")

    def failing_predict_fn(i: int) -> dict[str, float]:
        raise TimeoutError("endpoint is down")

    if traced:
        failing_predict_fn = mlflow.trace(failing_predict_fn)

    failed_run_id = _evaluate_predict_fn(failing_predict_fn)
    other_run_id = _evaluate_predict_fn(_traced_model_call)
    baseline_run_id, candidate_run_id = (
        (failed_run_id, other_run_id) if failed_run == "baseline" else (other_run_id, failed_run_id)
    )

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert result.scorers["score"].status == "scorer_errors"
    assert result.scorers["score"].n_paired == 0
    assert getattr(result.scorers["score"], f"n_{failed_run}_errors") == 10


def test_compare_evaluations_does_not_count_predict_errors_for_scorers_of_the_other_run():
    baseline_run_id = _evaluate_predict_fn(_traced_model_call, [score, not_failing])
    candidate_run_id = _evaluate_predict_fn(_raise_before_output, [score])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert list(result.scorers) == ["score"]


def test_compare_evaluations_pairs_rows_that_succeeded_on_a_retry(monkeypatch):
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_RETRIES", "1")
    throttled = set()

    def throttled_predict_fn(i: int) -> dict[str, float]:
        if i >= 7 and i not in throttled:
            throttled.add(i)
            raise RateLimitError("429")
        return {"score": i / 20 + 0.1}

    baseline_run_id = _evaluate_predict_fn(_traced_model_call)
    candidate_run_id = _evaluate_predict_fn(throttled_predict_fn)
    assert len(mlflow.search_traces(run_id=candidate_run_id, return_type="list")) == 13

    with mock.patch(f"{_COMPARISON_PACKAGE}.utils._logger.warning") as mock_warning:
        result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    mock_warning.assert_not_called()
    assert result.scorers["score"].status == "ok"
    assert result.scorers["score"].n_paired == 10
    assert result.scorers["score"].diff == pytest.approx(0.1)
    assert result.unpaired_candidate_trace_ids == []
    result.assert_improved(["score"])


@pytest.mark.parametrize("scorers", [[score], []])
def test_compare_evaluations_keeps_feedback_on_every_trace_of_a_row(scorers):
    # Each row has a retrieval and a generation trace, and only the generation trace is scored.
    baseline_run_id = _evaluate_predict_fn(_retrieve_and_generate, scorers)
    candidate_run_id = _evaluate_predict_fn(_retrieve_and_generate, scorers)
    for run_id, quality in ((baseline_run_id, 1.0), (candidate_run_id, 0.5)):
        for trace in mlflow.search_traces(run_id=run_id, return_type="list"):
            if trace.data._get_root_span().name == "_traced_retrieval":
                mlflow.log_feedback(
                    trace_id=trace.info.trace_id, name="retrieval_quality", value=quality
                )

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert set(result.scorers) == {"retrieval_quality", *(s.name for s in scorers)}
    assert result.scorers["retrieval_quality"].status == "ok"
    assert result.scorers["retrieval_quality"].n_paired == 10
    assert result.scorers["retrieval_quality"].diff == pytest.approx(-0.5)
    assert result.unpaired_baseline_trace_ids == []
    assert result.unpaired_candidate_trace_ids == []
    with pytest.raises(AssertionError, match="retrieval_quality"):
        result.assert_improved()


@mlflow.trace
def _traced_primary_model_call(question: str) -> dict[str, float]:
    raise ValueError("primary model is down")


def _fall_back_after_failed_traced_call(crashed_row: int | None):
    def predict_fn(i: int) -> dict[str, float]:
        try:
            return _traced_primary_model_call(f"question {i}")
        except ValueError:
            if i == crashed_row:
                raise TimeoutError("fallback model timed out")
            return _traced_model_call(i)

    return predict_fn


@pytest.mark.parametrize("crashed_row", [None, 9])
def test_compare_evaluations_keeps_feedback_on_a_failed_trace_whose_error_was_caught(
    crashed_row,
):
    # The primary trace of every row is in the `ERROR` state, but only `crashed_row` failed.
    baseline_run_id = _evaluate_predict_fn(_fall_back_after_failed_traced_call(None))
    candidate_run_id = _evaluate_predict_fn(_fall_back_after_failed_traced_call(crashed_row))
    for run_id, quality in ((baseline_run_id, 1.0), (candidate_run_id, 0.5)):
        for trace in mlflow.search_traces(run_id=run_id, return_type="list"):
            if trace.data._get_root_span().name == "_traced_primary_model_call":
                mlflow.log_feedback(
                    trace_id=trace.info.trace_id, name="primary_quality", value=quality
                )

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    n_failed = 0 if crashed_row is None else 1
    assert set(result.scorers) == {"primary_quality", "score"}
    for comparison in result.scorers.values():
        assert comparison.status == ("ok" if crashed_row is None else "scorer_errors")
        assert comparison.n_paired == 10 - n_failed
        assert comparison.n_baseline_errors == 0
        assert comparison.n_candidate_errors == n_failed
    assert result.scorers["primary_quality"].diff == pytest.approx(-0.5)
    with pytest.raises(AssertionError, match="primary_quality"):
        result.assert_improved()


@scorer
def skips_empty(outputs) -> float | None:
    return outputs.get("score")


@pytest.mark.parametrize("has_request_id", [False, True])
def test_compare_evaluations_keeps_duplicate_static_rows_without_feedback(has_request_id):
    rows = _rows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    if has_request_id:
        # The same kind of ID as `evaluate` generates for the rows of a `predict_fn`.
        rows = [{**row, "request_id": str(uuid.uuid4())} for row in rows]
    # Same inputs and ID as the first row, but the scorer returns no feedback for it.
    duplicate_row = {**rows[0], "outputs": {"answer": "n/a"}}
    baseline_run_id = _evaluate(rows, scorers=[skips_empty])
    candidate_run_id = _evaluate([*rows, duplicate_row], scorers=[skips_empty])

    with mock.patch(f"{_COMPARISON_PACKAGE}.utils._logger.warning") as mock_warning:
        result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert result.scorers["skips_empty"].n_paired == 6
    assert len(result.unpaired_baseline_trace_ids) == 1
    assert len(result.unpaired_candidate_trace_ids) == 2
    mock_warning.assert_called_once()
    assert (
        "2 row(s) share their eval request ID or inputs with another row"
        in mock_warning.call_args[0][0]
    )


def test_compare_evaluations_keeps_static_rows_that_are_attempts_of_another_run(monkeypatch):
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_RETRIES", "1")
    throttled = set()

    def throttled_predict_fn(i: int) -> dict[str, float]:
        if i >= 7 and i not in throttled:
            throttled.add(i)
            raise RateLimitError("429")
        return {"score": i / 20}

    @scorer
    def skips_failed(outputs) -> float | None:
        return outputs["score"] if outputs else None

    traces = mlflow.search_traces(
        run_id=_evaluate_predict_fn(throttled_predict_fn), return_type="list"
    )
    assert len(traces) == 13
    baseline_run_id = _evaluate(traces, scorers=[skips_failed])
    candidate_run_id = _evaluate(traces, scorers=[skips_failed])

    result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)

    assert result.scorers["skips_failed"].n_paired == 7
    assert len(result.unpaired_baseline_trace_ids) == 6
    assert len(result.unpaired_candidate_trace_ids) == 6
