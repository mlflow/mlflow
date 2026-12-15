"""Hand-computed unit tests for judge alignment statistics (no network)."""

import math

import pytest

from mlflow.genai.judges.alignment.metrics import (
    agreement,
    bootstrap_agreement_ci,
    cohen_kappa,
    detect_value_type,
    mean_absolute_error,
    per_class_precision_recall,
    self_consistency,
    summarize,
    t_interval,
)


class TestDetectValueType:
    def test_bool(self):
        assert detect_value_type([True, False, True]) == "bool"

    def test_numeric(self):
        assert detect_value_type([1, 2.5, -3]) == "numeric"

    def test_categorical(self):
        assert detect_value_type(["good", "bad"]) == "categorical"

    def test_mixed_bool_and_int_is_categorical(self):
        # bool is a subclass of int; a mix of the two is not bool-typed
        assert detect_value_type([True, 1, False]) == "categorical"

    def test_numeric_excluding_bools(self):
        assert detect_value_type([True, False]) == "bool"


class TestAgreement:
    def test_hand_computed(self):
        # 3 of 4 match
        assert agreement([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.75)

    def test_empty_is_nan(self):
        assert math.isnan(agreement([], []))

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            agreement([1], [1, 2])


class TestCohenKappa:
    def test_hand_computed(self):
        # po=0.75, pe=0.5*0.25+0.5*0.75=0.5 -> kappa=(0.75-0.5)/0.5=0.5
        assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)

    def test_perfect(self):
        assert cohen_kappa(["a", "b"], ["a", "b"]) == pytest.approx(1.0)

    def test_chance_level(self):
        # po = 0.5 and pe = 0.5 -> kappa == 0
        assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)

    def test_complete_disagreement(self):
        # po = 0, pe = 0.5 -> kappa = -1
        assert cohen_kappa([1, 0], [0, 1]) == pytest.approx(-1.0)

    def test_all_same_label(self):
        # both labelers always say 1: pe == 1, degenerate perfect agreement
        assert cohen_kappa([1, 1], [1, 1]) == 1.0


class TestMAE:
    def test_hand_computed(self):
        assert mean_absolute_error([1, 2], [2, 4]) == pytest.approx(1.5)

    def test_zero(self):
        assert mean_absolute_error([0.5, 0.5], [0.5, 0.5]) == 0.0


class TestPerClassPR:
    def test_hand_computed(self):
        pr = per_class_precision_recall(["a", "a", "b"], ["a", "b", "b"])
        assert pr["a"]["precision"] == pytest.approx(1.0)
        assert pr["a"]["recall"] == pytest.approx(0.5)
        assert pr["b"]["precision"] == pytest.approx(0.5)
        assert pr["b"]["recall"] == pytest.approx(1.0)

    def test_unpredicted_class_precision_none(self):
        pr = per_class_precision_recall(["a", "b"], ["a", "a"])
        assert pr["b"]["precision"] is None
        assert pr["b"]["recall"] == 0.0


class TestBootstrapCI:
    def test_seed_reproducible(self):
        ci1 = bootstrap_agreement_ci([1, 0, 1, 0], [1, 1, 0, 0], seed=42)
        ci2 = bootstrap_agreement_ci([1, 0, 1, 0], [1, 1, 0, 0], seed=42)
        assert ci1 == ci2

    def test_brackets_point_estimate(self):
        human = [1, 0, 1, 0, 1, 1]
        judge = [1, 0, 1, 1, 0, 1]
        lo, hi = bootstrap_agreement_ci(human, judge, n_resamples=500, seed=0)
        point = agreement(human, judge)
        assert lo <= point <= hi
        assert 0 <= lo <= hi <= 1

    def test_perfect_agreement_degenerate_ci(self):
        lo, hi = bootstrap_agreement_ci([1, 1], [1, 1], seed=0)
        assert lo == hi == 1.0


class TestTInterval:
    def test_hand_computed(self):
        # mean=2, sd=1, n=3, t_{0.975,2}=4.302653 -> half=4.302653/sqrt(3)
        mean, lo, hi = t_interval([1.0, 2.0, 3.0])
        assert mean == pytest.approx(2.0)
        half = 4.30265272991182 / math.sqrt(3)
        assert lo == pytest.approx(2.0 - half)
        assert hi == pytest.approx(2.0 + half)

    def test_zero_variance(self):
        mean, lo, hi = t_interval([5.0, 5.0])
        assert (mean, lo, hi) == (5.0, 5.0, 5.0)

    def test_single_value(self):
        mean, lo, hi = t_interval([7.0])
        assert (mean, lo, hi) == (7.0, 7.0, 7.0)


class TestSelfConsistency:
    def test_hand_computed(self):
        # trace 0: [a,a,b] -> 2/3 ; trace 1: [b,b,b] -> 1.0 ; mean = 5/6
        repeats = [["a", "b"], ["a", "b"], ["b", "b"]]
        assert self_consistency(repeats) == pytest.approx(5 / 6)

    def test_perfect(self):
        assert self_consistency([[1, 0], [1, 0]]) == 1.0

    def test_misaligned_repeats_raise(self):
        with pytest.raises(ValueError):
            self_consistency([[1], [1, 2]])


class TestSummarize:
    def test_categorical(self):
        human = ["good", "bad", "good", "bad"]
        repeats = [
            ["good", "good", "good", "bad"],
            ["good", "bad", "good", "bad"],
        ]
        s = summarize(human, repeats, confidence=0.95, seed=0)
        assert s["value_type"] == "categorical"
        assert s["n_traces"] == 4
        assert s["n_repeats"] == 2
        # repeat 0: 3/4 agree; repeat 1: all agree
        assert s["repeats"][0]["agreement"] == pytest.approx(0.75)
        assert s["repeats"][1]["agreement"] == pytest.approx(1.0)
        assert s["agreement_mean"] == pytest.approx(0.875)
        # pooled agreement over 8 pairs: 7/8
        assert s["pooled"]["agreement"] == pytest.approx(7 / 8)
        assert s["pooled"]["kappa"] is not None
        assert "per_class" in s["pooled"]
        assert 0 <= s["pooled"]["agreement_ci"][0] <= s["pooled"]["agreement_ci"][1] <= 1
        # per-trace consistency: trace 1 flips -> (1 + 0.5 + 1 + 1) / 4
        assert s["self_consistency"] == pytest.approx(0.875)

    def test_numeric(self):
        human = [1.0, 2.0]
        repeats = [[2.0, 3.0], [2.0, 2.0]]
        s = summarize(human, repeats, seed=1)
        assert s["value_type"] == "numeric"
        assert s["repeats"][0]["mae"] == pytest.approx(1.0)
        # repeat 1: |1-2| + |2-2| = 1 -> mae 0.5
        assert s["repeats"][1]["mae"] == pytest.approx(0.5)
        assert s["pooled"]["mae"] == pytest.approx(0.75)
        assert "kappa" not in s["pooled"]

    def test_bool(self):
        human = [True, False]
        repeats = [[True, True], [True, False]]
        s = summarize(human, repeats, seed=0)
        assert s["value_type"] == "bool"
        assert s["pooled"]["kappa"] is not None
        # both repeats agree on trace 0, trace 1 flips -> self-consistency 0.75
        assert s["self_consistency"] == pytest.approx(0.75)

    def test_mismatch_raises(self):
        with pytest.raises(ValueError):
            summarize([1, 2], [[1]])
