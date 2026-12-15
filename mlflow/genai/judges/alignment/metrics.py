"""Pure-statistics helpers for judge-vs-human agreement.

All functions are deterministic given their inputs (and, where applicable, a
seed); none of them touch the network or MLflow servers, so they are unit
tested with hand-computed values in ``tests/genai/judges/test_alignment_metrics.py``.

Value types follow ``make_judge``'s ``feedback_value_type``: ``bool``,
numeric (``int``/``float``), or categorical (``str`` / ``Literal[...]``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as scipy_stats


def detect_value_type(values: list[Any]) -> str:
    """Classify human labels as "bool", "numeric", or "categorical"."""
    values = [v for v in values if v is not None]
    if values and all(isinstance(v, bool) for v in values):
        return "bool"
    if values and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return "numeric"
    return "categorical"


def agreement(human: list[Any], judge: list[Any]) -> float:
    """Fraction of items where the judge exactly matches the human label."""
    if len(human) != len(judge):
        raise ValueError("human and judge lists must have equal length")
    if not human:
        return math.nan
    return sum(h == j for h, j in zip(human, judge)) / len(human)


def cohen_kappa(human: list[Any], judge: list[Any]) -> float:
    """Cohen's kappa for bool/categorical labels."""
    po = agreement(human, judge)
    labels = sorted(set(human) | set(judge), key=str)
    pe = sum(
        human.count(label) / len(human) * judge.count(label) / len(judge) for label in labels
    )
    # shortcut: pe == 1 means both label the same way for every item; po must also
    # be 1, so kappa is degenerate and reported as perfect agreement.
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def mean_absolute_error(human: list[float], judge: list[float]) -> float:
    """Mean absolute error for numeric labels."""
    if len(human) != len(judge):
        raise ValueError("human and judge lists must have equal length")
    if not human:
        return math.nan
    return sum(abs(h - j) for h, j in zip(human, judge)) / len(human)


def per_class_precision_recall(human: list[Any], judge: list[Any]) -> dict[Any, dict[str, float]]:
    """Per-class precision/recall keyed by the human label classes.

    Precision is None when the judge never predicts a class (division by zero).
    """
    classes = sorted(set(human), key=str)
    result: dict[Any, dict[str, float]] = {}
    for cls in classes:
        n_human = human.count(cls)
        n_judge = judge.count(cls)
        n_both = sum(1 for h, j in zip(human, judge) if h == cls and j == cls)
        result[cls] = {
            "precision": n_both / n_judge if n_judge else None,
            "recall": n_both / n_human,
        }
    return result


def bootstrap_agreement_ci(
    human: list[Any],
    judge: list[Any],
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for agreement, resampling traces with replacement."""
    h = np.asarray(human, dtype=object)
    j = np.asarray(judge, dtype=object)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(h), size=(n_resamples, len(h)))
    matched = h[idx] == j[idx]
    agreements = matched.mean(axis=1)
    alpha = 1 - confidence
    lo, hi = np.quantile(agreements, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def t_interval(values: list[float], confidence: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) Student-t confidence interval for the mean of `values`."""
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    if len(arr) < 2 or arr.std(ddof=1) == 0:
        return mean, mean, mean
    alpha = 1 - confidence
    half_width = scipy_stats.t.ppf(1 - alpha / 2, df=len(arr) - 1) * arr.std(ddof=1) / math.sqrt(
        len(arr)
    )
    return mean, mean - half_width, mean + half_width


def self_consistency(repeats: list[list[Any]]) -> float:
    """How often the judge gives the same answer across repeats.

    For each trace, the fraction of repeats that match the modal judge output,
    averaged over traces. 1.0 = perfectly self-consistent.
    """
    if not repeats:
        return math.nan
    n_traces = len(repeats[0])
    if any(len(r) != n_traces for r in repeats):
        raise ValueError("all repeats must cover the same traces")
    per_trace = []
    for i in range(n_traces):
        vals = [r[i] for r in repeats]
        modal = max(vals, key=vals.count)
        per_trace.append(vals.count(modal) / len(vals))
    return sum(per_trace) / n_traces


def summarize(
    human: list[Any],
    repeats: list[list[Any]],
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Full judge-evaluation summary.

    Args:
        human: human label per trace.
        repeats: judge outputs per trace, one list per repeat (aligned with human).
        confidence: CI level for bootstrap and t intervals.
        seed: bootstrap RNG seed.

    Returns a dict with value type, per-repeat metrics, pooled metrics with
    bootstrap CI, across-repeat agreement mean with t-interval, and
    self-consistency.
    """
    if len(human) != len(repeats[0]):
        raise ValueError("human labels and judge repeats must cover the same traces")
    value_type = detect_value_type(human)

    def _repeat_metrics(h, j):
        out: dict[str, Any] = {
            "agreement": agreement(h, j),
            "mae": mean_absolute_error(h, j) if value_type == "numeric" else None,
        }
        if value_type in ("bool", "categorical"):
            out["kappa"] = cohen_kappa(h, j)
            out["per_class"] = per_class_precision_recall(h, j)
        return out

    per_repeat = [_repeat_metrics(human, r) for r in repeats]

    # Pooled: all (trace, repeat) pairs, bootstrap resampling whole traces so a
    # resampled trace contributes all its repeats.
    pooled_judge = [v for r in repeats for v in r]
    pooled_human = [h for _ in repeats for h in human]
    pooled = _repeat_metrics(pooled_human, pooled_judge)
    rng = np.random.default_rng(seed)
    h = np.asarray(pooled_human, dtype=object)
    j = np.asarray(pooled_judge, dtype=object)
    idx_traces = rng.integers(0, len(human), size=(1000, len(human)))
    # Map each resampled trace to its pairs (each trace occupies len(repeats)
    # contiguous slots in the pooled arrays).
    pooled_agreements = []
    for row in idx_traces:
        pair_idx = np.concatenate(
            [np.arange(t * len(repeats), t * len(repeats) + len(repeats)) for t in row]
        )
        pooled_agreements.append((h[pair_idx] == j[pair_idx]).mean())
    alpha = 1 - confidence
    lo, hi = np.quantile(pooled_agreements, [alpha / 2, 1 - alpha / 2])
    pooled["agreement_ci"] = (float(lo), float(hi))

    repeat_agreements = [m["agreement"] for m in per_repeat]
    mean, lo_t, hi_t = t_interval(repeat_agreements, confidence)

    return {
        "value_type": value_type,
        "n_traces": len(human),
        "n_repeats": len(repeats),
        "repeats": per_repeat,
        "pooled": pooled,
        "agreement_mean": mean,
        "agreement_ci_t": (lo_t, hi_t),
        "self_consistency": self_consistency(repeats),
    }
