"""Loading, pairing and logging of the rows of two evaluation runs."""

import collections
import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Literal

import mlflow
from mlflow.entities.assessment import Assessment, Feedback
from mlflow.entities.metric import Metric
from mlflow.entities.trace import Trace
from mlflow.entities.trace_state import TraceState
from mlflow.genai.evaluation.comparison.entities import ComparisonResult, ScorerComparison
from mlflow.genai.evaluation.constant import PREDICT_ERROR_COUNT_METRIC
from mlflow.genai.utils.trace_utils import MINIMAL_TRACE_ROOT_SPAN_NAME
from mlflow.tracing.constant import AssessmentMetadataKey, TraceMetadataKey, TraceTagKey
from mlflow.tracking.client import MlflowClient
from mlflow.utils.time import get_current_time_millis

_logger = logging.getLogger(__name__)

_BASELINE_SHORT_ID_LENGTH = 8
_LOGGED_STATS = ("diff", "ci_low", "ci_high", "p_value", "effect_size", "n_paired")
# Only logged for scorers with errors, so the metrics of a ``"scorer_errors"`` comparison are
# not read as a clean result.
_LOGGED_ERROR_COUNTS = ("n_baseline_errors", "n_candidate_errors")

# Error code of the feedback logged by `mlflow.genai.evaluate` when a scorer raises.
_SCORER_INVOCATION_ERROR_CODE = "SCORER_ERROR"

_PairedOn = Literal["eval_request_id", "inputs_hash"]
# ``str()`` of an object without a JSON form, e.g. ``<Query object at 0x10f3b2d40>``.
_MEMORY_ADDRESS_PATTERN = re.compile(r" at 0x[0-9a-fA-F]+")


def _comparison_key(baseline_run_id: str, *parts: str) -> str:
    """
    Build the ``compare/<baseline_short_id>[/<part>...]`` key under which a comparison against
    ``baseline_run_id`` is logged. Metric keys and the artifact path are both derived from it,
    so comparisons of one candidate against several baselines do not overwrite each other.
    """
    return "/".join(["compare", baseline_run_id[:_BASELINE_SHORT_ID_LENGTH], *parts])


@dataclass
class _EvalRow:
    trace_id: str
    eval_request_id: str | None
    inputs_hash: str | None
    # Whether ``inputs_hash`` differs between runs because an input was serialized by its
    # memory address, see ``_hash_inputs``.
    inputs_hash_unstable: bool
    # A trace can hold several feedbacks of one name, e.g. when a scorer returns a list of
    # feedbacks. They are averaged per trace before pairing, see ``_mean_feedback_value``.
    feedbacks: dict[str, list[Feedback]]
    # Names of the feedback that errored on the trace. Errored feedback has no value, so it is
    # kept out of ``feedbacks``.
    errored_scorers: set[str]
    # Scorers that raised on the trace, by scorer name, with their identities from
    # ``_scorer_identities``. They are moved into ``errored_scorers`` by
    # ``_attribute_scorer_failures``.
    scorer_failures: dict[str, list[tuple[str, str]]]
    timestamp_ms: int
    state: TraceState
    # Whether the run being compared logged feedback, valid or errored, on the trace, including
    # feedback that a reviewer has since overridden.
    scored: bool
    # Whether ``predict_fn`` generated the trace in the run being compared, see
    # ``_is_predict_attempt``.
    is_predict_attempt: bool
    # Whether the trace shows that ``predict_fn`` raised for the row, so that no scorer ran on it,
    # see ``_mark_predict_failures``.
    predict_failed: bool = False


@dataclass
class _RowPair:
    baseline: _EvalRow
    candidate: _EvalRow
    paired_on: _PairedOn


@dataclass
class _Pairing:
    pairs: list[_RowPair]
    unpaired_baseline: list[_EvalRow]
    unpaired_candidate: list[_EvalRow]
    # Trace IDs of the unpaired rows that were left unpaired because their key is shared by
    # another row of the same run. The other unpaired rows have no match in the other run.
    duplicate_key_trace_ids: set[str]


def _hash_inputs(trace: Trace) -> tuple[str | None, bool]:
    """
    Hash of the root span inputs, and whether it is unstable across runs because an input
    without a JSON form was serialized by its memory address (``<Foo object at 0x...>``).
    """
    root_span = trace.data._get_root_span()
    if root_span is None or root_span.inputs is None:
        return None, False
    serialized = json.dumps(root_span.inputs, sort_keys=True, default=str)
    unstable = _MEMORY_ADDRESS_PATTERN.search(serialized) is not None
    return hashlib.sha256(serialized.encode()).hexdigest(), unstable


def _load_eval_rows(run_id: str) -> tuple[list[_EvalRow], int]:
    """
    Load the rows of a run from its traces, and the number of its predictions that failed. That
    number can exceed the rows marked as failed, because a ``predict_fn`` that does its own
    tracing leaves no trace when it raises before starting one, and a trace in the ``OK`` state
    when it raises after the trace ended.
    """
    run = MlflowClient().get_run(run_id)
    traces = mlflow.search_traces(
        locations=[run.info.experiment_id], run_id=run_id, return_type="list"
    )
    rows = []
    for trace in traces:
        feedbacks = collections.defaultdict(list)
        errored_scorers = set()
        scorer_failures = {}
        # Feedback that a reviewer overrode is invalid, but still shows that the run scored the row.
        scored = any(
            isinstance(assessment, Feedback) and _feedback_run_id(assessment) == run_id
            for assessment in trace.info.assessments
        )
        assessments_by_id = {a.assessment_id: a for a in trace.info.assessments}
        for assessment in trace.info.assessments:
            if (
                isinstance(assessment, Feedback)
                and assessment.valid is not False
                and assessment.name != "mlflow.trace_analysis"
                # A trace can be evaluated by several runs. Exclude feedback from other runs.
                and _feedback_run_id(assessment) in (None, run_id)
                and not _is_excluded_from_metrics(assessment, assessments_by_id)
            ):
                if assessment.error is None:
                    feedbacks[assessment.name].append(assessment)
                elif assessment.error.error_code == _SCORER_INVOCATION_ERROR_CODE and (
                    identities := _scorer_identities(assessment)
                ):
                    scorer_failures[assessment.name] = identities
                else:
                    errored_scorers.add(assessment.name)
        inputs_hash, inputs_hash_unstable = _hash_inputs(trace)
        rows.append(
            _EvalRow(
                trace_id=trace.info.trace_id,
                eval_request_id=trace.info.tags.get(TraceTagKey.EVAL_REQUEST_ID),
                inputs_hash=inputs_hash,
                inputs_hash_unstable=inputs_hash_unstable,
                feedbacks=dict(feedbacks),
                errored_scorers=errored_scorers,
                scorer_failures=scorer_failures,
                timestamp_ms=trace.info.timestamp_ms,
                state=trace.info.state,
                scored=scored,
                is_predict_attempt=_is_predict_attempt(trace, run_id),
            )
        )
    rows = _drop_superseded_attempts(rows)
    n_predict_errors = int(run.data.metrics.get(PREDICT_ERROR_COUNT_METRIC, 0))
    _mark_predict_failures(rows, n_predict_errors)
    return rows, n_predict_errors


def _mark_predict_failures(rows: list[_EvalRow], n_predict_errors: int) -> None:
    """
    Set ``predict_failed`` on the rows whose trace is in the ``ERROR`` state, unless the run
    scored a trace with the same eval request ID.

    A row without feedback from the run is not enough to tell that ``predict_fn`` raised for it:
    every scorer can return ``None`` on a row, and a run without scorers can be scored by people.
    Marking such rows would drop their feedback. The failures that no marked row shows, e.g.
    because ``predict_fn`` raised before its trace started or after it ended, are counted by
    ``_count_unpaired_predict_errors`` instead.
    """
    if not n_predict_errors:
        return
    # `mlflow.genai.evaluate` only scores a row whose `predict_fn` call succeeded, so a failed
    # trace of a scored row is an error that `predict_fn` caught.
    scored_request_ids = {row.eval_request_id for row in rows if row.scored}
    for row in rows:
        if (
            row.eval_request_id is not None
            and row.eval_request_id not in scored_request_ids
            and row.state == TraceState.ERROR
        ):
            row.predict_failed = True
            # Feedback logged outside the run, e.g. by a reviewer, must not hide the error.
            row.feedbacks.clear()


def _is_predict_attempt(trace: Trace, run_id: str) -> bool:
    """
    Whether ``trace`` was generated by calling ``predict_fn`` in the run ``run_id``.

    The traces that ``mlflow.genai.evaluate`` creates for the rows of a static dataset also have
    an eval request ID and this source run, but a fixed root span. The ID does not tell them
    apart, since a dataset can provide its own. A static dataset can also consist of the traces
    of an earlier ``predict_fn`` run, which keep the source run of that run.
    """
    if (
        TraceTagKey.EVAL_REQUEST_ID not in trace.info.tags
        or trace.info.trace_metadata.get(TraceMetadataKey.SOURCE_RUN) != run_id
    ):
        return False
    root_span = trace.data._get_root_span()
    return root_span is not None and root_span.name != MINIMAL_TRACE_ROOT_SPAN_NAME


def _drop_superseded_attempts(rows: list[_EvalRow]) -> list[_EvalRow]:
    """
    Drop the traces of the ``predict_fn`` attempts that were retried after a rate limit error.

    All traces that ``predict_fn`` generated for a row share its eval request ID: those of every
    attempt, and several per attempt when ``predict_fn`` starts more than one trace. The run scores
    only the last trace, but people can score the others, so a trace is kept if it was scored or
    has other feedback, unless it is a failed attempt: a trace in the ``ERROR`` state whose inputs
    another trace of the row repeats, as a retry does. If none is kept, because no attempt
    succeeded or every scorer returned ``None``, the latest trace is kept. Duplicate rows of a
    static dataset also share an eval request ID, but they are not attempts, so they are all kept.
    """
    rows_by_request_id = collections.defaultdict(list)
    for row in rows:
        if row.is_predict_attempt:
            rows_by_request_id[row.eval_request_id].append(row)
    superseded_trace_ids = set()
    for attempts in rows_by_request_id.values():
        counts = collections.Counter(row.inputs_hash for row in attempts)
        kept = [
            row
            for row in attempts
            if row.scored
            # A retry repeats the inputs. A failed trace with unique inputs is an error that
            # `predict_fn` caught, and people can score it too.
            or (row.feedbacks and (row.state != TraceState.ERROR or counts[row.inputs_hash] == 1))
        ] or [max(attempts, key=lambda r: r.timestamp_ms)]
        superseded_trace_ids.update(
            {row.trace_id for row in attempts} - {row.trace_id for row in kept}
        )
    return [row for row in rows if row.trace_id not in superseded_trace_ids]


def _feedback_run_id(feedback: Feedback) -> str | None:
    """
    ID of the run that logged ``feedback``. ``mlflow.genai.evaluate`` records the run only in
    the ``SOURCE_RUN_ID`` metadata of feedback it logs to existing traces, so the ``run_id`` of
    that feedback is ``None`` when read back from a SQL store.
    """
    return feedback.run_id or (feedback.metadata or {}).get(AssessmentMetadataKey.SOURCE_RUN_ID)


def _is_excluded_from_metrics(
    feedback: Feedback, assessments_by_id: dict[str | None, Assessment]
) -> bool:
    """
    Whether ``mlflow.genai.evaluate`` left ``feedback``, or the feedback it overrides, out of the
    run's metrics. ``mlflow.override_feedback`` does not copy the metadata that marks it.
    """
    assessment = feedback
    while assessment is not None:
        if AssessmentMetadataKey.EXCLUDED_FROM_METRICS in (assessment.metadata or {}):
            return True
        assessment = assessments_by_id.get(assessment.overrides) if assessment.overrides else None
    return False


def _scorer_identities(feedback: Feedback) -> list[tuple[str, str]]:
    """
    Keys identifying the scorer that logged ``feedback``, most specific first: its definition
    digest, then the name of a registered scorer, which stays the same across its versions.
    """
    metadata = feedback.metadata or {}
    return [
        (key, value)
        for key in (AssessmentMetadataKey.SCORER_DIGEST, AssessmentMetadataKey.SCORER_NAME)
        if (value := metadata.get(key))
    ]


def _attribute_scorer_failures(rows: list[_EvalRow]) -> None:
    """
    Count each scorer failure in ``rows`` as an error of the feedback names the scorer returns.

    A scorer that raises is logged as one errored feedback named after the scorer, but a scorer
    returning feedback of other names (e.g. ``clarity`` and ``safety``) is compared under those
    names. The names are those of the valid feedback of the same scorer on any of ``rows``,
    matched on its definition digest, or on its name for a registered scorer whose definition
    changed between the runs. ``rows`` should therefore hold the rows of both runs, for a scorer
    that failed on every row of one run. A failure of a scorer without matching valid feedback
    is counted under the scorer name.
    """
    names_by_identity = collections.defaultdict(set)
    for row in rows:
        for name, feedbacks in row.feedbacks.items():
            for feedback in feedbacks:
                for identity in _scorer_identities(feedback):
                    names_by_identity[identity].add(name)
    for row in rows:
        for name, identities in row.scorer_failures.items():
            names = next(
                (names_by_identity[i] for i in identities if i in names_by_identity), {name}
            )
            row.errored_scorers.update(names)


def _attribute_predict_errors(
    baseline_rows: list[_EvalRow], candidate_rows: list[_EvalRow]
) -> None:
    """
    Count each row whose ``predict_fn`` raised as an error of every scorer of its run.

    The scorers of a run are those with feedback on its other rows. A run whose predictions all
    failed has none, so its rows count as errors of the scorers of the other run.
    """
    baseline_scorers = _scorer_names(baseline_rows)
    candidate_scorers = _scorer_names(candidate_rows)
    for rows, names in (
        (baseline_rows, baseline_scorers or candidate_scorers),
        (candidate_rows, candidate_scorers or baseline_scorers),
    ):
        for row in rows:
            if row.predict_failed:
                row.errored_scorers.update(names)


def _scorer_names(rows: list[_EvalRow]) -> set[str]:
    return {name for row in rows for name in (*row.feedbacks, *row.errored_scorers)}


def _mean_feedback_value(feedbacks: list[Feedback]) -> float | None:
    """
    Average the values of the same-name feedbacks of one trace into the row's value for the
    scorer. :py:func:`mlflow.genai.evaluate` pools the same values into its ``<scorer>/mean``
    metric, so the per-trace mean is the value that metric is made of. ``_load_eval_rows`` has
    already dropped the feedback that the metric excludes because another scorer produced it.
    Returns ``None`` when no feedback has a value that can be cast to a float.
    """
    # `mlflow.genai.scorers.aggregation` imports numpy at module level, which `mlflow-skinny`
    # does not have.
    from mlflow.genai.scorers.aggregation import _cast_assessment_value_to_float

    values = [
        value
        for feedback in feedbacks
        if (value := _cast_assessment_value_to_float(feedback)) is not None
    ]
    return sum(values) / len(values) if values else None


def _is_pass_fail(feedback: Feedback) -> bool:
    # Strings reach the comparison only as yes/no ratings, which are pass/fail like booleans.
    return isinstance(feedback.value, (bool, str))


def _pair_rows(baseline_rows: list[_EvalRow], candidate_rows: list[_EvalRow]) -> _Pairing:
    """
    Pair rows on the eval request ID, then pair the remaining rows on the hash of their inputs.

    A key shared by several rows of the same run is ambiguous, so those rows are left unpaired.
    """
    pairs = []
    duplicate_key_trace_ids = set()
    key_names: tuple[_PairedOn, ...] = ("eval_request_id", "inputs_hash")
    for key_name in key_names:

        def unique_by_key(rows: list[_EvalRow]) -> dict[str, _EvalRow]:
            counts = collections.Counter(getattr(row, key_name) for row in rows)
            unique = {}
            for row in rows:
                if (key := getattr(row, key_name)) is None:
                    continue
                if counts[key] == 1:
                    unique[key] = row
                else:
                    duplicate_key_trace_ids.add(row.trace_id)
            return unique

        baseline_by_key = unique_by_key(baseline_rows)
        matched_trace_ids = set()
        for key, candidate in unique_by_key(candidate_rows).items():
            if baseline := baseline_by_key.get(key):
                pairs.append(_RowPair(baseline=baseline, candidate=candidate, paired_on=key_name))
                matched_trace_ids.update((id(baseline), id(candidate)))
        baseline_rows = [row for row in baseline_rows if id(row) not in matched_trace_ids]
        candidate_rows = [row for row in candidate_rows if id(row) not in matched_trace_ids]

    unpaired_trace_ids = {row.trace_id for row in (*baseline_rows, *candidate_rows)}
    return _Pairing(
        pairs=pairs,
        unpaired_baseline=baseline_rows,
        unpaired_candidate=candidate_rows,
        # A row with a duplicate eval request ID can still have been paired on its inputs.
        duplicate_key_trace_ids=duplicate_key_trace_ids & unpaired_trace_ids,
    )


def _count_unpaired_predict_errors(
    pairing: _Pairing, n_baseline_predict_errors: int, n_candidate_predict_errors: int
) -> tuple[int, int]:
    """
    Number of failed predictions of each run that no paired row marked as failed accounts for.

    Such a prediction left no trace, left a trace in the ``OK`` state because ``predict_fn`` raised
    after the trace ended, or its row could not be paired, e.g. because ``predict_fn`` raised
    between two traces, so that the inputs of its trace differ from those of the trace that the
    other run scored.
    """
    n_paired_baseline = sum(pair.baseline.predict_failed for pair in pairing.pairs)
    n_paired_candidate = sum(pair.candidate.predict_failed for pair in pairing.pairs)
    return (
        max(0, n_baseline_predict_errors - n_paired_baseline),
        max(0, n_candidate_predict_errors - n_paired_candidate),
    )


def _warn_unpaired_rows(pairing: _Pairing) -> None:
    unpaired = [*pairing.unpaired_baseline, *pairing.unpaired_candidate]
    if not unpaired:
        return
    no_match = [row for row in unpaired if row.trace_id not in pairing.duplicate_key_trace_ids]
    n_duplicate = len(unpaired) - len(no_match)
    reasons = []
    if no_match:
        reasons.append(
            f"{len(no_match)} row(s) have no match in the other run; evaluate both runs on the "
            "same rows, or inspect `unpaired_baseline_trace_ids` and "
            "`unpaired_candidate_trace_ids` for the rows that differ."
        )
    if n_unstable := sum(row.inputs_hash_unstable for row in no_match):
        reasons.append(
            f"{n_unstable} of the unmatched row(s) have inputs that were serialized by their "
            "memory address (e.g. '<Query object at 0x...>'), which differs between runs, so "
            "they cannot be paired on their inputs; make the inputs JSON-serializable, or "
            "evaluate a static dataset so that rows pair on their eval request ID."
        )
    if n_duplicate:
        reasons.append(
            f"{n_duplicate} row(s) share their eval request ID or inputs with another row of "
            "the same run, which makes their pairing ambiguous; remove duplicate rows from the "
            "evaluation dataset."
        )
    _logger.warning(
        f"{len(pairing.unpaired_baseline)} baseline row(s) and "
        f"{len(pairing.unpaired_candidate)} candidate row(s) could not be paired and are "
        "excluded from the comparison. " + " ".join(reasons)
    )


def _warn_scorers_in_one_run(baseline_scorers: set[str], candidate_scorers: set[str]) -> None:
    baseline_only = sorted(baseline_scorers - candidate_scorers)
    candidate_only = sorted(candidate_scorers - baseline_scorers)
    if not baseline_only and not candidate_only:
        return
    _logger.warning(
        "Scorers with feedback in only one run are not compared. Baseline run only: "
        f"{baseline_only}. Candidate run only: {candidate_only}. This is expected for a scorer "
        "added or removed between the runs. Otherwise, check whether a scorer was renamed, or "
        "whether a scorer that returns feedback under other names failed on every row of one "
        "run after its definition changed; register the scorer so that its failures are "
        "matched across versions."
    )


def _warn_scorer_errors(comparisons: dict[str, ScorerComparison]) -> None:
    errored = [c for c in comparisons.values() if c.n_baseline_errors or c.n_candidate_errors]
    if not errored:
        return
    counts = ", ".join(
        f"{c.scorer!r} ({c.n_baseline_errors} baseline and {c.n_candidate_errors} candidate row(s))"
        for c in errored
    )
    _logger.warning(
        "Scorers have errors, because the scorer or `predict_fn` raised. The rows with errors "
        f"are excluded from the comparison: {counts}. Errors are often not random, e.g. "
        "judge timeouts on long inputs, so the remaining rows can be biased. These scorers are "
        "reported with status 'scorer_errors' and fail `assert_improved()`; inspect the errors of "
        "the feedback and of `predict_fn` on the traces of the runs, fix their cause and evaluate "
        "again. The counts include failed predictions that no trace shows, e.g. because "
        "`predict_fn` raised before starting a trace, after it ended or between two traces. Their "
        "errors may only be in the logs of `mlflow.genai.evaluate`."
    )


def _log_comparison(result: ComparisonResult) -> None:
    client = MlflowClient()
    timestamp = get_current_time_millis()
    metrics = []
    for name, comparison in result.scorers.items():
        stats = _LOGGED_STATS
        if comparison.status == "scorer_errors":
            stats += _LOGGED_ERROR_COUNTS
        for stat in stats:
            value = getattr(comparison, stat)
            if value is not None and math.isfinite(value):
                key = _comparison_key(result.baseline_run_id, name, stat)
                metrics.append(Metric(key=key, value=float(value), timestamp=timestamp, step=0))
    if metrics:
        client.log_batch(result.candidate_run_id, metrics=metrics)
    # The metric keys only carry the short baseline ID. The artifact maps it back to the run.
    client.log_dict(
        result.candidate_run_id,
        {"baseline_run_id": result.baseline_run_id},
        f"{_comparison_key(result.baseline_run_id)}.json",
    )
