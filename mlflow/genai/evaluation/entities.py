"""Entities for evaluation."""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from mlflow.entities.assessment import Expectation, Feedback
from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
from mlflow.entities.dataset_record_source import DatasetRecordSource
from mlflow.entities.trace import Trace
from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation.constant import (
    PREDICT_ERROR_COUNT_METRIC,
    InputDatasetColumn,
    ResultDataFrameColumn,
)
from mlflow.genai.evaluation.context import get_context
from mlflow.genai.evaluation.quality_criteria import QualityCriteriaRule
from mlflow.genai.evaluation.utils import is_none_or_nan
from mlflow.genai.utils.trace_utils import extract_inputs_from_trace, extract_outputs_from_trace


def _assertion_outcome(
    value: Any,
    error_msg: str | None,
    rationale: str | None,
    pass_if: Callable[[Any], bool] | None,
) -> tuple[bool, str | None]:
    """Decide whether one scorer value passes, plus a failure detail."""
    if error_msg is not None:
        return False, error_msg
    if pass_if is not None:
        try:
            return bool(pass_if(value)), rationale or f"value={value!r}"
        except Exception as e:
            return False, f"pass_if raised {type(e).__name__}: {e}"
    # CategoricalRating is a StrEnum, so yes/no ratings arrive as strings. Only an
    # explicit yes/no is a recognized rating; any other string (e.g. "pass") falls
    # through to the pass_if hint below.
    if isinstance(value, str) and (rating := value.strip().lower()) in ("yes", "no"):
        return rating == "yes", rationale or f"value={value!r}"
    # pd.api.types.is_bool also covers NumPy bool_ from the dataframe.
    if pd.api.types.is_bool(value):
        return bool(value), rationale or f"value={value!r}"
    hint = (
        f"returned {value!r}; assertions need a yes/no rating or a bool. "
        f"Declare pass_if=... on the scorer to define what counts as passing."
    )
    # Always append the hint; a rationale augments it rather than replacing it.
    return False, f"{rationale}; {hint}" if rationale else hint


@dataclass
class _FeedbackOutcome:
    value: Any
    error_message: str | None
    rationale: str | None
    scorer_name: str


def _checked_feedback_outcomes(
    assessments: Any, scorer_names_by_assessment_id: dict[str, str]
) -> dict[str, list[_FeedbackOutcome]]:
    """Group the given feedback logged on a trace by name.

    Keeps every same-name feedback, unlike the single ``<name>/value`` cell in ``result_df``.
    """
    outcomes: dict[str, list[_FeedbackOutcome]] = {}
    if not isinstance(assessments, list):
        return outcomes
    for a in assessments:
        # Skip feedback that was overridden, matching Trace.search_assessments().
        if a.get("valid") is False:
            continue
        scorer_name = scorer_names_by_assessment_id.get(a.get("assessment_id"))
        if scorer_name is None:
            continue
        if feedback := a.get("feedback"):
            error = feedback.get("error") or {}
            outcomes.setdefault(a["assessment_name"], []).append(
                _FeedbackOutcome(
                    value=feedback.get("value"),
                    # The message is optional and empty for exceptions such as TimeoutError(), so
                    # fall back to the code to keep the error distinct from an unscored row.
                    error_message=error.get("error_message") or error.get("error_code"),
                    rationale=a.get("rationale"),
                    scorer_name=scorer_name,
                )
            )
    return outcomes


@dataclass
class ScorerStat:
    """Statistics for a single scorer's invocations during evaluation.

    Tracks total invocations and counts an invocation as failed when any returned
    feedback contains an error.
    """

    failure_count: int = 0
    total_count: int = 0

    def record_invocation(self, *, failed: bool) -> None:
        """Record a scorer invocation."""
        self.total_count += 1
        if failed:
            self.failure_count += 1

    def merge(self, other: "ScorerStat") -> None:
        """Merge stats from another ScorerStat."""
        self.failure_count += other.failure_count
        self.total_count += other.total_count

    @property
    def has_failures(self) -> bool:
        """Check if this scorer had any failures."""
        return self.failure_count > 0


@dataclass
class EvalItem:
    """Represents a row in the evaluation dataset."""

    """Unique identifier for the eval item."""
    request_id: str

    """Raw input to the model/application when `evaluate` is called."""
    inputs: dict[str, Any]

    """Raw output from the model/application."""
    outputs: Any

    """Expectations from the eval item."""
    expectations: dict[str, Any]

    """Tags from the eval item."""
    tags: dict[str, str] | None = None

    """Trace of the model invocation."""
    trace: Trace | None = None

    """Error message if the model invocation fails."""
    error_message: str | None = None

    """Source information for the eval item (e.g., from which trace it was created)."""
    source: DatasetRecordSource | None = None

    """Whether ``predict_fn`` raised for this item. Scorers are skipped for such items."""
    predict_failed: bool = False

    """Whether scores computed for this item could not be logged to its trace."""
    assessment_logging_failed: bool = False

    @classmethod
    def from_trace(cls, trace: Trace) -> "EvalItem":
        """
        Create an EvalItem from a Trace.

        Args:
            trace: The trace to create an EvalItem from.

        Returns:
            An EvalItem with the trace set, request_id from the trace, and the inputs and outputs
            of the trace's root span, as ``mlflow.genai.evaluate`` takes them from a trace.
            Unlike ``mlflow.genai.evaluate``, it does not take expectations from the trace.
        """
        return cls(
            request_id=trace.info.trace_id,
            inputs=extract_inputs_from_trace(trace),
            outputs=extract_outputs_from_trace(trace),
            expectations=None,
            trace=trace,
        )

    @classmethod
    def from_dataset_row(cls, row: dict[str, Any]) -> "EvalItem":
        """
        Create an EvalItem from a row of input Pandas Dataframe row.
        """
        if (inputs := row.get(InputDatasetColumn.INPUTS)) is not None:
            inputs = cls._parse_inputs(inputs)

        # Extract outputs column from the dataset. Pandas stores missing outputs as NaN.
        outputs = row.get(InputDatasetColumn.OUTPUTS)
        if is_none_or_nan(outputs):
            outputs = None

        # Extract trace column from the dataset.
        trace = row.get(InputDatasetColumn.TRACE)
        if is_none_or_nan(trace):
            trace = None
        else:
            trace = trace if isinstance(trace, Trace) else Trace.from_json(trace)

        # Extract expectations column from the dataset.
        expectations = row.get(InputDatasetColumn.EXPECTATIONS, {})
        if is_none_or_nan(expectations):
            expectations = {}

        # Extract tags column from the dataset.
        tags = row.get(InputDatasetColumn.TAGS, {})

        # Extract source column from the dataset.
        source = row.get(InputDatasetColumn.SOURCE)
        if is_none_or_nan(source):
            source = None

        # Get the request ID from the row, or generate a new unique ID if not present.
        request_id = row.get(InputDatasetColumn.REQUEST_ID)
        if is_none_or_nan(request_id):
            hashable_strings = [
                str(x) for x in [inputs, outputs, trace, expectations] if x is not None
            ]
            # this should not happen, but added a check in case
            if not hashable_strings:
                raise MlflowException.invalid_parameter_value(
                    "Dataset row must contain at least one non-None value"
                )
            request_id = hashlib.sha256(str(hashable_strings[0]).encode()).hexdigest()

        return cls(
            request_id=request_id,
            inputs=inputs,
            outputs=outputs,
            expectations=expectations,
            tags=tags,
            trace=trace,
            source=source,
        )

    @classmethod
    def _parse_inputs(cls, data: str | dict[str, Any]) -> Any:
        # The inputs can be either a dictionary or JSON-serialized version of it.
        if isinstance(data, dict):
            return data
        elif isinstance(data, str):  # JSON-serialized string
            try:
                return json.loads(data)
            except Exception:
                pass
        return data

    def get_expectation_assessments(self) -> list[Expectation]:
        """Get the expectations as a list of Expectation objects."""
        expectations = []
        for name, value in self.expectations.items():
            source_id = get_context().get_user_name()
            expectations.append(
                Expectation(
                    trace_id=self.trace.info.trace_id if self.trace else None,
                    name=name,
                    source=AssessmentSource(
                        source_type=AssessmentSourceType.HUMAN,
                        source_id=source_id or "unknown",
                    ),
                    value=value,
                )
            )
        return expectations

    def to_dict(self) -> dict[str, Any]:
        inputs = {
            ResultDataFrameColumn.REQUEST_ID: self.request_id,
            ResultDataFrameColumn.INPUTS: self.inputs,
            ResultDataFrameColumn.OUTPUTS: self.outputs,
            ResultDataFrameColumn.TRACE: self.trace.to_json() if self.trace else None,
            ResultDataFrameColumn.EXPECTATIONS: self.expectations,
            ResultDataFrameColumn.TAGS: self.tags,
            ResultDataFrameColumn.ERROR_MESSAGE: self.error_message,
        }
        return {k: v for k, v in inputs.items() if v is not None}


@dataclass
class EvalResult:
    """Holds the result of the evaluation for an eval item."""

    eval_item: EvalItem
    """A collection of assessments from scorers."""
    assessments: list[Feedback] = field(default_factory=list)
    """Error message encountered in processing the eval item."""
    eval_error: str | None = None
    """Statistics for each scorer that ran on this eval item."""
    scorer_stats: dict[str, ScorerStat] = field(default_factory=dict)
    """Name of the scorer that produced each feedback, keyed by feedback name. A scorer can name
    its feedback differently from itself, so this links a feedback back to its scorer."""
    scorer_names_by_feedback: dict[str, str] = field(default_factory=dict)
    """Each feedback in ``assessments`` paired with the name of the scorer that produced it.
    Unlike ``scorer_names_by_feedback``, this tells apart scorers that emit the same name."""
    feedback_scorer_names: list[tuple[Feedback, str]] = field(default_factory=list)

    def to_pd_series(self) -> pd.Series:
        """Converts the EvalResult to a flattened pd.Series."""
        inputs = self.eval_item.to_dict()
        assessments = self.get_assessments_dict()

        # Merge dictionaries and convert to pd.Series
        return pd.Series(inputs | assessments)

    def get_assessments_dict(self) -> dict[str, Any]:
        result = {}
        for assessment in self.assessments:
            if not isinstance(assessment, Feedback):
                continue

            result |= {
                f"{assessment.name}/value": assessment.value,
                f"{assessment.name}/rationale": assessment.rationale,
                f"{assessment.name}/error_message": assessment.error_message,
                f"{assessment.name}/error_code": assessment.error_code,
            }

        return result


@dataclass
class EvaluationResult:
    run_id: str
    metrics: dict[str, float]
    result_df: pd.DataFrame | None
    # Per-scorer ``pass_if`` predicates, keyed by scorer name. Populated by the
    # evaluation harness from the scorers that declare one. In-process only.
    pass_criteria: dict[str, Callable[[Any], bool]] = field(default_factory=dict)
    # Run-level conditions parsed from ``evaluate(quality_criteria=...)``. In-process only.
    quality_criteria: list[QualityCriteriaRule] = field(default_factory=list)
    # Names of the feedback this run's scorers produced, keyed by trace ID. Populated by the
    # evaluation harness so ``passed`` checks only those ``/value`` columns of each row, skipping
    # dataset expectations and feedback logged on the traces outside this run. ``None`` checks
    # every ``/value`` column. In-process only.
    scorer_feedback_names_by_trace: dict[str, set[str]] | None = None
    # Name of the scorer that produced each feedback, keyed by trace ID and then feedback name.
    # A scorer can name its feedback differently from itself, so ``passed`` uses this to look up
    # the ``pass_criteria`` of the scorer that produced each row's feedback. Feedback without an
    # entry uses its own name as the scorer name. In-process only.
    scorer_names_by_feedback_by_trace: dict[str, dict[str, str]] = field(default_factory=dict)
    # Feedback that is reported only as a metric and not checked by ``passed``, such as the
    # per-span ``<name>/precision`` that ``RetrievalRelevance`` adds next to its per-document
    # verdicts, mapped to the name of the scorer that reports it. Same-name feedback from another
    # scorer is still checked. In-process only.
    metric_only_feedback_names: dict[str, str] = field(default_factory=dict)
    # The assessments this ``evaluate()`` call logged and ``passed`` checks, keyed by trace ID and
    # then assessment ID, mapped to the name of the scorer that produced each. Excludes
    # metric-only feedback. Lets ``passed`` check every same-name feedback while skipping
    # feedback from earlier calls, other scorers' metric-only feedback, and overridden feedback.
    # A ``/value`` column with no matching assessment falls back to its cell. In-process only.
    checked_feedback_by_trace: dict[str, dict[str, str]] = field(default_factory=dict)

    def __repr__(self) -> str:
        metrics_str = "\n    ".join([f"{k}: {v}" for k, v in self.metrics.items()])
        result_df_str = (
            f"{len(self.result_df)} rows x {len(self.result_df.columns)} cols"
            if self.result_df is not None
            else "None"
        )
        return (
            "EvaluationResult(\n"
            f"  run_id: {self.run_id}\n"
            "  metrics:\n"
            f"    {metrics_str}\n"
            f"  result_df: {result_df_str}\n"
            ")"
        )

    @property
    def passed(self) -> bool:
        """``True`` when ``predict_fn`` succeeded for every row, every scorer passed for
        every row, and every condition in ``quality_criteria`` holds.

        A value passes when it is a ``yes`` rating (or ``"yes"``) or ``True``.
        Declare ``@scorer(pass_if=...)`` to define passing for other values.
        When a scorer returns several feedbacks with the same name for a row (for example
        ``RetrievalGroundedness``, one per retriever span), each of them must pass.
        ``RetrievalRelevance`` passes on its per-document verdicts; its ``/precision`` value
        is reported as a metric only.
        Only the feedback this ``evaluate()`` call's scorers produced is checked. Dataset
        expectations and feedback logged on the traces outside this call stay in
        ``result_df`` but don't affect ``passed``. A run does not pass when ``predict_fn``
        raised for any row (counted in the ``predict_error_count`` metric), when its per-row
        results are unavailable, or when no scorer produced a value for any row. Scores are
        read from the rows' traces, so scores that could not be logged to a trace (counted in
        the ``assessment_logging_error_count`` metric) are not checked.

        Usage::

            result = mlflow.genai.evaluate(...)
            assert result.passed, result.reason
        """
        return not self._failures()

    @property
    def reason(self) -> str:
        """Human-readable explanation of which scorers failed and why, including how many
        rows were not scored because ``predict_fn`` raised.

        Empty string when the run passed.
        """
        failures = self._failures()
        if not failures:
            return ""
        if len(failures) == 1:
            return failures[0]
        return f"{len(failures)} assertions failed:\n" + "\n".join(f"  - {f}" for f in failures)

    def _failures(self) -> list[str]:
        failures = self._row_failures()
        if predict_error_count := self.metrics.get(PREDICT_ERROR_COUNT_METRIC):
            failures.append(
                f"predict_fn raised for {int(predict_error_count)} row(s), which were not scored"
            )
        for rule in self.quality_criteria:
            if failure := rule.check(self.metrics):
                failures.append(failure)
        return failures

    def _row_failures(self) -> list[str]:
        if self.result_df is None:
            return [
                "per-row results are unavailable (the result table could not be built), "
                "so the run cannot be checked"
            ]

        value_cols = [c for c in self.result_df.columns if c.endswith("/value")]

        failures: list[str] = []
        num_scored = 0
        for _, row in self.result_df.iterrows():
            scorer_names_by_feedback = self.scorer_names_by_feedback_by_trace.get(
                row.get("trace_id"), {}
            )
            row_value_cols = value_cols
            if self.scorer_feedback_names_by_trace is not None:
                # Filter per row: a trace the scorers skipped can still carry feedback with the
                # same name that was logged outside this run.
                names = self.scorer_feedback_names_by_trace.get(row.get("trace_id"), set())
                row_value_cols = [c for c in value_cols if c.removesuffix("/value") in names]
            checked_outcomes = _checked_feedback_outcomes(
                row.get("assessments"),
                self.checked_feedback_by_trace.get(row.get("trace_id"), {}),
            )
            for col in row_value_cols:
                feedback_name = col.removesuffix("/value")
                # The cell holds only the last same-name feedback, so check every feedback this
                # evaluation logged on the trace. Fall back to the cell when the row has none.
                outcomes = checked_outcomes.get(feedback_name)
                if not outcomes:
                    cell_scorer_name = scorer_names_by_feedback.get(feedback_name, feedback_name)
                    if self.metric_only_feedback_names.get(feedback_name) == cell_scorer_name:
                        continue
                    outcomes = [
                        _FeedbackOutcome(
                            value=row.get(col),
                            error_message=row.get(f"{feedback_name}/error_message"),
                            rationale=row.get(f"{feedback_name}/rationale"),
                            scorer_name=cell_scorer_name,
                        )
                    ]
                for outcome in outcomes:
                    value = outcome.value
                    error_msg = outcome.error_message
                    error_msg = None if is_none_or_nan(error_msg) else error_msg
                    # Skip cells a scorer did not produce for this row.
                    if error_msg is None and is_none_or_nan(value):
                        continue
                    num_scored += 1
                    rationale = None if is_none_or_nan(outcome.rationale) else outcome.rationale
                    pass_if = self.pass_criteria.get(outcome.scorer_name)
                    passed, detail = _assertion_outcome(value, error_msg, rationale, pass_if)
                    if not passed:
                        failures.append(f"{feedback_name}: {detail}" if detail else feedback_name)
        # Skipping a single missing cell is fine, but a run where no scorer produced a
        # value for any row has no evidence to pass on.
        if num_scored == 0:
            failures.append(
                "no scorer produced a value for any row; check that the scorers return a "
                "value and receive the inputs they need"
            )
        return failures

    # For backwards compatibility
    @property
    def tables(self) -> dict[str, pd.DataFrame]:
        return {"eval_results": self.result_df} if self.result_df is not None else {}
