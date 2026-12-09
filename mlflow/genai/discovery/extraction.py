from __future__ import annotations

import logging
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.entities.span import Span, SpanType
from mlflow.entities.span_status import SpanStatusCode
from mlflow.entities.trace import Trace
from mlflow.environment_variables import MLFLOW_GENAI_EVAL_MAX_WORKERS
from mlflow.gateway.constants import GatewayCaller
from mlflow.genai.discovery.constants import (
    FAILURE_LABEL_SYSTEM_PROMPT,
)
from mlflow.genai.discovery.entities import _ConversationAnalysis, _TriageResult
from mlflow.genai.judges.constants import _AFFIRMATIVE_VALUES, _NEGATIVE_VALUES
from mlflow.genai.utils.llm_utils import _call_llm, _TokenCounter
from mlflow.tracing.constant import AssessmentMetadataKey, TraceMetadataKey

_logger = logging.getLogger(__name__)

# Span types that represent generic LLM plumbing, not meaningful execution steps.
_GENERIC_SPAN_TYPES = {SpanType.LLM, SpanType.CHAT_MODEL, SpanType.EMBEDDING}

# Trailing whitespace is required so a symptom that legitimately starts with a hyphen
# (e.g. "-1 returned instead of an error") keeps it.
_BULLET_PREFIX = re.compile(r"^\s*[-*+]\s+")


def _has_error(span: Span) -> bool:
    return bool(span.status and span.status.status_code == SpanStatusCode.ERROR)


def extract_execution_path(trace: Trace) -> str:
    """
    Extract a compact execution path from a trace's span tree.

    Filters out generic LLM/embedding spans and returns the meaningful
    execution steps: sub-agents routed to, tools called, etc. Only
    depth-1 spans (direct children of root) and their children are
    included — the root span itself is always excluded.

    Args:
        trace: The trace to extract the execution path from.

    Returns:
        A string like ``"ask_sports_assistant > get_live_scores, web_search"``
        or ``"(no routing)"`` if only generic spans were found.
    """
    spans = trace.data.spans
    if not spans:
        return "(no spans)"

    # Build a map from parent span ID to child spans
    children_by_parent: dict[str | None, list[Span]] = defaultdict(list)
    for span in spans:
        children_by_parent[span.parent_id].append(span)

    # Find root spans (parent_id=None). If none found (malformed trace), use the first span.
    roots = children_by_parent.get(None)
    if not roots:
        _logger.debug("Trace has no root span (parent_id=None), falling back to first span")
        roots = spans[:1]

    # Build mapping from depth-1 spans to their non-generic children.
    # Depth-1 spans are the top-level orchestrator calls (sub-agents, tools).
    # Keyed by span_id (not name) to avoid collisions when duplicate names exist.
    top_level: list[tuple[str, str, bool]] = []  # (span_id, name, has_error)
    children_of: dict[str, list[str]] = defaultdict(list)

    for root in roots:
        for depth1_span in children_by_parent.get(root.span_id, []):
            if depth1_span.span_type in _GENERIC_SPAN_TYPES:
                continue
            top_level.append((depth1_span.span_id, depth1_span.name, _has_error(depth1_span)))

            # Collect non-generic descendants (depth 2+) iteratively
            stack = list(children_by_parent.get(depth1_span.span_id, []))
            while stack:
                child = stack.pop()
                if child.span_type not in _GENERIC_SPAN_TYPES:
                    suffix = " [ERROR]" if _has_error(child) else ""
                    children_of[depth1_span.span_id].append(f"{child.name}{suffix}")
                stack.extend(children_by_parent.get(child.span_id, []))

    if not top_level:
        return "(no routing)"

    # Format as "parent > child1, child2 | parent2 > child3"
    parts = []
    for span_id, name, has_error in top_level:
        display = f"{name} [ERROR]" if has_error else name
        if child_entries := children_of.get(span_id, []):
            unique_children = list(dict.fromkeys(child_entries))
            parts.append(f"{display} > {', '.join(unique_children)}")
        else:
            parts.append(display)

    return " | ".join(parts) if parts else "(no routing)"


def extract_execution_paths_for_session(traces: list[Trace]) -> str:
    """
    Extract combined execution paths across all traces in a session.

    Deduplicates paths and joins them, giving a compact summary of
    what the agent did across the entire conversation.
    """
    paths = list(dict.fromkeys(extract_execution_path(trace) for trace in traces))
    return "; ".join(paths) if paths else "(no routing)"


def extract_span_errors(trace: Trace, max_length: int = 500) -> str:
    """
    Collect deduplicated error messages from all spans in a trace.

    Checks both span status descriptions and exception events, deduplicates
    them, and returns a truncated semicolon-separated string.
    """
    spans = trace.data.spans
    if not spans:
        return ""

    # Use dict for ordered deduplication (preserves first-seen order)
    errors: dict[str, None] = {}

    for span in spans:
        if not _has_error(span):
            continue

        # Grab the span-level status description (e.g. "tool call failed")
        if span.status.description:
            errors.setdefault(f"{span.name}: {span.status.description}", None)

        # Also check exception events for detailed stack traces / error types
        for event in span.events or []:
            if event.name != "exception":
                continue
            attrs = event.attributes or {}
            exc_type = attrs.get("exception.type", "")
            exc_msg = attrs.get("exception.message", "")
            if msg := f"{exc_type}: {exc_msg}" if exc_type else exc_msg:
                errors.setdefault(msg, None)

    if not errors:
        return ""

    return "; ".join(errors)[:max_length]


def _is_session_scoped(assessment) -> bool:
    """Whether an assessment applies to the whole conversation rather than one turn."""
    metadata = getattr(assessment, "metadata", None) or {}
    return TraceMetadataKey.TRACE_SESSION in metadata


def extract_assessment_rationale(
    trace: Trace, scorer_name: str, *, session_scoped=None, run_id: str | None = None
) -> str:
    """
    The most recent usable rationale among a trace's assessments for one scorer.

    An assessment carrying an error is skipped: the scorer failed, so its rationale describes
    that failure rather than the trace. The rationale is what is read rather than the value,
    because a bare label such as ``"no"`` is ambiguous without the scorer's criterion.

    The newest is taken rather than the first found, because re-evaluating a session leaves
    several assessments from the same scorer on the same trace. Taking whichever came back
    first let a superseded verdict -- including a passing one from before the regression --
    describe the session that is being analyzed now.

    Args:
        trace: The trace to read.
        scorer_name: The scorer whose assessments to read.
        session_scoped: When True, return only conversation-scoped rationales; when False,
            only per-turn ones. ``None`` reads both.
        run_id: The evaluation run whose rationales to read, alongside human ones, as
            :func:`extract_failing_traces` reads verdicts. ``None`` reads every run's.
    """
    usable = [
        assessment
        for assessment in trace.search_assessments(scorer_name, type="feedback")
        if _counts_for_run(assessment, run_id)
        and getattr(assessment, "error", None) is None
        and assessment.rationale
        and (session_scoped is None or _is_session_scoped(assessment) == session_scoped)
    ]
    if not usable:
        return ""
    # An assessment with no recorded time sorts oldest: it cannot be shown to supersede one
    # that is timestamped, and preferring it would reintroduce the arbitrary pick.
    newest = max(usable, key=lambda assessment: getattr(assessment, "create_time_ms", None) or 0)
    return newest.rationale


def collect_session_rationales(
    traces: list[Trace],
    rationale_map: dict[str, str],
    scorer_name: str,
    session_traces: list[Trace] | None = None,
    run_id: str | None = None,
) -> str:
    """Combine triage rationales, feedback, and span errors for a session.

    Conversation-scoped feedback -- an assessment whose metadata carries
    ``mlflow.trace.session`` -- applies to the whole session, so it is collected once from
    the session's first trace and labelled as such, rather than being attributed to whichever
    turn happened to fail. Per-turn feedback stays attached to its own trace.

    Deduplicates identical text across traces and returns a semicolon-separated string.

    Args:
        traces: The failing traces whose per-turn signal is collected.
        rationale_map: Trace ID to triage rationale.
        scorer_name: The scorer whose feedback to read.
        session_traces: Every trace in the session, in order. Session-scoped feedback is read
            from its first trace, which may itself have passed triage. Defaults to ``traces``.
        run_id: The evaluation run whose feedback to read, alongside human feedback. ``None``
            reads every run's.
    """
    seen: set[str] = set()
    parts: list[str] = []

    # Session-level first: it frames the turns that follow, and reading it from the session's
    # own first trace means it is not missed when that turn passed triage.
    if ordered_session := (session_traces if session_traces is not None else traces):
        if session_feedback := extract_assessment_rationale(
            ordered_session[0], scorer_name, session_scoped=True, run_id=run_id
        ):
            seen.add(session_feedback)
            parts.append(f"[session feedback] {session_feedback}")

    for trace in traces:
        for text, prefix in [
            (rationale_map.get(trace.info.trace_id, ""), ""),
            (
                extract_assessment_rationale(
                    trace, scorer_name, session_scoped=False, run_id=run_id
                ),
                "[human feedback] ",
            ),
            (extract_span_errors(trace), "[span errors] "),
        ]:
            if text and text not in seen:
                seen.add(text)
                parts.append(f"{prefix}{text}" if prefix else text)
    return "; ".join(parts)


def extract_failure_labels(
    analyses: list[_ConversationAnalysis],
    model: str,
    token_counter: _TokenCounter | None = None,
) -> tuple[list[str], list[int]]:
    """
    Extract short failure labels that combine execution path with symptom.

    Each label has the format ``[execution_path] symptom description``.
    The execution path comes from the trace spans (which sub-agents/tools
    were called). The symptom is extracted by an LLM from the triage
    rationale. A single conversation may produce multiple labels if it
    exhibits multiple distinct failures.

    Args:
        analyses: Conversation analyses to generate labels for.
        model: Model URI for the label-generation LLM.
        token_counter: Optional token counter for tracking LLM usage.

    Returns:
        A tuple of (labels, label_to_analysis) where label_to_analysis[i]
        is the index into ``analyses`` that produced labels[i].
    """
    if not analyses:
        return [], []

    def _generate_labels(analysis: _ConversationAnalysis) -> list[str]:
        rationale = analysis.rationale_summary
        if analysis.categories:
            rationale += f"\nIdentified categories: {', '.join(analysis.categories)}"
        response = _call_llm(
            model,
            [
                {"role": "system", "content": FAILURE_LABEL_SYSTEM_PROMPT},
                {"role": "user", "content": rationale},
            ],
            token_counter=token_counter,
            gateway_caller=GatewayCaller.ISSUE_DETECTION,
        )
        content = response.choices[0].message.content.strip()
        symptoms = [
            _BULLET_PREFIX.sub("", line).strip() for line in content.splitlines() if line.strip()
        ]
        return [f"[{analysis.execution_path}] {symptom}" for symptom in (symptoms or [content])]

    # Generate labels in parallel — each analysis is an independent LLM call
    max_workers = min(MLFLOW_GENAI_EVAL_MAX_WORKERS.get(), len(analyses))
    raw_labels: list[list[str] | None] = [None] * len(analyses)
    with ThreadPoolExecutor(
        max_workers=max_workers, thread_name_prefix="MlflowIssueDiscoveryLabel"
    ) as executor:
        future_to_idx = {
            executor.submit(_generate_labels, analysis): i for i, analysis in enumerate(analyses)
        }
        for future in as_completed(future_to_idx):
            raw_labels[future_to_idx[future]] = future.result()

    # Flatten into (labels, label_to_analysis) preserving analysis order
    labels: list[str] = []
    label_to_analysis: list[int] = []
    for analysis_idx, analysis_labels in enumerate(raw_labels):
        for label in analysis_labels or []:
            labels.append(label)
            label_to_analysis.append(analysis_idx)

    return labels, label_to_analysis


def _read_passed(value) -> bool | None:
    """Read a pass/fail verdict, or ``None`` when the value doesn't say which.

    A string is read by its word through the judges' shared verdict vocabulary, so ``"no"``
    (a ``CategoricalRating``), a judge's ``"false"``, ``"fail"`` or ``"0"`` is a failure rather
    than a truthy non-empty string.
    """
    if isinstance(value, (bool, int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _AFFIRMATIVE_VALUES:
            return True
        if normalized in _NEGATIVE_VALUES:
            return False
    return None


def _parse_assessment_value(value) -> tuple[bool | None, list[str]]:
    """Parse a feedback value into (passed, categories).

    Handles bool, number, and verdict-word string values (yes/no, true/false, pass/fail, 1/0,
    ...), and dict[str, str] structured output with "passed" and "categories" keys. ``passed``
    is ``None`` when the value has no readable verdict, such as a dict without "passed" or an
    unknown word.
    """
    if isinstance(value, dict):
        passed = _read_passed(value.get("passed"))
        cats = [c.strip() for c in str(value.get("categories") or "").split(",") if c.strip()]
        return passed, cats
    return _read_passed(value), []


def _counts_for_run(assessment, run_id: str | None) -> bool:
    """
    Whether a verdict counts for triage scoped to ``run_id``: from that run, or from a human.

    The run is read from the assessment's metadata, where evaluation records it, rather than
    ``Assessment.run_id``. The SQL store fills that field from a column evaluation leaves empty,
    so a verdict read straight from the database, as a detection job reads it, has no run there.
    """
    if run_id is None:
        return True
    if (assessment.metadata or {}).get(AssessmentMetadataKey.SOURCE_RUN_ID) == run_id:
        return True
    return assessment.source.source_type == AssessmentSourceType.HUMAN


def extract_failing_traces(
    scored_traces: list[Trace],
    scorer_names: str | list[str],
    run_id: str | None = None,
) -> _TriageResult:
    """
    Extract failing traces and their rationales from scored trace objects.

    After ``mlflow.genai.evaluate()`` runs, assessments are written to
    traces as Feedback objects. This function walks each trace's
    assessments to find failures.

    ``scorer_names`` can be a single scorer name or a list. A trace is
    considered failing if ANY scorer's most-recent Feedback reads as a
    failure (``False``, ``0``, or a negative word such as ``"no"``, ``"false"`` or ``"fail"``),
    and rationales from all failing scorers are combined.

    A scorer that errored says nothing about the trace: the judge failed, so the trace is
    recorded as a scorer problem rather than classified. A scorer that returned no value, or a
    value with no readable verdict (a dict without "passed", or a word outside the judges'
    verdict vocabulary), leaves the trace unclassified. Neither is a pass, and both are counted
    so a run cannot report a clean scan over a sample it never judged.

    With ``run_id``, only the verdicts that run logged count, plus any a human gave. A trace
    keeps every earlier run's verdicts, so without it a trace this run didn't judge is read on a
    verdict an earlier run gave, possibly under different categories, instructions or model,
    instead of being reported as unclassified. A human's verdict, such as a correction of the
    judge, is kept: it carries no run, and it judges the trace rather than repeating an earlier
    run's criteria. The scope is the run, so a run reused for several evaluations reads all of
    their verdicts.

    Args:
        scored_traces: Traces with scorer assessments attached.
        scorer_names: One or more scorer names to check for failures.
        run_id: The evaluation run whose verdicts to read, alongside human ones. ``None`` reads
            every run's.
    """
    if isinstance(scorer_names, str):
        scorer_names = [scorer_names]

    failing: list[Trace] = []
    rationale_map: dict[str, str] = {}
    categories_map: dict[str, list[str]] = {}
    scorer_error_ids: list[str] = []
    unclassified_ids: list[str] = []
    scorer_errors: dict[str, str] = {}

    for trace in scored_traces:
        row_rationales: list[str] = []
        row_categories: list[str] = []
        is_failing = False
        judged = False
        errors: list[str] = []
        for scorer_name in scorer_names:
            assessments = [
                assessment
                for assessment in trace.search_assessments(scorer_name, type="feedback")
                if _counts_for_run(assessment, run_id)
            ]
            assessment = assessments[-1] if assessments else None
            if assessment is None:
                continue
            # An assessment error means the scorer or judge failed. Record it against the
            # scorer and do not let it stand in for a verdict on the trace.
            if getattr(assessment, "error", None) is not None:
                error = assessment.error
                message = getattr(error, "error_message", None) or str(error)
                # Every failing scorer is recorded: knowing one of three failed says less
                # than knowing which, and a run log is where that is read.
                errors.append(f"{scorer_name}: {message}" if message else scorer_name)
                continue
            if assessment.value is None:
                continue
            passed, cats = _parse_assessment_value(assessment.value)
            # A value with no readable verdict is treated like no value: not a pass.
            if passed is None:
                continue
            judged = True
            row_categories.extend(cats)
            if not passed:
                is_failing = True
                if assessment.rationale:
                    row_rationales.append(assessment.rationale)

        trace_id = trace.info.trace_id
        # A scorer error only counts as one when no other scorer reached a verdict; a trace
        # judged by one scorer is classified even if another failed on it.
        if not judged:
            if errors:
                scorer_error_ids.append(trace_id)
                scorer_errors[trace_id] = "; ".join(errors)
            else:
                unclassified_ids.append(trace_id)
            continue

        if not is_failing:
            continue

        failing.append(trace)
        rationale_map[trace_id] = "; ".join(row_rationales)
        categories_map[trace_id] = list(dict.fromkeys(row_categories))

    return _TriageResult(
        failing,
        rationale_map,
        categories_map,
        scorer_error_trace_ids=scorer_error_ids,
        unclassified_trace_ids=unclassified_ids,
        scorer_errors=scorer_errors,
    )
