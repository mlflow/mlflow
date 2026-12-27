import json
from unittest.mock import MagicMock, patch

import pytest

import mlflow
from mlflow.entities.assessment import Feedback
from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import GatewayCaller
from mlflow.genai.discovery.clustering import recluster_singletons
from mlflow.genai.discovery.constants import (
    DEFAULT_MODEL,
    DEFAULT_SCORER_NAME,
    build_satisfaction_instructions,
)
from mlflow.genai.discovery.entities import (
    Issue,
    _ConversationAnalysis,
    _IdentifiedIssue,
    _TriageResult,
)
from mlflow.genai.discovery.matching import MatchOutcome
from mlflow.genai.discovery.pipeline import (
    _annotate_issue_traces,
    _cluster_and_identify,
    _dedup_issues,
    _is_non_issue,
    _limit_issues,
    build_issue_discovery_scorer,
    discover_issues,
)
from mlflow.genai.discovery.utils import get_session_id, verify_scorer
from mlflow.genai.evaluation.context import NoneContext, _set_context
from mlflow.genai.evaluation.entities import EvaluationResult
from mlflow.genai.utils.llm_utils import _ModelCost
from mlflow.genai.utils.message_utils import pydantic_to_response_format
from mlflow.protos.databricks_pb2 import PERMISSION_DENIED
from mlflow.tracing.constant import AssessmentMetadataKey
from mlflow.types.chat import ChatChoice, ChatCompletionResponse, ChatMessage, ChatUsage
from mlflow.utils.mlflow_tags import MLFLOW_RUN_TYPE, MLFLOW_RUN_TYPE_ISSUE_DETECTION

from tests.genai.discovery.conftest import _TestScorer


@pytest.fixture(autouse=True)
def _mock_set_experiment():
    with patch("mlflow.genai.discovery.pipeline.mlflow.set_experiment"):
        yield
    _set_context(NoneContext())


def _mock_start_run(**kwargs):
    mock_run = MagicMock()
    mock_run.info.run_id = "run-id"
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=mock_run)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


def _triage_eval(run_id="run-1"):
    return EvaluationResult(run_id=run_id, metrics={}, result_df=None)


def create_identified_issue(**kwargs) -> _IdentifiedIssue:
    defaults = {
        "name": "Issue: Test issue",
        "description": "A test issue",
        "root_cause": "A test root cause",
        "example_indices": [0],
        "severity": "high",
        "categories": [],
        "category_rationale": "",
    }
    defaults.update(kwargs)
    return _IdentifiedIssue(**defaults)


def _schema_contains_key(node, key: str) -> bool:
    if isinstance(node, dict):
        return key in node or any(_schema_contains_key(value, key) for value in node.values())
    if isinstance(node, list):
        return any(_schema_contains_key(value, key) for value in node)
    return False


def test_identified_issue_response_format_is_strict_schema():
    response_format = pydantic_to_response_format(_IdentifiedIssue)
    schema = response_format["json_schema"]["schema"]

    assert set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False
    assert not _schema_contains_key(schema, "default")


def test_discover_issues_no_experiment():
    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value=None),
        pytest.raises(Exception, match="No experiment specified|Pass traces"),
    ):
        discover_issues()


def test_discover_issues_empty_experiment():
    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="exp-1"),
        patch("mlflow.genai.discovery.pipeline.sample_traces", return_value=[]),
    ):
        result = discover_issues()

    assert result.issues == []
    assert result.total_traces_analyzed == 0


def test_discover_issues_all_traces_pass(make_trace):
    traces = [make_trace() for _ in range(5)]

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="exp-1"),
        patch("mlflow.genai.discovery.pipeline.sample_traces", return_value=traces),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ) as mock_extract,
        patch("mlflow.genai.discovery.pipeline.mlflow.MlflowClient"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.start_run",
            side_effect=_mock_start_run,
        ),
    ):
        result = discover_issues()

    mock_extract.assert_called_once()
    assert result.issues == []
    assert "no issues found" in result.summary.lower()


def test_discover_issues_full_pipeline(make_trace):
    traces = [make_trace() for _ in range(10)]
    failing = traces[:3]
    rationale_map = {t.info.trace_id: "bad" for t in failing}

    cluster_summary_issue = _IdentifiedIssue(
        name="slow_response",
        description="Responses take too long",
        root_cause="Complex queries",
        example_indices=[0, 1],
        severity="high",
        categories=[],
        category_rationale="",
    )

    mock_issue = _make_issue(name="slow_response", description="Responses take too long")

    with mlflow.start_run() as run:
        triage_run_id = run.info.run_id

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="0"),
        patch("mlflow.genai.discovery.pipeline.sample_traces", return_value=traces),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(triage_run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(["label1", "label2", "label3"], [0, 1, 2]),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.cluster_by_llm",
            return_value=[[0, 1, 2]],
        ) as mock_cluster,
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster",
            return_value=cluster_summary_issue,
        ) as mock_summarize,
        patch("mlflow.tracing.client.TracingClient._create_issue", return_value=mock_issue),
        patch("mlflow.genai.discovery.pipeline.mlflow.MlflowClient"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.start_run",
            side_effect=_mock_start_run,
        ),
        patch("mlflow.genai.discovery.pipeline._annotate_issue_traces") as mock_annotate,
    ):
        result = discover_issues()

    mock_cluster.assert_called_once()
    mock_summarize.assert_called_once()
    mock_annotate.assert_called_once()
    assert len(result.issues) == 1
    assert result.issues[0].name == "slow_response"
    assert result.triage_run_id == triage_run_id


def test_discover_issues_low_severity_issues_filtered(make_trace):
    traces = [make_trace() for _ in range(5)]
    failing = traces[:2]
    rationale_map = {t.info.trace_id: "bad" for t in failing}

    # summarize_cluster returns issue with low severity (below MIN_SEVERITY="low")
    low_severity_issue = _IdentifiedIssue(
        name="rare_issue",
        description="Happens very rarely",
        root_cause="Unknown",
        example_indices=[0],
        severity="not_an_issue",
        categories=[],
        category_rationale="",
    )

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="exp-1"),
        patch("mlflow.genai.discovery.pipeline.sample_traces", return_value=traces),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(["label1", "label2"], [0, 1]),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.cluster_by_llm",
            return_value=[[0, 1]],
        ) as mock_cluster,
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster",
            return_value=low_severity_issue,
        ) as mock_summarize,
        patch("mlflow.genai.discovery.pipeline.mlflow.MlflowClient"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.start_run",
            side_effect=_mock_start_run,
        ),
    ):
        result = discover_issues()

    mock_cluster.assert_called_once()
    # Called once for the original cluster, then twice more for singleton re-splits
    # (severity=not_an_issue < low triggers re-splitting of the 2-member cluster)
    assert mock_summarize.call_count == 3
    assert len(result.issues) == 0


def test_discover_issues_explicit_experiment_id():
    with patch(
        "mlflow.genai.discovery.pipeline.sample_traces",
        return_value=[],
    ) as mock_sample:
        discover_issues(experiment_id="exp-42")

    mock_sample.assert_called_once()
    search_kwargs = mock_sample.call_args[0][1]
    assert search_kwargs["locations"] == ["exp-42"]


def test_discover_issues_passes_filter_string():
    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="exp-1"),
        patch("mlflow.genai.discovery.pipeline.sample_traces", return_value=[]) as mock_sample,
    ):
        discover_issues(filter_string="tag.env = 'prod'")

    search_kwargs = mock_sample.call_args[0][1]
    assert search_kwargs["filter_string"] == "tag.env = 'prod'"


def test_discover_issues_custom_satisfaction_scorer(make_trace):
    custom_scorer = _TestScorer(name="custom")
    traces = [make_trace()]

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="exp-1"),
        patch("mlflow.genai.discovery.pipeline.sample_traces", return_value=traces),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(),
        ) as mock_eval,
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ),
        patch("mlflow.genai.discovery.pipeline.mlflow.MlflowClient"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.start_run",
            side_effect=_mock_start_run,
        ),
    ):
        discover_issues(scorers=[custom_scorer])

    mock_eval.assert_called_once()
    triage_call_kwargs = mock_eval.call_args[1]
    assert triage_call_kwargs["scorers"] == [custom_scorer]


def test_discover_issues_additional_scorers(make_trace):
    custom_scorer = _TestScorer(name="custom")
    extra_scorer = _TestScorer(name="extra")
    traces = [make_trace()]

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="exp-1"),
        patch("mlflow.genai.discovery.pipeline.sample_traces", return_value=traces),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(),
        ) as mock_eval,
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ),
        patch("mlflow.genai.discovery.pipeline.mlflow.MlflowClient"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.start_run",
            side_effect=_mock_start_run,
        ),
    ):
        discover_issues(scorers=[custom_scorer, extra_scorer])

    mock_eval.assert_called_once()
    triage_call_kwargs = mock_eval.call_args[1]
    assert triage_call_kwargs["scorers"] == [custom_scorer, extra_scorer]


@pytest.mark.parametrize(
    ("name", "severity", "expected"),
    [
        # Severity-based detection
        ("Some issue", "not_an_issue", True),
        ("Another issue", "not_an_issue", True),
        # Canonical keyword in name
        ("NO_ISSUE_DETECTED", "high", True),
        ("no_issue_detected", "medium", True),
        ("Issue: NO_ISSUE_DETECTED variant", "low", True),
        # Both severity and keyword
        ("NO_ISSUE_DETECTED", "not_an_issue", True),
        # Real issues — not filtered
        ("Slow response times [api]", "high", False),
        ("Data errors [db]", "medium", False),
        ("Missing data [api]", "low", False),
    ],
)
def test_is_non_issue(name, severity, expected):
    issue = _IdentifiedIssue(
        name=name,
        description="test",
        root_cause="test",
        example_indices=[0],
        severity=severity,
        categories=[],
        category_rationale="",
    )
    assert _is_non_issue(issue) == expected


@pytest.mark.parametrize(
    "issue_name",
    ["No issues detected [general]", "NO_ISSUE_DETECTED"],
)
def test_discover_issues_filters_non_issues(make_trace, issue_name):
    traces = [make_trace() for _ in range(10)]
    failing = traces[:3]
    rationale_map = {t.info.trace_id: "bad" for t in failing}

    no_issue_result = _IdentifiedIssue(
        name=issue_name,
        description="Not a real failure.",
        root_cause="N/A",
        example_indices=[0, 1, 2],
        severity="not_an_issue",
        categories=[],
        category_rationale="",
    )

    with mlflow.start_run() as run:
        triage_run_id = run.info.run_id

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="exp-1"),
        patch("mlflow.genai.discovery.pipeline.sample_traces", return_value=traces),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(triage_run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(["label1", "label2", "label3"], [0, 1, 2]),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.cluster_by_llm",
            return_value=[[0, 1, 2]],
        ),
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster",
            return_value=no_issue_result,
        ),
        patch("mlflow.genai.discovery.pipeline.mlflow.MlflowClient"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.start_run",
            side_effect=_mock_start_run,
        ),
    ):
        result = discover_issues()

    assert len(result.issues) == 0


def _make_litellm_response(content: str):
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = content
    return mock_response


def _make_issue(**kwargs):
    defaults = {
        "issue_id": "test-id",
        "experiment_id": "0",
        "name": "Test issue",
        "description": "Test description",
        "status": "open",
        "created_timestamp": 0,
        "last_updated_timestamp": 0,
        "severity": "high",
        "root_causes": ["Test cause"],
    }
    defaults.update(kwargs)
    return Issue(**defaults)


def test_annotate_traces_annotates_each_trace_with_feedback():
    issues = [
        _make_issue(
            name="Slow responses [api]",
            description="Responses take too long",
            root_causes=["Complex queries"],
        ),
    ]
    issue_trace_ids = {issues[0].issue_id: ["trace-1", "trace-2"]}
    rationale_map = {
        "trace-1": "Response was slow and incomplete",
        "trace-2": "Timed out on user request",
    }

    with (
        patch(
            "mlflow.genai.discovery.pipeline._call_llm",
            return_value=_make_litellm_response("This trace shows slow response behavior."),
        ) as mock_completion,
        patch("mlflow.genai.discovery.pipeline.mlflow.log_issue") as mock_log_issue,
    ):
        _annotate_issue_traces(issues, issue_trace_ids, rationale_map, {}, "openai:/gpt-5-mini")

    assert mock_completion.call_count == 2
    assert mock_log_issue.call_count == 2
    for c in mock_log_issue.call_args_list:
        assert c.kwargs["issue_name"] == "Slow responses [api]"
        assert c.kwargs["issue_id"] == issues[0].issue_id
        assert "slow response" in c.kwargs["rationale"]


def test_annotate_traces_no_work_items_returns_early():
    issues = [
        _make_issue(
            name="Empty issue",
            description="No traces",
            root_causes=["N/A"],
        ),
    ]

    with patch("mlflow.genai.discovery.pipeline._call_llm") as mock_completion:
        _annotate_issue_traces(issues, {}, {}, {}, "openai:/gpt-5-mini")

    mock_completion.assert_not_called()


def test_annotate_traces_llm_failure_falls_back_to_triage_rationale():
    issues = [
        _make_issue(
            name="Timeout [api]",
            description="Request timed out",
            root_causes=["Upstream latency"],
            severity="low",
        ),
    ]
    issue_trace_ids = {issues[0].issue_id: ["t1"]}
    rationale_map = {"t1": "Original triage rationale"}

    with (
        patch(
            "mlflow.genai.discovery.pipeline._call_llm",
            side_effect=Exception("LLM unavailable"),
        ),
        patch("mlflow.genai.discovery.pipeline.mlflow.log_issue") as mock_log_issue,
    ):
        _annotate_issue_traces(issues, issue_trace_ids, rationale_map, {}, "openai:/gpt-5-mini")

    mock_log_issue.assert_called_once()
    rationale = mock_log_issue.call_args.kwargs["rationale"]
    assert "Original triage rationale" in rationale
    assert "Timeout [api]" in rationale


def test_annotate_traces_log_issue_failure_handled_gracefully():
    issues = [
        _make_issue(
            name="Error [db]",
            description="DB error",
            root_causes=["Connection pool"],
            severity="low",
        ),
    ]
    issue_trace_ids = {issues[0].issue_id: ["t1"]}

    with (
        patch(
            "mlflow.genai.discovery.pipeline._call_llm",
            return_value=_make_litellm_response("Annotation."),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.log_issue",
            side_effect=Exception("Tracking server down"),
        ),
    ):
        _annotate_issue_traces(
            issues, issue_trace_ids, {"t1": "rationale"}, {}, "openai:/gpt-5-mini"
        )

    # No error raised — failure handled gracefully


def test_annotate_traces_permission_denial_fails_the_run():
    issue = _make_issue(name="Error [db]", severity="low")

    with (
        patch(
            "mlflow.genai.discovery.pipeline._call_llm",
            return_value=_make_litellm_response("Annotation."),
        ) as mock_call_llm,
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.log_issue",
            side_effect=MlflowException("No write access", error_code=PERMISSION_DENIED),
        ) as mock_log_issue,
        patch("mlflow.genai.discovery.pipeline.MLFLOW_GENAI_EVAL_MAX_WORKERS.get", return_value=1),
        pytest.raises(MlflowException, match="No write access"),
    ):
        _annotate_issue_traces(
            [issue],
            {issue.issue_id: ["t1", "t2", "t3"]},
            {"t1": "rationale", "t2": "rationale", "t3": "rationale"},
            {},
            "openai:/gpt-5-mini",
        )

    mock_call_llm.assert_called_once()
    mock_log_issue.assert_called_once()


def test_annotate_traces_multiple_issues_annotated_independently():
    issue_a = _make_issue(
        issue_id="a", name="Issue A", description="Desc A", root_causes=["Cause A"]
    )
    issue_b = _make_issue(
        issue_id="b", name="Issue B", description="Desc B", root_causes=["Cause B"]
    )
    issues = [issue_a, issue_b]
    issue_trace_ids = {"a": ["t1"], "b": ["t2", "t3"]}
    rationale_map = {"t1": "r1", "t2": "r2", "t3": "r3"}

    with (
        patch(
            "mlflow.genai.discovery.pipeline._call_llm",
            return_value=_make_litellm_response("Annotated."),
        ),
        patch("mlflow.genai.discovery.pipeline.mlflow.log_issue") as mock_log_issue,
    ):
        _annotate_issue_traces(issues, issue_trace_ids, rationale_map, {}, "openai:/gpt-5-mini")

    assert mock_log_issue.call_count == 3
    issue_names = [c.kwargs["issue_name"] for c in mock_log_issue.call_args_list]
    assert issue_names.count("Issue A") == 1
    assert issue_names.count("Issue B") == 2


def test_annotate_traces_session_level_logs_on_first_trace():
    issues = [
        _make_issue(
            name="Slow responses [api]",
            description="Responses take too long",
            root_causes=["Complex queries"],
        ),
    ]
    issue_trace_ids = {issues[0].issue_id: ["trace-1", "trace-2", "trace-3"]}
    rationale_map = {
        "trace-1": "Response was slow",
        "trace-2": "Timed out",
        "trace-3": "Also slow",
    }
    trace_to_session = {
        "trace-1": "session-A",
        "trace-2": "session-A",
        "trace-3": "session-B",
    }
    session_first_trace = {
        "session-A": "trace-0",
        "session-B": "trace-3",
    }

    with (
        patch(
            "mlflow.genai.discovery.pipeline._call_llm",
            return_value=_make_litellm_response("Session-level annotation."),
        ),
        patch("mlflow.genai.discovery.pipeline.mlflow.log_issue") as mock_log_issue,
    ):
        _annotate_issue_traces(
            issues,
            issue_trace_ids,
            rationale_map,
            {},
            "openai:/gpt-5-mini",
            trace_to_session=trace_to_session,
            session_first_trace=session_first_trace,
        )

    # 2 sessions -> 2 log_issue calls (not 3 per-trace)
    assert mock_log_issue.call_count == 2
    logged_trace_ids = {c.kwargs["trace_id"] for c in mock_log_issue.call_args_list}
    assert logged_trace_ids == {"trace-0", "trace-3"}
    for c in mock_log_issue.call_args_list:
        assert c.kwargs["issue_name"] == "Slow responses [api]"
        metadata = c.kwargs["metadata"]
        assert "mlflow.trace.session" in metadata
    session_ids = {
        c.kwargs["metadata"]["mlflow.trace.session"] for c in mock_log_issue.call_args_list
    }
    assert session_ids == {"session-A", "session-B"}


def _cluster_response(groups):
    response = MagicMock()
    response.choices[0].message.content = json.dumps({"groups": groups})
    response.choices[0].finish_reason = "stop"
    return response


def test_cluster_and_identify_enforces_max_issues_after_singleton_refinement():
    labels = [f"Tool {i} failed" for i in range(5)]
    analyses = [
        _ConversationAnalysis(full_rationale=label, affected_trace_ids=[f"trace-{i}"])
        for i, label in enumerate(labels)
    ]
    initial = _cluster_response([
        {"name": "Shared failure", "indices": [0, 1]},
        {"name": "Unrelated failures", "indices": [2, 3, 4]},
    ])
    # Refinement truncates its own output to max_issues, so the overflow comes from adding the
    # retained multi-analysis issue back.
    refined = _cluster_response([{"name": labels[i], "indices": [i]} for i in range(3)])

    def summarize(indices, *args, **kwargs):
        severity = "not_an_issue" if indices == [2, 3, 4] else "high"
        return create_identified_issue(example_indices=indices, severity=severity)

    with (
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(labels, list(range(5))),
        ) as mock_extract,
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster", side_effect=summarize
        ) as mock_summarize,
        patch(
            "mlflow.genai.discovery.clustering._call_llm", side_effect=[initial, refined]
        ) as mock_cluster_llm,
        patch(
            "mlflow.genai.discovery.pipeline._call_llm", return_value=_cluster_response([])
        ) as mock_dedup_llm,
    ):
        issues = _cluster_and_identify(analyses, "test", max_issues=2, categories=[])

    mock_extract.assert_called_once()
    assert mock_summarize.call_count == 5
    assert mock_cluster_llm.call_count == 2
    mock_dedup_llm.assert_called_once()
    assert [issue.example_indices for issue in issues] == [[0, 1], [2]]


def test_limit_issues_keeps_most_severe():
    issues = [
        create_identified_issue(name="low", severity="low", example_indices=[0, 1, 2]),
        create_identified_issue(name="high", severity="high", example_indices=[3]),
        create_identified_issue(name="medium", severity="medium", example_indices=[4]),
    ]

    result = _limit_issues(issues, max_issues=2)

    assert [issue.name for issue in result] == ["high", "medium"]


def test_limit_issues_breaks_severity_ties_by_support_then_order():
    issues = [
        create_identified_issue(name="first", example_indices=[0]),
        create_identified_issue(name="second", example_indices=[1]),
        create_identified_issue(name="larger", example_indices=[2, 3]),
    ]

    result = _limit_issues(issues, max_issues=2)

    assert [issue.name for issue in result] == ["larger", "first"]


def test_limit_issues_leaves_results_within_limit_unchanged():
    issues = [
        create_identified_issue(name="low", severity="low"),
        create_identified_issue(name="high", severity="high"),
    ]

    assert _limit_issues(issues, max_issues=2) == issues


def test_recluster_merges_similar_singletons():
    analyses = [
        _ConversationAnalysis(
            full_rationale="API failure: tool error A",
            affected_trace_ids=["t1"],
        ),
        _ConversationAnalysis(
            full_rationale="API failure: tool error B",
            affected_trace_ids=["t2"],
        ),
    ]
    singletons = [
        _IdentifiedIssue(
            name="Issue A",
            description="Error A",
            root_cause="API failure",
            example_indices=[0],
            severity="high",
            categories=[],
            category_rationale="",
        ),
        _IdentifiedIssue(
            name="Issue B",
            description="Error B",
            root_cause="API failure",
            example_indices=[1],
            severity="high",
            categories=[],
            category_rationale="",
        ),
    ]
    labels = {0: "[tool_call] API timeout", 1: "[tool_call] API timeout"}

    merged_issue = _IdentifiedIssue(
        name="Issue: API timeouts",
        description="Merged",
        root_cause="API failure",
        example_indices=[0, 1],
        severity="high",
        categories=[],
        category_rationale="",
    )

    with (
        patch(
            "mlflow.genai.discovery.clustering.cluster_by_llm",
            return_value=[[0, 1]],
        ) as mock_cluster,
        patch(
            "mlflow.genai.discovery.clustering.summarize_cluster",
            return_value=merged_issue,
        ) as mock_summarize,
    ):
        result = recluster_singletons(
            singletons, labels, analyses, "openai:/gpt-5", 25, categories=[]
        )

    mock_cluster.assert_called_once()
    mock_summarize.assert_called_once()
    assert len(result) == 1
    assert result[0].example_indices == [0, 1]


def test_recluster_keeps_unmerged_singletons():
    analyses = [
        _ConversationAnalysis(
            full_rationale="error A",
            affected_trace_ids=["t1"],
        ),
        _ConversationAnalysis(
            full_rationale="error B",
            affected_trace_ids=["t2"],
        ),
    ]
    singletons = [
        _IdentifiedIssue(
            name="Issue A",
            description="A",
            root_cause="A",
            example_indices=[0],
            severity="high",
            categories=[],
            category_rationale="",
        ),
        _IdentifiedIssue(
            name="Issue B",
            description="B",
            root_cause="B",
            example_indices=[1],
            severity="high",
            categories=[],
            category_rationale="",
        ),
    ]
    labels = {0: "[path_a] symptom a", 1: "[path_b] symptom b"}

    with patch(
        "mlflow.genai.discovery.clustering.cluster_by_llm",
        return_value=[[0], [1]],
    ) as mock_cluster:
        result = recluster_singletons(
            singletons, labels, analyses, "openai:/gpt-5", 25, categories=[]
        )

    mock_cluster.assert_called_once()
    assert len(result) == 2


def test_recluster_single_singleton_returns_as_is():
    singletons = [
        _IdentifiedIssue(
            name="Solo",
            description="Only one",
            root_cause="N/A",
            example_indices=[0],
            severity="high",
            categories=[],
            category_rationale="",
        ),
    ]
    result = recluster_singletons(singletons, {0: "label"}, [], "m", 25, categories=[])
    assert len(result) == 1
    assert result[0].name == "Solo"


def test_recluster_low_severity_merge_keeps_originals():
    analyses = [
        _ConversationAnalysis(
            full_rationale="A",
            affected_trace_ids=["t1"],
        ),
        _ConversationAnalysis(
            full_rationale="B",
            affected_trace_ids=["t2"],
        ),
    ]
    singletons = [
        _IdentifiedIssue(
            name="A",
            description="A",
            root_cause="A",
            example_indices=[0],
            severity="low",
            categories=[],
            category_rationale="",
        ),
        _IdentifiedIssue(
            name="B",
            description="B",
            root_cause="B",
            example_indices=[1],
            severity="low",
            categories=[],
            category_rationale="",
        ),
    ]
    labels = {0: "label a", 1: "label b"}

    low_severity_merged = _IdentifiedIssue(
        name="Merged",
        description="M",
        root_cause="M",
        example_indices=[0, 1],
        severity="not_an_issue",
        categories=[],
        category_rationale="",
    )

    with (
        patch(
            "mlflow.genai.discovery.clustering.cluster_by_llm",
            return_value=[[0, 1]],
        ),
        patch(
            "mlflow.genai.discovery.clustering.summarize_cluster",
            return_value=low_severity_merged,
        ),
    ):
        result = recluster_singletons(
            singletons, labels, analyses, "openai:/gpt-5", 25, categories=[]
        )

    assert len(result) == 2
    assert result[0].name == "A"
    assert result[1].name == "B"


# ---- verify_scorer ----


def test_verify_scorer_happy_path(make_trace):
    trace = make_trace()
    feedback = Feedback(
        name="test_scorer",
        value=True,
        source=AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE, source_id="test"),
    )
    scorer = MagicMock(return_value=feedback)
    scorer.name = "test_scorer"

    verify_scorer(scorer, trace)

    scorer.assert_called_once_with(trace=trace)


def test_verify_scorer_with_session(make_trace):
    trace = make_trace()
    session = [trace, make_trace()]
    feedback = Feedback(
        name="test_scorer",
        value=True,
        source=AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE, source_id="test"),
    )
    scorer = MagicMock(return_value=feedback)
    scorer.name = "test_scorer"

    verify_scorer(scorer, trace, session=session)

    scorer.assert_called_once_with(session=session)


def test_verify_scorer_non_feedback_raises(make_trace):
    trace = make_trace()
    scorer = MagicMock(return_value="not a Feedback")
    scorer.name = "test_scorer"

    with pytest.raises(Exception, match="returned str instead of Feedback"):
        verify_scorer(scorer, trace)


def test_verify_scorer_null_value_raises(make_trace):
    trace = make_trace()
    feedback = MagicMock(spec=Feedback)
    feedback.value = None
    feedback.error_message = "model API error"
    scorer = MagicMock(return_value=feedback)
    scorer.name = "test_scorer"

    with pytest.raises(Exception, match="returned null value"):
        verify_scorer(scorer, trace)


def test_build_issue_discovery_scorer_returns_scorer_with_defaults():
    scorer = build_issue_discovery_scorer()
    assert scorer.name == DEFAULT_SCORER_NAME
    assert scorer.model == DEFAULT_MODEL


def test_build_issue_discovery_scorer_custom_model():
    scorer = build_issue_discovery_scorer(model="openai:/gpt-5")
    assert scorer.model == "openai:/gpt-5"


def test_build_satisfaction_instructions_categories_conversation():
    instructions = build_satisfaction_instructions(
        use_conversation=True, categories=["hallucination", "tool errors"]
    )
    assert "hallucination" in instructions
    assert "tool errors" in instructions
    assert "issue categories" in instructions


def test_build_satisfaction_instructions_categories_trace():
    instructions = build_satisfaction_instructions(use_conversation=False, categories=["latency"])
    assert "latency" in instructions
    assert "issue categories" in instructions


def test_discover_issues_with_custom_run_id(make_trace):
    traces = [make_trace()]

    with mlflow.start_run() as run:
        custom_run_id = run.info.run_id

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(custom_run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ),
    ):
        result = discover_issues(traces=traces, run_id=custom_run_id)
        assert result.triage_run_id == custom_run_id
        mlflow.get_run(custom_run_id)


def test_discover_issues_reads_only_its_own_triage_verdicts(make_trace):
    traces = [make_trace()]
    failing = _TriageResult(traces, {traces[0].info.trace_id: "bad"}, {})

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval("run-triage"),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces", return_value=failing
        ) as mock_extract,
        patch(
            "mlflow.genai.discovery.pipeline._build_analyses", return_value=([], {})
        ) as mock_analyses,
        patch("mlflow.genai.discovery.pipeline._cluster_and_identify", return_value=[]),
    ):
        discover_issues(traces=traces)

    # Both the verdicts and the rationales describing the failures come from this run.
    assert mock_extract.call_args.kwargs["run_id"] == "run-triage"
    assert mock_analyses.call_args.kwargs["run_id"] == "run-triage"


def test_discover_issues_tags_run_with_issue_detection_marker(make_trace):
    traces = [make_trace()]
    scorer = _TestScorer(name="test")

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ),
    ):
        result = discover_issues(traces=traces, scorers=[scorer])

    run = mlflow.get_run(result.triage_run_id)
    assert run.data.tags[MLFLOW_RUN_TYPE] == MLFLOW_RUN_TYPE_ISSUE_DETECTION


def test_discover_issues_counts_only_the_issues_this_run_filed(make_trace):
    traces = [make_trace() for _ in range(3)]
    failing = traces[:2]
    rationale_map = {trace.info.trace_id: "bad" for trace in failing}

    with mlflow.start_run() as run:
        run_id = run.info.run_id

    # One finding filed by this run, one matched onto an issue an earlier run already reported.
    filed = _make_issue(issue_id="filed-now", source_run_id=run_id)
    refreshed = _make_issue(issue_id="already-reported", source_run_id="an-earlier-run")

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="0"),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(["label1", "label2"], [0, 1]),
        ),
        patch("mlflow.genai.discovery.pipeline.cluster_by_llm", return_value=[[0, 1]]),
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster",
            return_value=create_identified_issue(example_indices=[0, 1]),
        ),
        patch("mlflow.genai.discovery.pipeline.read_match_candidates", return_value=[refreshed]),
        patch(
            "mlflow.genai.discovery.pipeline.match_findings_to_existing_issues",
            return_value=MatchOutcome(matched={0: refreshed.issue_id}, candidates_considered=1),
        ),
        patch(
            "mlflow.genai.discovery.pipeline._build_issues",
            return_value=([filed, refreshed], {}),
        ),
        patch("mlflow.genai.discovery.pipeline._annotate_issue_traces"),
    ):
        result = discover_issues(traces=traces, run_id=run_id)

    assert len(result.issues) == 2
    assert result.new_issue_count == 1


def test_discover_issues_reports_no_new_issues_when_none_were_filed(make_trace):
    traces = [make_trace() for _ in range(3)]
    failing = traces[:2]
    rationale_map = {trace.info.trace_id: "bad" for trace in failing}

    with mlflow.start_run() as run:
        run_id = run.info.run_id

    refreshed = _make_issue(issue_id="already-reported", source_run_id="an-earlier-run")

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="0"),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(["label1", "label2"], [0, 1]),
        ),
        patch("mlflow.genai.discovery.pipeline.cluster_by_llm", return_value=[[0, 1]]),
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster",
            return_value=create_identified_issue(example_indices=[0, 1]),
        ),
        patch("mlflow.genai.discovery.pipeline.read_match_candidates", return_value=[refreshed]),
        patch(
            "mlflow.genai.discovery.pipeline.match_findings_to_existing_issues",
            return_value=MatchOutcome(matched={0: refreshed.issue_id}, candidates_considered=1),
        ),
        patch(
            "mlflow.genai.discovery.pipeline._build_issues",
            return_value=([refreshed], {}),
        ),
        patch("mlflow.genai.discovery.pipeline._annotate_issue_traces"),
    ):
        result = discover_issues(traces=traces, run_id=run_id)

    assert len(result.issues) == 1
    assert result.new_issue_count == 0


def test_an_issue_refreshed_by_the_run_that_filed_it_is_not_counted_as_new(make_trace):
    """
    `run_id` lets a second detection attach to the run that filed the candidates it is now
    offered, so the run that filed an issue does not separate new from refreshed.
    """
    traces = [make_trace() for _ in range(3)]
    failing = traces[:2]
    rationale_map = {trace.info.trace_id: "bad" for trace in failing}

    with mlflow.start_run() as run:
        run_id = run.info.run_id

    # Filed by an earlier detection against this same run.
    already_filed = _make_issue(issue_id="filed-earlier", source_run_id=run_id)

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="0"),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(["label1", "label2"], [0, 1]),
        ),
        patch("mlflow.genai.discovery.pipeline.cluster_by_llm", return_value=[[0, 1]]),
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster",
            return_value=create_identified_issue(example_indices=[0, 1]),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.read_match_candidates",
            return_value=[already_filed],
        ),
        patch(
            "mlflow.genai.discovery.pipeline.match_findings_to_existing_issues",
            return_value=MatchOutcome(matched={0: already_filed.issue_id}, candidates_considered=1),
        ),
        patch(
            "mlflow.genai.discovery.pipeline._build_issues",
            return_value=([already_filed], {}),
        ),
        patch("mlflow.genai.discovery.pipeline._annotate_issue_traces"),
    ):
        result = discover_issues(traces=traces, run_id=run_id)

    assert len(result.issues) == 1
    assert result.new_issue_count == 0


def test_the_run_reads_running_until_its_issues_have_been_filed(make_trace):
    """
    Every consumer reads the run, not the pipeline, so a run that settles before its issues
    exist reads as a detection that completed and found nothing.
    """
    traces = [make_trace() for _ in range(3)]
    failing = traces[:2]
    rationale_map = {trace.info.trace_id: "bad" for trace in failing}

    with mlflow.start_run() as run:
        run_id = run.info.run_id

    status_when_filed = []

    def _file_issue(*args, **kwargs):
        status_when_filed.append(mlflow.get_run(run_id).info.status)
        return _make_issue(name="slow_response")

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="0"),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(["label1", "label2"], [0, 1]),
        ),
        patch("mlflow.genai.discovery.pipeline.cluster_by_llm", return_value=[[0, 1]]),
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster",
            return_value=create_identified_issue(name="slow_response", example_indices=[0, 1]),
        ),
        patch("mlflow.genai.discovery.pipeline.read_match_candidates", return_value=[]),
        patch("mlflow.tracing.client.TracingClient._create_issue", side_effect=_file_issue),
        patch("mlflow.genai.discovery.pipeline._annotate_issue_traces"),
    ):
        result = discover_issues(traces=traces, run_id=run_id)

    assert len(result.issues) == 1
    assert status_when_filed == ["RUNNING"]
    # Still settles once the pipeline is done, rather than being left dangling.
    assert mlflow.get_run(run_id).info.status == "FINISHED"


def test_a_run_whose_later_phase_raises_reads_failed(make_trace):
    traces = [make_trace() for _ in range(3)]
    failing = traces[:2]
    rationale_map = {trace.info.trace_id: "bad" for trace in failing}

    with mlflow.start_run() as run:
        run_id = run.info.run_id

    with (
        patch("mlflow.genai.discovery.pipeline._get_experiment_id", return_value="0"),
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline._cluster_and_identify",
            side_effect=RuntimeError("clustering failed"),
        ),
        pytest.raises(RuntimeError, match="clustering failed"),
    ):
        discover_issues(traces=traces, run_id=run_id)

    assert mlflow.get_run(run_id).info.status == "FAILED"


def test_discover_issues_returns_total_cost_usd_field(make_trace):
    from mlflow.entities.assessment import Feedback
    from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
    from mlflow.tracing.constant import AssessmentMetadataKey

    traces = [make_trace() for _ in range(5)]
    failing = traces[:2]
    rationale_map = {t.info.trace_id: "bad" for t in failing}

    with mlflow.start_run() as run:
        triage_run_id = run.info.run_id

    mock_traces_with_cost = []
    for trace in traces:
        mock_trace = MagicMock()
        mock_trace.info.trace_id = trace.info.trace_id
        mock_trace.info.assessments = [
            Feedback(
                name="test_scorer",
                value=True,
                source=AssessmentSource(source_type=AssessmentSourceType.CODE),
                trace_id=trace.info.trace_id,
                rationale="test",
                metadata={
                    AssessmentMetadataKey.SOURCE_RUN_ID: triage_run_id,
                    AssessmentMetadataKey.JUDGE_COST: 0.01,
                    AssessmentMetadataKey.JUDGE_INPUT_TOKENS: 100,
                    AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS: 50,
                },
            )
        ]
        mock_traces_with_cost.append(mock_trace)

    cluster_summary_issue = _IdentifiedIssue(
        name="slow_response",
        description="Responses take too long",
        root_cause="Complex queries",
        example_indices=[0, 1],
        severity="high",
        categories=[],
        category_rationale="",
    )

    mock_issue = _make_issue(name="slow_response", description="Responses take too long")

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(triage_run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.get_trace",
            side_effect=mock_traces_with_cost,
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(["label1", "label2"], [0, 1]),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.cluster_by_llm",
            return_value=[[0, 1]],
        ),
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster",
            return_value=cluster_summary_issue,
        ),
        patch("mlflow.tracing.client.TracingClient._create_issue", return_value=mock_issue),
        patch("mlflow.genai.discovery.pipeline._annotate_issue_traces"),
    ):
        result = discover_issues(traces=traces, experiment_id="0")

    assert hasattr(result, "total_cost_usd")
    assert result.total_cost_usd is not None
    assert isinstance(result.total_cost_usd, float)
    assert result.total_cost_usd > 0


def test_discover_issues_returns_none_cost_when_no_traces():
    result = discover_issues(traces=[])
    assert result.total_cost_usd == 0.0
    assert result.total_traces_analyzed == 0


def test_discover_issues_returns_cost_when_all_pass(make_trace):
    from mlflow.entities.assessment import Feedback
    from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
    from mlflow.tracing.constant import AssessmentMetadataKey

    traces = [make_trace() for _ in range(5)]

    with mlflow.start_run() as run:
        triage_run_id = run.info.run_id

    mock_traces_with_cost = []
    for trace in traces:
        mock_trace = MagicMock()
        mock_trace.info.trace_id = trace.info.trace_id
        mock_trace.info.assessments = [
            Feedback(
                name="test_scorer",
                value=True,
                source=AssessmentSource(source_type=AssessmentSourceType.CODE),
                trace_id=trace.info.trace_id,
                rationale="test",
                metadata={
                    AssessmentMetadataKey.SOURCE_RUN_ID: triage_run_id,
                    AssessmentMetadataKey.JUDGE_COST: 0.005,
                    AssessmentMetadataKey.JUDGE_INPUT_TOKENS: 50,
                    AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS: 25,
                },
            )
        ]
        mock_traces_with_cost.append(mock_trace)

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(triage_run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.get_trace",
            side_effect=mock_traces_with_cost,
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ),
    ):
        result = discover_issues(traces=traces)

    assert result.total_cost_usd is not None
    assert isinstance(result.total_cost_usd, float)
    assert result.total_cost_usd > 0


@pytest.mark.parametrize(
    ("judge_cost", "expected_judge_cost"),
    [
        # The gateway adapter records no cost for a `gateway:/` judge, so its tokens are priced
        # with the endpoint's model.
        ({}, 0.002),
        ({AssessmentMetadataKey.JUDGE_COST: 0.5}, 0.5),
    ],
)
def test_discover_issues_adds_judge_cost_to_native_calls_on_gateway_endpoint(
    make_trace, judge_cost, expected_judge_cost
):
    trace = make_trace()
    trace.info.assessments = [
        Feedback(
            name=DEFAULT_SCORER_NAME,
            value={"passed": "false"},
            source=AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE),
            trace_id=trace.info.trace_id,
            rationale="bad",
            metadata={
                AssessmentMetadataKey.SOURCE_RUN_ID: "run-1",
                AssessmentMetadataKey.JUDGE_INPUT_TOKENS: 100,
                AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS: 10,
                **judge_cost,
            },
        )
    ]
    native_response = ChatCompletionResponse(
        created=0,
        model="gpt-5-mini",
        choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content="hi"))],
        usage=ChatUsage(prompt_tokens=200, completion_tokens=80, total_tokens=280),
    )

    def cluster_and_identify(*args, token_counter, **kwargs):
        token_counter.track(native_response)
        return []

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer") as mock_verify,
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate", return_value=_triage_eval()
        ) as mock_evaluate,
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.get_trace", return_value=trace
        ) as mock_get_trace,
        patch(
            "mlflow.genai.discovery.pipeline._cluster_and_identify",
            side_effect=cluster_and_identify,
        ) as mock_cluster,
        patch(
            "mlflow.genai.utils.llm_utils._resolve_model_for_gateway",
            return_value="openai:/gpt-5-mini",
        ) as mock_resolve,
        patch(
            "mlflow.genai.utils.llm_utils._fetch_model_cost",
            return_value=_ModelCost(input_cost_per_token=1e-5, output_cost_per_token=1e-4),
        ) as mock_fetch_cost,
    ):
        result = discover_issues(traces=[trace], model="gateway:/my-endpoint")

    mock_verify.assert_called_once()
    mock_evaluate.assert_called_once()
    mock_get_trace.assert_called_once_with(trace.info.trace_id)
    mock_cluster.assert_called_once()
    mock_resolve.assert_called_once_with("my-endpoint")
    mock_fetch_cost.assert_called_with("openai", "gpt-5-mini")
    assert result.total_cost_usd == pytest.approx(expected_judge_cost + 0.01)


def test_discover_issues_filters_invalid_categories(make_trace):
    traces = [make_trace() for _ in range(5)]
    failing = traces[:2]
    rationale_map = {t.info.trace_id: "bad" for t in failing}

    # Issue returned from summarize_cluster has both valid and invalid categories
    cluster_summary_issue = _IdentifiedIssue(
        name="issue_with_categories",
        description="Issue with mixed categories",
        root_cause="Root cause",
        example_indices=[0, 1],
        severity="high",
        categories=["hallucination", "invalid_category", "tool_error", "another_invalid"],
        category_rationale="",
    )

    mock_issue = _make_issue(
        name="issue_with_categories", description="Issue with mixed categories"
    )

    with mlflow.start_run() as run:
        triage_run_id = run.info.run_id

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(triage_run_id),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult(failing, rationale_map, {}),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failure_labels",
            return_value=(["label1", "label2"], [0, 1]),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.cluster_by_llm",
            return_value=[[0, 1]],
        ),
        patch(
            "mlflow.genai.discovery.pipeline.summarize_cluster",
            return_value=cluster_summary_issue,
        ) as mock_summarize,
        patch("mlflow.tracing.client.TracingClient._create_issue", return_value=mock_issue),
        patch("mlflow.genai.discovery.pipeline._annotate_issue_traces"),
    ):
        discover_issues(
            traces=traces,
            experiment_id="0",
            categories=["hallucination", "tool_error"],
        )

    mock_summarize.assert_called_once()
    call_kwargs = mock_summarize.call_args.kwargs
    assert call_kwargs["categories"] == ["hallucination", "tool_error"]


def test_discover_issues_with_mixed_session_traces(make_trace):

    traces = [
        make_trace(session_id="session-1"),
        make_trace(session_id="session-1"),
        make_trace(session_id=None),
        make_trace(session_id=None),
    ]

    calls = MagicMock()
    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer", calls.verify),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            calls.evaluate,
        ),
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ),
    ):
        calls.evaluate.return_value = _triage_eval()
        result = discover_issues(
            traces=traces,
        )

    assert result is not None
    assert result.total_traces_analyzed == 4

    # Both judges are verified, each on a sample it will judge, before either evaluation runs.
    assert [c[0] for c in calls.mock_calls] == ["verify", "verify", "evaluate", "evaluate"]
    conversation_check, trace_check = calls.verify.call_args_list
    assert all(get_session_id(t) is not None for t in conversation_check.kwargs["session"])
    assert "conversation" in conversation_check.args[0].template_variables
    assert trace_check.kwargs["session"] is None
    assert get_session_id(trace_check.args[1]) is None
    assert "conversation" not in trace_check.args[0].template_variables


def test_discover_issues_judges_traces_without_a_session_on_their_own(make_trace):
    # Evaluation hands a conversation-level judge only the traces that have a session, so the
    # rest go to the trace-level judge, under the same name so triage reads both verdicts.
    in_session = [make_trace(session_id="session-1"), make_trace(session_id="session-1")]
    alone = [make_trace(session_id=None), make_trace(session_id=None)]

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(),
        ) as mock_evaluate,
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ) as mock_extract,
    ):
        discover_issues(traces=in_session + alone)

    assert mock_evaluate.call_count == 2
    conversation_call, trace_call = mock_evaluate.call_args_list
    assert conversation_call.kwargs["data"] == in_session
    assert trace_call.kwargs["data"] == alone
    (conversation_judge,) = conversation_call.kwargs["scorers"]
    (trace_judge,) = trace_call.kwargs["scorers"]
    assert "conversation" in conversation_judge.template_variables
    assert "conversation" not in trace_judge.template_variables
    assert conversation_judge.name == trace_judge.name == DEFAULT_SCORER_NAME
    # Every trace is read for a verdict, whichever judge gave it.
    assert len(mock_extract.call_args.args[0]) == 4


@pytest.mark.parametrize("session_ids", [["session-1", "session-1"], [None, None]])
def test_discover_issues_runs_one_judge_when_traces_agree_on_sessions(make_trace, session_ids):
    traces = [make_trace(session_id=session_id) for session_id in session_ids]

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(),
        ) as mock_evaluate,
        patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ),
    ):
        discover_issues(traces=traces)

    mock_evaluate.assert_called_once()
    assert mock_evaluate.call_args.kwargs["data"] == traces


def test_annotate_traces_leaves_a_trace_without_a_session_unscoped():
    # In a run that mixes sessions with standalone traces, a standalone trace is annotated on its
    # own, with no session ID, rather than under one made from its trace ID.
    issues = [_make_issue(name="Wrong refund policy", description="desc", root_causes=["c"])]
    issue_trace_ids = {issues[0].issue_id: ["trace-1", "trace-alone"]}
    rationale_map = {"trace-1": "Promised a refund", "trace-alone": "Also promised one"}

    with (
        patch(
            "mlflow.genai.discovery.pipeline._call_llm",
            return_value=_make_litellm_response("Annotation."),
        ),
        patch("mlflow.genai.discovery.pipeline.mlflow.log_issue") as mock_log_issue,
    ):
        _annotate_issue_traces(
            issues,
            issue_trace_ids,
            rationale_map,
            {},
            "openai:/gpt-5-mini",
            trace_to_session={"trace-1": "session-A"},
            session_first_trace={"session-A": "trace-1", "trace-alone": "trace-alone"},
        )

    metadata_by_trace = {
        c.kwargs["trace_id"]: c.kwargs["metadata"] for c in mock_log_issue.call_args_list
    }
    assert metadata_by_trace == {
        "trace-1": {"mlflow.trace.session": "session-A"},
        "trace-alone": None,
    }


def test_discover_issues_counts_and_reports_a_failing_trace_without_a_session(make_trace):
    # A mixed run evaluates twice. The second evaluation's judge cost must be counted, and a trace
    # it fails must reach analysis and annotation, without a session made up for it.
    from mlflow.tracing.constant import AssessmentMetadataKey

    with mlflow.start_run() as run:
        triage_run_id = run.info.run_id

    def verdict(trace, passed, cost):
        trace.info.assessments = [
            Feedback(
                name=DEFAULT_SCORER_NAME,
                value={"passed": passed, "categories": "correctness"},
                source=AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE),
                trace_id=trace.info.trace_id,
                rationale="Promised an unconditional refund" if passed == "false" else "Fine",
                metadata={
                    AssessmentMetadataKey.SOURCE_RUN_ID: triage_run_id,
                    AssessmentMetadataKey.JUDGE_COST: cost,
                },
            )
        ]
        return trace

    first_turn = verdict(make_trace(session_id="session-1"), "true", 0.01)
    second_turn = make_trace(session_id="session-1")
    alone = verdict(make_trace(session_id=None), "false", 0.02)
    traces = [first_turn, second_turn, alone]
    issue = _make_issue(name="Wrong refund policy", description="Promises refunds")
    summary = _IdentifiedIssue(
        name="Wrong refund policy",
        description="Promises refunds",
        root_cause="Ignores the retrieved policy",
        example_indices=[0],
        severity="high",
        categories=["correctness"],
        category_rationale="",
    )

    with (
        patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.genai.evaluate",
            return_value=_triage_eval(triage_run_id),
        ) as mock_evaluate,
        patch("mlflow.genai.discovery.pipeline.mlflow.get_trace", side_effect=traces),
        patch("mlflow.genai.discovery.pipeline.extract_failure_labels", return_value=(["l"], [0])),
        patch("mlflow.genai.discovery.pipeline.cluster_by_llm", return_value=[[0]]),
        patch("mlflow.genai.discovery.pipeline.summarize_cluster", return_value=summary),
        patch("mlflow.tracing.client.TracingClient._create_issue", return_value=issue),
        patch("mlflow.genai.discovery.pipeline._annotate_issue_traces") as mock_annotate,
    ):
        result = discover_issues(traces=traces, experiment_id="0")

    assert mock_evaluate.call_count == 2
    assert result.total_cost_usd == pytest.approx(0.03)
    assert [i.name for i in result.issues] == ["Wrong refund policy"]
    issue_trace_ids = mock_annotate.call_args.args[1]
    assert issue_trace_ids == {issue.issue_id: [alone.info.trace_id]}
    trace_to_session = mock_annotate.call_args.kwargs["trace_to_session"]
    assert alone.info.trace_id not in trace_to_session
    assert trace_to_session[first_turn.info.trace_id] == "session-1"


def _make_dedup_response(
    groups: list[list[int]],
    names: list[str] | None = None,
    descriptions: list[str] | None = None,
    root_causes: list[str] | None = None,
):
    group_objects = [
        {
            "indices": indices,
            "name": names[i] if names and i < len(names) else "Issue: Merged issue",
            "description": descriptions[i]
            if descriptions and i < len(descriptions)
            else "Merged description",
            "root_cause": root_causes[i]
            if root_causes and i < len(root_causes)
            else "Merged root cause",
        }
        for i, indices in enumerate(groups)
    ]
    return _make_litellm_response(json.dumps({"groups": group_objects}))


def test_dedup_issues_empty():
    assert _dedup_issues([]) == []


def test_dedup_issues_single():
    issue = create_identified_issue()
    result = _dedup_issues([issue])
    assert result == [issue]


def test_dedup_issues_similar_issues_merged():
    issue1 = create_identified_issue(
        example_indices=[0], severity="low", categories=["correctness"]
    )
    issue2 = create_identified_issue(example_indices=[1], severity="high", categories=["latency"])
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm",
        return_value=_make_dedup_response([[0, 1]]),
    ):
        result = _dedup_issues([issue1, issue2])
    assert len(result) == 1
    assert set(result[0].example_indices) == {0, 1}
    assert result[0].severity == "high"
    assert result[0].categories == ["correctness", "latency"]
    # LLM-generated consolidated fields are applied
    assert result[0].name == "Issue: Merged issue"
    assert result[0].description == "Merged description"
    assert result[0].root_cause == "Merged root cause"


def test_dedup_issues_consolidated_fields_from_llm():
    issue1 = create_identified_issue(name="Issue: Foo", description="desc 1", root_cause="rc 1")
    issue2 = create_identified_issue(name="Issue: Bar", description="desc 2", root_cause="rc 2")
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm",
        return_value=_make_dedup_response(
            [[0, 1]],
            names=["Issue: Consolidated name"],
            descriptions=["Unified description"],
            root_causes=["Common root cause"],
        ),
    ):
        result = _dedup_issues([issue1, issue2])
    assert len(result) == 1
    assert result[0].name == "Issue: Consolidated name"
    assert result[0].description == "Unified description"
    assert result[0].root_cause == "Common root cause"


def test_dedup_issues_dissimilar_issues_not_merged():
    issue1 = create_identified_issue(example_indices=[0])
    issue2 = create_identified_issue(example_indices=[1])
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm",
        return_value=_make_dedup_response([]),
    ):
        result = _dedup_issues([issue1, issue2])
    assert len(result) == 2


@pytest.mark.parametrize(
    "indices",
    [[], [0], [0, 3], [0, -1], [-4, 0], [0, 0], [0, 1, 1]],
    ids=["empty", "singleton", "out-of-range", "negative", "below-range", "self-merge", "repeated"],
)
def test_dedup_issues_invalid_group_preserves_issues(indices):
    issues = [create_identified_issue(name=f"Issue: {i}", example_indices=[i]) for i in range(3)]
    original = [issue.model_dump() for issue in issues]
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm",
        return_value=_make_dedup_response([indices]),
    ) as mock_call:
        result = _dedup_issues(issues)

    assert [issue.model_dump() for issue in result] == original
    mock_call.assert_called_once()


@pytest.mark.parametrize("invalid_indices", [[0, 1, 4], [0, 1, -1], [0, 1, 1]])
@pytest.mark.parametrize("invalid_first", [True, False])
def test_dedup_issues_skips_invalid_group_and_merges_valid_group(invalid_indices, invalid_first):
    issues = [create_identified_issue(name=f"Issue: {i}", example_indices=[i]) for i in range(4)]
    original = [issue.model_dump() for issue in issues]
    groups = [invalid_indices, [2, 3]] if invalid_first else [[2, 3], invalid_indices]
    names = (
        ["Issue: Invalid", "Issue: Valid"] if invalid_first else ["Issue: Valid", "Issue: Invalid"]
    )
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm",
        return_value=_make_dedup_response(groups, names=names),
    ) as mock_call:
        result = _dedup_issues(issues)

    assert len(result) == 3
    assert [issue.model_dump() for issue in result[:2]] == original[:2]
    assert result[2].name == "Issue: Valid"
    assert result[2].description == "Merged description"
    assert result[2].root_cause == "Merged root cause"
    assert set(result[2].example_indices) == {2, 3}
    mock_call.assert_called_once()


@pytest.mark.parametrize("invalid_first", [True, False], ids=["invalid-first", "invalid-last"])
def test_dedup_issues_invalid_group_cannot_overwrite_valid_merge(invalid_first):
    issues = [create_identified_issue(name=f"Issue: {i}", example_indices=[i]) for i in range(3)]
    untouched = issues[2].model_dump()
    groups = [[0, 2, 3], [0, 1]] if invalid_first else [[0, 1], [0, 2, 3]]
    names = (
        ["Issue: Invalid", "Issue: Valid"] if invalid_first else ["Issue: Valid", "Issue: Invalid"]
    )
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm",
        return_value=_make_dedup_response(
            groups, names=names, descriptions=names, root_causes=names
        ),
    ) as mock_call:
        result = _dedup_issues(issues)

    assert len(result) == 2
    assert set(result[0].example_indices) == {0, 1}
    assert result[0].name == "Issue: Valid"
    assert result[0].description == "Issue: Valid"
    assert result[0].root_cause == "Issue: Valid"
    assert result[1].model_dump() == untouched
    mock_call.assert_called_once()


def test_dedup_issues_merges_example_indices_deduped():
    issue1 = create_identified_issue(example_indices=[0, 1])
    issue2 = create_identified_issue(example_indices=[1, 2])
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm",
        return_value=_make_dedup_response([[0, 1]]),
    ):
        result = _dedup_issues([issue1, issue2])
    assert len(result) == 1
    assert set(result[0].example_indices) == {0, 1, 2}


def test_dedup_issues_categories_preserve_order_and_uniqueness():
    issue1 = create_identified_issue(categories=["correctness", "latency"])
    issue2 = create_identified_issue(categories=["latency", "hallucination"])
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm",
        return_value=_make_dedup_response([[0, 1]]),
    ):
        result = _dedup_issues([issue1, issue2])
    assert len(result) == 1
    assert result[0].categories == ["correctness", "latency", "hallucination"]


def test_dedup_issues_overlapping_groups_merged_transitively():
    issue0 = create_identified_issue(example_indices=[0], severity="low")
    issue1 = create_identified_issue(example_indices=[1], severity="medium")
    issue2 = create_identified_issue(example_indices=[2], severity="high")
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm",
        return_value=_make_dedup_response([[0, 1], [1, 2]]),
    ):
        result = _dedup_issues([issue0, issue1, issue2])
    assert len(result) == 1
    assert set(result[0].example_indices) == {0, 1, 2}
    assert result[0].severity == "high"


def test_dedup_issues_llm_failure_returns_original():
    issues = [create_identified_issue(example_indices=[i]) for i in range(3)]
    with patch("mlflow.genai.discovery.pipeline._call_llm", side_effect=Exception("API error")):
        result = _dedup_issues(issues)
    assert result == issues


# ---- structured evidence on annotations ----


def _evidence_trace():
    import mlflow as _mlflow
    from mlflow.entities.span import SpanType

    @_mlflow.trace(name="agent", span_type=SpanType.AGENT)
    def _run():
        with _mlflow.start_span(name="retrieve", span_type=SpanType.RETRIEVER) as span:
            span.set_outputs({"documents": []})
        with _mlflow.start_span(name="generate", span_type=SpanType.LLM) as span:
            span.set_outputs({"text": "You have 45 days."})
        return "You have 45 days."

    _run()
    return _mlflow.get_trace(_mlflow.get_last_active_trace_id())


def test_annotate_traces_stores_a_span_anchored_walkthrough():
    trace = _evidence_trace()
    retrieve = next(s.span_id for s in trace.data.spans if s.name == "retrieve")
    issues = [
        _make_issue(
            name="Answers from an empty context",
            description="The agent answers when retrieval returned nothing",
            root_causes=["retrieve_documents returns no documents"],
        )
    ]
    generated = json.dumps({
        "summary": "Retrieval returned nothing and the agent answered anyway.",
        "steps": [
            {
                "span_id": retrieve,
                "text": "Retrieval returned 0 documents for the refund question.",
                "highlights": ["0 documents"],
                "highlight_tone": "error",
            }
        ],
        "primary_span_id": retrieve,
    })

    with (
        patch(
            "mlflow.genai.discovery.evidence._call_llm",
            return_value=_make_litellm_response(generated),
        ),
        patch("mlflow.genai.discovery.pipeline.mlflow.log_issue") as mock_log_issue,
    ):
        _annotate_issue_traces(
            issues,
            {issues[0].issue_id: [trace.info.trace_id]},
            {trace.info.trace_id: "answered from an empty context"},
            {trace.info.trace_id: trace},
            "openai:/gpt-5-mini",
        )

    evidence = mock_log_issue.call_args.kwargs["evidence"]
    assert evidence is not None
    assert [step.span_id for step in evidence.steps] == [retrieve]
    assert evidence.primary_span_id == retrieve
    # The summary doubles as the rationale, so a reader without the schema still sees it.
    assert mock_log_issue.call_args.kwargs["rationale"] == evidence.summary


def test_annotate_traces_falls_back_to_prose_when_evidence_generation_fails():
    trace = _evidence_trace()
    issues = [
        _make_issue(
            name="Answers from an empty context",
            description="The agent answers when retrieval returned nothing",
            root_causes=["retrieve_documents returns no documents"],
        )
    ]

    with (
        patch(
            "mlflow.genai.discovery.evidence._call_llm",
            side_effect=Exception("evidence model unavailable"),
        ),
        patch(
            "mlflow.genai.discovery.pipeline._call_llm",
            return_value=_make_litellm_response("The agent answered from an empty context."),
        ),
        patch("mlflow.genai.discovery.pipeline.mlflow.log_issue") as mock_log_issue,
    ):
        _annotate_issue_traces(
            issues,
            {issues[0].issue_id: [trace.info.trace_id]},
            {trace.info.trace_id: "answered from an empty context"},
            {trace.info.trace_id: trace},
            "openai:/gpt-5-mini",
        )

    # The finding is still recorded; only its navigability is lost.
    mock_log_issue.assert_called_once()
    assert mock_log_issue.call_args.kwargs["evidence"] is None
    assert "empty context" in mock_log_issue.call_args.kwargs["rationale"]


def test_evidence_the_store_refuses_still_records_the_issue_reference():
    # Reported in review. Nothing bounds how many steps the generator emits, so evidence that
    # passes validation can still overflow the 65,535-byte assessment metadata column. A single
    # `except` around `log_issue` dropped the entire reference, so the trace stopped showing the
    # issue at all -- strictly worse than showing it without the span-anchored walkthrough.
    from mlflow.entities.issue_evidence import IssueEvidence, IssueEvidenceStep
    from mlflow.exceptions import MlflowException

    oversized = IssueEvidence(
        summary="Retrieval returned nothing and the agent answered anyway.",
        steps=[
            IssueEvidenceStep(
                span_id=f"span{index:04d}",
                text="x" * 900,
                highlights=["x" * 20],
                highlight_tone="error",
            )
            for index in range(80)
        ],
    )
    issues = [_make_issue(name="Refund falsely confirmed")]
    issue_trace_ids = {issues[0].issue_id: ["t1"]}

    def reject_evidence(**kwargs):
        if kwargs.get("evidence") is not None:
            raise MlflowException.invalid_parameter_value("exceeds the 65535-byte limit")

    with (
        patch("mlflow.genai.discovery.pipeline.format_trace_content", return_value="content"),
        patch(
            "mlflow.genai.discovery.pipeline.generate_trace_evidence",
            return_value=(oversized, "Retrieval returned nothing."),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.log_issue", side_effect=reject_evidence
        ) as mock_log_issue,
    ):
        _annotate_issue_traces(
            issues, issue_trace_ids, {"t1": "triage said so"}, {"t1": MagicMock()}, DEFAULT_MODEL
        )

    # Attempted with the walkthrough, then retried without it rather than giving up.
    assert mock_log_issue.call_count == 2
    assert mock_log_issue.call_args_list[0].kwargs["evidence"] is oversized
    retry = mock_log_issue.call_args_list[1].kwargs
    assert retry["evidence"] is None
    # The prose the generator produced is kept, so the reference still explains itself.
    assert retry["rationale"] == "Retrieval returned nothing."
    assert retry["issue_id"] == issues[0].issue_id


def test_a_reference_that_cannot_be_stored_at_all_is_given_up_on_quietly():
    # The retry must not turn one unstorable reference into an endless pair of failures.
    issues = [_make_issue(name="Refund falsely confirmed")]

    with (
        patch("mlflow.genai.discovery.pipeline.format_trace_content", return_value="content"),
        patch(
            "mlflow.genai.discovery.pipeline.generate_trace_evidence",
            return_value=(None, "prose only"),
        ),
        patch(
            "mlflow.genai.discovery.pipeline.mlflow.log_issue",
            side_effect=Exception("store is down"),
        ) as mock_log_issue,
    ):
        _annotate_issue_traces(
            issues,
            {issues[0].issue_id: ["t1"]},
            {"t1": "triage"},
            {"t1": MagicMock()},
            DEFAULT_MODEL,
        )

    # No evidence to drop, so there is nothing to retry: one attempt, no exception escaping.
    mock_log_issue.assert_called_once()


def test_an_issue_of_unknown_severity_does_not_break_the_final_sort():
    # Reported in review. An issue matched onto one already in the store carries that row's
    # severity, and the column is nullable -- so one untyped row raised TypeError from this
    # sort. It runs after every database write but before evidence annotation, so the run
    # published its issues and then lost all of their trace annotations.
    from mlflow.entities.issue import Issue, IssueSeverity, IssueStatus
    from mlflow.genai.discovery.pipeline import _severity_sort_key

    def _issue(issue_id, severity):
        return Issue(
            issue_id=issue_id,
            experiment_id="1",
            name=issue_id,
            description="d",
            status=IssueStatus.PENDING,
            severity=severity,
            created_timestamp=1,
            last_updated_timestamp=1,
        )

    # Mixed types on purpose: a newly created issue carries the enum, a row read back from
    # the store carries a plain string, and this list holds both after matching.
    issues = [
        _issue("unknown", None),
        _issue("low", "low"),
        _issue("high", IssueSeverity.HIGH),
        _issue("medium", "medium"),
    ]

    issues.sort(key=_severity_sort_key, reverse=True)

    # Ordered by severity, not alphabetically. Before the fix a plain string fell back to
    # `str` comparison, which put "high" below "low" and the most severe issues last.
    assert [issue.issue_id for issue in issues] == ["high", "medium", "low", "unknown"]


def test_only_unknown_severities_still_sort():
    from mlflow.entities.issue import Issue, IssueStatus
    from mlflow.genai.discovery.pipeline import _severity_sort_key

    issues = [
        Issue(
            issue_id=f"iss-{index}",
            experiment_id="1",
            name="n",
            description="d",
            status=IssueStatus.PENDING,
            severity=None,
            created_timestamp=1,
            last_updated_timestamp=1,
        )
        for index in range(3)
    ]

    # Two unknowns compare against each other, which is where a naive sentinel would raise.
    issues.sort(key=_severity_sort_key, reverse=True)
    assert len(issues) == 3


def test_build_issue_discovery_scorer_attributes_its_gateway_usage_to_issue_detection():
    scorer = build_issue_discovery_scorer(model="gateway:/my-endpoint")

    assert scorer._gateway_caller == GatewayCaller.ISSUE_DETECTION


def test_annotate_traces_attributes_llm_calls_to_issue_detection():
    issues = [_make_issue(name="Slow responses", description="Too slow", root_causes=["Queries"])]

    with (
        patch(
            "mlflow.genai.discovery.pipeline._call_llm",
            return_value=_make_litellm_response("This trace is slow."),
        ) as mock_call,
        patch("mlflow.genai.discovery.pipeline.mlflow.log_issue"),
    ):
        _annotate_issue_traces(
            issues, {issues[0].issue_id: ["trace-1"]}, {"trace-1": "slow"}, {}, "gateway:/my-ep"
        )

    assert mock_call.call_args.kwargs["gateway_caller"] == GatewayCaller.ISSUE_DETECTION


def test_dedup_issues_attributes_llm_calls_to_issue_detection():
    with patch(
        "mlflow.genai.discovery.pipeline._call_llm", return_value=_make_dedup_response([[0, 1]])
    ) as mock_call:
        _dedup_issues([create_identified_issue(), create_identified_issue()])

    assert mock_call.call_args.kwargs["gateway_caller"] == GatewayCaller.ISSUE_DETECTION


def test_generate_trace_evidence_attributes_llm_calls_to_issue_detection():
    from mlflow.genai.discovery.evidence import generate_trace_evidence

    trace = _evidence_trace()
    retrieve = next(s.span_id for s in trace.data.spans if s.name == "retrieve")
    generated = json.dumps({
        "summary": "Retrieval returned nothing and the agent answered anyway.",
        "steps": [
            {
                "span_id": retrieve,
                "text": "Retrieval returned 0 documents.",
                "highlights": ["0 documents"],
                "highlight_tone": "error",
            }
        ],
        "primary_span_id": retrieve,
    })

    with patch(
        "mlflow.genai.discovery.evidence._call_llm",
        return_value=_make_litellm_response(generated),
    ) as mock_call:
        generate_trace_evidence(
            issue_name="Answers from an empty context",
            issue_description="The agent answers when retrieval returned nothing",
            root_causes="retrieve_documents returns no documents",
            trace=trace,
            trace_content="agent > retrieve > generate",
            triage_rationale="Answered without documents",
            categories=None,
            model="gateway:/my-endpoint",
        )

    assert mock_call.call_args.kwargs["gateway_caller"] == GatewayCaller.ISSUE_DETECTION
