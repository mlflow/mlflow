import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import pytest
from opentelemetry import trace as trace_api
from sqlalchemy import literal, select, union_all
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Query

from mlflow.entities import (
    Assessment,
    AssessmentSource,
    AssessmentSourceType,
    Expectation,
    Feedback,
    trace_location,
)
from mlflow.entities.assessment import AssessmentError
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_metrics import (
    AggregationType,
    MetricAggregation,
    MetricViewType,
)
from mlflow.entities.trace_status import TraceStatus
from mlflow.exceptions import MlflowException
from mlflow.genai.judges import CategoricalRating
from mlflow.store.db import db_types
from mlflow.store.tracking.dbmodels.models import SqlSpan, SqlTraceInfo, SqlTraceMetadata
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.utils.sql_trace_metrics_postgres import (
    _apply_postgres_trace_first_span_query,
)
from mlflow.store.tracking.utils.sql_trace_metrics_utils import (
    _apply_filters,
    _partition_span_metric_filters,
    get_time_bucket_expression,
    query_metrics,
    validate_query_trace_metrics_params,
)
from mlflow.tracing.constant import (
    AssessmentMetricDimensionKey,
    AssessmentMetricKey,
    CostKey,
    SpanAttributeKey,
    SpanMetricDimensionKey,
    SpanMetricKey,
    TokenUsageKey,
    TraceMetadataKey,
    TraceMetricDimensionKey,
    TraceMetricKey,
    TraceTagKey,
)
from mlflow.utils.time import get_current_time_millis

from tests.store.tracking.sqlalchemy_store.conftest import create_test_span

pytestmark = pytest.mark.notrackingurimock


def _postgres_span_bucket_boundary_query(time_interval_seconds):
    bucket_ns = time_interval_seconds * 1_000_000_000
    timestamps = {-(2**63), -1, 0, 1, 2**63 - 1}
    for multiplier in [-2, -1, 1, 2, 1_750_000_000 // time_interval_seconds]:
        boundary = multiplier * bucket_ns
        timestamps.update(
            value for value in [boundary - 1, boundary, boundary + 1] if -(2**63) <= value < 2**63
        )
    timestamps = sorted(timestamps)
    spans = union_all(
        *(select(literal(value).label("start_time_unix_nano")) for value in timestamps)
    ).cte("spans")
    expression = get_time_bucket_expression(
        MetricViewType.SPANS, time_interval_seconds, db_types.POSTGRES
    )
    query = (
        select(SqlSpan.start_time_unix_nano, expression)
        .add_cte(spans)
        .order_by(SqlSpan.start_time_unix_nano)
    )
    expected = [
        (value, (value // bucket_ns) * time_interval_seconds * 1000) for value in timestamps
    ]
    return query, expected


def test_postgres_span_time_buckets_use_exact_quotient():
    query, _ = _postgres_span_bucket_boundary_query(86400)
    statement = str(
        query.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
    )
    assert "div(spans.start_time_unix_nano, 86400000000000)" in statement
    assert "mod(spans.start_time_unix_nano, 86400000000000)" in statement
    assert " / " not in statement


@pytest.mark.parametrize("time_interval_seconds", [1, 60, 86400, 10_000_000_000])
def test_postgres_span_time_bucket_boundaries(store, time_interval_seconds):
    if store.db_type != db_types.POSTGRES:
        pytest.skip("PostgreSQL-specific exact span bucketing")
    query, expected = _postgres_span_bucket_boundary_query(time_interval_seconds)
    with store.ManagedSessionMaker() as session:
        assert [tuple(row) for row in session.execute(query)] == expected


def test_postgres_span_query_materializes_trace_filters_before_span_join(
    store: SqlAlchemyStore,
):
    with store.ManagedSessionMaker() as session:
        trace_filters, span_filters = _partition_span_metric_filters([
            "trace.status = 'OK'",
            "span.status = 'ERROR'",
        ])
        query = _apply_filters(
            store.trace_store._trace_query(session), trace_filters, MetricViewType.SPANS
        )
        query = _apply_postgres_trace_first_span_query(query)
        query = _apply_filters(query, span_filters, MetricViewType.SPANS)
        statement = str(query.statement.compile(dialect=postgresql.dialect()))

    join_position = statement.index("FROM spans JOIN metric_trace_ids")
    assert "WITH metric_trace_ids AS MATERIALIZED" in statement
    assert statement.index("trace_info.status") < join_position
    assert statement.index("WHERE spans.status") > join_position


@pytest.mark.parametrize(
    ("metric_name", "aggregations", "filter_fragment", "uses_trace_cte"),
    [
        (
            SpanMetricKey.SPAN_COUNT,
            [MetricAggregation(aggregation_type=AggregationType.COUNT)],
            "trace_info.timestamp_ms >= 1000",
            True,
        ),
        (
            SpanMetricKey.TOTAL_COST,
            [MetricAggregation(aggregation_type=AggregationType.SUM)],
            "spans.start_time_unix_nano >= 1000000000",
            False,
        ),
    ],
)
def test_postgres_span_time_range_uses_metric_authoritative_timestamp(
    store: SqlAlchemyStore,
    monkeypatch: pytest.MonkeyPatch,
    metric_name: str,
    aggregations: list[MetricAggregation],
    filter_fragment: str,
    uses_trace_cte: bool,
):
    statements = []

    def capture_statement(query):
        statements.append(
            str(
                query.statement.compile(
                    dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
                )
            )
        )
        return []

    monkeypatch.setattr(Query, "all", capture_statement)
    with store.ManagedSessionMaker() as session:
        query_metrics(
            view_type=MetricViewType.SPANS,
            db_type=db_types.POSTGRES,
            query=store.trace_store._trace_query(session).filter(SqlTraceInfo.experiment_id == 7),
            metric_name=metric_name,
            aggregations=aggregations,
            dimensions=None,
            filters=None if uses_trace_cte else ["span.status = 'ERROR'"],
            time_interval_seconds=None,
            max_results=1000,
            time_ranges_ms=[(1000, 2000)],
            accessible_experiment_ids=[7],
        )

    statement = statements[0]
    filter_position = statement.index(filter_fragment)
    if uses_trace_cte:
        join_position = statement.index("FROM spans JOIN metric_trace_ids")
        assert filter_position < join_position
    else:
        assert "metric_trace_ids" not in statement
        assert "FROM spans" in statement
        assert "spans.experiment_id IN (7)" in statement
        assert "spans.status = 'ERROR'" in statement


def test_postgres_span_cost_trace_filter_keeps_materialized_trace_ids(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch
):
    statements = []

    def capture_statement(query):
        statements.append(
            str(
                query.statement.compile(
                    dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
                )
            )
        )
        return []

    monkeypatch.setattr(Query, "all", capture_statement)
    with store.ManagedSessionMaker() as session:
        query_metrics(
            view_type=MetricViewType.SPANS,
            db_type=db_types.POSTGRES,
            query=store.trace_store._trace_query(session).filter(SqlTraceInfo.experiment_id == 7),
            metric_name=SpanMetricKey.TOTAL_COST,
            aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
            dimensions=None,
            filters=["trace.status = 'OK'"],
            time_interval_seconds=None,
            max_results=1000,
            time_ranges_ms=[(1000, 2000)],
            accessible_experiment_ids=[7],
        )

    statement = statements[0]
    join_position = statement.index("FROM spans JOIN metric_trace_ids")
    assert "WITH metric_trace_ids AS MATERIALIZED" in statement
    assert statement.index("trace_info.experiment_id = 7") < join_position
    assert statement.index("trace_info.status = 'OK'") < join_position
    assert statement.index("spans.start_time_unix_nano >= 1000000000") > join_position


@pytest.mark.parametrize(
    ("metric_name", "column_name"),
    [
        (SpanMetricKey.INPUT_COST, "input_cost"),
        (SpanMetricKey.OUTPUT_COST, "output_cost"),
        (SpanMetricKey.TOTAL_COST, "total_cost"),
    ],
)
def test_postgres_span_cost_query_filters_null_metric_values(
    store: SqlAlchemyStore,
    monkeypatch: pytest.MonkeyPatch,
    metric_name: str,
    column_name: str,
):
    statements = []

    def capture_statement(query):
        statements.append(str(query.statement.compile(dialect=postgresql.dialect())))
        return []

    monkeypatch.setattr(Query, "all", capture_statement)
    with store.ManagedSessionMaker() as session:
        query_metrics(
            view_type=MetricViewType.SPANS,
            db_type=db_types.POSTGRES,
            query=store.trace_store._trace_query(session),
            metric_name=metric_name,
            aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
            dimensions=None,
            filters=None,
            time_interval_seconds=None,
            max_results=100,
            accessible_experiment_ids=[7],
        )

    assert len(statements) == 1
    assert f"spans.{column_name} IS NOT NULL" in statements[0]


def test_query_trace_metrics_counts_otel_tool_spans(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("otel_tool_metrics")
    store.log_spans(
        experiment_id,
        [
            create_test_span(
                "tr-otel-tools",
                name="tool_execution",
                span_id=1,
                span_type=None,
                attributes={"gen_ai.operation.name": "execute_tool"},
            ),
            create_test_span(
                "tr-otel-tools",
                name="model_call",
                span_id=2,
                parent_id=1,
                span_type=None,
                attributes={"gen_ai.operation.name": "chat"},
            ),
        ],
    )

    result = store.query_trace_metrics(
        experiment_ids=[experiment_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["span.type = 'TOOL'"],
        dimensions=[SpanMetricDimensionKey.SPAN_NAME],
    )

    assert len(result) == 1
    assert result[0].dimensions == {SpanMetricDimensionKey.SPAN_NAME: "tool_execution"}
    assert result[0].values == {"COUNT": 1}


def test_query_trace_metrics_count_no_dimensions(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_count_no_dimensions")

    for i in range(5):
        trace_info = TraceInfo(
            trace_id=f"trace{i}",
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100 + i * 10,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {},
        "values": {"COUNT": 5},
    }


def test_query_trace_metrics_session_count_no_dimensions(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_session_count_no_dimensions")

    traces_data = [
        ("trace1", "session-a"),
        ("trace2", "session-a"),
        ("trace3", "session-b"),
        ("trace4", "session-c"),
        ("trace5", None),
    ]

    for trace_id, session_id in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
            trace_metadata={TraceMetadataKey.TRACE_SESSION: session_id}
            if session_id is not None
            else {},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.SESSION_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.SESSION_COUNT,
        "dimensions": {},
        "values": {"COUNT": 3},
    }


def test_query_trace_metrics_session_count_with_trace_metadata_filter_on_other_key(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("test_session_count_with_trace_metadata_filter_on_other_key")

    traces_data = [
        ("trace1", "session-a", "run-1"),
        ("trace2", "session-a", "run-1"),
        ("trace3", "session-b", "run-1"),
        ("trace4", "session-c", "run-2"),
        ("trace5", None, "run-1"),
    ]

    for trace_id, session_id, source_run_id in traces_data:
        trace_metadata = {TraceMetadataKey.SOURCE_RUN: source_run_id}
        if session_id is not None:
            trace_metadata[TraceMetadataKey.TRACE_SESSION] = session_id

        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
            trace_metadata=trace_metadata,
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.SESSION_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=[f"trace.metadata.`{TraceMetadataKey.SOURCE_RUN}` = 'run-1'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.SESSION_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


@pytest.mark.parametrize(
    ("metadata_key", "matching_value", "other_value"),
    [
        (
            TraceMetadataKey.TOKEN_USAGE,
            {TokenUsageKey.TOTAL_TOKENS: 10},
            {TokenUsageKey.TOTAL_TOKENS: 20},
        ),
        (
            TraceMetadataKey.COST,
            {CostKey.TOTAL_COST: 0.1},
            {CostKey.TOTAL_COST: 0.2},
        ),
    ],
)
@pytest.mark.parametrize(
    ("view_type", "metric_name"),
    [
        (MetricViewType.TRACES, TraceMetricKey.TRACE_COUNT),
        (MetricViewType.ASSESSMENTS, AssessmentMetricKey.ASSESSMENT_COUNT),
    ],
)
def test_query_trace_metrics_filters_promoted_metadata(
    store: SqlAlchemyStore,
    metadata_key: str,
    matching_value: dict[str, int | float],
    other_value: dict[str, int | float],
    view_type: MetricViewType,
    metric_name: str,
):
    exp_id = store.create_experiment(f"filter-promoted-metadata-{uuid.uuid4()}")
    for trace_id, metadata_value in (("matching", matching_value), ("other", other_value)):
        store.start_trace(
            TraceInfo(
                trace_id=trace_id,
                trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
                request_time=get_current_time_millis(),
                execution_duration=100,
                state=TraceStatus.OK,
                trace_metadata={metadata_key: json.dumps(metadata_value)},
            )
        )
        store.create_assessment(
            Feedback(
                trace_id=trace_id,
                name="quality",
                value=True,
                source=AssessmentSource(
                    source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
                ),
            )
        )

    with store.ManagedSessionMaker() as session:
        assert (
            session.query(SqlTraceMetadata).filter(SqlTraceMetadata.key == metadata_key).count()
            == 0
        )

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=view_type,
        metric_name=metric_name,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=[f"trace.metadata.`{metadata_key}` = '{json.dumps(matching_value)}'"],
    )

    assert len(result) == 1
    assert result[0].values == {"COUNT": 1}


def test_query_trace_metrics_count_by_status(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_count_by_status")

    traces_data = [
        ("trace1", TraceStatus.OK),
        ("trace2", TraceStatus.OK),
        ("trace3", TraceStatus.OK),
        ("trace4", TraceStatus.ERROR),
        ("trace5", TraceStatus.ERROR),
    ]

    for trace_id, status in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=status,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[TraceMetricDimensionKey.TRACE_STATUS],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {TraceMetricDimensionKey.TRACE_STATUS: "ERROR"},
        "values": {"COUNT": 2},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {TraceMetricDimensionKey.TRACE_STATUS: "OK"},
        "values": {"COUNT": 3},
    }


def test_query_trace_metrics_count_by_name(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_count_by_name")

    traces_data = [
        ("trace1", "workflow_a"),
        ("trace2", "workflow_a"),
        ("trace3", "workflow_a"),
        ("trace4", "workflow_b"),
        ("trace5", "workflow_b"),
    ]

    for trace_id, name in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: name},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": {"COUNT": 3},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_b"},
        "values": {"COUNT": 2},
    }


def test_query_trace_metrics_count_by_custom_tag(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_count_by_custom_tag")
    tag_key = "deployment.region:primary"
    next_day = 86_400_000
    for index, (timestamp, status, tags) in enumerate([
        (100, TraceStatus.OK, {tag_key: "west", "tier": "prod"}),
        (200, TraceStatus.OK, {tag_key: "west", "tier": "prod"}),
        (300, TraceStatus.ERROR, {tag_key: "east", "tier": "test"}),
        (next_day + 100, TraceStatus.OK, {tag_key: "east"}),
        (next_day + 200, TraceStatus.OK, {"tier": "prod"}),
    ]):
        store.start_trace(
            TraceInfo(
                trace_id=f"tag-trace-{index}",
                trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
                request_time=timestamp,
                execution_duration=1,
                state=status,
                tags={**tags, TraceTagKey.TRACE_NAME: "workflow"},
            )
        )

    query = {
        "experiment_ids": [exp_id],
        "view_type": MetricViewType.TRACES,
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "aggregations": [MetricAggregation(aggregation_type=AggregationType.COUNT)],
        "start_time_ms": 0,
        "end_time_ms": 2 * next_day,
    }
    keys = store.query_trace_metrics(**query, dimensions=[TraceMetricDimensionKey.TAG_KEY])
    assert {point.dimensions["tag_key"]: point.values["COUNT"] for point in keys} == {
        tag_key: 4,
        "tier": 4,
    }
    values = store.query_trace_metrics(
        **query,
        time_interval_seconds=86400,
        dimensions=[f"{TraceMetricDimensionKey.TAG_VALUE_PREFIX}{tag_key}"],
        filters=["trace.status = 'OK'"],
    )
    assert [
        (point.dimensions["time_bucket"], point.dimensions["tag_value"], point.values["COUNT"])
        for point in values
    ] == [
        ("1970-01-01T00:00:00+00:00", "west", 2),
        ("1970-01-02T00:00:00+00:00", "east", 1),
    ]


def test_query_trace_metrics_count_by_multiple_dimensions(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_count_by_multiple_dimensions")

    traces_data = [
        ("trace1", TraceStatus.OK, "workflow_a"),
        ("trace2", TraceStatus.OK, "workflow_a"),
        ("trace3", TraceStatus.ERROR, "workflow_a"),
        ("trace4", TraceStatus.OK, "workflow_b"),
        ("trace5", TraceStatus.ERROR, "workflow_b"),
    ]

    for trace_id, status, name in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=status,
            tags={TraceTagKey.TRACE_NAME: name},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[TraceMetricDimensionKey.TRACE_STATUS, TraceMetricDimensionKey.TRACE_NAME],
    )

    assert len(result) == 4
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            TraceMetricDimensionKey.TRACE_STATUS: "ERROR",
            TraceMetricDimensionKey.TRACE_NAME: "workflow_a",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            TraceMetricDimensionKey.TRACE_STATUS: "ERROR",
            TraceMetricDimensionKey.TRACE_NAME: "workflow_b",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[2]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            TraceMetricDimensionKey.TRACE_STATUS: "OK",
            TraceMetricDimensionKey.TRACE_NAME: "workflow_a",
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[3]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            TraceMetricDimensionKey.TRACE_STATUS: "OK",
            TraceMetricDimensionKey.TRACE_NAME: "workflow_b",
        },
        "values": {"COUNT": 1},
    }


def test_query_trace_metrics_latency_avg(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_latency_avg")

    traces_data = [
        ("trace1", "workflow_a", 100),
        ("trace2", "workflow_a", 200),
        ("trace3", "workflow_a", 300),
        ("trace4", "workflow_b", 150),
        ("trace5", "workflow_b", 250),
    ]

    for trace_id, name, duration in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=duration,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: name},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.LATENCY,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.LATENCY,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": {"AVG": 200.0},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.LATENCY,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_b"},
        "values": {"AVG": 200.0},
    }


def test_query_trace_metrics_min_max(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_latency_min_max")

    for trace_id, duration in [("trace1", 100), ("trace2", 300)]:
        store.start_trace(
            TraceInfo(
                trace_id=trace_id,
                trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
                request_time=get_current_time_millis(),
                execution_duration=duration,
                state=TraceStatus.OK,
                tags={TraceTagKey.TRACE_NAME: "workflow"},
            )
        )

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.LATENCY,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.MIN),
            MetricAggregation(aggregation_type=AggregationType.MAX),
        ],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.LATENCY,
        "dimensions": {},
        "values": {"MIN": 100, "MAX": 300},
    }


@pytest.mark.parametrize(
    ("view_type", "metric_name"),
    [
        (MetricViewType.TRACES, TraceMetricKey.LATENCY),
        (MetricViewType.TRACES, TraceMetricKey.INPUT_TOKENS),
        (MetricViewType.TRACES, TraceMetricKey.OUTPUT_TOKENS),
        (MetricViewType.TRACES, TraceMetricKey.TOTAL_TOKENS),
        (MetricViewType.TRACES, TraceMetricKey.CACHE_READ_INPUT_TOKENS),
        (MetricViewType.TRACES, TraceMetricKey.CACHE_CREATION_INPUT_TOKENS),
        (MetricViewType.SPANS, SpanMetricKey.LATENCY),
        (MetricViewType.SPANS, SpanMetricKey.INPUT_COST),
        (MetricViewType.SPANS, SpanMetricKey.OUTPUT_COST),
        (MetricViewType.SPANS, SpanMetricKey.TOTAL_COST),
        (MetricViewType.ASSESSMENTS, AssessmentMetricKey.ASSESSMENT_VALUE),
    ],
)
def test_value_metrics_accept_min_max(view_type: MetricViewType, metric_name: str):
    validate_query_trace_metrics_params(
        view_type,
        metric_name,
        [
            MetricAggregation(aggregation_type=AggregationType.MIN),
            MetricAggregation(aggregation_type=AggregationType.MAX),
        ],
        dimensions=None,
    )


@pytest.mark.parametrize(
    "percentile_value",
    [50.0, 75.0, 90.0, 95.0, 99.0],
)
def test_query_trace_metrics_latency_percentiles(
    store: SqlAlchemyStore,
    percentile_value: float,
):
    exp_id = store.create_experiment(f"test_latency_percentile_{percentile_value}")

    traces_data = [
        ("trace1", "workflow_a", 100),
        ("trace2", "workflow_a", 200),
        ("trace3", "workflow_a", 300),
        ("trace4", "workflow_b", 100),
        ("trace5", "workflow_b", 200),
    ]

    for trace_id, name, duration in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=duration,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: name},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.LATENCY,
        aggregations=[
            MetricAggregation(
                aggregation_type=AggregationType.PERCENTILE, percentile_value=percentile_value
            )
        ],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    # Calculate expected values based on database type
    expected_workflow_a = pytest.approx(
        np.percentile([100.0, 200.0, 300.0], percentile_value),
        abs=0.01,
    )
    expected_workflow_b = pytest.approx(
        np.percentile([100.0, 200.0], percentile_value),
        abs=0.01,
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.LATENCY,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": {f"P{percentile_value}": expected_workflow_a},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.LATENCY,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_b"},
        "values": {f"P{percentile_value}": expected_workflow_b},
    }


def test_query_trace_metrics_latency_percentile_identical_values(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_latency_percentile_identical")

    # All traces have the same duration - tests edge case where lower and upper
    # interpolation points are the same
    traces_data = [
        ("trace1", "workflow_a", 50),
        ("trace2", "workflow_a", 50),
    ]

    for trace_id, name, duration in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=duration,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: name},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.LATENCY,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.AVG),
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=50),
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=95),
        ],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    # When all values are identical, any percentile should return that value
    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.LATENCY,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": {
            "AVG": 50.0,
            "P50": pytest.approx(50.0, abs=0.01),
            "P95": pytest.approx(50.0, abs=0.01),
        },
    }


def test_query_trace_metrics_latency_multiple_aggregations(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_latency_multiple_aggregations")

    traces_data = [
        ("trace1", "workflow_a", 100),
        ("trace2", "workflow_a", 200),
        ("trace3", "workflow_a", 300),
        ("trace4", "workflow_a", 400),
        ("trace5", "workflow_a", 500),
    ]

    for trace_id, name, duration in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=duration,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: name},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.LATENCY,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.AVG),
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=95),
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=99),
        ],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    # Calculate expected percentile value based on database type
    values = [100.0, 200.0, 300.0, 400.0, 500.0]
    expected_p95 = pytest.approx(np.percentile(values, 95.0), abs=0.01)
    expected_p99 = pytest.approx(np.percentile(values, 99.0), abs=0.01)

    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.LATENCY,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": {
            "AVG": pytest.approx(300.0, abs=0.01),
            "P95": expected_p95,
            "P99": expected_p99,
        },
    }


def test_query_trace_metrics_with_time_interval(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_with_time_interval")

    base_time = 1577836800000  # 2020-01-01 00:00:00 UTC in milliseconds
    hour_ms = 60 * 60 * 1000

    traces_data = [
        ("trace1", base_time, 100),
        ("trace2", base_time + 10 * 60 * 1000, 200),
        ("trace3", base_time + hour_ms, 150),
        ("trace4", base_time + hour_ms + 30 * 60 * 1000, 250),
        ("trace5", base_time + 2 * hour_ms, 300),
    ]

    for trace_id, timestamp, duration in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=timestamp,
            execution_duration=duration,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        time_interval_seconds=3600,  # 1 hour
        start_time_ms=base_time,
        end_time_ms=base_time + 3 * hour_ms,
    )

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(base_time / 1000, tz=timezone.utc).isoformat()
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(
                (base_time + hour_ms) / 1000, tz=timezone.utc
            ).isoformat()
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[2]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(
                (base_time + 2 * hour_ms) / 1000, tz=timezone.utc
            ).isoformat()
        },
        "values": {"COUNT": 1},
    }


def test_query_trace_metrics_session_count_with_time_interval(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_session_count_with_time_interval")

    base_time = 1577836800000  # 2020-01-01 00:00:00 UTC in milliseconds
    hour_ms = 60 * 60 * 1000

    traces_data = [
        ("trace1", base_time, "session-a"),
        ("trace2", base_time + 10 * 60 * 1000, "session-a"),
        ("trace3", base_time + 20 * 60 * 1000, "session-b"),
        ("trace4", base_time + hour_ms, "session-c"),
        ("trace5", base_time + hour_ms + 30 * 60 * 1000, "session-c"),
        ("trace6", base_time + 2 * hour_ms, None),
    ]

    for trace_id, timestamp, session_id in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=timestamp,
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
            trace_metadata={TraceMetadataKey.TRACE_SESSION: session_id}
            if session_id is not None
            else {},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.SESSION_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        time_interval_seconds=3600,
        start_time_ms=base_time,
        end_time_ms=base_time + 3 * hour_ms,
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.SESSION_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(base_time / 1000, tz=timezone.utc).isoformat()
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.SESSION_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(
                (base_time + hour_ms) / 1000, tz=timezone.utc
            ).isoformat()
        },
        "values": {"COUNT": 1},
    }


def test_query_trace_metrics_with_time_interval_and_dimensions(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_with_time_interval_and_dimensions")

    base_time = 1577836800000  # 2020-01-01 00:00:00 UTC in milliseconds
    hour_ms = 60 * 60 * 1000

    traces_data = [
        ("trace1", base_time, TraceStatus.OK, 100),
        ("trace2", base_time + 10 * 60 * 1000, TraceStatus.ERROR, 200),
        ("trace3", base_time + hour_ms, TraceStatus.OK, 150),
        ("trace4", base_time + hour_ms, TraceStatus.ERROR, 250),
    ]

    for trace_id, timestamp, status, duration in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=timestamp,
            execution_duration=duration,
            state=status,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[TraceMetricDimensionKey.TRACE_STATUS],
        time_interval_seconds=3600,  # 1 hour
        start_time_ms=base_time,
        end_time_ms=base_time + 2 * hour_ms,
    )

    assert len(result) == 4
    time_bucket_1 = datetime.fromtimestamp(base_time / 1000, tz=timezone.utc).isoformat()
    time_bucket_2 = datetime.fromtimestamp(
        (base_time + hour_ms) / 1000, tz=timezone.utc
    ).isoformat()
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_1,
            TraceMetricDimensionKey.TRACE_STATUS: "ERROR",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_1,
            TraceMetricDimensionKey.TRACE_STATUS: "OK",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[2]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_2,
            TraceMetricDimensionKey.TRACE_STATUS: "ERROR",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[3]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_2,
            TraceMetricDimensionKey.TRACE_STATUS: "OK",
        },
        "values": {"COUNT": 1},
    }


def test_query_trace_metrics_with_status_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_with_status_filter")

    traces_data = [
        ("trace1", TraceStatus.OK),
        ("trace2", TraceStatus.OK),
        ("trace3", TraceStatus.OK),
        ("trace4", TraceStatus.ERROR),
        ("trace5", TraceStatus.ERROR),
    ]

    for trace_id, status in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=status,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["trace.status = 'OK'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {},
        "values": {"COUNT": 3},
    }

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["trace.status = 'ERROR'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


def test_query_trace_metrics_with_source_run_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_with_source_run_filter")

    traces_data = [
        ("trace1", "run_123"),
        ("trace2", "run_123"),
        ("trace3", "run_456"),
        ("trace4", "run_456"),
        ("trace5", None),  # No source run
    ]

    for trace_id, source_run in traces_data:
        metadata = {TraceMetadataKey.SOURCE_RUN: source_run} if source_run else {}
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
            trace_metadata=metadata,
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=[f"trace.metadata.`{TraceMetadataKey.SOURCE_RUN}` = 'run_123'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=[f"trace.metadata.`{TraceMetadataKey.SOURCE_RUN}` = 'run_456'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


def test_query_trace_metrics_source_run_filter_includes_linked_otlp_traces(
    store: SqlAlchemyStore,
):
    """OTLP traces have no mlflow.sourceRun metadata; they are linked post-hoc via
    link_traces_to_run(). Q2/Q3 on the Traces tab filter by mlflow.sourceRun — this test
    verifies that the filter also matches entity-association-linked traces (issue #23530).
    """
    exp_id = store.create_experiment("test_linked_otlp_traces")

    run = store.create_run(
        experiment_id=exp_id,
        user_id="test",
        start_time=get_current_time_millis(),
        tags=[],
        run_name="eval-run",
    )
    run_id = run.info.run_id

    # Native trace: has mlflow.sourceRun in metadata (pre-existing path)
    native_trace = TraceInfo(
        trace_id="native-trace-1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "native"},
        trace_metadata={TraceMetadataKey.SOURCE_RUN: run_id},
    )
    store.start_trace(native_trace)

    # OTLP traces: no mlflow.sourceRun metadata, linked post-hoc via link_traces_to_run
    for i in range(2):
        otlp_trace = TraceInfo(
            trace_id=f"otlp-trace-{i}",
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=50,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "otlp"},
            trace_metadata={},
        )
        store.start_trace(otlp_trace)

    store.link_traces_to_run(trace_ids=["otlp-trace-0", "otlp-trace-1"], run_id=run_id)

    # Add an assessment on the linked OTLP trace to cover Q3 (assessment score distribution)
    store.create_assessment(
        Feedback(
            trace_id="otlp-trace-0",
            name="correctness",
            value=True,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
    )

    # Unrelated trace — must not appear in results
    unrelated = TraceInfo(
        trace_id="unrelated-trace",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=50,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "other"},
        trace_metadata={},
    )
    store.start_trace(unrelated)

    # Q2: trace count badge — 1 native (metadata path) + 2 OTLP (entity association path)
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=[f"trace.metadata.`{TraceMetadataKey.SOURCE_RUN}` = '{run_id}'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {},
        "values": {"COUNT": 3},
    }

    # Q3: assessment score distribution — assessment on the linked OTLP trace must be found
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=[f"trace.metadata.`{TraceMetadataKey.SOURCE_RUN}` = '{run_id}'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {},
        "values": {"COUNT": 1},
    }


def test_query_trace_metrics_with_multiple_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_with_multiple_filters")

    traces_data = [
        ("trace1", TraceStatus.OK, "run_123"),
        ("trace2", TraceStatus.OK, "run_123"),
        ("trace3", TraceStatus.ERROR, "run_123"),
        ("trace4", TraceStatus.OK, "run_456"),
        ("trace5", TraceStatus.ERROR, "run_456"),
    ]

    for trace_id, status, source_run in traces_data:
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=status,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
            trace_metadata={TraceMetadataKey.SOURCE_RUN: source_run},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=[
            "trace.status = 'OK'",
            f"trace.metadata.`{TraceMetadataKey.SOURCE_RUN}` = 'run_123'",
        ],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


def test_query_trace_metrics_with_tag_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_with_tag_filter")

    traces_data = [
        ("trace1", "model_v1"),
        ("trace2", "model_v1"),
        ("trace3", "model_v2"),
        ("trace4", "model_v2"),
        ("trace5", None),  # No model tag
    ]

    for trace_id, model_version in traces_data:
        tags = {TraceTagKey.TRACE_NAME: "test_trace", "tag1": "value1"}
        if model_version:
            tags["model.version"] = model_version

        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags=tags,
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["trace.tag.tag1 = 'value1'"],
    )
    assert len(result) == 1
    assert asdict(result[0])["values"] == {"COUNT": 5}

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["trace.tag.`model.version` = 'model_v1'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["trace.tag.`model.version` = 'model_v2'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TRACE_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


@pytest.mark.parametrize(
    ("filter_string", "error_match"),
    [
        ("status = 'OK'", r"Invalid identifier 'status'"),
        ("trace.status != 'OK'", r"Invalid comparator: '!=', only '=' operator is supported"),
        ("trace.unsupported_field = 'value'", r"Invalid entity 'unsupported_field' specified"),
        ("span.status = 'OK'", r"Filtering by span is only supported for SPANS view type"),
        (
            "assessment.type = 'feedback'",
            r"Filtering by assessment is only supported for ASSESSMENTS view type",
        ),
    ],
)
def test_query_trace_metrics_with_invalid_filter(
    store: SqlAlchemyStore, filter_string: str, error_match: str
):
    exp_id = store.create_experiment("test_with_invalid_filter")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    with pytest.raises(MlflowException, match=error_match):
        store.query_trace_metrics(
            experiment_ids=[exp_id],
            view_type=MetricViewType.TRACES,
            metric_name=TraceMetricKey.TRACE_COUNT,
            aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
            filters=[filter_string],
        )


@pytest.fixture
def traces_with_token_usage_setup(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_traces_with_token_usage")
    traces_data = [
        ("trace1", "workflow_a", 100, 50, 150),
        ("trace2", "workflow_a", 200, 100, 300),
        ("trace3", "workflow_a", 150, 75, 225),
        ("trace4", "workflow_b", 300, 150, 450),
        ("trace5", "workflow_b", 250, 125, 375),
    ]

    for trace_id, name, input_tokens, output_tokens, total_tokens in traces_data:
        token_usage = {
            TraceMetricKey.INPUT_TOKENS: input_tokens,
            TraceMetricKey.OUTPUT_TOKENS: output_tokens,
            TraceMetricKey.TOTAL_TOKENS: total_tokens,
        }
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: name},
            trace_metadata={TraceMetadataKey.TOKEN_USAGE: json.dumps(token_usage)},
        )
        store.start_trace(trace_info)
    return exp_id, store


def test_query_trace_metrics_total_tokens_sum(traces_with_token_usage_setup):
    exp_id, store = traces_with_token_usage_setup

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TOTAL_TOKENS,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TOTAL_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": {"SUM": 675},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.TOTAL_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_b"},
        "values": {"SUM": 825},
    }


def test_query_trace_metrics_total_tokens_avg(traces_with_token_usage_setup):
    exp_id, store = traces_with_token_usage_setup

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TOTAL_TOKENS,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TOTAL_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": {"AVG": 225.0},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.TOTAL_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_b"},
        "values": {"AVG": 412.5},
    }


def test_query_trace_metrics_total_tokens_percentiles(traces_with_token_usage_setup):
    exp_id, store = traces_with_token_usage_setup
    percentiles = [50, 75, 90, 95, 99]

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TOTAL_TOKENS,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=p)
            for p in percentiles
        ],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    # Calculate expected values based on database type
    workflow_a_values = [150, 225, 300]
    workflow_b_values = [375, 450]

    expected_workflow_a_values = {f"P{p}": np.percentile(workflow_a_values, p) for p in percentiles}
    expected_workflow_b_values = {f"P{p}": np.percentile(workflow_b_values, p) for p in percentiles}

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TOTAL_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": expected_workflow_a_values,
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.TOTAL_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_b"},
        "values": expected_workflow_b_values,
    }


def test_query_trace_metrics_total_tokens_no_dimensions(traces_with_token_usage_setup):
    exp_id, store = traces_with_token_usage_setup

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TOTAL_TOKENS,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.SUM),
            MetricAggregation(aggregation_type=AggregationType.AVG),
        ],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.TOTAL_TOKENS,
        "dimensions": {},
        "values": {"SUM": 1500, "AVG": 300.0},
    }


def test_query_trace_metrics_total_tokens_without_token_usage(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_total_tokens_without_token_usage")

    for i in range(3):
        trace_info = TraceInfo(
            trace_id=f"trace{i}",
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
        )
        store.start_trace(trace_info)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TOTAL_TOKENS,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
    )

    # No data points returned when all aggregation values are None
    assert len(result) == 0


@pytest.fixture
def traces_with_cached_token_usage_setup(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_traces_with_cached_token_usage")
    traces_data = [
        # (trace_id, name, input, output, total, cache_read, cache_creation)
        ("trace1", "workflow_a", 100, 50, 150, 30, 10),
        ("trace2", "workflow_a", 200, 100, 300, 60, 20),
        ("trace3", "workflow_a", 150, 75, 225, 0, 0),
        ("trace4", "workflow_b", 300, 150, 450, 100, 50),
        ("trace5", "workflow_b", 250, 125, 375, 80, 40),
    ]

    for trace_id, name, input_t, output_t, total_t, cache_read, cache_creation in traces_data:
        token_usage = {
            TraceMetricKey.INPUT_TOKENS: input_t,
            TraceMetricKey.OUTPUT_TOKENS: output_t,
            TraceMetricKey.TOTAL_TOKENS: total_t,
            TraceMetricKey.CACHE_READ_INPUT_TOKENS: cache_read,
            TraceMetricKey.CACHE_CREATION_INPUT_TOKENS: cache_creation,
        }
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: name},
            trace_metadata={TraceMetadataKey.TOKEN_USAGE: json.dumps(token_usage)},
        )
        store.start_trace(trace_info)
    return exp_id, store


def test_query_trace_metrics_cache_read_input_tokens_sum(traces_with_cached_token_usage_setup):
    exp_id, store = traces_with_cached_token_usage_setup

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.CACHE_READ_INPUT_TOKENS,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.CACHE_READ_INPUT_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": {"SUM": 90},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.CACHE_READ_INPUT_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_b"},
        "values": {"SUM": 180},
    }


def test_query_trace_metrics_cache_creation_input_tokens_sum(traces_with_cached_token_usage_setup):
    exp_id, store = traces_with_cached_token_usage_setup

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.CACHE_CREATION_INPUT_TOKENS,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[TraceMetricDimensionKey.TRACE_NAME],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.CACHE_CREATION_INPUT_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_a"},
        "values": {"SUM": 30},
    }
    assert asdict(result[1]) == {
        "metric_name": TraceMetricKey.CACHE_CREATION_INPUT_TOKENS,
        "dimensions": {TraceMetricDimensionKey.TRACE_NAME: "workflow_b"},
        "values": {"SUM": 90},
    }


def test_query_trace_metrics_cache_read_input_tokens_no_dimensions(
    traces_with_cached_token_usage_setup,
):
    exp_id, store = traces_with_cached_token_usage_setup

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.CACHE_READ_INPUT_TOKENS,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.SUM),
            MetricAggregation(aggregation_type=AggregationType.AVG),
        ],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": TraceMetricKey.CACHE_READ_INPUT_TOKENS,
        "dimensions": {},
        "values": {"SUM": 270, "AVG": 54.0},
    }


def test_query_span_metrics_count_no_dimensions(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_count_no_dimensions")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span("trace1", "span1", span_id=1, span_type="LLM", start_ns=1000000000),
        create_test_span("trace1", "span2", span_id=2, span_type="CHAIN", start_ns=1100000000),
        create_test_span("trace1", "span3", span_id=3, span_type="LLM", start_ns=1200000000),
        create_test_span("trace1", "span4", span_id=4, span_type="TOOL", start_ns=1300000000),
        create_test_span("trace1", "span5", span_id=5, span_type="LLM", start_ns=1400000000),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {},
        "values": {"COUNT": 5},
    }


def test_query_span_metrics_count_by_span_type(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_count_by_span_type")

    # Create a trace first
    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different types
    spans = [
        create_test_span("trace1", "span1", span_id=1, span_type="LLM", start_ns=1000000000),
        create_test_span("trace1", "span2", span_id=2, span_type="LLM", start_ns=1100000000),
        create_test_span("trace1", "span3", span_id=3, span_type="LLM", start_ns=1200000000),
        create_test_span("trace1", "span4", span_id=4, span_type="CHAIN", start_ns=1300000000),
        create_test_span("trace1", "span5", span_id=5, span_type="CHAIN", start_ns=1400000000),
        create_test_span("trace1", "span6", span_id=6, span_type="TOOL", start_ns=1500000000),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_TYPE],
    )

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_TYPE: "CHAIN"},
        "values": {"COUNT": 2},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_TYPE: "LLM"},
        "values": {"COUNT": 3},
    }
    assert asdict(result[2]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_TYPE: "TOOL"},
        "values": {"COUNT": 1},
    }


def test_query_span_metrics_count_by_span_status(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_count_by_span_status")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different statuses
    spans = [
        create_test_span(
            "trace1",
            "span1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "span2",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "span3",
            span_id=3,
            span_type="LLM",
            start_ns=1200000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "span4",
            span_id=4,
            span_type="CHAIN",
            start_ns=1300000000,
            status=trace_api.StatusCode.ERROR,
        ),
        create_test_span(
            "trace1",
            "span5",
            span_id=5,
            span_type="CHAIN",
            start_ns=1400000000,
            status=trace_api.StatusCode.ERROR,
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_STATUS],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_STATUS: "ERROR"},
        "values": {"COUNT": 2},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_STATUS: "OK"},
        "values": {"COUNT": 3},
    }


def test_query_span_metrics_with_time_interval(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_with_time_interval")

    # Base time in nanoseconds (2020-01-01 00:00:00 UTC)
    base_time_ns = 1577836800000000000
    hour_ns = 60 * 60 * 1_000_000_000

    # Create a trace
    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=base_time_ns // 1_000_000,  # Convert to milliseconds
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans at different times
    spans = [
        create_test_span("trace1", "span1", span_id=1, span_type="LLM", start_ns=base_time_ns),
        create_test_span(
            "trace1",
            "span2",
            span_id=2,
            span_type="LLM",
            start_ns=base_time_ns + 10 * 60 * 1_000_000_000,
        ),
        create_test_span(
            "trace1", "span3", span_id=3, span_type="LLM", start_ns=base_time_ns + hour_ns
        ),
        create_test_span(
            "trace1",
            "span4",
            span_id=4,
            span_type="LLM",
            start_ns=base_time_ns + hour_ns + 30 * 60 * 1_000_000_000,
        ),
        create_test_span(
            "trace1", "span5", span_id=5, span_type="LLM", start_ns=base_time_ns + 2 * hour_ns
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        time_interval_seconds=3600,  # 1 hour
        start_time_ms=base_time_ns // 1_000_000,
        end_time_ms=(base_time_ns + 3 * hour_ns) // 1_000_000,
    )

    base_time_ms = base_time_ns // 1_000_000
    hour_ms = 60 * 60 * 1000

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(base_time_ms / 1000, tz=timezone.utc).isoformat()
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(
                (base_time_ms + hour_ms) / 1000, tz=timezone.utc
            ).isoformat()
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[2]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(
                (base_time_ms + 2 * hour_ms) / 1000, tz=timezone.utc
            ).isoformat()
        },
        "values": {"COUNT": 1},
    }


def test_query_span_metrics_with_time_interval_and_dimensions(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_with_time_interval_and_dimensions")

    # Base time in nanoseconds (2020-01-01 00:00:00 UTC)
    base_time_ns = 1577836800000000000
    hour_ns = 60 * 60 * 1_000_000_000

    # Create a trace
    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=base_time_ns // 1_000_000,
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans at different times with different types
    spans = [
        create_test_span("trace1", "span1", span_id=1, span_type="LLM", start_ns=base_time_ns),
        create_test_span(
            "trace1",
            "span2",
            span_id=2,
            span_type="CHAIN",
            start_ns=base_time_ns + 10 * 60 * 1_000_000_000,
        ),
        create_test_span(
            "trace1", "span3", span_id=3, span_type="LLM", start_ns=base_time_ns + hour_ns
        ),
        create_test_span(
            "trace1", "span4", span_id=4, span_type="CHAIN", start_ns=base_time_ns + hour_ns
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_TYPE],
        time_interval_seconds=3600,  # 1 hour
        start_time_ms=base_time_ns // 1_000_000,
        end_time_ms=(base_time_ns + 2 * hour_ns) // 1_000_000,
    )

    base_time_ms = base_time_ns // 1_000_000
    hour_ms = 60 * 60 * 1000
    time_bucket_1 = datetime.fromtimestamp(base_time_ms / 1000, tz=timezone.utc).isoformat()
    time_bucket_2 = datetime.fromtimestamp(
        (base_time_ms + hour_ms) / 1000, tz=timezone.utc
    ).isoformat()

    assert len(result) == 4
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_1,
            SpanMetricDimensionKey.SPAN_TYPE: "CHAIN",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_1,
            SpanMetricDimensionKey.SPAN_TYPE: "LLM",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[2]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_2,
            SpanMetricDimensionKey.SPAN_TYPE: "CHAIN",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[3]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_2,
            SpanMetricDimensionKey.SPAN_TYPE: "LLM",
        },
        "values": {"COUNT": 1},
    }


def test_query_span_metrics_with_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_with_filters")

    # Create traces with different statuses
    trace1 = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace1)

    trace2 = TraceInfo(
        trace_id="trace2",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.ERROR,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace2)

    # Create spans for trace1 (OK status)
    spans_trace1 = [
        create_test_span("trace1", "span1", span_id=1, span_type="LLM", start_ns=1000000000),
        create_test_span("trace1", "span2", span_id=2, span_type="LLM", start_ns=1100000000),
        create_test_span("trace1", "span3", span_id=3, span_type="CHAIN", start_ns=1200000000),
    ]
    store.log_spans(exp_id, spans_trace1)

    # Create spans for trace2 (ERROR status)
    spans_trace2 = [
        create_test_span("trace2", "span4", span_id=4, span_type="LLM", start_ns=1300000000),
        create_test_span("trace2", "span5", span_id=5, span_type="CHAIN", start_ns=1400000000),
    ]
    store.log_spans(exp_id, spans_trace2)

    # Query spans only for traces with OK status
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["trace.status = 'OK'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {},
        "values": {"COUNT": 3},
    }

    # Query spans grouped by type for traces with ERROR status
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_TYPE],
        filters=["trace.status = 'ERROR'"],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_TYPE: "CHAIN"},
        "values": {"COUNT": 1},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_TYPE: "LLM"},
        "values": {"COUNT": 1},
    }


def test_query_span_metrics_across_multiple_traces(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_across_multiple_traces")

    # Create multiple traces
    for i in range(3):
        trace_info = TraceInfo(
            trace_id=f"trace{i}",
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: f"workflow_{i}"},
        )
        store.start_trace(trace_info)

        # Create spans for each trace
        spans = [
            create_test_span(
                f"trace{i}",
                f"span{i}_1",
                span_id=i * 10 + 1,
                span_type="LLM",
                start_ns=1000000000 + i * 100000000,
            ),
            create_test_span(
                f"trace{i}",
                f"span{i}_2",
                span_id=i * 10 + 2,
                span_type="CHAIN",
                start_ns=1100000000 + i * 100000000,
            ),
        ]
        store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_TYPE],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_TYPE: "CHAIN"},
        "values": {"COUNT": 3},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_TYPE: "LLM"},
        "values": {"COUNT": 3},
    }


def test_query_span_metrics_with_span_status_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_with_status_filter")

    trace1 = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace1)

    trace2 = TraceInfo(
        trace_id="trace2",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.ERROR,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace2)

    spans_ok = [
        create_test_span(
            "trace1",
            "span1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "span2",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "span3",
            span_id=3,
            span_type="CHAIN",
            start_ns=1200000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "span3",
            span_id=3,
            span_type="CHAIN",
            start_ns=1200000000,
            status=trace_api.StatusCode.OK,
        ),
    ]
    store.log_spans(exp_id, spans_ok)

    spans_error = [
        create_test_span(
            "trace2",
            "span4",
            span_id=4,
            span_type="LLM",
            start_ns=1300000000,
            status=trace_api.StatusCode.ERROR,
        ),
        create_test_span(
            "trace2",
            "span5",
            span_id=5,
            span_type="CHAIN",
            start_ns=1400000000,
            status=trace_api.StatusCode.ERROR,
        ),
    ]
    store.log_spans(exp_id, spans_error)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_TYPE],
        filters=["span.status = 'OK'"],
    )

    # Should only count spans from trace1 (OK status)
    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_TYPE: "CHAIN"},
        "values": {"COUNT": 1},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_TYPE: "LLM"},
        "values": {"COUNT": 2},
    }


def test_query_span_metrics_with_span_name_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_with_name_filter")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different names
    spans = [
        create_test_span(
            "trace1", "generate_response", span_id=1, span_type="LLM", start_ns=1000000000
        ),
        create_test_span(
            "trace1", "generate_response", span_id=2, span_type="LLM", start_ns=1100000000
        ),
        create_test_span(
            "trace1", "process_input", span_id=3, span_type="CHAIN", start_ns=1200000000
        ),
        create_test_span(
            "trace1", "validate_output", span_id=4, span_type="TOOL", start_ns=1300000000
        ),
    ]
    store.log_spans(exp_id, spans)

    # Query spans with span.name filter
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["span.name = 'generate_response'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


def test_query_span_metrics_with_span_type_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_with_type_filter")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span("trace1", "span1", span_id=1, span_type="LLM", start_ns=1000000000),
        create_test_span("trace1", "span2", span_id=2, span_type="TOOL", start_ns=1100000000),
        create_test_span("trace1", "span3", span_id=3, span_type="CHAIN", start_ns=1200000000),
        create_test_span("trace1", "span4", span_id=4, span_type="TOOL", start_ns=1300000000),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["span.type = 'TOOL'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


@pytest.mark.parametrize(
    ("filter_string", "error_match"),
    [
        ("status = 'OK'", r"Invalid identifier 'status'"),
        ("span.status != 'OK'", r"Invalid comparator: '!=', only '=' operator is supported"),
        ("span.invalid_field = 'value'", r"Invalid entity 'invalid_field' specified"),
        ("span.status.extra = 'value'", r"does not require a key"),
        ("span.name LIKE 'test%'", r"only '=' operator is supported"),
    ],
)
def test_query_span_metrics_invalid_filters(
    store: SqlAlchemyStore, filter_string: str, error_match: str
):
    exp_id = store.create_experiment("test_span_invalid_filters")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span("trace1", "span1", span_id=1, span_type="LLM", start_ns=1000000000),
    ]
    store.log_spans(exp_id, spans)

    with pytest.raises(MlflowException, match=error_match):
        store.query_trace_metrics(
            experiment_ids=[exp_id],
            view_type=MetricViewType.SPANS,
            metric_name=SpanMetricKey.SPAN_COUNT,
            aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
            filters=[filter_string],
        )


def test_query_span_metrics_count_by_span_name(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_count_by_span_name")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different names
    spans = [
        create_test_span(
            "trace1", "generate_response", span_id=1, span_type="LLM", start_ns=1000000000
        ),
        create_test_span(
            "trace1", "generate_response", span_id=2, span_type="LLM", start_ns=1100000000
        ),
        create_test_span(
            "trace1", "generate_response", span_id=3, span_type="LLM", start_ns=1200000000
        ),
        create_test_span(
            "trace1", "process_input", span_id=4, span_type="CHAIN", start_ns=1300000000
        ),
        create_test_span(
            "trace1", "process_input", span_id=5, span_type="CHAIN", start_ns=1400000000
        ),
        create_test_span(
            "trace1", "validate_output", span_id=6, span_type="TOOL", start_ns=1500000000
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_NAME],
    )

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_NAME: "generate_response"},
        "values": {"COUNT": 3},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_NAME: "process_input"},
        "values": {"COUNT": 2},
    }
    assert asdict(result[2]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_NAME: "validate_output"},
        "values": {"COUNT": 1},
    }

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_NAME],
        filters=["span.type = 'TOOL'"],
    )
    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {SpanMetricDimensionKey.SPAN_NAME: "validate_output"},
        "values": {"COUNT": 1},
    }


def test_query_span_metrics_count_by_span_name_and_type(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_count_by_span_name_and_type")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different names and types
    spans = [
        create_test_span("trace1", "llm_call", span_id=1, span_type="LLM", start_ns=1000000000),
        create_test_span("trace1", "llm_call", span_id=2, span_type="LLM", start_ns=1100000000),
        create_test_span("trace1", "tool_call", span_id=3, span_type="TOOL", start_ns=1200000000),
        create_test_span("trace1", "tool_call", span_id=4, span_type="TOOL", start_ns=1300000000),
        create_test_span("trace1", "chain_call", span_id=5, span_type="CHAIN", start_ns=1400000000),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_NAME, SpanMetricDimensionKey.SPAN_TYPE],
    )

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_NAME: "chain_call",
            SpanMetricDimensionKey.SPAN_TYPE: "CHAIN",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_NAME: "llm_call",
            SpanMetricDimensionKey.SPAN_TYPE: "LLM",
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[2]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_NAME: "tool_call",
            SpanMetricDimensionKey.SPAN_TYPE: "TOOL",
        },
        "values": {"COUNT": 2},
    }


def test_query_span_metrics_latency_avg(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_latency_avg")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different latencies (end_ns - start_ns in nanoseconds)
    # Latency in ms = (end_ns - start_ns) / 1_000_000
    spans = [
        # 100ms latency
        create_test_span(
            "trace1",
            "span1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            end_ns=1100000000,
        ),
        # 200ms latency
        create_test_span(
            "trace1",
            "span2",
            span_id=2,
            span_type="LLM",
            start_ns=2000000000,
            end_ns=2200000000,
        ),
        # 300ms latency
        create_test_span(
            "trace1",
            "span3",
            span_id=3,
            span_type="LLM",
            start_ns=3000000000,
            end_ns=3300000000,
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.LATENCY,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {},
        "values": {"AVG": 200.0},  # (100 + 200 + 300) / 3 = 200
    }


def test_query_span_metrics_latency_avg_by_span_name(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_latency_avg_by_span_name")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different names and latencies
    spans = [
        # generate_response: 100ms, 200ms, 300ms -> avg = 200ms
        create_test_span(
            "trace1",
            "generate_response",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            end_ns=1100000000,
        ),
        create_test_span(
            "trace1",
            "generate_response",
            span_id=2,
            span_type="LLM",
            start_ns=2000000000,
            end_ns=2200000000,
        ),
        create_test_span(
            "trace1",
            "generate_response",
            span_id=3,
            span_type="LLM",
            start_ns=3000000000,
            end_ns=3300000000,
        ),
        # process_input: 50ms, 150ms -> avg = 100ms
        create_test_span(
            "trace1",
            "process_input",
            span_id=4,
            span_type="CHAIN",
            start_ns=4000000000,
            end_ns=4050000000,
        ),
        create_test_span(
            "trace1",
            "process_input",
            span_id=5,
            span_type="CHAIN",
            start_ns=5000000000,
            end_ns=5150000000,
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.LATENCY,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[SpanMetricDimensionKey.SPAN_NAME],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {SpanMetricDimensionKey.SPAN_NAME: "generate_response"},
        "values": {"AVG": 200.0},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {SpanMetricDimensionKey.SPAN_NAME: "process_input"},
        "values": {"AVG": 100.0},
    }


def test_query_span_metrics_latency_by_span_status(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_latency_by_span_status")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different statuses and latencies
    spans = [
        # OK status: 100ms, 200ms -> avg = 150ms
        create_test_span(
            "trace1",
            "span1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            end_ns=1100000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "span2",
            span_id=2,
            span_type="LLM",
            start_ns=2000000000,
            end_ns=2200000000,
            status=trace_api.StatusCode.OK,
        ),
        # ERROR status: 50ms, 150ms -> avg = 100ms
        create_test_span(
            "trace1",
            "span3",
            span_id=3,
            span_type="LLM",
            start_ns=3000000000,
            end_ns=3050000000,
            status=trace_api.StatusCode.ERROR,
        ),
        create_test_span(
            "trace1",
            "span4",
            span_id=4,
            span_type="LLM",
            start_ns=4000000000,
            end_ns=4150000000,
            status=trace_api.StatusCode.ERROR,
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.LATENCY,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[SpanMetricDimensionKey.SPAN_STATUS],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {SpanMetricDimensionKey.SPAN_STATUS: "ERROR"},
        "values": {"AVG": 100.0},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {SpanMetricDimensionKey.SPAN_STATUS: "OK"},
        "values": {"AVG": 150.0},
    }


@pytest.mark.parametrize(
    "percentile_value",
    [50.0, 75.0, 90.0, 95.0, 99.0],
)
def test_query_span_metrics_latency_percentiles(
    store: SqlAlchemyStore,
    percentile_value: float,
):
    exp_id = store.create_experiment(f"test_span_latency_percentile_{percentile_value}")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different latencies: 100ms, 200ms, 300ms, 400ms, 500ms
    spans = [
        create_test_span(
            "trace1",
            "span1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            end_ns=1100000000,  # 100ms
        ),
        create_test_span(
            "trace1",
            "span2",
            span_id=2,
            span_type="LLM",
            start_ns=2000000000,
            end_ns=2200000000,  # 200ms
        ),
        create_test_span(
            "trace1",
            "span3",
            span_id=3,
            span_type="LLM",
            start_ns=3000000000,
            end_ns=3300000000,  # 300ms
        ),
        create_test_span(
            "trace1",
            "span4",
            span_id=4,
            span_type="LLM",
            start_ns=4000000000,
            end_ns=4400000000,  # 400ms
        ),
        create_test_span(
            "trace1",
            "span5",
            span_id=5,
            span_type="LLM",
            start_ns=5000000000,
            end_ns=5500000000,  # 500ms
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.LATENCY,
        aggregations=[
            MetricAggregation(
                aggregation_type=AggregationType.PERCENTILE, percentile_value=percentile_value
            )
        ],
    )

    # Calculate expected percentile value
    latency_values = [100.0, 200.0, 300.0, 400.0, 500.0]
    expected_percentile = pytest.approx(
        np.percentile(latency_values, percentile_value),
        abs=0.01,
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {},
        "values": {f"P{percentile_value}": expected_percentile},
    }


def test_query_span_metrics_latency_percentiles_by_span_name(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_latency_percentiles_by_span_name")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different names and latencies
    spans = [
        # generate_response: 100ms, 200ms, 300ms
        create_test_span(
            "trace1",
            "generate_response",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            end_ns=1100000000,
        ),
        create_test_span(
            "trace1",
            "generate_response",
            span_id=2,
            span_type="LLM",
            start_ns=2000000000,
            end_ns=2200000000,
        ),
        create_test_span(
            "trace1",
            "generate_response",
            span_id=3,
            span_type="LLM",
            start_ns=3000000000,
            end_ns=3300000000,
        ),
        # process_input: 50ms, 150ms
        create_test_span(
            "trace1",
            "process_input",
            span_id=4,
            span_type="CHAIN",
            start_ns=4000000000,
            end_ns=4050000000,
        ),
        create_test_span(
            "trace1",
            "process_input",
            span_id=5,
            span_type="CHAIN",
            start_ns=5000000000,
            end_ns=5150000000,
        ),
    ]
    store.log_spans(exp_id, spans)

    percentile_value = 50.0
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.LATENCY,
        aggregations=[
            MetricAggregation(
                aggregation_type=AggregationType.PERCENTILE, percentile_value=percentile_value
            )
        ],
        dimensions=[SpanMetricDimensionKey.SPAN_NAME],
    )

    # Calculate expected percentile values
    gen_resp_values = [100.0, 200.0, 300.0]
    proc_input_values = [50.0, 150.0]

    expected_gen_resp = np.percentile(gen_resp_values, percentile_value)
    expected_proc_input = np.percentile(proc_input_values, percentile_value)

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {SpanMetricDimensionKey.SPAN_NAME: "generate_response"},
        "values": {f"P{percentile_value}": expected_gen_resp},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {SpanMetricDimensionKey.SPAN_NAME: "process_input"},
        "values": {f"P{percentile_value}": expected_proc_input},
    }


def test_query_span_metrics_latency_multiple_aggregations(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_latency_multiple_aggregations")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with latencies: 100ms, 200ms, 300ms, 400ms, 500ms
    spans = [
        create_test_span(
            "trace1",
            "span1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            end_ns=1100000000,
        ),
        create_test_span(
            "trace1",
            "span2",
            span_id=2,
            span_type="LLM",
            start_ns=2000000000,
            end_ns=2200000000,
        ),
        create_test_span(
            "trace1",
            "span3",
            span_id=3,
            span_type="LLM",
            start_ns=3000000000,
            end_ns=3300000000,
        ),
        create_test_span(
            "trace1",
            "span4",
            span_id=4,
            span_type="LLM",
            start_ns=4000000000,
            end_ns=4400000000,
        ),
        create_test_span(
            "trace1",
            "span5",
            span_id=5,
            span_type="LLM",
            start_ns=5000000000,
            end_ns=5500000000,
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.LATENCY,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.AVG),
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=50),
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=95),
        ],
    )

    latency_values = [100.0, 200.0, 300.0, 400.0, 500.0]
    expected_p50 = pytest.approx(np.percentile(latency_values, 50.0), abs=0.01)
    expected_p95 = pytest.approx(np.percentile(latency_values, 95.0), abs=0.01)

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {},
        "values": {"AVG": pytest.approx(300.0, abs=0.01), "P50": expected_p50, "P95": expected_p95},
    }


def test_query_span_metrics_latency_by_span_name_and_status(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_latency_by_span_name_and_status")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different names, statuses, and latencies
    spans = [
        # generate_response + OK: 100ms, 200ms -> avg = 150ms
        create_test_span(
            "trace1",
            "generate_response",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            end_ns=1100000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "generate_response",
            span_id=2,
            span_type="LLM",
            start_ns=2000000000,
            end_ns=2200000000,
            status=trace_api.StatusCode.OK,
        ),
        # generate_response + ERROR: 300ms
        create_test_span(
            "trace1",
            "generate_response",
            span_id=3,
            span_type="LLM",
            start_ns=3000000000,
            end_ns=3300000000,
            status=trace_api.StatusCode.ERROR,
        ),
        # process_input + OK: 50ms
        create_test_span(
            "trace1",
            "process_input",
            span_id=4,
            span_type="CHAIN",
            start_ns=4000000000,
            end_ns=4050000000,
            status=trace_api.StatusCode.OK,
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.LATENCY,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[SpanMetricDimensionKey.SPAN_NAME, SpanMetricDimensionKey.SPAN_STATUS],
    )

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_NAME: "generate_response",
            SpanMetricDimensionKey.SPAN_STATUS: "ERROR",
        },
        "values": {"AVG": 300.0},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_NAME: "generate_response",
            SpanMetricDimensionKey.SPAN_STATUS: "OK",
        },
        "values": {"AVG": 150.0},
    }
    assert asdict(result[2]) == {
        "metric_name": SpanMetricKey.LATENCY,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_NAME: "process_input",
            SpanMetricDimensionKey.SPAN_STATUS: "OK",
        },
        "values": {"AVG": 50.0},
    }


def test_query_assessment_metrics_count_no_dimensions(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_count_no_dimensions")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessments = [
        Feedback(
            trace_id=trace_id,
            name="correctness",
            value=True,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user1@test.com"
            ),
        ),
        Feedback(
            trace_id=trace_id,
            name="relevance",
            value=0.8,
            source=AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE, source_id="gpt-4"),
        ),
        Expectation(
            trace_id=trace_id,
            name="expected_output",
            value="Hello World",
            source=AssessmentSource(source_type=AssessmentSourceType.CODE, source_id="test_suite"),
        ),
    ]

    for assessment in assessments:
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {},
        "values": {"COUNT": 3},
    }


def test_query_assessment_metrics_count_by_name(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_count_by_name")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create assessments with different names
    assessments_data = [
        ("correctness", True),
        ("correctness", False),
        ("relevance", 0.9),
        ("relevance", 0.8),
        ("relevance", 0.7),
        ("quality", "high"),
    ]

    for name, value in assessments_data:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "correctness"},
        "values": {"COUNT": 2},
    }
    assert asdict(result[1]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "quality"},
        "values": {"COUNT": 1},
    }
    assert asdict(result[2]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "relevance"},
        "values": {"COUNT": 3},
    }


def test_query_assessment_metrics_count_by_value_and_name(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_count_by_value")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create assessments with different values
    assessments_data = [
        ("correctness", True),
        ("correctness", True),
        ("correctness", False),
        ("quality", "high"),
        ("quality", "high"),
        ("quality", "low"),
    ]

    for name, value in assessments_data:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[
            AssessmentMetricDimensionKey.ASSESSMENT_NAME,
            AssessmentMetricDimensionKey.ASSESSMENT_VALUE,
        ],
    )

    # Values are stored as JSON strings
    assert len(result) == 4
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            AssessmentMetricDimensionKey.ASSESSMENT_NAME: "correctness",
            AssessmentMetricDimensionKey.ASSESSMENT_VALUE: json.dumps(False),
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[1]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            AssessmentMetricDimensionKey.ASSESSMENT_NAME: "correctness",
            AssessmentMetricDimensionKey.ASSESSMENT_VALUE: json.dumps(True),
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[2]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            AssessmentMetricDimensionKey.ASSESSMENT_NAME: "quality",
            AssessmentMetricDimensionKey.ASSESSMENT_VALUE: json.dumps("high"),
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[3]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            AssessmentMetricDimensionKey.ASSESSMENT_NAME: "quality",
            AssessmentMetricDimensionKey.ASSESSMENT_VALUE: json.dumps("low"),
        },
        "values": {"COUNT": 1},
    }


def test_query_assessment_metrics_with_time_interval(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_with_time_interval")

    # Base time in milliseconds (2020-01-01 00:00:00 UTC)
    base_time_ms = 1577836800000
    hour_ms = 60 * 60 * 1000

    trace_times = [
        base_time_ms,
        base_time_ms + 10 * 60 * 1000,  # +10 minutes
        base_time_ms + hour_ms,  # +1 hour
        base_time_ms + hour_ms + 30 * 60 * 1000,  # +1.5 hours
        base_time_ms + 2 * hour_ms,  # +2 hours
    ]

    for i, timestamp in enumerate(trace_times):
        trace_id = f"tr-{uuid.uuid4().hex}"
        store.start_trace(
            TraceInfo(
                trace_id=trace_id,
                trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
                request_time=timestamp,
                execution_duration=100,
                state=TraceStatus.OK,
                tags={TraceTagKey.TRACE_NAME: "test_trace"},
            )
        )
        assessment = Feedback(
            trace_id=trace_id,
            name=f"quality_{i}",
            value=True,
            create_time_ms=timestamp,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        time_interval_seconds=3600,  # 1 hour
        start_time_ms=base_time_ms,
        end_time_ms=base_time_ms + 3 * hour_ms,
    )

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(base_time_ms / 1000, tz=timezone.utc).isoformat()
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[1]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(
                (base_time_ms + hour_ms) / 1000, tz=timezone.utc
            ).isoformat()
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[2]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(
                (base_time_ms + 2 * hour_ms) / 1000, tz=timezone.utc
            ).isoformat()
        },
        "values": {"COUNT": 1},
    }


def test_query_assessment_metrics_with_time_interval_and_dimensions(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_with_time_interval_and_dimensions")

    # Base time in milliseconds (2020-01-01 00:00:00 UTC)
    base_time_ms = 1577836800000
    hour_ms = 60 * 60 * 1000

    # Create assessments on traces from different times with different names.
    assessments_data = [
        (base_time_ms, "correctness"),
        (base_time_ms + 10 * 60 * 1000, "relevance"),
        (base_time_ms + hour_ms, "correctness"),
        (base_time_ms + hour_ms, "relevance"),
    ]

    for timestamp, name in assessments_data:
        trace_id = f"tr-{uuid.uuid4().hex}"
        store.start_trace(
            TraceInfo(
                trace_id=trace_id,
                trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
                request_time=timestamp,
                execution_duration=100,
                state=TraceStatus.OK,
                tags={TraceTagKey.TRACE_NAME: "test_trace"},
            )
        )
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=True,
            create_time_ms=timestamp,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
        time_interval_seconds=3600,  # 1 hour
        start_time_ms=base_time_ms,
        end_time_ms=base_time_ms + 2 * hour_ms,
    )

    time_bucket_1 = datetime.fromtimestamp(base_time_ms / 1000, tz=timezone.utc).isoformat()
    time_bucket_2 = datetime.fromtimestamp(
        (base_time_ms + hour_ms) / 1000, tz=timezone.utc
    ).isoformat()

    assert len(result) == 4
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_1,
            AssessmentMetricDimensionKey.ASSESSMENT_NAME: "correctness",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[1]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_1,
            AssessmentMetricDimensionKey.ASSESSMENT_NAME: "relevance",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[2]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_2,
            AssessmentMetricDimensionKey.ASSESSMENT_NAME: "correctness",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[3]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {
            "time_bucket": time_bucket_2,
            AssessmentMetricDimensionKey.ASSESSMENT_NAME: "relevance",
        },
        "values": {"COUNT": 1},
    }


def test_query_assessment_metrics_with_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_with_filters")

    # Create traces with different statuses
    trace_id1 = f"tr-{uuid.uuid4().hex}"
    trace1 = TraceInfo(
        trace_id=trace_id1,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace1)

    trace_id2 = f"tr-{uuid.uuid4().hex}"
    trace2 = TraceInfo(
        trace_id=trace_id2,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.ERROR,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace2)

    # Create assessments for trace1 (OK status)
    for i in range(3):
        assessment = Feedback(
            trace_id=trace_id1,
            name=f"quality_{i}",
            value=True,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    # Create assessments for trace2 (ERROR status)
    for i in range(2):
        assessment = Feedback(
            trace_id=trace_id2,
            name=f"error_check_{i}",
            value=False,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    # Query assessments only for traces with OK status
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["trace.status = 'OK'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {},
        "values": {"COUNT": 3},
    }

    # Query assessments for traces with ERROR status
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["trace.status = 'ERROR'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


def test_query_assessment_metrics_across_multiple_traces(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_across_multiple_traces")

    # Create multiple traces
    for i in range(3):
        trace_id = f"tr-{uuid.uuid4().hex}"
        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: f"workflow_{i}"},
        )
        store.start_trace(trace_info)

        # Create assessments for each trace
        assessments_data = [
            ("correctness", True),
            ("relevance", 0.9),
        ]
        for name, value in assessments_data:
            assessment = Feedback(
                trace_id=trace_id,
                name=name,
                value=value,
                source=AssessmentSource(
                    source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
                ),
            )
            store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "correctness"},
        "values": {"COUNT": 3},
    }
    assert asdict(result[1]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "relevance"},
        "values": {"COUNT": 3},
    }


def test_query_assessment_metrics_excludes_overridden_assessments(store: SqlAlchemyStore):
    # Regression test for https://github.com/mlflow/mlflow/issues/24132. Assessments in an
    # override chain (marked valid=False) must not be counted or bucketed, otherwise the
    # Quality Overview over-counts superseded feedback.
    exp_id = store.create_experiment("test_assessment_excludes_overridden")

    trace_id = f"tr-{uuid.uuid4().hex}"
    store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "demo"},
        )
    )

    source = AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="reviewer")
    # yes -> override to no -> override to yes; only the final assessment stays valid.
    fb1 = store.create_assessment(
        Feedback(trace_id=trace_id, name="user_satisfaction", value="yes", source=source)
    )
    fb2 = store.create_assessment(
        Feedback(
            trace_id=trace_id,
            name="user_satisfaction",
            value="no",
            source=source,
            overrides=fb1.assessment_id,
        )
    )
    store.create_assessment(
        Feedback(
            trace_id=trace_id,
            name="user_satisfaction",
            value="yes",
            source=source,
            overrides=fb2.assessment_id,
        )
    )

    count_result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
    )
    assert len(count_result) == 1
    assert asdict(count_result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {},
        "values": {"COUNT": 1},
    }

    histogram_result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_VALUE],
    )
    assert len(histogram_result) == 1
    assert asdict(histogram_result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_VALUE: json.dumps("yes")},
        "values": {"COUNT": 1},
    }

    # The overridden "no" (0.0) must not drag down the average of the valid "yes" (1.0).
    value_result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )
    assert len(value_result) == 1
    assert asdict(value_result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "user_satisfaction"},
        "values": {"AVG": 1.0},
    }


def test_query_assessment_count_by_value_groups_equal_numbers(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_count_by_value_groups_equal_numbers")
    trace_id = f"tr-{uuid.uuid4().hex}"
    store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
        )
    )
    # An int is stored as `4` and a float as `4.0`. `"4.0"` is a string, not a number.
    for value in [4, 4.0, 4, 10.0, 10, 4.5, 4.05, "4.0", True]:
        store.create_assessment(
            Feedback(
                trace_id=trace_id,
                name="rating",
                value=value,
                source=AssessmentSource(
                    source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
                ),
            )
        )

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_VALUE],
    )

    counts = {
        point.dimensions[AssessmentMetricDimensionKey.ASSESSMENT_VALUE]: point.values["COUNT"]
        for point in result
    }
    assert counts == {"4": 3, "10": 2, "4.5": 1, "4.05": 1, '"4.0"': 1, "true": 1}


def test_query_assessment_value_avg_by_name(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_value_avg_by_name")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessments_data = [
        ("accuracy", 0.8),
        ("accuracy", 0.9),
        ("accuracy", 0.85),
        ("precision", 0.7),
        ("precision", 0.75),
        ("quality", "high"),
    ]

    for name, value in assessments_data:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )

    # Only 2 results - "quality" is excluded because non-numeric values result in None
    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "accuracy"},
        "values": {"AVG": pytest.approx(0.85, abs=0.01)},
    }
    assert asdict(result[1]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "precision"},
        "values": {"AVG": pytest.approx(0.725, abs=0.01)},
    }


def test_query_assessment_value_with_boolean_values(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_value_with_boolean")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessments_data = [
        ("correctness", True),
        ("correctness", True),
        ("correctness", False),
        ("correctness", True),
    ]

    for name, value in assessments_data:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "correctness"},
        "values": {"AVG": pytest.approx(3 / 4, abs=0.01)},
    }


def test_query_assessment_value_with_yes_no_string_values(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_value_with_yes_no")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessments_data = [
        ("quality", CategoricalRating.YES),
        ("quality", CategoricalRating.YES),
        ("quality", CategoricalRating.NO),
        ("quality", CategoricalRating.YES),
        ("quality", CategoricalRating.UNKNOWN),
    ]

    for name, value in assessments_data:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "quality"},
        "values": {"AVG": pytest.approx(0.75, abs=0.01)},
    }


@pytest.mark.parametrize(
    "percentile_value",
    [50.0, 75.0, 90.0, 95.0, 99.0],
)
def test_query_assessment_value_percentiles(
    store: SqlAlchemyStore,
    percentile_value: float,
):
    exp_id = store.create_experiment(f"test_assessment_value_p{percentile_value}")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessments_data_accuracy = [
        ("accuracy", 0.1),
        ("accuracy", 0.2),
        ("accuracy", 0.3),
        ("accuracy", 0.4),
        ("accuracy", 0.5),
    ]
    assessments_data_score = [
        ("score", 10.0),
        ("score", 20.0),
        ("score", 30.0),
    ]

    for name, value in assessments_data_accuracy + assessments_data_score:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[
            MetricAggregation(
                aggregation_type=AggregationType.PERCENTILE, percentile_value=percentile_value
            )
        ],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )

    accuracy_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    score_values = [10.0, 20.0, 30.0]

    expected_accuracy = pytest.approx(
        np.percentile(accuracy_values, percentile_value),
        abs=0.01,
    )
    expected_score = pytest.approx(
        np.percentile(score_values, percentile_value),
        abs=0.01,
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "accuracy"},
        "values": {f"P{percentile_value}": expected_accuracy},
    }
    assert asdict(result[1]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "score"},
        "values": {f"P{percentile_value}": expected_score},
    }


def test_query_assessment_value_mixed_types(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_value_mixed_types")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessments_data = [
        ("rating", 5.0),
        ("rating", 4.5),
        ("rating", 3.0),
        ("status", "good"),
        ("status", "bad"),
        ("passed", True),
        ("passed", False),
        ("passed", True),
    ]

    for name, value in assessments_data:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )

    # Only 2 results - "status" is excluded because non-numeric values result in None
    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "passed"},
        "values": {"AVG": pytest.approx(2.0 / 3.0, abs=0.01)},
    }
    assert asdict(result[1]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "rating"},
        "values": {"AVG": pytest.approx(12.5 / 3.0, abs=0.01)},
    }


def test_query_assessment_value_multiple_aggregations(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_value_multiple_aggs")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessments_data = [
        ("score", 10.0),
        ("score", 20.0),
        ("score", 30.0),
        ("score", 40.0),
        ("score", 50.0),
    ]

    for name, value in assessments_data:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.AVG),
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=50),
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=95),
        ],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )

    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    expected_p50 = pytest.approx(np.percentile(values, 50.0), abs=0.01)
    expected_p95 = pytest.approx(np.percentile(values, 95.0), abs=0.01)

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "score"},
        "values": {"AVG": pytest.approx(30.0, abs=0.01), "P50": expected_p50, "P95": expected_p95},
    }


@pytest.mark.parametrize(
    "assessment_type",
    [Feedback, Expectation],
)
def test_query_assessment_value_no_dimensions(
    store: SqlAlchemyStore, assessment_type: type[Assessment]
):
    exp_id = store.create_experiment("test_assessment_value_no_dimensions")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessments_data = [
        ("accuracy", 0.8),
        ("accuracy", 0.9),
        ("precision", 0.7),
        ("recall", 0.85),
    ]

    for name, value in assessments_data:
        assessment = assessment_type(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {},
        "values": {"AVG": pytest.approx(3.25 / 4, abs=0.01)},
    }


def test_query_assessment_value_with_time_bucket(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_value_time_bucket")

    # Base time in milliseconds (2020-01-01 00:00:00 UTC)
    base_time_ms = 1577836800000
    hour_ms = 60 * 60 * 1000

    # Create assessments with numeric values on traces from different times.
    assessment_data = [
        # Hour 0: avg should be (0.8 + 0.9) / 2 = 0.85
        (base_time_ms, "accuracy", 0.8),
        (base_time_ms + 10 * 60 * 1000, "accuracy", 0.9),
        # Hour 1: avg should be (0.7 + 0.75) / 2 = 0.725
        (base_time_ms + hour_ms, "precision", 0.7),
        (base_time_ms + hour_ms + 30 * 60 * 1000, "precision", 0.75),
        # Hour 2: avg should be 0.95
        (base_time_ms + 2 * hour_ms, "recall", 0.95),
    ]

    for timestamp, name, value in assessment_data:
        trace_id = f"tr-{uuid.uuid4().hex}"
        store.start_trace(
            TraceInfo(
                trace_id=trace_id,
                trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
                request_time=timestamp,
                execution_duration=100,
                state=TraceStatus.OK,
                tags={TraceTagKey.TRACE_NAME: "test_trace"},
            )
        )
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            create_time_ms=timestamp,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        time_interval_seconds=3600,
        start_time_ms=base_time_ms,
        end_time_ms=base_time_ms + 3 * hour_ms,
    )

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(base_time_ms / 1000, tz=timezone.utc).isoformat()
        },
        "values": {"AVG": pytest.approx(0.85, abs=0.01)},
    }
    assert asdict(result[1]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(
                (base_time_ms + hour_ms) / 1000, tz=timezone.utc
            ).isoformat()
        },
        "values": {"AVG": pytest.approx(0.725, abs=0.01)},
    }
    assert asdict(result[2]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {
            "time_bucket": datetime.fromtimestamp(
                (base_time_ms + 2 * hour_ms) / 1000, tz=timezone.utc
            ).isoformat()
        },
        "values": {"AVG": pytest.approx(0.95, abs=0.01)},
    }


@pytest.mark.parametrize(
    "assessment_type",
    [Feedback, Expectation],
)
def test_query_assessment_invalid_values(store: SqlAlchemyStore, assessment_type: type[Assessment]):
    exp_id = store.create_experiment("test_assessment_invalid_values")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessments_data = [
        ("string_score", json.dumps("test")),
        ("list_score", json.dumps([1, 2, 3])),
        ("dict_score", json.dumps({"a": 1, "b": 2})),
    ]

    for name, value in assessments_data:
        assessment = assessment_type(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
    )

    # No results - all values are non-numeric so all aggregations return None
    assert len(result) == 0


def test_query_assessment_value_with_null_value(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_value_null_value")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessment = Feedback(
        trace_id=trace_id,
        name="score",
        value=None,
        error=AssessmentError(
            error_message="Null value",
            error_code="NULL_VALUE",
        ),
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"),
    )
    store.create_assessment(assessment)
    assessment = Feedback(
        trace_id=trace_id,
        name="score",
        value=12,
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"),
    )
    store.create_assessment(assessment)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=["assessment_name"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {"assessment_name": "score"},
        "values": {"AVG": 12},
    }


def test_query_assessment_value_with_assessment_name_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_value_with_filter")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create multiple assessments with different names
    assessments_data = [
        ("accuracy", 0.8),
        ("accuracy", 0.9),
        ("precision", 0.7),
        ("recall", 0.85),
    ]

    for name, value in assessments_data:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    # Query with assessment_name filter
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_VALUE,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[AssessmentMetricDimensionKey.ASSESSMENT_NAME],
        filters=["assessment.name = 'accuracy'"],
    )

    # Should only return accuracy results
    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_VALUE,
        "dimensions": {AssessmentMetricDimensionKey.ASSESSMENT_NAME: "accuracy"},
        "values": {"AVG": pytest.approx(0.85, abs=0.01)},
    }


def test_query_assessment_with_type_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_with_type_filter")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create feedback assessments
    for i in range(3):
        assessment = Feedback(
            trace_id=trace_id,
            name=f"feedback_{i}",
            value=0.8,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    # Create expectation assessments
    for i in range(2):
        assessment = Expectation(
            trace_id=trace_id,
            name=f"expectation_{i}",
            value="expected",
            source=AssessmentSource(source_type=AssessmentSourceType.CODE, source_id="test_suite"),
        )
        store.create_assessment(assessment)

    # Query with assessment.type = 'feedback'
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["assessment.type = 'feedback'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {},
        "values": {"COUNT": 3},
    }

    # Query with assessment.type = 'expectation'
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=["assessment.type = 'expectation'"],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


def test_query_assessment_with_combined_name_and_type_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_combined_filters")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create feedback assessments with different names
    feedback_data = [
        ("accuracy", 0.8),
        ("accuracy", 0.9),
        ("precision", 0.7),
    ]
    for name, value in feedback_data:
        assessment = Feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"
            ),
        )
        store.create_assessment(assessment)

    # Create expectation assessments
    expectation_data = [
        ("accuracy", "expected_value"),
        ("recall", "expected_value"),
    ]
    for name, value in expectation_data:
        assessment = Expectation(
            trace_id=trace_id,
            name=name,
            value=value,
            source=AssessmentSource(source_type=AssessmentSourceType.CODE, source_id="test_suite"),
        )
        store.create_assessment(assessment)

    # Query with both type and name filters - should only return feedback with name 'accuracy'
    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.ASSESSMENTS,
        metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        filters=[
            "assessment.type = 'feedback'",
            "assessment.name = 'accuracy'",
        ],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": AssessmentMetricKey.ASSESSMENT_COUNT,
        "dimensions": {},
        "values": {"COUNT": 2},
    }


@pytest.mark.parametrize(
    ("filter_string", "error_match"),
    [
        ("name = 'accuracy'", r"Invalid identifier 'name'"),
        (
            "assessment.name != 'accuracy'",
            r"Invalid comparator: '!=', only '=' operator is supported",
        ),
        ("assessment.invalid_field = 'value'", r"Invalid entity 'invalid_field' specified"),
        ("assessment.name.extra = 'value'", r"does not require a key"),
        ("assessment.type LIKE 'feed%'", r"only '=' operator is supported"),
        ("assessment.value = '0.8'", r"Invalid entity 'value' specified"),
    ],
)
def test_query_assessments_metrics_invalid_filters(
    store: SqlAlchemyStore, filter_string: str, error_match: str
):
    exp_id = store.create_experiment("test_assessment_invalid_filters")

    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    assessment = Feedback(
        trace_id=trace_id,
        name="accuracy",
        value=0.8,
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="user@test.com"),
    )
    store.create_assessment(assessment)

    with pytest.raises(MlflowException, match=error_match):
        store.query_trace_metrics(
            experiment_ids=[exp_id],
            view_type=MetricViewType.ASSESSMENTS,
            metric_name=AssessmentMetricKey.ASSESSMENT_COUNT,
            aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
            filters=[filter_string],
        )


def test_query_span_metrics_cost_sum(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_cost_sum")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            "llm_call_1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.001,
                    "output_cost": 0.002,
                    "total_cost": 0.003,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        ),
        create_test_span(
            "trace1",
            "llm_call_2",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.002,
                    "output_cost": 0.003,
                    "total_cost": 0.005,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        ),
        create_test_span(
            "trace1",
            "llm_call_3",
            span_id=3,
            span_type="LLM",
            start_ns=1200000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.003,
                    "output_cost": 0.004,
                    "total_cost": 0.007,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {},
        "values": {"SUM": 0.015},
    }


def test_query_span_metrics_cost_by_model_name(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_cost_by_model")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            "gpt4_call_1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.01,
                    "output_cost": 0.02,
                    "total_cost": 0.03,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        ),
        create_test_span(
            "trace1",
            "gpt4_call_2",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.01,
                    "output_cost": 0.02,
                    "total_cost": 0.03,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        ),
        create_test_span(
            "trace1",
            "claude_call",
            span_id=3,
            span_type="LLM",
            start_ns=1200000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.005,
                    "output_cost": 0.015,
                    "total_cost": 0.02,
                },
                SpanAttributeKey.MODEL: "claude-3",
            },
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[SpanMetricDimensionKey.SPAN_MODEL_NAME],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_NAME: "claude-3"},
        "values": {"SUM": 0.02},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_NAME: "gpt-4"},
        "values": {"SUM": 0.06},
    }


def test_query_span_metrics_cost_avg_by_model_name(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_cost_avg_by_model")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            "gpt4_call_1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.01,
                    "output_cost": 0.02,
                    "total_cost": 0.03,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        ),
        create_test_span(
            "trace1",
            "gpt4_call_2",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.02,
                    "output_cost": 0.03,
                    "total_cost": 0.05,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[SpanMetricDimensionKey.SPAN_MODEL_NAME],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_NAME: "gpt-4"},
        "values": {"AVG": 0.04},
    }


def test_query_span_metrics_cost_multiple_aggregations(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_cost_multiple_agg")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            f"llm_call_{i}",
            span_id=i,
            span_type="LLM",
            start_ns=1000000000 + i * 100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": i,
                    "output_cost": i,
                    "total_cost": 2 * i,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        )
        for i in range(1, 6)
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.SUM),
            MetricAggregation(aggregation_type=AggregationType.AVG),
        ],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {},
        "values": {"SUM": 30.0, "AVG": 6.0},
    }


def test_query_span_metrics_input_output_cost(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_input_output_cost")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            "llm_call_1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.01,
                    "output_cost": 0.03,
                    "total_cost": 0.04,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        ),
        create_test_span(
            "trace1",
            "llm_call_2",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.02,
                    "output_cost": 0.04,
                    "total_cost": 0.06,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        ),
    ]
    store.log_spans(exp_id, spans)

    input_result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.INPUT_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
    )
    assert len(input_result) == 1
    assert asdict(input_result[0]) == {
        "metric_name": SpanMetricKey.INPUT_COST,
        "dimensions": {},
        "values": {"SUM": 0.03},
    }

    output_result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.OUTPUT_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
    )
    assert len(output_result) == 1
    assert asdict(output_result[0]) == {
        "metric_name": SpanMetricKey.OUTPUT_COST,
        "dimensions": {},
        "values": {"SUM": 0.07},
    }


def test_query_span_metrics_cost_across_multiple_traces(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_cost_multiple_traces")

    for i in range(3):
        trace_info = TraceInfo(
            trace_id=f"trace{i}",
            trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "test_trace"},
        )
        store.start_trace(trace_info)

        spans = [
            create_test_span(
                f"trace{i}",
                "llm_call",
                span_id=1,
                span_type="LLM",
                start_ns=1000000000,
                attributes={
                    SpanAttributeKey.LLM_COST: {
                        "input_cost": 0.01,
                        "output_cost": 0.02,
                        "total_cost": 0.03,
                    },
                    SpanAttributeKey.MODEL: "gpt-4",
                },
            ),
        ]
        store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[SpanMetricDimensionKey.SPAN_MODEL_NAME],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_NAME: "gpt-4"},
        "values": {"SUM": 0.09},
    }


@pytest.mark.parametrize("percentile_value", [50, 90, 95, 99])
def test_query_span_metrics_cost_percentiles(store: SqlAlchemyStore, percentile_value: float):
    exp_id = store.create_experiment(f"test_span_cost_percentile_{percentile_value}")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            f"llm_call_{i}",
            span_id=i,
            span_type="LLM",
            start_ns=1000000000 + i * 100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.005 * i,
                    "output_cost": 0.005 * i,
                    "total_cost": 0.01 * i,
                },
                SpanAttributeKey.MODEL: "gpt-4",
            },
        )
        for i in range(1, 11)
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[
            MetricAggregation(
                aggregation_type=AggregationType.PERCENTILE, percentile_value=percentile_value
            )
        ],
    )

    cost_values = [0.01 * i for i in range(1, 11)]
    expected_percentile = pytest.approx(
        np.percentile(cost_values, percentile_value),
        abs=0.001,
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {},
        "values": {f"P{percentile_value}": expected_percentile},
    }


def test_query_span_metrics_cost_by_model_provider(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_cost_by_provider")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            "openai_call_1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.01,
                    "output_cost": 0.02,
                    "total_cost": 0.03,
                },
                SpanAttributeKey.MODEL: "gpt-4",
                SpanAttributeKey.MODEL_PROVIDER: "openai",
            },
        ),
        create_test_span(
            "trace1",
            "openai_call_2",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.015,
                    "output_cost": 0.025,
                    "total_cost": 0.04,
                },
                SpanAttributeKey.MODEL: "gpt-4-turbo",
                SpanAttributeKey.MODEL_PROVIDER: "openai",
            },
        ),
        create_test_span(
            "trace1",
            "anthropic_call",
            span_id=3,
            span_type="LLM",
            start_ns=1200000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.005,
                    "output_cost": 0.015,
                    "total_cost": 0.02,
                },
                SpanAttributeKey.MODEL: "claude-3-5-sonnet",
                SpanAttributeKey.MODEL_PROVIDER: "anthropic",
            },
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[SpanMetricDimensionKey.SPAN_MODEL_PROVIDER],
    )

    assert len(result) == 2
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "anthropic"},
        "values": {"SUM": 0.02},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "openai"},
        "values": {"SUM": 0.07},
    }


def test_query_span_metrics_cost_avg_by_model_provider(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_cost_avg_by_provider")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            f"openai_call_{i}",
            span_id=i,
            span_type="LLM",
            start_ns=1000000000 + i * 100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.01 * i,
                    "output_cost": 0.01 * i,
                    "total_cost": 0.02 * i,
                },
                SpanAttributeKey.MODEL: "gpt-4",
                SpanAttributeKey.MODEL_PROVIDER: "openai",
            },
        )
        for i in range(1, 4)
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=[SpanMetricDimensionKey.SPAN_MODEL_PROVIDER],
    )

    assert len(result) == 1
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "openai"},
        "values": {"AVG": 0.04},
    }


def test_query_span_metrics_cost_by_model_name_and_provider(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_cost_by_name_and_provider")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            "gpt4_call",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.01,
                    "output_cost": 0.02,
                    "total_cost": 0.03,
                },
                SpanAttributeKey.MODEL: "gpt-4",
                SpanAttributeKey.MODEL_PROVIDER: "openai",
            },
        ),
        create_test_span(
            "trace1",
            "gpt4_turbo_call",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.005,
                    "output_cost": 0.015,
                    "total_cost": 0.02,
                },
                SpanAttributeKey.MODEL: "gpt-4-turbo",
                SpanAttributeKey.MODEL_PROVIDER: "openai",
            },
        ),
        create_test_span(
            "trace1",
            "claude_call",
            span_id=3,
            span_type="LLM",
            start_ns=1200000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.008,
                    "output_cost": 0.012,
                    "total_cost": 0.02,
                },
                SpanAttributeKey.MODEL: "claude-3-5-sonnet",
                SpanAttributeKey.MODEL_PROVIDER: "anthropic",
            },
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[
            SpanMetricDimensionKey.SPAN_MODEL_NAME,
            SpanMetricDimensionKey.SPAN_MODEL_PROVIDER,
        ],
    )

    assert len(result) == 3
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_MODEL_NAME: "claude-3-5-sonnet",
            SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "anthropic",
        },
        "values": {"SUM": 0.02},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_MODEL_NAME: "gpt-4",
            SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "openai",
        },
        "values": {"SUM": 0.03},
    }
    assert asdict(result[2]) == {
        "metric_name": SpanMetricKey.TOTAL_COST,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_MODEL_NAME: "gpt-4-turbo",
            SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "openai",
        },
        "values": {"SUM": 0.02},
    }


def test_query_span_metrics_input_output_cost_by_provider(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_input_output_cost_by_provider")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    spans = [
        create_test_span(
            "trace1",
            "openai_call",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.01,
                    "output_cost": 0.02,
                    "total_cost": 0.03,
                },
                SpanAttributeKey.MODEL: "gpt-4",
                SpanAttributeKey.MODEL_PROVIDER: "openai",
            },
        ),
        create_test_span(
            "trace1",
            "anthropic_call",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.005,
                    "output_cost": 0.015,
                    "total_cost": 0.02,
                },
                SpanAttributeKey.MODEL: "claude-3-5-sonnet",
                SpanAttributeKey.MODEL_PROVIDER: "anthropic",
            },
        ),
    ]
    store.log_spans(exp_id, spans)

    # Test INPUT_COST
    result_input = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.INPUT_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[SpanMetricDimensionKey.SPAN_MODEL_PROVIDER],
    )

    assert len(result_input) == 2
    assert asdict(result_input[0]) == {
        "metric_name": SpanMetricKey.INPUT_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "anthropic"},
        "values": {"SUM": 0.005},
    }
    assert asdict(result_input[1]) == {
        "metric_name": SpanMetricKey.INPUT_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "openai"},
        "values": {"SUM": 0.01},
    }

    # Test OUTPUT_COST
    result_output = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.OUTPUT_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[SpanMetricDimensionKey.SPAN_MODEL_PROVIDER],
    )

    assert len(result_output) == 2
    assert asdict(result_output[0]) == {
        "metric_name": SpanMetricKey.OUTPUT_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "anthropic"},
        "values": {"SUM": 0.015},
    }
    assert asdict(result_output[1]) == {
        "metric_name": SpanMetricKey.OUTPUT_COST,
        "dimensions": {SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "openai"},
        "values": {"SUM": 0.02},
    }


def test_query_span_metrics_count_by_span_status_and_model_provider(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_count_by_status_and_provider")

    trace_info = TraceInfo(
        trace_id="trace1",
        trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        tags={TraceTagKey.TRACE_NAME: "test_trace"},
    )
    store.start_trace(trace_info)

    # Create spans with different statuses and model providers
    spans = [
        # OpenAI OK spans
        create_test_span(
            "trace1",
            "openai_ok_1",
            span_id=1,
            span_type="LLM",
            start_ns=1000000000,
            status=trace_api.StatusCode.OK,
            attributes={SpanAttributeKey.MODEL_PROVIDER: "openai"},
        ),
        create_test_span(
            "trace1",
            "openai_ok_2",
            span_id=2,
            span_type="LLM",
            start_ns=1100000000,
            status=trace_api.StatusCode.OK,
            attributes={SpanAttributeKey.MODEL_PROVIDER: "openai"},
        ),
        # OpenAI ERROR span
        create_test_span(
            "trace1",
            "openai_error",
            span_id=3,
            span_type="LLM",
            start_ns=1200000000,
            status=trace_api.StatusCode.ERROR,
            attributes={SpanAttributeKey.MODEL_PROVIDER: "openai"},
        ),
        # Anthropic OK span
        create_test_span(
            "trace1",
            "anthropic_ok",
            span_id=4,
            span_type="LLM",
            start_ns=1300000000,
            status=trace_api.StatusCode.OK,
            attributes={SpanAttributeKey.MODEL_PROVIDER: "anthropic"},
        ),
        # Anthropic ERROR spans
        create_test_span(
            "trace1",
            "anthropic_error_1",
            span_id=5,
            span_type="LLM",
            start_ns=1400000000,
            status=trace_api.StatusCode.ERROR,
            attributes={SpanAttributeKey.MODEL_PROVIDER: "anthropic"},
        ),
        create_test_span(
            "trace1",
            "anthropic_error_2",
            span_id=6,
            span_type="LLM",
            start_ns=1500000000,
            status=trace_api.StatusCode.ERROR,
            attributes={SpanAttributeKey.MODEL_PROVIDER: "anthropic"},
        ),
        # Spans WITHOUT model provider - these should NOT appear in results
        create_test_span(
            "trace1",
            "no_provider_ok_1",
            span_id=7,
            span_type="CHAIN",
            start_ns=1600000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "no_provider_ok_2",
            span_id=8,
            span_type="CHAIN",
            start_ns=1700000000,
            status=trace_api.StatusCode.OK,
        ),
        create_test_span(
            "trace1",
            "no_provider_error",
            span_id=9,
            span_type="CHAIN",
            start_ns=1800000000,
            status=trace_api.StatusCode.ERROR,
        ),
    ]
    store.log_spans(exp_id, spans)

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.SPAN_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[SpanMetricDimensionKey.SPAN_STATUS, SpanMetricDimensionKey.SPAN_MODEL_PROVIDER],
    )

    # Results should be sorted by dimensions: first by status, then by provider.
    # Spans without model provider (None value) are filtered out.
    assert len(result) == 4
    assert asdict(result[0]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_STATUS: "ERROR",
            SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "anthropic",
        },
        "values": {"COUNT": 2},
    }
    assert asdict(result[1]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_STATUS: "ERROR",
            SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "openai",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[2]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_STATUS: "OK",
            SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "anthropic",
        },
        "values": {"COUNT": 1},
    }
    assert asdict(result[3]) == {
        "metric_name": SpanMetricKey.SPAN_COUNT,
        "dimensions": {
            SpanMetricDimensionKey.SPAN_STATUS: "OK",
            SpanMetricDimensionKey.SPAN_MODEL_PROVIDER: "openai",
        },
        "values": {"COUNT": 2},
    }


@pytest.fixture
def gateway_traces_setup(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_gateway_caller_dimension")
    # (trace_id, caller, total_tokens, span cost); the last trace never went through the gateway.
    traces_data = [
        ("gw1", "judge", 150, 0.01),
        ("gw2", "judge", 300, 0.02),
        ("gw3", "simulator", 225, 0.03),
        ("gw4", "OpenAI", 450, 0.04),
        ("app1", None, 600, 0.05),
    ]
    for trace_id, caller, total_tokens, cost in traces_data:
        trace_metadata = {
            TraceMetadataKey.TOKEN_USAGE: json.dumps({TraceMetricKey.TOTAL_TOKENS: total_tokens})
        }
        if caller is not None:
            trace_metadata[TraceMetadataKey.GATEWAY_CALLER] = caller
        store.start_trace(
            TraceInfo(
                trace_id=trace_id,
                trace_location=trace_location.TraceLocation.from_experiment_id(exp_id),
                request_time=get_current_time_millis(),
                execution_duration=100,
                state=TraceStatus.OK,
                trace_metadata=trace_metadata,
            )
        )
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    "llm_call",
                    span_id=1,
                    span_type="LLM",
                    attributes={
                        SpanAttributeKey.LLM_COST: {
                            "input_cost": cost / 2,
                            "output_cost": cost / 2,
                            "total_cost": cost,
                        },
                        SpanAttributeKey.MODEL: "gpt-4o-mini",
                    },
                )
            ],
        )
    return exp_id, store


@pytest.mark.parametrize(
    ("view_type", "metric_name", "aggregation", "dimension", "expected"),
    [
        (
            MetricViewType.TRACES,
            TraceMetricKey.TRACE_COUNT,
            AggregationType.COUNT,
            TraceMetricDimensionKey.GATEWAY_CALLER,
            {"OpenAI": 1, "judge": 2, "simulator": 1},
        ),
        (
            MetricViewType.TRACES,
            TraceMetricKey.TOTAL_TOKENS,
            AggregationType.SUM,
            TraceMetricDimensionKey.GATEWAY_CALLER,
            {"OpenAI": 450, "judge": 450, "simulator": 225},
        ),
        (
            MetricViewType.SPANS,
            SpanMetricKey.TOTAL_COST,
            AggregationType.SUM,
            SpanMetricDimensionKey.GATEWAY_CALLER,
            {"OpenAI": 0.04, "judge": 0.03, "simulator": 0.03},
        ),
    ],
)
def test_query_trace_metrics_grouped_by_gateway_caller(
    gateway_traces_setup, view_type, metric_name, aggregation, dimension, expected
):
    exp_id, store = gateway_traces_setup

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=view_type,
        metric_name=metric_name,
        aggregations=[MetricAggregation(aggregation_type=aggregation)],
        dimensions=[dimension],
    )

    # Traces without a gateway caller are left out rather than grouped under a null caller.
    actual = {dp.dimensions[dimension]: dp.values[aggregation.value] for dp in result}
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    ("view_type", "metric_name", "aggregation", "dimension", "expected"),
    [
        (
            MetricViewType.TRACES,
            TraceMetricKey.TRACE_COUNT,
            AggregationType.COUNT,
            TraceMetricDimensionKey.GATEWAY_CALLER,
            {"OpenAI": 1, "judge": 2, "simulator": 1},
        ),
        (
            MetricViewType.SPANS,
            SpanMetricKey.TOTAL_COST,
            AggregationType.SUM,
            SpanMetricDimensionKey.GATEWAY_CALLER,
            {"OpenAI": 0.04, "judge": 0.03, "simulator": 0.03},
        ),
    ],
)
def test_query_trace_metrics_repeated_gateway_caller_dimension(
    gateway_traces_setup, view_type, metric_name, aggregation, dimension, expected
):
    exp_id, store = gateway_traces_setup

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=view_type,
        metric_name=metric_name,
        aggregations=[MetricAggregation(aggregation_type=aggregation)],
        dimensions=[dimension, dimension],
    )

    actual = {dp.dimensions[dimension]: dp.values[aggregation.value] for dp in result}
    assert actual == pytest.approx(expected)
    assert all(set(dp.dimensions) == {dimension} for dp in result)


def test_query_trace_metrics_gateway_caller_dimension_with_caller_filter(gateway_traces_setup):
    exp_id, store = gateway_traces_setup

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.SPANS,
        metric_name=SpanMetricKey.TOTAL_COST,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
        dimensions=[SpanMetricDimensionKey.GATEWAY_CALLER],
        filters=[f'trace.metadata.`{TraceMetadataKey.GATEWAY_CALLER}` = "judge"'],
    )

    assert [(dp.dimensions, dp.values) for dp in result] == [
        ({SpanMetricDimensionKey.GATEWAY_CALLER: "judge"}, {"SUM": pytest.approx(0.03)})
    ]


def test_query_trace_metrics_gateway_caller_dimension_with_time_buckets(gateway_traces_setup):
    exp_id, store = gateway_traces_setup
    now = get_current_time_millis()

    result = store.query_trace_metrics(
        experiment_ids=[exp_id],
        view_type=MetricViewType.TRACES,
        metric_name=TraceMetricKey.TRACE_COUNT,
        aggregations=[MetricAggregation(aggregation_type=AggregationType.COUNT)],
        dimensions=[TraceMetricDimensionKey.GATEWAY_CALLER],
        time_interval_seconds=86400,
        start_time_ms=now - 86400 * 1000,
        end_time_ms=now + 86400 * 1000,
    )

    assert sum(dp.values["COUNT"] for dp in result) == 4
    assert all(
        set(dp.dimensions) == {"time_bucket", TraceMetricDimensionKey.GATEWAY_CALLER}
        for dp in result
    )


@pytest.mark.parametrize("filters", [None, ["trace.status = 'OK'"]])
def test_postgres_span_cost_gateway_caller_joins_through_the_span(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch, filters
):
    statements = []

    def capture_statement(query):
        statements.append(str(query.statement.compile(dialect=postgresql.dialect())))
        return []

    monkeypatch.setattr(Query, "all", capture_statement)
    with store.ManagedSessionMaker() as session:
        query_metrics(
            view_type=MetricViewType.SPANS,
            db_type=db_types.POSTGRES,
            query=store.trace_store._trace_query(session),
            metric_name=SpanMetricKey.TOTAL_COST,
            aggregations=[MetricAggregation(aggregation_type=AggregationType.SUM)],
            dimensions=[SpanMetricDimensionKey.GATEWAY_CALLER],
            filters=filters,
            time_interval_seconds=None,
            max_results=1000,
            accessible_experiment_ids=[7],
        )

    # Without trace filters PostgreSQL queries spans alone, so the join must not need trace_info.
    assert (
        "JOIN trace_request_metadata AS gateway_caller_metadata "
        "ON gateway_caller_metadata.request_id = spans.trace_id"
    ) in statements[0]
