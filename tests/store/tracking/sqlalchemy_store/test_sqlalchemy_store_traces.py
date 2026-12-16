import asyncio
import contextlib
import json
import random
import re
import sqlite3
import threading
import time
import tracemalloc
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest
import sqlalchemy
from opentelemetry import trace as trace_api
from opentelemetry.proto.trace.v1.trace_pb2 import Span as OTelProtoSpan
from opentelemetry.sdk.resources import Resource as _OTelResource
from opentelemetry.sdk.trace import ReadableSpan as OTelReadableSpan
from sqlalchemy.dialects import mssql, mysql, postgresql
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

import mlflow
import mlflow.store.tracing.sqlalchemy_store as sqlalchemy_store_module
import mlflow.tracing.trace_archival_service as trace_archival_service_module
from mlflow.entities import (
    AssessmentSource,
    Expectation,
    ExperimentTag,
    Feedback,
    Link,
    SpanType,
    ViewType,
    trace_location,
)
from mlflow.entities.model_registry import PromptVersion
from mlflow.entities.span import Span, create_mlflow_span
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_state import TraceState
from mlflow.entities.trace_status import TraceStatus
from mlflow.entities.workspace import TraceArchivalConfig, Workspace
from mlflow.environment_variables import (
    MLFLOW_SQL_TRACE_ROLLUPS_ENABLED,
    MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS,
    MLFLOW_TRACE_ARCHIVAL_CONFIG,
    MLFLOW_TRACE_DELETE_MAX_WORKERS,
)
from mlflow.exceptions import (
    MlflowException,
    MlflowNotImplementedException,
    MlflowTraceDataCorrupted,
    MlflowTracingException,
)
from mlflow.protos.databricks_pb2 import (
    BAD_REQUEST,
    DEADLINE_EXCEEDED,
    INVALID_PARAMETER_VALUE,
    INVALID_STATE,
    RESOURCE_DOES_NOT_EXIST,
    TEMPORARILY_UNAVAILABLE,
    ErrorCode,
)
from mlflow.store.artifact.artifact_repo import ArtifactRepository
from mlflow.store.db.db_types import MSSQL, MYSQL, POSTGRES, SQLITE
from mlflow.store.db.utils import _get_managed_session_maker
from mlflow.store.entities.span_skill_link import SkillLinkRole, SpanSkillLink
from mlflow.store.tracing.sqlalchemy_store import SqlAlchemyTraceStore
from mlflow.store.tracking.dbmodels.models import (
    SqlSpan,
    SqlSpanMetrics,
    SqlSpanSkillLink,
    SqlTraceInfo,
    SqlTraceMetadata,
    SqlTraceMetrics,
    SqlTraceTag,
)
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.utils.trace_archival import _TraceArchiveCandidate, _TraceDeleteSelection
from mlflow.store.workspace.abstract_store import ResolvedTraceArchivalConfig
from mlflow.tracing.constant import (
    MAX_CHARS_IN_TRACE_INFO_METADATA,
    MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE,
    CostKey,
    SpanAttributeKey,
    SpansLocation,
    TokenUsageKey,
    TraceArchivalFailureReason,
    TraceExperimentTagKey,
    TraceMetadataKey,
    TraceSizeStatsKey,
    TraceTagKey,
)
from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME
from mlflow.tracing.utils import TraceJSONEncoder, dump_span_attribute_value
from mlflow.utils.file_utils import TempDir, local_file_uri_to_path
from mlflow.utils.mlflow_tags import (
    MLFLOW_ARTIFACT_LOCATION,
    MLFLOW_LINKED_SKILLS,
    MLFLOW_LINKED_SKILLS_TOTAL,
)
from mlflow.utils.time import get_current_time_millis
from mlflow.utils.uri import append_to_uri_path
from mlflow.utils.workspace_context import (
    ServerWorkspaceContext,
    WorkspaceContext,
    get_request_workspace,
    is_request_workspace_resolved,
)
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME, WORKSPACES_DIR_NAME

from tests.store.tracking.sqlalchemy_store.conftest import (
    IS_MSSQL,
    _create_experiments,
    _create_trace,
    create_mock_span_context,
    create_test_otel_span,
    create_test_span,
)

pytestmark = pytest.mark.notrackingurimock


def test_resolve_trace_archival_config_returns_defaults_for_single_tenant(
    store: SqlAlchemyStore, workspaces_enabled: bool
):
    if workspaces_enabled:
        pytest.skip("Workspace-aware resolution is covered separately.")

    resolved = store.resolve_trace_archival_config(
        default_trace_archival_location="s3://archive/default",
        default_retention="30d",
    )

    assert resolved.config == TraceArchivalConfig(
        location="s3://archive/default",
        retention="30d",
    )
    assert not resolved.append_workspace_prefix


def test_legacy_start_and_end_trace_v2(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_experiment")
    trace_info = store.deprecated_start_trace_v2(
        experiment_id=experiment_id,
        timestamp_ms=1234,
        request_metadata={"rq1": "foo", "rq2": "bar"},
        tags={"tag1": "apple", "tag2": "orange"},
    )
    request_id = trace_info.request_id

    assert trace_info.request_id is not None
    assert trace_info.experiment_id == experiment_id
    assert trace_info.timestamp_ms == 1234
    assert trace_info.execution_time_ms is None
    assert trace_info.status == TraceStatus.IN_PROGRESS
    assert trace_info.request_metadata == {
        "rq1": "foo",
        "rq2": "bar",
    }
    artifact_location = trace_info.tags[MLFLOW_ARTIFACT_LOCATION]
    assert artifact_location.endswith(f"/{experiment_id}/traces/{request_id}/artifacts")
    assert trace_info.tags == {
        "tag1": "apple",
        "tag2": "orange",
        MLFLOW_ARTIFACT_LOCATION: artifact_location,
    }
    assert trace_info.to_v3() == store.get_trace_info(request_id)

    trace_info = store.deprecated_end_trace_v2(
        request_id=request_id,
        timestamp_ms=2345,
        status=TraceStatus.OK,
        # Update one key and add a new key
        request_metadata={
            "rq1": "updated",
            "rq3": "baz",
        },
        tags={"tag1": "updated", "tag3": "grape"},
    )
    assert trace_info.request_id == request_id
    assert trace_info.experiment_id == experiment_id
    assert trace_info.timestamp_ms == 1234
    assert trace_info.execution_time_ms == 2345 - 1234
    assert trace_info.status == TraceStatus.OK
    assert trace_info.request_metadata == {
        "rq1": "updated",
        "rq2": "bar",
        "rq3": "baz",
    }
    assert trace_info.tags == {
        "tag1": "updated",
        "tag2": "orange",
        "tag3": "grape",
        MLFLOW_ARTIFACT_LOCATION: artifact_location,
    }
    assert trace_info.to_v3() == store.get_trace_info(request_id)


def test_legacy_trace_v2_writes_reserved_fields_to_authoritative_columns(
    store: SqlAlchemyStore,
):
    experiment_id = store.create_experiment("test_legacy_reserved_fields")
    trace_info = store.deprecated_start_trace_v2(
        experiment_id=experiment_id,
        timestamp_ms=1234,
        request_metadata={
            TraceMetadataKey.TRACE_SESSION: "session-1",
            TraceMetadataKey.TOKEN_USAGE: json.dumps({
                TokenUsageKey.INPUT_TOKENS: 4,
                TokenUsageKey.OUTPUT_TOKENS: 6,
                TokenUsageKey.TOTAL_TOKENS: 10,
            }),
            TraceMetadataKey.COST: json.dumps({
                CostKey.INPUT_COST: 0.04,
                CostKey.OUTPUT_COST: 0.06,
                CostKey.TOTAL_COST: 0.1,
            }),
        },
        tags={TraceTagKey.TRACE_NAME: "initial-name"},
    )

    trace_info = store.deprecated_end_trace_v2(
        request_id=trace_info.request_id,
        timestamp_ms=2345,
        status=TraceStatus.OK,
        request_metadata={
            TraceMetadataKey.TOKEN_USAGE: json.dumps({"total_tokens": 20}),
            TraceMetadataKey.COST: json.dumps({CostKey.TOTAL_COST: 0.2}),
        },
        tags={TraceTagKey.TRACE_NAME: "final-name"},
    )

    assert trace_info.tags[TraceTagKey.TRACE_NAME] == "final-name"
    assert trace_info.request_metadata[TraceMetadataKey.TRACE_SESSION] == "session-1"
    assert json.loads(trace_info.request_metadata[TraceMetadataKey.TOKEN_USAGE]) == {
        TokenUsageKey.INPUT_TOKENS: 4,
        TokenUsageKey.OUTPUT_TOKENS: 6,
        TokenUsageKey.TOTAL_TOKENS: 20,
    }
    assert json.loads(trace_info.request_metadata[TraceMetadataKey.COST]) == {
        CostKey.INPUT_COST: 0.04,
        CostKey.OUTPUT_COST: 0.06,
        CostKey.TOTAL_COST: 0.2,
    }

    with store.ManagedSessionMaker() as session:
        sql_trace_info = session.get(SqlTraceInfo, trace_info.request_id)
        assert sql_trace_info.trace_name == "final-name"
        assert sql_trace_info.session_id == "session-1"
        assert sql_trace_info.input_tokens == 4
        assert sql_trace_info.output_tokens == 6
        assert sql_trace_info.total_tokens == 20
        assert sql_trace_info.input_cost == 0.04
        assert sql_trace_info.output_cost == 0.06
        assert sql_trace_info.total_cost == 0.2
        assert (
            session
            .query(SqlTraceTag)
            .filter_by(request_id=trace_info.request_id, key=TraceTagKey.TRACE_NAME)
            .count()
            == 0
        )
        assert (
            session
            .query(SqlTraceMetadata)
            .filter(
                SqlTraceMetadata.request_id == trace_info.request_id,
                SqlTraceMetadata.key.in_([
                    TraceMetadataKey.TRACE_SESSION,
                    TraceMetadataKey.TOKEN_USAGE,
                    TraceMetadataKey.COST,
                ]),
            )
            .count()
            == 0
        )


def test_start_trace(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_experiment")
    trace_info = TraceInfo(
        trace_id="tr-123",
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1234,
        execution_duration=100,
        state=TraceState.OK,
        tags={"tag1": "apple", "tag2": "orange"},
        trace_metadata={"rq1": "foo", "rq2": "bar"},
    )
    trace_info = store.start_trace(trace_info)
    trace_id = trace_info.trace_id

    assert trace_info.trace_id is not None
    assert trace_info.experiment_id == experiment_id
    assert trace_info.request_time == 1234
    assert trace_info.execution_duration == 100
    assert trace_info.state == TraceState.OK
    assert {"rq1": "foo", "rq2": "bar"}.items() <= trace_info.trace_metadata.items()
    assert trace_info.trace_metadata.get(TraceMetadataKey.TRACE_INFO_FINALIZED) == "true"
    artifact_location = trace_info.tags[MLFLOW_ARTIFACT_LOCATION]
    assert artifact_location.endswith(f"/{experiment_id}/traces/{trace_id}/artifacts")
    assert trace_info.tags == {
        "tag1": "apple",
        "tag2": "orange",
        MLFLOW_ARTIFACT_LOCATION: artifact_location,
    }
    assert trace_info == store.get_trace_info(trace_id)


@pytest.mark.parametrize("merge", [False, True])
def test_start_trace_stringifies_non_string_tag_and_metadata_values(
    store: SqlAlchemyStore, merge: bool
):
    experiment_id = store.create_experiment("test_experiment")
    location = trace_location.TraceLocation.from_experiment_id(experiment_id)
    if merge:
        store.start_trace(
            TraceInfo(
                trace_id="tr-123", trace_location=location, request_time=1234, state=TraceState.OK
            )
        )
    trace_info = TraceInfo(
        trace_id="tr-123",
        trace_location=location,
        request_time=1234,
        state=TraceState.OK,
        tags={"is_eval": True, "doc_ids": ["d1", "d2"], "name": "apple"},
        trace_metadata={"count": 3, "info": {"k": 3}, "user": "alice"},
    )

    store.start_trace(trace_info)

    stored = store.get_trace_info("tr-123")
    assert {"is_eval": "True", "doc_ids": "['d1', 'd2']", "name": "apple"}.items() <= (
        stored.tags.items()
    )
    assert {"count": "3", "info": "{'k': 3}", "user": "alice"}.items() <= (
        stored.trace_metadata.items()
    )


@pytest.mark.parametrize(
    "trace_id",
    [
        "",
        "..",
        ".",
        "tr-seed/..",
        "a/b",
        "/tmp/escaped",
        ".. ",
        ". ",
        "...",
        " ..",
        "%2e%2e",
        "%2e%2e%2fx",
        "tr-a?b",
        "tr-a#b",
        "..\t",
    ],
)
def test_start_trace_rejects_trace_ids_that_are_not_single_path_components(
    store: SqlAlchemyStore, trace_id: str
):
    experiment_id = store.create_experiment("test_experiment")
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1234,
        state=TraceState.OK,
    )

    with pytest.raises(MlflowException, match="parameter 'trace_id'") as exc_info:
        store.start_trace(trace_info)

    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"
    with pytest.raises(MlflowException, match="not found"):
        store.get_trace_info(trace_id)


def test_start_trace_allows_custom_single_component_trace_ids(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_experiment")
    trace_info = TraceInfo(
        trace_id="tr-custom.id",
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1234,
        state=TraceState.OK,
    )

    assert store.start_trace(trace_info).trace_id == "tr-custom.id"
    assert store.get_trace_info("tr-custom.id").trace_id == "tr-custom.id"


def test_log_spans_rejects_a_batch_with_an_invalid_new_trace_id(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_experiment")
    spans = [
        create_test_span("tr-valid", span_id=1, trace_num=1),
        create_test_span("..", span_id=2, trace_num=2),
    ]

    with pytest.raises(MlflowException, match="parameter 'trace_id'") as exc_info:
        store.log_spans(experiment_id, spans)

    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"
    with pytest.raises(MlflowException, match="not found"):
        store.get_trace_info("tr-valid")


@pytest.mark.parametrize("trace_id", ["%2e%2e", "tr-a?b", "tr-a#b"])
def test_existing_traces_with_uri_special_characters_accept_spans_and_can_be_deleted(
    store: SqlAlchemyStore, trace_id: str
):
    experiment_id = store.create_experiment("test_experiment")
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1234,
        state=TraceState.OK,
    )
    with mock.patch(
        "mlflow.store.tracing.sqlalchemy_store._validate_new_trace_id"
    ) as mock_validate:
        store.start_trace(trace_info)
    mock_validate.assert_called_once_with(trace_id)

    store.log_spans(experiment_id, [create_test_span(trace_id)])

    assert store.delete_traces(experiment_id, trace_ids=[trace_id]) == 1


@pytest.mark.parametrize(
    ("tags", "trace_metadata", "limit"),
    [
        (
            {TraceTagKey.TRACE_NAME: "n" * (MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE + 1)},
            {},
            MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE,
        ),
        (
            {},
            {TraceMetadataKey.TRACE_SESSION: "s" * (MAX_CHARS_IN_TRACE_INFO_METADATA + 1)},
            MAX_CHARS_IN_TRACE_INFO_METADATA,
        ),
    ],
)
def test_start_trace_rejects_oversized_promoted_dimensions(
    store: SqlAlchemyStore, tags, trace_metadata, limit
):
    experiment_id = store.create_experiment(f"test_oversized_trace_dimension_{limit}")
    trace_info = TraceInfo(
        trace_id=f"tr-oversized-{limit}",
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1234,
        execution_duration=100,
        state=TraceState.OK,
        tags=tags,
        trace_metadata=trace_metadata,
    )

    with pytest.raises(MlflowException, match=rf"maximum length of {limit}"):
        store.start_trace(trace_info)


def test_set_trace_tag_rejects_oversized_trace_name(store_and_trace_info):
    store, trace_info = store_and_trace_info

    with pytest.raises(
        MlflowException, match=rf"maximum length of {MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE}"
    ):
        store.set_trace_tag(
            trace_info.trace_id,
            TraceTagKey.TRACE_NAME,
            "n" * (MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE + 1),
        )


@pytest.fixture
def store_with_traces(store):
    exp1 = store.create_experiment("exp1")
    exp2 = store.create_experiment("exp2")

    _create_trace(
        store,
        "tr-0",
        exp2,
        request_time=0,
        execution_duration=6,
        state=TraceState.OK,
        tags={"mlflow.traceName": "ddd"},
        trace_metadata={TraceMetadataKey.SOURCE_RUN: "run0"},
    )
    _create_trace(
        store,
        "tr-1",
        exp2,
        request_time=1,
        execution_duration=2,
        state=TraceState.ERROR,
        tags={"mlflow.traceName": "aaa", "fruit": "apple", "color": "red"},
        trace_metadata={TraceMetadataKey.SOURCE_RUN: "run1"},
    )
    _create_trace(
        store,
        "tr-2",
        exp1,
        request_time=2,
        execution_duration=4,
        state=TraceState.STATE_UNSPECIFIED,
        tags={"mlflow.traceName": "bbb", "fruit": "apple", "color": "green"},
    )
    _create_trace(
        store,
        "tr-3",
        exp1,
        request_time=3,
        execution_duration=10,
        state=TraceState.OK,
        tags={"mlflow.traceName": "ccc", "fruit": "orange"},
    )
    _create_trace(
        store,
        "tr-4",
        exp1,
        request_time=4,
        execution_duration=10,
        state=TraceState.OK,
        tags={"mlflow.traceName": "ddd", "color": "blue"},
    )

    return store


@pytest.mark.parametrize(
    ("order_by", "expected_ids"),
    [
        # Default order: descending by start time
        ([], ["tr-4", "tr-3", "tr-2", "tr-1", "tr-0"]),
        # Order by start time
        (["timestamp"], ["tr-0", "tr-1", "tr-2", "tr-3", "tr-4"]),
        (["timestamp DESC"], ["tr-4", "tr-3", "tr-2", "tr-1", "tr-0"]),
        # Order by execution_time and timestamp
        (
            ["execution_time DESC", "timestamp ASC"],
            ["tr-3", "tr-4", "tr-0", "tr-2", "tr-1"],
        ),
        # Order by end time (timestamp + execution_time)
        (["end_time"], ["tr-1", "tr-2", "tr-0", "tr-3", "tr-4"]),
        (["end_time_ms DESC"], ["tr-4", "tr-3", "tr-2", "tr-0", "tr-1"]),
        # Order by experiment ID
        (["experiment_id"], ["tr-4", "tr-3", "tr-2", "tr-1", "tr-0"]),
        # Order by status
        (["status"], ["tr-1", "tr-4", "tr-3", "tr-0", "tr-2"]),
        # Order by name
        (["name"], ["tr-1", "tr-2", "tr-3", "tr-4", "tr-0"]),
        # Order by tag (null comes last)
        (["tag.fruit"], ["tr-2", "tr-1", "tr-3", "tr-4", "tr-0"]),
        # Order by multiple tags
        (["tag.fruit", "tag.color"], ["tr-2", "tr-1", "tr-3", "tr-4", "tr-0"]),
        # Order by non-existent tag (should be ordered by default order)
        (["tag.nonexistent"], ["tr-4", "tr-3", "tr-2", "tr-1", "tr-0"]),
        # Order by run Id
        (["run_id"], ["tr-0", "tr-1", "tr-4", "tr-3", "tr-2"]),
    ],
)
def test_search_traces_order_by(store_with_traces, order_by, expected_ids):
    exp1 = store_with_traces.get_experiment_by_name("exp1").experiment_id
    exp2 = store_with_traces.get_experiment_by_name("exp2").experiment_id
    trace_infos, _ = store_with_traces.search_traces(
        locations=[exp1, exp2],
        filter_string=None,
        max_results=5,
        order_by=order_by,
    )
    actual_ids = [trace_info.trace_id for trace_info in trace_infos]
    assert actual_ids == expected_ids


@pytest.mark.parametrize(
    ("order_by", "needs_null_ordering"),
    [
        ("timestamp ASC", False),
        ("timestamp DESC", False),
        ("experiment_id", False),
        ("status", False),
        ("execution_time DESC", True),
        ("end_time DESC", False),
        ("name", True),
        ("tag.nonexistent", True),
        ("run_id", True),
    ],
)
def test_search_traces_order_by_null_handling(store, order_by, needs_null_ordering):
    with store.ManagedSessionMaker() as session:
        selects, clauses, joins = sqlalchemy_store_module._get_orderby_clauses_for_search_traces(
            [order_by], session
        )
        query = session.query(SqlTraceInfo, *selects)
        for join in joins:
            query = query.outerjoin(join, SqlTraceInfo.request_id == join.c.request_id)
        statement = str(query.order_by(*clauses).statement.compile(dialect=postgresql.dialect()))

    assert ("CASE WHEN" in statement) == needs_null_ordering
    assert statement.endswith("trace_info.request_id ASC") or statement.endswith(
        "trace_info.request_id"
    )
    if order_by.startswith("timestamp"):
        direction = " DESC" if order_by.endswith("DESC") else ""
        assert f"ORDER BY trace_info.timestamp_ms{direction}, trace_info.request_id" in statement


def test_search_traces_timeout_is_ignored_on_sqlite(store, monkeypatch):
    if store.db_type != SQLITE:
        pytest.skip("Other databases are covered by tests/db/test_search_traces_timeout.py")

    exp_id = _create_experiments(store, "test_search_traces_timeout")
    _create_trace(store, "tr-0", exp_id)
    monkeypatch.setenv(MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS.name, "0.001")
    statements = []

    def capture(conn, cursor, statement, *args):
        statements.append(statement)

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", capture)
    try:
        traces, _ = store.search_traces(locations=[exp_id])
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", capture)

    assert [t.trace_id for t in traces] == ["tr-0"]
    assert not any("statement_timeout" in s or "MAX_EXECUTION_TIME" in s for s in statements)


class _FakeDriverError(Exception):
    def __init__(self, *args, pgcode=None, sqlstate=None):
        super().__init__(*args)
        self.pgcode = pgcode
        self.sqlstate = sqlstate


def _dbapi_error(orig):
    return sqlalchemy.exc.DBAPIError("SELECT 1", {}, orig)


@pytest.mark.parametrize(("value", "expected_ms"), [("0.0001", 1), ("1.5", 1500)])
def test_search_traces_timeout_is_applied_on_postgres(store, monkeypatch, value, expected_ms):
    monkeypatch.setenv(MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS.name, value)
    monkeypatch.setattr(store, "db_type", POSTGRES)
    session = mock.MagicMock()
    stmt = mock.MagicMock()

    assert store.trace_store._apply_search_traces_timeout(session, stmt) is stmt
    session.execute.assert_called_once()
    assert session.execute.call_args.args[1] == {"timeout": str(expected_ms)}
    stmt.prefix_with.assert_not_called()


@pytest.mark.parametrize(("value", "expected_ms"), [("0.0001", 1), ("1.5", 1500)])
def test_search_traces_timeout_is_applied_on_mysql(store, monkeypatch, value, expected_ms):
    monkeypatch.setenv(MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS.name, value)
    monkeypatch.setattr(store, "db_type", MYSQL)
    session = mock.MagicMock()
    stmt = mock.MagicMock()

    assert (
        store.trace_store._apply_search_traces_timeout(session, stmt)
        is stmt.prefix_with.return_value
    )
    stmt.prefix_with.assert_called_once_with(f"/*+ MAX_EXECUTION_TIME({expected_ms}) */")
    session.execute.assert_not_called()


@pytest.mark.parametrize("value", [None, "0", "-1", "inf", "nan"])
@pytest.mark.parametrize(
    ("db_type", "orig"),
    [(POSTGRES, _FakeDriverError(pgcode="57014")), (MYSQL, _FakeDriverError(3024, "timeout"))],
)
def test_search_traces_timeout_is_disabled(store, monkeypatch, value, db_type, orig):
    if value is None:
        monkeypatch.delenv(MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS.name, raising=False)
    else:
        monkeypatch.setenv(MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS.name, value)
    monkeypatch.setattr(store, "db_type", db_type)
    session = mock.MagicMock()
    stmt = mock.MagicMock()

    assert store.trace_store._apply_search_traces_timeout(session, stmt) is stmt
    session.execute.assert_not_called()
    stmt.prefix_with.assert_not_called()
    # A cancel from the server's own limit must not be attributed to the disabled variable.
    assert not store.trace_store._is_search_traces_timeout_error(_dbapi_error(orig))


@pytest.mark.parametrize(
    ("db_type", "orig", "expected"),
    [
        (POSTGRES, _FakeDriverError(pgcode="57014"), True),
        (POSTGRES, _FakeDriverError(sqlstate="57014"), True),
        (POSTGRES, _FakeDriverError(pgcode="40P01"), False),
        (POSTGRES, _FakeDriverError(), False),
        (MYSQL, _FakeDriverError(3024, "maximum statement execution time exceeded"), True),
        (MYSQL, _FakeDriverError(1205, "lock wait timeout exceeded"), False),
        (MYSQL, _FakeDriverError(), False),
        (SQLITE, _FakeDriverError(pgcode="57014"), False),
    ],
)
def test_is_search_traces_timeout_error(store, monkeypatch, db_type, orig, expected):
    monkeypatch.setenv(MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS.name, "1")
    monkeypatch.setattr(store, "db_type", db_type)

    assert store.trace_store._is_search_traces_timeout_error(_dbapi_error(orig)) is expected


def test_search_traces_raises_deadline_exceeded_on_timeout(store, monkeypatch):
    exp_id = _create_experiments(store, "test_search_traces_timeout_error")
    _create_trace(store, "tr-0", exp_id)
    monkeypatch.setenv(MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS.name, "2.5")
    monkeypatch.setattr(store, "db_type", POSTGRES)
    monkeypatch.setattr(
        store.trace_store, "_apply_search_traces_timeout", lambda session, stmt: stmt
    )
    error = _dbapi_error(_FakeDriverError(pgcode="57014"))
    monkeypatch.setattr(
        sqlalchemy_store_module, "_build_trace_infos_from_rows", mock.Mock(side_effect=error)
    )

    with pytest.raises(MlflowException, match="2.5 second limit") as exc_info:
        store.search_traces(locations=[exp_id])

    assert exc_info.value.error_code == ErrorCode.Name(DEADLINE_EXCEEDED)
    assert exc_info.value.__cause__ is error


def test_search_traces_reraises_other_database_errors(store, monkeypatch):
    exp_id = _create_experiments(store, "test_search_traces_other_error")
    _create_trace(store, "tr-0", exp_id)
    monkeypatch.setenv(MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS.name, "2.5")
    monkeypatch.setattr(store, "db_type", POSTGRES)
    monkeypatch.setattr(
        store.trace_store, "_apply_search_traces_timeout", lambda session, stmt: stmt
    )
    error = _dbapi_error(_FakeDriverError("deadlock detected", pgcode="40P01"))
    monkeypatch.setattr(
        sqlalchemy_store_module, "_build_trace_infos_from_rows", mock.Mock(side_effect=error)
    )

    with pytest.raises(MlflowException, match="deadlock detected") as exc_info:
        store.search_traces(locations=[exp_id])

    assert exc_info.value.error_code == ErrorCode.Name(BAD_REQUEST)
    assert exc_info.value.__cause__ is error


@pytest.mark.parametrize("direction", ["ASC", "DESC"])
def test_search_traces_order_by_nullable_attribute(store, direction):
    exp_id = store.create_experiment("nullable-ordering")
    _create_trace(store, "tr-missing", exp_id, execution_duration=None)
    _create_trace(store, "tr-fast", exp_id, execution_duration=1)
    _create_trace(store, "tr-slow", exp_id, execution_duration=2)

    traces, _ = store.search_traces([exp_id], order_by=[f"execution_time {direction}"])
    ordered_ids = ["tr-fast", "tr-slow"] if direction == "ASC" else ["tr-slow", "tr-fast"]
    assert [trace.trace_id for trace in traces] == [*ordered_ids, "tr-missing"]


@pytest.mark.parametrize(
    ("filter_string", "expected_ids"),
    [
        # Search by name
        ("name = 'aaa'", ["tr-1"]),
        ("name != 'aaa'", ["tr-4", "tr-3", "tr-2", "tr-0"]),
        # Search by status
        ("status = 'OK'", ["tr-4", "tr-3", "tr-0"]),
        ("status != 'OK'", ["tr-2", "tr-1"]),
        ("attributes.status = 'OK'", ["tr-4", "tr-3", "tr-0"]),
        ("attributes.name != 'aaa'", ["tr-4", "tr-3", "tr-2", "tr-0"]),
        ("trace.status = 'OK'", ["tr-4", "tr-3", "tr-0"]),
        ("trace.name != 'aaa'", ["tr-4", "tr-3", "tr-2", "tr-0"]),
        # Search by timestamp
        ("`timestamp` >= 1 AND execution_time < 10", ["tr-2", "tr-1"]),
        # Search by tag
        ("tag.fruit = 'apple'", ["tr-2", "tr-1"]),
        # tags is an alias for tag
        ("tags.fruit = 'apple' and tags.color != 'red'", ["tr-2"]),
        # Search by request metadata
        ("run_id = 'run0'", ["tr-0"]),
        (f"request_metadata.{TraceMetadataKey.SOURCE_RUN} = 'run0'", ["tr-0"]),
        (f"request_metadata.{TraceMetadataKey.SOURCE_RUN} = 'run1'", ["tr-1"]),
        (f"request_metadata.`{TraceMetadataKey.SOURCE_RUN}` = 'run0'", ["tr-0"]),
        (f"metadata.{TraceMetadataKey.SOURCE_RUN} = 'run0'", ["tr-0"]),
        (f"metadata.{TraceMetadataKey.SOURCE_RUN} != 'run0'", ["tr-1"]),
    ],
)
def test_search_traces_with_filter(store_with_traces, filter_string, expected_ids):
    exp1 = store_with_traces.get_experiment_by_name("exp1").experiment_id
    exp2 = store_with_traces.get_experiment_by_name("exp2").experiment_id

    trace_infos, _ = store_with_traces.search_traces(
        locations=[exp1, exp2],
        filter_string=filter_string,
        max_results=5,
        order_by=[],
    )
    actual_ids = [trace_info.trace_id for trace_info in trace_infos]
    assert actual_ids == expected_ids


def test_search_traces_with_skill_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_skill_filter")
    matching_trace = _create_trace(store, "skill-trace-1", exp_id)
    second_matching_trace = _create_trace(store, "skill-trace-2", exp_id)
    non_matching_trace = _create_trace(store, "skill-trace-3", exp_id)
    version_ten_trace = _create_trace(store, "skill-trace-10", exp_id)
    strict_name_trace = _create_trace(store, "skill-trace-strict", exp_id)
    multi_skill_trace = _create_trace(store, "skill-trace-multi", exp_id)

    store.trace_store.upsert_span_skill_links(
        matching_trace.trace_id,
        [
            _span_skill_link(skill_workspace=DEFAULT_WORKSPACE_NAME, span_id="span-1"),
            _span_skill_link(skill_workspace=DEFAULT_WORKSPACE_NAME, span_id="span-2"),
        ],
    )
    store.trace_store.upsert_span_skill_links(
        second_matching_trace.trace_id,
        [
            _span_skill_link(
                skill_workspace=DEFAULT_WORKSPACE_NAME,
                skill_version=2,
                span_id="span-3",
            ),
            _span_skill_link(
                skill_workspace=DEFAULT_WORKSPACE_NAME,
                skill_organization="acme",
                span_id="span-4",
            ),
        ],
    )
    store.trace_store.upsert_span_skill_links(
        non_matching_trace.trace_id,
        [
            _span_skill_link(
                skill_workspace=DEFAULT_WORKSPACE_NAME,
                skill_name="other-skill",
                span_id="span-5",
            )
        ],
    )
    store.trace_store.upsert_span_skill_links(
        version_ten_trace.trace_id,
        [
            _span_skill_link(
                skill_workspace=DEFAULT_WORKSPACE_NAME,
                skill_version=10,
                span_id="span-6",
            )
        ],
    )
    store.trace_store.upsert_span_skill_links(
        strict_name_trace.trace_id,
        [
            _span_skill_link(
                skill_workspace=DEFAULT_WORKSPACE_NAME,
                skill_name="review-strict",
                span_id="span-7",
            )
        ],
    )
    store.trace_store.upsert_span_skill_links(
        multi_skill_trace.trace_id,
        [
            _span_skill_link(
                skill_workspace=DEFAULT_WORKSPACE_NAME,
                skill_name="review",
                span_id="review-span",
            ),
            _span_skill_link(
                skill_workspace=DEFAULT_WORKSPACE_NAME,
                skill_name="lint",
                skill_version=4,
                span_id="lint-span",
            ),
        ],
    )

    traces, _ = store.search_traces([exp_id], filter_string="skill = 'review'")
    assert len(traces) == 4
    assert {trace.trace_id for trace in traces} == {
        matching_trace.trace_id,
        second_matching_trace.trace_id,
        version_ten_trace.trace_id,
        multi_skill_trace.trace_id,
    }

    traces, _ = store.search_traces([exp_id], filter_string="skill = 'review/2'")
    assert [trace.trace_id for trace in traces] == [second_matching_trace.trace_id]

    traces, _ = store.search_traces([exp_id], filter_string="skill = 'review/1'")
    assert {trace.trace_id for trace in traces} == {
        matching_trace.trace_id,
        multi_skill_trace.trace_id,
    }

    traces, _ = store.search_traces([exp_id], filter_string="skill = '@acme/review'")
    assert [trace.trace_id for trace in traces] == [second_matching_trace.trace_id]

    traces, _ = store.search_traces([exp_id], filter_string="skill = 'default:@acme/review'")
    assert [trace.trace_id for trace in traces] == [second_matching_trace.trace_id]

    traces, _ = store.search_traces([exp_id], filter_string="skill = 'review-strict/1'")
    assert [trace.trace_id for trace in traces] == [strict_name_trace.trace_id]

    traces, _ = store.search_traces([exp_id], filter_string="skill = 'review' AND skill = 'lint/4'")
    assert [trace.trace_id for trace in traces] == [multi_skill_trace.trace_id]


def test_search_traces_with_workspace_qualified_skill_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_skill_workspace_filter")
    shared_trace = _create_trace(store, "shared-skill-trace", exp_id)
    default_trace = _create_trace(store, "default-skill-trace", exp_id)
    mixed_reference_trace = _create_trace(store, "mixed-reference-trace", exp_id)
    multi_skill_trace = _create_trace(store, "multi-skill-trace", exp_id)
    split_skill_workspace_trace = _create_trace(store, "split-skill-workspace-trace", exp_id)

    store.trace_store.upsert_span_skill_links(
        shared_trace.trace_id,
        [_span_skill_link(skill_workspace="shared")],
    )
    store.trace_store.upsert_span_skill_links(
        default_trace.trace_id,
        [_span_skill_link(skill_workspace=DEFAULT_WORKSPACE_NAME)],
    )
    store.trace_store.upsert_span_skill_links(
        mixed_reference_trace.trace_id,
        [
            _span_skill_link(skill_workspace="shared", skill_name="other-skill"),
            _span_skill_link(
                skill_workspace=DEFAULT_WORKSPACE_NAME,
                skill_name="review",
            ),
        ],
    )
    store.trace_store.upsert_span_skill_links(
        multi_skill_trace.trace_id,
        [
            _span_skill_link(
                skill_workspace="shared",
                skill_name="review",
                span_id="review-span",
            ),
            _span_skill_link(
                skill_workspace="shared",
                skill_name="lint",
                skill_version=4,
                span_id="lint-span",
            ),
        ],
    )
    store.trace_store.upsert_span_skill_links(
        split_skill_workspace_trace.trace_id,
        [
            _span_skill_link(
                skill_workspace="shared",
                skill_name="review",
                span_id="shared-review-span",
            ),
            _span_skill_link(
                skill_workspace=DEFAULT_WORKSPACE_NAME,
                skill_name="lint",
                skill_version=4,
                span_id="default-lint-span",
            ),
        ],
    )

    traces, _ = store.search_traces([exp_id], filter_string="skill = 'shared:review'")
    assert {trace.trace_id for trace in traces} == {
        shared_trace.trace_id,
        multi_skill_trace.trace_id,
        split_skill_workspace_trace.trace_id,
    }

    traces, _ = store.search_traces(
        [exp_id],
        filter_string="skill = 'shared:review' AND skill = 'shared:lint/4'",
    )
    assert [trace.trace_id for trace in traces] == [multi_skill_trace.trace_id]

    traces, _ = store.search_traces(
        [exp_id],
        filter_string="skill = 'shared:review' AND skill = 'default:lint/4'",
    )
    assert [trace.trace_id for trace in traces] == [split_skill_workspace_trace.trace_id]


@pytest.mark.parametrize(
    "filter_string",
    [
        "skill != 'review'",
        "skill.workspace = 'shared'",
        "skill.workspace LIKE 'shared'",
        "skill = 'review@production'",
    ],
)
def test_search_traces_rejects_invalid_skill_filter(store: SqlAlchemyStore, filter_string):
    exp_id = store.create_experiment("test_invalid_skill_filter")
    with pytest.raises(MlflowException, match="(?i)skill|comparator|identity|version"):
        store.search_traces([exp_id], filter_string=filter_string)


def test_search_traces_with_skill_filter_pagination_time_order_and_empty_results(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("test_skill_filter_pagination")
    matching_traces = [
        _create_trace(store, f"skill-page-{index}", exp_id, request_time=index)
        for index in range(1, 4)
    ]
    for index, trace in enumerate(matching_traces, start=1):
        store.trace_store.upsert_span_skill_links(
            trace.trace_id,
            [
                _span_skill_link(
                    skill_workspace=DEFAULT_WORKSPACE_NAME,
                    skill_version=index,
                    span_id=f"page-span-{index}",
                )
            ],
        )

    page, token = store.search_traces(
        [exp_id],
        filter_string="skill = 'review' AND timestamp_ms >= 2",
        max_results=1,
        order_by=["timestamp ASC"],
    )
    assert [trace.trace_id for trace in page] == [matching_traces[1].trace_id]
    assert token is not None

    page, token = store.search_traces(
        [exp_id],
        filter_string="skill = 'review' AND timestamp_ms >= 2",
        max_results=1,
        order_by=["timestamp ASC"],
        page_token=token,
    )
    assert [trace.trace_id for trace in page] == [matching_traces[2].trace_id]
    assert token is None

    traces, token = store.search_traces(
        [exp_id], filter_string="skill = 'missing-skill'", order_by=["timestamp ASC"]
    )
    assert traces == []
    assert token is None


def test_search_traces_uses_narrow_child_projections(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("narrow-child-projections")
    _create_trace(
        store,
        "tr-narrow",
        experiment_id,
        trace_metadata={"metadata-key": "metadata-value"},
        tags={"tag-key": "tag-value"},
    )
    store.create_assessment(
        Feedback(
            name="quality",
            value=True,
            source=AssessmentSource(source_type="HUMAN", source_id="user@example.com"),
            trace_id="tr-narrow",
        )
    )

    statements = []

    def capture_statement(_conn, _cursor, statement, _parameters, _context, _executemany):
        statements.append(statement.lower())

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", capture_statement)
    try:
        traces, _ = store.search_traces(locations=[experiment_id])
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", capture_statement)

    assert len(traces) == 1
    trace = traces[0]
    assert trace.tags["tag-key"] == "tag-value"
    assert trace.trace_metadata["metadata-key"] == "metadata-value"
    assert [assessment.name for assessment in trace.assessments] == ["quality"]
    trace.to_proto()

    statements = [statement.replace('"', "").replace("`", "") for statement in statements]
    assert any(
        "trace_tags.request_id, trace_tags.key, trace_tags.value" in statement
        for statement in statements
    )
    assert any(
        "trace_request_metadata.request_id, trace_request_metadata.key, "
        "trace_request_metadata.value" in statement
        for statement in statements
    )


@pytest.mark.parametrize(
    ("filter_string", "error"),
    [
        ("invalid", r"Invalid clause\(s\) in filter string"),
        ("name = 'foo' AND invalid", r"Invalid clause\(s\) in filter string"),
        ("foo.bar = 'baz'", r"Invalid entity type 'foo'"),
        ("invalid = 'foo'", r"Invalid attribute key 'invalid'"),
        ("trace.tags.foo = 'bar'", r"Invalid attribute key 'tags\.foo'"),
        ("trace.status < 'OK'", r"Invalid comparator '<'"),
        ("name IN ('foo', 'bar')", r"Invalid comparator 'IN'"),
    ],
)
def test_search_traces_with_invalid_filter(store_with_traces, filter_string, error):
    exp1 = store_with_traces.get_experiment_by_name("exp1").experiment_id
    exp2 = store_with_traces.get_experiment_by_name("exp2").experiment_id

    with pytest.raises(MlflowException, match=error):
        store_with_traces.search_traces(
            locations=[exp1, exp2],
            filter_string=filter_string,
        )


@pytest.mark.parametrize(
    ("metadata_key", "first_value", "second_value", "other_key", "other_value"),
    [
        (
            TraceMetadataKey.TOKEN_USAGE,
            {TokenUsageKey.INPUT_TOKENS: 1, TokenUsageKey.TOTAL_TOKENS: 3},
            {TokenUsageKey.OUTPUT_TOKENS: 2, TokenUsageKey.TOTAL_TOKENS: 4},
            TraceMetadataKey.COST,
            {CostKey.TOTAL_COST: 0.1},
        ),
        (
            TraceMetadataKey.COST,
            {CostKey.INPUT_COST: 0.1, CostKey.TOTAL_COST: 0.3},
            {CostKey.OUTPUT_COST: 0.2, CostKey.TOTAL_COST: 0.4},
            TraceMetadataKey.TOKEN_USAGE,
            {TokenUsageKey.TOTAL_TOKENS: 10},
        ),
    ],
)
@pytest.mark.parametrize(
    ("comparator", "value_kind", "expected"),
    [
        ("=", "canonical", {"first"}),
        ("!=", "canonical", {"second"}),
        ("=", "reversed", set()),
        ("!=", "reversed", {"first", "second"}),
        ("IS NOT NULL", None, {"first", "second"}),
        ("IS NULL", None, {"other", "absent"}),
    ],
)
def test_search_traces_filters_reserved_metadata_from_authoritative_columns(
    store: SqlAlchemyStore,
    metadata_key: str,
    first_value: dict[str, int | float],
    second_value: dict[str, int | float],
    other_key: str,
    other_value: dict[str, int | float],
    comparator: str,
    value_kind: str | None,
    expected: set[str],
):
    exp_id = store.create_experiment(f"search-reserved-{metadata_key}")
    for trace_id, request_time, metadata in (
        ("first", 1, {metadata_key: json.dumps(first_value)}),
        ("second", 2, {metadata_key: json.dumps(second_value)}),
        ("other", 3, {other_key: json.dumps(other_value)}),
        ("absent", 4, {}),
    ):
        _create_trace(
            store,
            trace_id,
            exp_id,
            request_time=request_time,
            trace_metadata=metadata,
        )

    value = {
        "canonical": json.dumps(first_value),
        "reversed": json.dumps(dict(reversed(first_value.items()))),
        None: None,
    }[value_kind]
    filter_string = f"metadata.`{metadata_key}` {comparator}"
    if value is not None:
        filter_string += f" '{value}'"
    traces, _ = store.search_traces([exp_id], filter_string=filter_string)

    assert {trace.trace_id for trace in traces} == expected


@pytest.mark.parametrize("metadata_key", [TraceMetadataKey.TOKEN_USAGE, TraceMetadataKey.COST])
@pytest.mark.parametrize("comparator", ["LIKE", "ILIKE", "RLIKE"])
def test_search_traces_rejects_pattern_matching_for_reserved_metadata(
    store: SqlAlchemyStore, metadata_key: str, comparator: str
):
    exp_id = store.create_experiment(f"reject-reserved-{metadata_key}-{comparator}")

    with pytest.raises(MlflowException, match="is not supported for reserved metadata"):
        store.search_traces(
            [exp_id],
            filter_string=f"metadata.`{metadata_key}` {comparator} '%total%'",
        )


@pytest.mark.parametrize("metadata_key", [TraceMetadataKey.TOKEN_USAGE, TraceMetadataKey.COST])
def test_search_traces_rejects_ordering_by_reserved_metadata(
    store: SqlAlchemyStore, metadata_key: str
):
    exp_id = store.create_experiment(f"reject-reserved-order-{metadata_key}")

    with pytest.raises(MlflowException, match="Ordering by reserved metadata"):
        store.search_traces([exp_id], order_by=[f"metadata.`{metadata_key}` ASC"])


def test_search_traces_raise_if_max_results_arg_is_invalid(store):
    with pytest.raises(
        MlflowException,
        match="Invalid value 50001 for parameter 'max_results' supplied.",
    ):
        store.search_traces(locations=[], max_results=50001)

    with pytest.raises(
        MlflowException, match="Invalid value -1 for parameter 'max_results' supplied."
    ):
        store.search_traces(locations=[], max_results=-1)


def test_search_traces_pagination(store_with_traces):
    exps = [
        store_with_traces.get_experiment_by_name("exp1").experiment_id,
        store_with_traces.get_experiment_by_name("exp2").experiment_id,
    ]

    traces, token = store_with_traces.search_traces(exps, max_results=2)
    assert [t.trace_id for t in traces] == ["tr-4", "tr-3"]

    traces, token = store_with_traces.search_traces(exps, max_results=2, page_token=token)
    assert [t.trace_id for t in traces] == ["tr-2", "tr-1"]

    traces, token = store_with_traces.search_traces(exps, max_results=2, page_token=token)
    assert [t.trace_id for t in traces] == ["tr-0"]
    assert token is None


@pytest.mark.parametrize("page_size", [5, 2, 1])
def test_search_traces_last_full_page_offers_no_token(store, page_size):
    # A page that ends exactly on the last trace used to hand back a token anyway, because the
    # token was issued whenever the page came back full. The page behind it was empty, so a UI
    # that trusts the token -- as the Issues tab's evidence list does -- showed a "Show more"
    # button that loaded nothing.
    exp = store.create_experiment("exp-boundary")
    total = 5
    for index in range(total):
        _create_trace(store, f"tr-{index}", exp, request_time=index)

    seen = []
    token = None
    pages = 0
    while True:
        traces, token = store.search_traces([exp], max_results=page_size, page_token=token)
        seen.extend(trace.trace_id for trace in traces)
        pages += 1
        if token is None:
            break
        # Every page a token promises has to contain something, or the promise was false.
        assert traces, "a token was issued for an empty page"
        assert pages <= total + 1, "pagination did not terminate"

    assert len(seen) == total
    # No empty trailing page: `total` divides evenly by each page size under test except 2, and
    # the even cases are exactly the ones the old condition got wrong.
    assert pages == -(-total // page_size)


@pytest.mark.parametrize("order_by", [None, ["timestamp DESC"]])
def test_search_traces_pagination_tie_breaker(store, order_by):
    # This test is for ensuring the tie breaker for ordering traces with the same timestamp
    # works correctly.
    exp1 = store.create_experiment("exp1")

    trace_ids = [f"tr-{i}" for i in range(5)]
    random.shuffle(trace_ids)
    # Insert traces with random order
    for rid in trace_ids:
        _create_trace(store, rid, exp1, request_time=0)

    # Insert 5 more traces with newer timestamp
    trace_ids = [f"tr-{i + 5}" for i in range(5)]
    random.shuffle(trace_ids)
    for rid in trace_ids:
        _create_trace(store, rid, exp1, request_time=1)

    traces, token = store.search_traces([exp1], max_results=3, order_by=order_by)
    assert [t.trace_id for t in traces] == ["tr-5", "tr-6", "tr-7"]
    traces, token = store.search_traces([exp1], max_results=3, page_token=token, order_by=order_by)
    assert [t.trace_id for t in traces] == ["tr-8", "tr-9", "tr-0"]
    traces, token = store.search_traces([exp1], max_results=3, page_token=token, order_by=order_by)
    assert [t.trace_id for t in traces] == ["tr-1", "tr-2", "tr-3"]
    traces, token = store.search_traces([exp1], max_results=3, page_token=token, order_by=order_by)
    assert [t.trace_id for t in traces] == ["tr-4"]


def test_search_traces_with_run_id_filter(store: SqlAlchemyStore):
    # Create experiment and run
    exp_id = store.create_experiment("test_run_filter")
    run = store.create_run(exp_id, user_id="user", start_time=0, tags=[], run_name="test_run")
    run_id = run.info.run_id

    # Create traces with different relationships to the run
    # Trace 1: Has run_id in metadata (direct association)
    trace1_id = "tr-direct"
    _create_trace(store, trace1_id, exp_id, trace_metadata={"mlflow.sourceRun": run_id})

    # Trace 2: Linked via entity association
    trace2_id = "tr-linked"
    _create_trace(store, trace2_id, exp_id)
    store.link_traces_to_run([trace2_id], run_id)

    # Trace 3: Both metadata and entity association
    trace3_id = "tr-both"
    _create_trace(store, trace3_id, exp_id, trace_metadata={"mlflow.sourceRun": run_id})
    store.link_traces_to_run([trace3_id], run_id)

    # Trace 4: No association with the run
    trace4_id = "tr-unrelated"
    _create_trace(store, trace4_id, exp_id)

    # Search for traces with run_id filter
    traces, _ = store.search_traces([exp_id], filter_string=f'attributes.run_id = "{run_id}"')
    trace_ids = {t.trace_id for t in traces}

    # Should return traces 1, 2, and 3 but not 4
    assert trace_ids == {trace1_id, trace2_id, trace3_id}

    # Test with another run to ensure isolation
    run2 = store.create_run(exp_id, user_id="user", start_time=0, tags=[], run_name="test_run2")
    run2_id = run2.info.run_id

    # Create a trace linked to run2
    trace5_id = "tr-run2"
    _create_trace(store, trace5_id, exp_id)
    store.link_traces_to_run([trace5_id], run2_id)

    # Search for traces with run2_id filter
    traces, _ = store.search_traces([exp_id], filter_string=f'attributes.run_id = "{run2_id}"')
    trace_ids = {t.trace_id for t in traces}

    # Should only return trace5
    assert trace_ids == {trace5_id}

    # Original run_id search should still return the same traces
    traces, _ = store.search_traces([exp_id], filter_string=f'attributes.run_id = "{run_id}"')
    trace_ids = {t.trace_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id}


def test_search_traces_with_run_id_and_other_filters(store: SqlAlchemyStore):
    # Create experiment and run
    exp_id = store.create_experiment("test_combined_filters")
    run = store.create_run(exp_id, user_id="user", start_time=0, tags=[], run_name="test_run")
    run_id = run.info.run_id

    # Create traces with different tags and run associations
    trace1_id = "tr-tag1-linked"
    _create_trace(store, trace1_id, exp_id, tags={"type": "training"})
    store.link_traces_to_run([trace1_id], run_id)

    trace2_id = "tr-tag2-linked"
    _create_trace(store, trace2_id, exp_id, tags={"type": "inference"})
    store.link_traces_to_run([trace2_id], run_id)

    trace3_id = "tr-tag1-notlinked"
    _create_trace(store, trace3_id, exp_id, tags={"type": "training"})

    # Search with run_id and tag filter
    traces, _ = store.search_traces(
        [exp_id], filter_string=f'run_id = "{run_id}" AND tags.type = "training"'
    )
    trace_ids = {t.trace_id for t in traces}

    # Should only return trace1 (linked to run AND has training tag)
    assert trace_ids == {trace1_id}

    # Search with run_id only
    traces, _ = store.search_traces([exp_id], filter_string=f'run_id = "{run_id}"')
    trace_ids = {t.trace_id for t in traces}

    # Should return both linked traces
    assert trace_ids == {trace1_id, trace2_id}


def test_search_traces_with_span_name_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_search")

    # Create traces with spans that have different names
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create spans with different names
    span1 = create_test_span(trace1_id, name="database_query", span_id=111, span_type="FUNCTION")
    span2 = create_test_span(trace2_id, name="api_call", span_id=222, span_type="FUNCTION")
    span3 = create_test_span(trace3_id, name="database_update", span_id=333, span_type="FUNCTION")

    # Add spans to store
    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])

    # Test exact match
    traces, _ = store.search_traces([exp_id], filter_string='span.name = "database_query"')
    assert len(traces) == 1
    assert traces[0].trace_id == trace1_id

    # Test LIKE pattern matching
    traces, _ = store.search_traces([exp_id], filter_string='span.name LIKE "database%"')
    trace_ids = {t.trace_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # Test match trace2 specifically
    traces, _ = store.search_traces([exp_id], filter_string='span.name = "api_call"')
    assert len(traces) == 1
    assert traces[0].trace_id == trace2_id

    # Test NOT EQUAL
    traces, _ = store.search_traces([exp_id], filter_string='span.name != "api_call"')
    trace_ids = {t.trace_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # Test no matches
    traces, _ = store.search_traces([exp_id], filter_string='span.name = "nonexistent"')
    assert len(traces) == 0


@pytest.mark.parametrize("field", ["name", "type"])
@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        (r"INPUT\_GUARDRAIL", {"input_guardrail"}),
        ("input_guardrail", {"input_guardrail", "inputXguardrail"}),
        (r"100\%\_literal", {"100%_literal"}),
        (r"%\%%", {"100%_literal"}),
        (r"path\\name", {r"path\name"}),
        (r"\[abc]", {"[abc]"}),
        ("trailing\\", set()),
        (r"trailing\\", {"trailing\\"}),
    ],
)
def test_search_traces_span_ilike_escape(store: SqlAlchemyStore, field, pattern, expected):
    if pattern == "trailing\\" and store.db_type != SQLITE:
        pytest.skip("Incomplete LIKE escape patterns have database-specific behavior.")
    exp_id = store.create_experiment("span_ilike_escape")
    values = [
        "input_guardrail",
        "inputXguardrail",
        "100%_literal",
        r"path\name",
        "[abc]",
        "a",
        "trailing\\",
    ]
    trace_names = {}
    for index, value in enumerate(values):
        trace_id = f"trace{index}"
        _create_trace(store, trace_id, exp_id)
        store.log_spans(
            exp_id, [create_test_span(trace_id, name=value, span_type=value, span_id=index + 1)]
        )
        trace_names[trace_id] = value

    traces, _ = store.search_traces([exp_id], filter_string=f"span.{field} ILIKE '{pattern}'")
    assert {trace_names[trace.trace_id] for trace in traces} == expected


@pytest.mark.parametrize("field", ["name", "type"])
@pytest.mark.parametrize(
    ("comparison", "expected"),
    [
        ("= '100%\\it''s'", {"100%\\it's"}),
        ("!= '100%\\it''s'", {"plain", "100%\\it''s"}),
        (r"ILIKE '100\%\\IT''S'", {"100%\\it's"}),
        (r"ILIKE '%\%\\it''s%'", {"100%\\it's"}),
        ("= \"100%\\it''s\"", {"100%\\it''s"}),
        ("IN ('100%\\it''s')", {"100%\\it's"}),
        ("NOT IN ('100%\\it''s', 'plain')", {"100%\\it''s"}),
    ],
)
def test_search_traces_span_escaped_quote(store: SqlAlchemyStore, field, comparison, expected):
    exp_id = store.create_experiment("span_escaped_quote")
    trace_names = {}
    for index, value in enumerate(["plain", "100%\\it's", "100%\\it''s"]):
        trace_id = f"trace{index}"
        _create_trace(store, trace_id, exp_id)
        store.log_spans(
            exp_id, [create_test_span(trace_id, name=value, span_type=value, span_id=index + 1)]
        )
        trace_names[trace_id] = value

    traces, _ = store.search_traces([exp_id], filter_string=f"span.{field} {comparison}")
    assert {trace_names[trace.trace_id] for trace in traces} == expected


def test_search_traces_with_full_text_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_plain_text_search")

    # Create traces with spans that have different content
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create spans with different content
    span1 = create_test_span(
        trace1_id,
        name="database_query",
        span_id=111,
        span_type="FUNCTION",
        attributes={"llm.inputs": "what's MLflow?"},
    )
    span2 = create_test_span(
        trace2_id,
        name="api_request",
        span_id=222,
        span_type="TOOL",
        attributes={"response.token.usage": "123"},
    )
    span3 = create_test_span(
        trace3_id,
        name="computation",
        span_id=333,
        span_type="FUNCTION",
        attributes={"llm.outputs": 'MLflow is a tool for " testing " ...'},
    )
    span4 = create_test_span(
        trace3_id,
        name="result",
        span_id=444,
        parent_id=333,
        span_type="WORKFLOW",
        attributes={"test": '"the number increased 90%"'},
    )

    # Add spans to store
    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3, span4])

    # Test full text search using trace.text LIKE
    # match span name
    traces, _ = store.search_traces([exp_id], filter_string='trace.text LIKE "%database_query%"')
    assert len(traces) == 1
    assert traces[0].trace_id == trace1_id

    # match span type
    traces, _ = store.search_traces([exp_id], filter_string='trace.text LIKE "%FUNCTION%"')
    trace_ids = {t.trace_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # match span content / attributes
    traces, _ = store.search_traces([exp_id], filter_string='trace.text LIKE "%what\'s MLflow?%"')
    assert len(traces) == 1
    assert traces[0].trace_id == trace1_id

    traces, _ = store.search_traces(
        [exp_id], filter_string='trace.text LIKE "%MLflow is a tool for%"'
    )
    assert len(traces) == 1
    assert traces[0].trace_id == trace3_id

    traces, _ = store.search_traces([exp_id], filter_string='trace.text LIKE "%llm.%"')
    trace_ids = {t.trace_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    traces, _ = store.search_traces([exp_id], filter_string='trace.text LIKE "%90%%"')
    assert len(traces) == 1
    assert traces[0].trace_id == trace3_id


@pytest.mark.skipif(IS_MSSQL, reason="MSSQL stores span content with non-ASCII escaped.")
@pytest.mark.parametrize("text", ["café", "¿Qué es MLflow?", "什么是MLflow", "🚀 launch"])
@pytest.mark.parametrize("key", ["trace.text", "span.content"])
def test_search_traces_with_full_text_filter_non_ascii(store: SqlAlchemyStore, key, text):
    exp_id = store.create_experiment("test_non_ascii_text_search")
    trace_id = "trace_non_ascii"
    _create_trace(store, trace_id, exp_id)
    _create_trace(store, "trace_ascii", exp_id)

    def make_span(trace_id, span_id, inputs):
        # Serialize inputs the way the tracing SDK does, rather than with `json.dumps`
        # defaults like `create_test_span`, which would already escape non-ASCII text.
        otel_span = OTelReadableSpan(
            name="chat",
            context=create_mock_span_context(12345, span_id),
            attributes={
                SpanAttributeKey.REQUEST_ID: json.dumps(trace_id),
                SpanAttributeKey.SPAN_TYPE: json.dumps("LLM"),
                SpanAttributeKey.INPUTS: dump_span_attribute_value(inputs),
            },
            start_time=1_000_000_000,
            end_time=2_000_000_000,
            resource=_OTelResource.get_empty(),
        )
        return create_mlflow_span(otel_span, trace_id, "LLM")

    store.log_spans(exp_id, [make_span(trace_id, 111, {"question": text})])
    store.log_spans(exp_id, [make_span("trace_ascii", 222, {"question": "ascii only"})])

    for comparator in ("LIKE", "ILIKE"):
        traces, _ = store.search_traces([exp_id], filter_string=f'{key} {comparator} "%{text}%"')
        assert [t.trace_id for t in traces] == [trace_id]

    assert store.get_trace(trace_id).data.spans[0].inputs == {"question": text}


def test_search_traces_with_invalid_span_attribute(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_error")

    # Test invalid span attribute should raise error
    with pytest.raises(
        MlflowException,
        match=(
            "Invalid span attribute 'duration'. Supported attributes: name, status, "
            "type, attributes.<attribute_name>."
        ),
    ):
        store.search_traces([exp_id], filter_string='span.duration = "1000"')

    with pytest.raises(
        MlflowException,
        match=(
            "Invalid span attribute 'parent_id'. Supported attributes: name, status, "
            "type, attributes.<attribute_name>."
        ),
    ):
        store.search_traces([exp_id], filter_string='span.parent_id = "123"')

    with pytest.raises(
        MlflowException,
        match="span.content comparator '=' not one of ",
    ):
        store.search_traces([exp_id], filter_string='span.content = "test"')


def test_search_traces_with_span_type_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_type_search")

    # Create traces with spans that have different types
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create spans with different types
    span1 = create_test_span(trace1_id, name="llm_call", span_id=111, span_type="LLM")
    span2 = create_test_span(trace2_id, name="retriever_call", span_id=222, span_type="RETRIEVER")
    span3 = create_test_span(trace3_id, name="chain_call", span_id=333, span_type="CHAIN")

    # Add spans to store
    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])

    # Test exact match
    traces, _ = store.search_traces([exp_id], filter_string='span.type = "LLM"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test IN operator
    traces, _ = store.search_traces([exp_id], filter_string='span.type IN ("LLM", "RETRIEVER")')
    assert len(traces) == 2
    assert {t.request_id for t in traces} == {trace1_id, trace2_id}

    # Test NOT IN operator
    traces, _ = store.search_traces([exp_id], filter_string='span.type NOT IN ("LLM", "RETRIEVER")')
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test != operator
    traces, _ = store.search_traces([exp_id], filter_string='span.type != "LLM"')
    assert len(traces) == 2
    assert {t.request_id for t in traces} == {trace2_id, trace3_id}

    # Test LIKE operator
    traces, _ = store.search_traces([exp_id], filter_string='span.type LIKE "LLM"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test ILIKE operator
    traces, _ = store.search_traces([exp_id], filter_string='span.type ILIKE "llm"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id


def test_search_traces_with_span_status_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_status_search")

    # Create traces with spans that have different statuses
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create spans with different statuses
    span1 = create_test_span(
        trace1_id, name="success_span", span_id=111, status=trace_api.StatusCode.OK
    )
    span2 = create_test_span(
        trace2_id, name="error_span", span_id=222, status=trace_api.StatusCode.ERROR
    )
    span3 = create_test_span(
        trace3_id, name="unset_span", span_id=333, status=trace_api.StatusCode.UNSET
    )

    # Add spans to store
    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])

    # Test exact match with OK status
    traces, _ = store.search_traces([exp_id], filter_string='span.status = "OK"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test exact match with ERROR status
    traces, _ = store.search_traces([exp_id], filter_string='span.status = "ERROR"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test IN operator
    traces, _ = store.search_traces([exp_id], filter_string='span.status IN ("OK", "ERROR")')
    assert len(traces) == 2
    assert {t.request_id for t in traces} == {trace1_id, trace2_id}

    # Test != operator
    traces, _ = store.search_traces([exp_id], filter_string='span.status != "ERROR"')
    assert len(traces) == 2
    assert {t.request_id for t in traces} == {trace1_id, trace3_id}


def create_test_span_with_content(
    trace_id,
    name="test_span",
    span_id=111,
    parent_id=None,
    status=trace_api.StatusCode.UNSET,
    status_desc=None,
    start_ns=1000000000,
    end_ns=2000000000,
    span_type="LLM",
    trace_num=12345,
    custom_attributes=None,
    inputs=None,
    outputs=None,
) -> Span:
    context = create_mock_span_context(trace_num, span_id)
    parent_context = create_mock_span_context(trace_num, parent_id) if parent_id else None

    attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id),
        "mlflow.spanType": json.dumps(span_type, cls=TraceJSONEncoder),
    }

    # Add custom attributes
    if custom_attributes:
        for key, value in custom_attributes.items():
            attributes[key] = json.dumps(value, cls=TraceJSONEncoder)

    # Add inputs and outputs
    if inputs:
        attributes["mlflow.spanInputs"] = json.dumps(inputs, cls=TraceJSONEncoder)
    if outputs:
        attributes["mlflow.spanOutputs"] = json.dumps(outputs, cls=TraceJSONEncoder)

    otel_span = OTelReadableSpan(
        name=name,
        context=context,
        parent=parent_context,
        attributes=attributes,
        start_time=start_ns,
        end_time=end_ns,
        status=trace_api.Status(status, status_desc),
        resource=_OTelResource.get_empty(),
    )
    return create_mlflow_span(otel_span, trace_id, span_type)


def test_search_traces_with_span_content_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_content_search")

    # Create traces
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create spans with different content
    span1 = create_test_span_with_content(
        trace1_id,
        name="gpt_span",
        span_id=111,
        span_type="LLM",
        custom_attributes={"model": "gpt-4", "temperature": 0.7},
        inputs={"prompt": "Tell me about machine learning"},
        outputs={"response": "Machine learning is a subset of AI"},
    )

    span2 = create_test_span_with_content(
        trace2_id,
        name="claude_span",
        span_id=222,
        span_type="LLM",
        custom_attributes={"model": "claude-3", "max_tokens": 1000},
        inputs={"query": "What is neural network?"},
        outputs={"response": "A neural network is..."},
    )

    span3 = create_test_span_with_content(
        trace3_id,
        name="vector_span",
        span_id=333,
        span_type="RETRIEVER",
        custom_attributes={"database": "vector_store"},
        inputs={"search": "embeddings"},
        outputs={"documents": ["doc1", "doc2"]},
    )

    # Add spans to store
    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])

    # Test LIKE operator for model in content
    traces, _ = store.search_traces([exp_id], filter_string='span.content LIKE "%gpt-4%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test LIKE operator for input text
    traces, _ = store.search_traces([exp_id], filter_string='span.content LIKE "%neural network%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test LIKE operator for attribute
    traces, _ = store.search_traces([exp_id], filter_string='span.content LIKE "%temperature%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test ILIKE operator (case-insensitive)
    traces, _ = store.search_traces(
        [exp_id], filter_string='span.content ILIKE "%MACHINE LEARNING%"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test LIKE with wildcard patterns
    traces, _ = store.search_traces([exp_id], filter_string='span.content LIKE "%model%"')
    assert len(traces) == 2  # Both LLM spans have "model" in their attributes
    assert {t.request_id for t in traces} == {trace1_id, trace2_id}

    # Test searching for array content
    traces, _ = store.search_traces([exp_id], filter_string='span.content LIKE "%doc1%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id


def test_search_traces_with_combined_span_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_combined_span_search")

    # Create traces
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)
    _create_trace(store, trace4_id, exp_id)

    # Create spans with various combinations
    span1 = create_test_span_with_content(
        trace1_id,
        name="llm_success",
        span_id=111,
        span_type="LLM",
        status=trace_api.StatusCode.OK,
        custom_attributes={"model": "gpt-4"},
    )

    span2 = create_test_span_with_content(
        trace2_id,
        name="llm_error",
        span_id=222,
        span_type="LLM",
        status=trace_api.StatusCode.ERROR,
        custom_attributes={"model": "gpt-3.5"},
    )

    span3 = create_test_span_with_content(
        trace3_id,
        name="retriever_success",
        span_id=333,
        span_type="RETRIEVER",
        status=trace_api.StatusCode.OK,
        custom_attributes={"database": "pinecone"},
    )

    span4 = create_test_span_with_content(
        trace4_id,
        name="llm_success_claude",
        span_id=444,
        span_type="LLM",
        status=trace_api.StatusCode.OK,
        custom_attributes={"model": "claude-3"},
    )

    # Add spans to store (must log spans for each trace separately)
    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])
    store.log_spans(exp_id, [span4])

    # Test: type = LLM AND status = OK
    traces, _ = store.search_traces(
        [exp_id], filter_string='span.type = "LLM" AND span.status = "OK"'
    )
    assert len(traces) == 2
    assert {t.request_id for t in traces} == {trace1_id, trace4_id}

    # Test: type = LLM AND content contains gpt
    traces, _ = store.search_traces(
        [exp_id], filter_string='span.type = "LLM" AND span.content LIKE "%gpt%"'
    )
    assert len(traces) == 2
    assert {t.request_id for t in traces} == {trace1_id, trace2_id}

    # Test: name LIKE pattern AND status = OK
    traces, _ = store.search_traces(
        [exp_id], filter_string='span.name LIKE "%success%" AND span.status = "OK"'
    )
    assert len(traces) == 3
    assert {t.request_id for t in traces} == {trace1_id, trace3_id, trace4_id}

    # Test: Complex combination - (type = LLM AND status = OK) AND content LIKE gpt
    traces, _ = store.search_traces(
        [exp_id],
        filter_string='span.type = "LLM" AND span.status = "OK" AND span.content LIKE "%gpt-4%"',
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id


def test_search_traces_combined_span_filters_match_same_span(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_same_span_filter")

    trace1_id = "trace1"
    _create_trace(store, trace1_id, exp_id)

    span1a = create_test_span_with_content(
        trace1_id,
        name="search_web",
        span_id=111,
        span_type="TOOL",
        status=trace_api.StatusCode.ERROR,
        custom_attributes={"query": "test"},
    )
    span1b = create_test_span_with_content(
        trace1_id,
        name="other_tool",
        span_id=112,
        span_type="TOOL",
        status=trace_api.StatusCode.OK,
        custom_attributes={"data": "value"},
    )

    trace2_id = "trace2"
    _create_trace(store, trace2_id, exp_id)

    span2 = create_test_span_with_content(
        trace2_id,
        name="search_web",
        span_id=222,
        span_type="TOOL",
        status=trace_api.StatusCode.OK,
        custom_attributes={"query": "test2"},
    )

    store.log_spans(exp_id, [span1a, span1b])
    store.log_spans(exp_id, [span2])

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.name = "search_web" AND span.status = "OK"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.name = "search_web" AND span.status = "ERROR"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.name = "other_tool" AND span.status = "OK"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    traces, _ = store.search_traces([exp_id], filter_string='span.name = "search_web"')
    assert len(traces) == 2
    assert {t.request_id for t in traces} == {trace1_id, trace2_id}

    traces, _ = store.search_traces([exp_id], filter_string='span.status = "OK"')
    assert len(traces) == 2
    assert {t.request_id for t in traces} == {trace1_id, trace2_id}


def test_search_traces_span_filters_deduplicate_matching_spans(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_filter_dedup")
    trace_id = "trace1"
    _create_trace(store, trace_id, exp_id)

    span1 = create_test_span_with_content(
        trace_id,
        name="first_match",
        span_id=111,
        custom_attributes={"prompt": "needle"},
    )
    span2 = create_test_span_with_content(
        trace_id,
        name="second_match",
        span_id=222,
        custom_attributes={"response": "needle again"},
    )

    store.log_spans(exp_id, [span1, span2])

    traces, _ = store.search_traces([exp_id], filter_string='trace.text ILIKE "%needle%"')
    assert [t.request_id for t in traces] == [trace_id]


def test_search_traces_span_filters_remain_experiment_scoped(store: SqlAlchemyStore):
    target_exp_id = store.create_experiment("target_exp")
    other_exp_id = store.create_experiment("other_exp")

    _create_trace(store, "target-trace", target_exp_id, request_time=1000)
    _create_trace(store, "other-trace", other_exp_id, request_time=1000)

    matching_span = create_test_span_with_content(
        "other-trace",
        name="other_match",
        span_id=111,
        custom_attributes={"prompt": "needle"},
    )
    store.log_spans(other_exp_id, [matching_span])

    traces, _ = store.search_traces([target_exp_id], filter_string='trace.text ILIKE "%needle%"')
    assert traces == []


def test_search_traces_span_filters_respect_trace_time_window(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_time_window")
    early_trace_id = "trace-early"
    late_trace_id = "trace-late"

    _create_trace(store, early_trace_id, exp_id, request_time=1000)
    _create_trace(store, late_trace_id, exp_id, request_time=2000)

    early_matching_span = create_test_span_with_content(
        early_trace_id,
        name="early_match",
        span_id=111,
        custom_attributes={"prompt": "needle"},
    )
    late_non_matching_span = create_test_span_with_content(
        late_trace_id,
        name="late_non_match",
        span_id=222,
        custom_attributes={"prompt": "different"},
    )
    store.log_spans(exp_id, [early_matching_span])
    store.log_spans(exp_id, [late_non_matching_span])

    traces, _ = store.search_traces(
        [exp_id],
        filter_string='timestamp >= 1500 AND timestamp < 2500 AND trace.text ILIKE "%needle%"',
    )
    assert traces == []


def test_search_traces_span_filters_use_correlated_exists(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_correlated_exists")

    with store.ManagedSessionMaker() as session:
        cases_orderby, parsed_orderby, sorting_joins = (
            sqlalchemy_store_module._get_orderby_clauses_for_search_traces([], session)
        )
        stmt = store.trace_store._trace_query(session)
        if cases_orderby:
            stmt = stmt.add_columns(*cases_orderby)

        (
            attribute_filters,
            non_attribute_filters,
            span_attribute_filters,
            span_filters,
            run_id_filter,
        ) = sqlalchemy_store_module._get_filter_clauses_for_search_traces(
            (
                "timestamp >= 20000 AND timestamp > 25000 AND timestamp < 30000 "
                'AND trace.text ILIKE "%needle%"'
            ),
            session,
            store._get_dialect(),
            store.trace_store._trace_query(session).filter(
                SqlTraceInfo.experiment_id == int(exp_id)
            ),
        )
        stmt = store.trace_store._apply_trace_filter_clauses(
            stmt,
            attribute_filters,
            non_attribute_filters,
            span_attribute_filters,
            span_filters,
            run_id_filter,
        )

        for join_target in sorting_joins:
            stmt = stmt.outerjoin(join_target)

        stmt = stmt.filter(SqlTraceInfo.experiment_id.in_([int(exp_id)])).order_by(*parsed_orderby)
        compiled_sql = str(
            stmt.statement.compile(
                dialect=postgresql.dialect(),
                compile_kwargs={"literal_binds": True},
            )
        ).lower()

    assert "exists (select *" in compiled_sql
    assert "spans.trace_id = trace_info.request_id" in compiled_sql
    assert "spans.experiment_id = trace_info.experiment_id" in compiled_sql
    assert "spans.start_time_unix_nano >= 15000000000" in compiled_sql
    assert "spans.start_time_unix_nano <" not in compiled_sql
    assert "join spans" not in compiled_sql
    assert "select distinct spans.trace_id as request_id" not in compiled_sql


def test_search_traces_span_filters_with_no_results(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_no_results")

    # Create a trace with a span
    trace_id = "trace1"
    _create_trace(store, trace_id, exp_id)

    span = create_test_span_with_content(
        trace_id,
        name="test_span",
        span_id=111,
        span_type="LLM",
        status=trace_api.StatusCode.OK,
        custom_attributes={"model": "gpt-4"},
    )

    store.log_spans(exp_id, [span])

    # Test searching for non-existent type
    traces, _ = store.search_traces([exp_id], filter_string='span.type = "NONEXISTENT"')
    assert len(traces) == 0

    # Test searching for non-existent content
    traces, _ = store.search_traces(
        [exp_id], filter_string='span.content LIKE "%nonexistent_model%"'
    )
    assert len(traces) == 0

    # Test contradictory conditions
    traces, _ = store.search_traces(
        [exp_id], filter_string='span.type = "LLM" AND span.type = "RETRIEVER"'
    )
    assert len(traces) == 0


def test_search_traces_with_span_attributes_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_attributes_search")

    # Create traces with spans having custom attributes
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create spans with different custom attributes
    span1 = create_test_span_with_content(
        trace1_id,
        name="llm_span",
        span_id=111,
        span_type="LLM",
        custom_attributes={"model": "gpt-4", "temperature": 0.7, "max_tokens": 1000},
    )

    span2 = create_test_span_with_content(
        trace2_id,
        name="llm_span",
        span_id=222,
        span_type="LLM",
        custom_attributes={"model": "claude-3", "temperature": 0.5, "provider": "anthropic"},
    )

    span3 = create_test_span_with_content(
        trace3_id,
        name="retriever_span",
        span_id=333,
        span_type="RETRIEVER",
        custom_attributes={"database": "pinecone", "top_k": 10, "similarity.threshold": 0.8},
    )

    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])

    traces, _ = store.search_traces([exp_id], filter_string='span.attributes.model LIKE "%gpt-4%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.attributes.temperature LIKE "%0.7%"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.attributes.provider LIKE "%anthropic%"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.attributes.database LIKE "%pinecone%"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.attributes.nonexistent LIKE "%value%"'
    )
    assert len(traces) == 0

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.attributes.similarity.threshold LIKE "%0.8%"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id


def test_search_traces_with_feedback_and_expectation_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_feedback_expectation_search")

    # Create multiple traces
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)
    _create_trace(store, trace4_id, exp_id)

    # Create feedback for trace1 and trace2
    feedback1 = Feedback(
        trace_id=trace1_id,
        name="correctness",
        value=True,
        source=AssessmentSource(source_type="HUMAN", source_id="user1@example.com"),
        rationale="The response is accurate",
    )

    feedback2 = Feedback(
        trace_id=trace2_id,
        name="correctness",
        value=False,
        source=AssessmentSource(source_type="LLM_JUDGE", source_id="gpt-4"),
        rationale="The response contains errors",
    )

    feedback3 = Feedback(
        trace_id=trace2_id,
        name="helpfulness",
        value=5,
        source=AssessmentSource(source_type="HUMAN", source_id="user2@example.com"),
    )

    feedback4 = Feedback(
        trace_id=trace1_id,
        name="quality",
        value="high",
        source=AssessmentSource(source_type="HUMAN", source_id="user1@example.com"),
    )

    # Create expectations for trace3 and trace4
    expectation1 = Expectation(
        trace_id=trace3_id,
        name="response_length",
        value=150,
        source=AssessmentSource(source_type="CODE", source_id="length_checker"),
    )

    expectation2 = Expectation(
        trace_id=trace4_id,
        name="response_length",
        value=200,
        source=AssessmentSource(source_type="CODE", source_id="length_checker"),
    )

    expectation3 = Expectation(
        trace_id=trace4_id,
        name="latency_ms",
        value=1000,
        source=AssessmentSource(source_type="CODE", source_id="latency_monitor"),
    )

    expectation4 = Expectation(
        trace_id=trace3_id,
        name="priority",
        value="urgent",
        source=AssessmentSource(source_type="CODE", source_id="priority_checker"),
    )

    # Store assessments
    store.create_assessment(feedback1)
    store.create_assessment(feedback2)
    store.create_assessment(feedback3)
    store.create_assessment(feedback4)
    store.create_assessment(expectation1)
    store.create_assessment(expectation2)
    store.create_assessment(expectation3)
    store.create_assessment(expectation4)

    # Test: Search for traces with correctness feedback = True
    traces, _ = store.search_traces([exp_id], filter_string='feedback.correctness = "true"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: Search for traces with correctness feedback = False
    traces, _ = store.search_traces([exp_id], filter_string='feedback.correctness = "false"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: Search for traces with helpfulness feedback = 5
    traces, _ = store.search_traces([exp_id], filter_string='feedback.helpfulness = "5"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: Search for traces with string-valued feedback
    traces, _ = store.search_traces([exp_id], filter_string='feedback.quality = "high"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: Search for traces with response_length expectation = 150
    traces, _ = store.search_traces([exp_id], filter_string='expectation.response_length = "150"')
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test: Search for traces with response_length expectation = 200
    traces, _ = store.search_traces([exp_id], filter_string='expectation.response_length = "200"')
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id

    # Test: Search for traces with latency_ms expectation = 1000
    traces, _ = store.search_traces([exp_id], filter_string='expectation.latency_ms = "1000"')
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id

    # Test: Search for traces with string-valued expectation
    traces, _ = store.search_traces([exp_id], filter_string='expectation.priority = "urgent"')
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test: Combined filter with AND - trace with multiple expectations
    traces, _ = store.search_traces(
        [exp_id],
        filter_string='expectation.response_length = "200" AND expectation.latency_ms = "1000"',
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id

    # Test: Search for non-existent feedback
    traces, _ = store.search_traces([exp_id], filter_string='feedback.nonexistent = "value"')
    assert len(traces) == 0

    # Test: Search for non-existent expectation
    traces, _ = store.search_traces([exp_id], filter_string='expectation.nonexistent = "value"')
    assert len(traces) == 0


def test_search_traces_with_assessment_numeric_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_numeric_search")
    trace_ids = [f"trace{i}" for i in range(1, 7)]
    for trace_id in trace_ids:
        _create_trace(store, trace_id, exp_id)

    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")
    for trace_id, score, quality in [
        ("trace1", 2, "low"),
        ("trace2", 3.0, "medium"),
        ("trace3", 3.5, "high"),
        ("trace4", 4, "high"),
    ]:
        store.create_assessment(
            Feedback(trace_id=trace_id, name="score", value=score, source=source)
        )
        store.create_assessment(
            Feedback(trace_id=trace_id, name="quality", value=quality, source=source)
        )

    for trace_id, threshold in [("trace1", 0.25), ("trace2", 0.5), ("trace3", 0.75)]:
        store.create_assessment(
            Expectation(trace_id=trace_id, name="threshold", value=threshold, source=source)
        )

    for trace_id, value in [("trace5", "high"), ("trace6", True)]:
        store.create_assessment(
            Feedback(trace_id=trace_id, name="score", value=value, source=source)
        )

    def search(filter_string):
        traces, _ = store.search_traces([exp_id], filter_string=filter_string)
        return {trace.request_id for trace in traces}

    assert search("feedback.score > 3") == {"trace3", "trace4"}
    assert search("feedback.score >= 3.5") == {"trace3", "trace4"}
    assert search("feedback.score < 3.5") == {"trace1", "trace2"}
    assert search("feedback.score <= 3") == {"trace1", "trace2"}
    assert search('feedback.score > 3 AND feedback.quality = "high"') == {"trace3", "trace4"}
    assert search("feedback.score >= 3.0 AND feedback.score < 4") == {"trace2", "trace3"}
    assert search("expectation.threshold > 0.25") == {"trace2", "trace3"}
    assert search("expectation.threshold <= 0.5") == {"trace1", "trace2"}
    assert search("feedback.score > 0") == {"trace1", "trace2", "trace3", "trace4"}

    with pytest.raises(MlflowException, match="Expected a numeric value for feedback"):
        store.search_traces([exp_id], filter_string='feedback.score > "high"')

    with pytest.raises(MlflowException, match="Expected a quoted string value for feedback"):
        store.search_traces([exp_id], filter_string="feedback.quality = 3")


def test_search_traces_numeric_filters_exclude_nan_and_infinity(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_numeric_nan_inf")
    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")
    for trace_id, score in [
        ("trace_finite", 3.0),
        ("trace_nan", float("nan")),
        ("trace_inf", float("inf")),
        ("trace_neg_inf", float("-inf")),
    ]:
        _create_trace(store, trace_id, exp_id)
        store.create_assessment(
            Feedback(trace_id=trace_id, name="score", value=score, source=source)
        )

    def search(filter_string):
        traces, _ = store.search_traces([exp_id], filter_string=filter_string)
        return {trace.request_id for trace in traces}

    # NaN/+Inf/-Inf serialize to the JSON literals "NaN"/"Infinity"/"-Infinity" and must be
    # excluded from numeric comparisons (a naive CAST coerces them to 0 or errors out).
    assert search("feedback.score < 4") == {"trace_finite"}
    assert search("feedback.score > 4") == set()
    assert search("feedback.score > 0") == {"trace_finite"}
    assert search("feedback.score <= 3") == {"trace_finite"}


@pytest.mark.parametrize(
    ("filter_string", "expected_trace_ids"),
    [
        ("feedback.rating = '4'", {"trace_int", "trace_float", "trace_string"}),
        ("feedback.rating = '4.0'", {"trace_int", "trace_float"}),
        ("feedback.rating = '4.00'", {"trace_int", "trace_float"}),
        ("feedback.rating = '4.5'", {"trace_fraction"}),
        ("feedback.rating = 'true'", {"trace_bool"}),
        # `True` is not the number 1
        ("feedback.rating = '1'", set()),
        (
            "feedback.rating != '4'",
            {"trace_fraction", "trace_bool", "trace_big", "trace_big_neighbor"},
        ),
        (
            "feedback.rating != '4.0'",
            {"trace_string", "trace_fraction", "trace_bool", "trace_big", "trace_big_neighbor"},
        ),
        # Both integers are the same double, so they are only told apart as text
        ("feedback.rating = '9007199254740992'", {"trace_big"}),
        ("feedback.rating = '9007199254740993'", {"trace_big_neighbor"}),
        ("expectation.count = '42'", {"trace_int", "trace_float", "trace_string"}),
        ("expectation.count = '42.0'", {"trace_int", "trace_float"}),
        ("expectation.count != '42'", {"trace_fraction"}),
    ],
)
def test_search_traces_assessment_equality_filters_compare_numbers_numerically(
    store: SqlAlchemyStore, filter_string: str, expected_trace_ids: set[str]
):
    exp_id = store.create_experiment("test_assessment_numeric_equality")
    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")
    # An integer logged through a tracking server is stored as a float (`4` becomes `4.0`), see
    # https://github.com/mlflow/mlflow/issues/28770
    for trace_id, feedback_value, expectation_value in [
        ("trace_int", 4, 42),
        ("trace_float", 4.0, 42.0),
        ("trace_string", "4", "42"),
        ("trace_fraction", 4.5, 42.5),
        ("trace_bool", True, None),
        ("trace_big", 2**53, None),
        ("trace_big_neighbor", 2**53 + 1, None),
    ]:
        _create_trace(store, trace_id, exp_id)
        store.create_assessment(
            Feedback(trace_id=trace_id, name="rating", value=feedback_value, source=source)
        )
        if expectation_value is not None:
            store.create_assessment(
                Expectation(trace_id=trace_id, name="count", value=expectation_value, source=source)
            )

    traces, _ = store.search_traces([exp_id], filter_string=filter_string)
    assert {trace.request_id for trace in traces} == expected_trace_ids


@pytest.mark.parametrize(
    ("filter_string", "expected_trace_ids"),
    [
        ("feedback.rating LIKE 'good'", {"trace_string"}),
        ("feedback.rating LIKE 'go%'", {"trace_string"}),
        ("feedback.rating LIKE '%good%'", {"trace_string"}),
        ("feedback.rating LIKE 'GOOD'", set()),
        ("feedback.rating LIKE '\"good\"'", set()),
        ("feedback.rating ILIKE 'GOOD'", {"trace_string"}),
        ("feedback.rating ILIKE 'GO%'", {"trace_string"}),
        ("feedback.rating RLIKE '^good$'", {"trace_string"}),
        ("feedback.rating LIKE '%café%'", {"trace_non_ascii"}),
        ("feedback.rating ILIKE 'CAFé'", {"trace_non_ascii"}),
        ("feedback.rating RLIKE '^café$'", {"trace_non_ascii"}),
        # Stored as the surrogate pair escape `\ud83d\udc4d`
        ("feedback.rating LIKE '%👍'", {"trace_emoji"}),
        ("""feedback.rating LIKE 'say "hi"'""", {"trace_quoted"}),
        ("""feedback.rating LIKE '%"hi"%'""", {"trace_quoted"}),
        ("feedback.rating LIKE '4'", {"trace_numeric"}),
        ("feedback.rating RLIKE '^4$'", {"trace_numeric"}),
        ("feedback.rating LIKE 'true'", {"trace_bool"}),
        ("feedback.rating RLIKE '^true$'", {"trace_bool"}),
        ("feedback.rating LIKE 'NaN'", {"trace_nan"}),
        # Longer than the 4000 characters MSSQL `JSON_VALUE` can return
        ("feedback.rating LIKE '%needle'", {"trace_long"}),
        ("feedback.rating ILIKE '%NEEDLE'", {"trace_long"}),
        ("expectation.label LIKE 'success'", {"trace_string"}),
        ("expectation.label LIKE 'succ%'", {"trace_string"}),
        ("expectation.label ILIKE 'SUCCESS'", {"trace_string"}),
        ("expectation.label RLIKE '^success$'", {"trace_string"}),
        ("expectation.label LIKE '%ü%'", {"trace_non_ascii"}),
        ("expectation.label LIKE '7'", {"trace_numeric"}),
    ],
)
def test_search_traces_assessment_pattern_filters_match_decoded_strings(
    store: SqlAlchemyStore, filter_string: str, expected_trace_ids: set[str]
):
    if IS_MSSQL and "RLIKE" in filter_string:
        pytest.skip("RLIKE is not supported for MSSQL database dialect.")

    exp_id = store.create_experiment("test_assessment_pattern_filters")
    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")
    for trace_id, feedback_value, expectation_value in [
        ("trace_string", "good", "success"),
        ("trace_non_ascii", "café", "über"),
        ("trace_emoji", "ok 👍", None),
        ("trace_quoted", 'say "hi"', None),
        ("trace_numeric", 4, 7),
        ("trace_bool", True, None),
        ("trace_nan", float("nan"), None),
        ("trace_long", "x" * 5000 + "needle", None),
    ]:
        _create_trace(store, trace_id, exp_id)
        store.create_assessment(
            Feedback(trace_id=trace_id, name="rating", value=feedback_value, source=source)
        )
        if expectation_value is not None:
            store.create_assessment(
                Expectation(trace_id=trace_id, name="label", value=expectation_value, source=source)
            )

    traces, _ = store.search_traces([exp_id], filter_string=filter_string)
    assert {trace.request_id for trace in traces} == expected_trace_ids


@pytest.mark.parametrize(
    "value",
    [
        # Stored as `"a\u0000b"`, which PostgreSQL can't convert to text
        "a\x00b",
        # Unpaired surrogate escapes, which PostgreSQL and MySQL reject as invalid JSON
        "\ud800",
        "x\udc00",
        "\ud800é",
    ],
    ids=["nul", "lone-high-surrogate", "lone-low-surrogate", "high-surrogate-without-low"],
)
def test_search_traces_assessment_pattern_filters_tolerate_undecodable_strings(
    store: SqlAlchemyStore, value: str
):
    exp_id = store.create_experiment("test_assessment_pattern_filters_undecodable")
    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")
    for trace_id, feedback_value in [("trace_good", "good"), ("trace_undecodable", value)]:
        _create_trace(store, trace_id, exp_id)
        store.create_assessment(
            Feedback(trace_id=trace_id, name="rating", value=feedback_value, source=source)
        )

    def search(filter_string):
        traces, _ = store.search_traces([exp_id], filter_string=filter_string)
        return {trace.request_id for trace in traces}

    assert search("feedback.rating LIKE 'go%'") == {"trace_good"}
    assert search("feedback.rating LIKE '%'") == {"trace_good", "trace_undecodable"}


def test_search_traces_with_run_id(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_run_id")
    run1_id = "run1"
    run2_id = "run2"
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id, trace_metadata={"mlflow.sourceRun": run1_id})
    _create_trace(store, trace2_id, exp_id, trace_metadata={"mlflow.sourceRun": run2_id})
    _create_trace(store, trace3_id, exp_id)

    traces, _ = store.search_traces([exp_id], filter_string='trace.run_id = "run1"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    traces, _ = store.search_traces([exp_id], filter_string='trace.run_id = "run2"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    traces, _ = store.search_traces([exp_id], filter_string='trace.run_id = "run3"')
    assert len(traces) == 0


def test_search_traces_with_client_request_id_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_client_request_id")

    # Create traces with different client_request_ids
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id, client_request_id="client-req-abc")
    _create_trace(store, trace2_id, exp_id, client_request_id="client-req-xyz")
    _create_trace(store, trace3_id, exp_id, client_request_id=None)

    # Test: Exact match with =
    traces, _ = store.search_traces(
        [exp_id], filter_string='trace.client_request_id = "client-req-abc"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: Not equal with !=
    traces, _ = store.search_traces(
        [exp_id], filter_string='trace.client_request_id != "client-req-abc"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: LIKE pattern matching
    traces, _ = store.search_traces([exp_id], filter_string='trace.client_request_id LIKE "%abc%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: ILIKE case-insensitive pattern matching
    traces, _ = store.search_traces([exp_id], filter_string='trace.client_request_id ILIKE "%ABC%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id


def test_search_traces_with_name_like_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_name_like")

    # Create traces with different names
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id, tags={TraceTagKey.TRACE_NAME: "GenerateResponse"})
    _create_trace(store, trace2_id, exp_id, tags={TraceTagKey.TRACE_NAME: "QueryDatabase"})
    _create_trace(store, trace3_id, exp_id, tags={TraceTagKey.TRACE_NAME: "GenerateEmbedding"})

    # Test: LIKE with prefix
    traces, _ = store.search_traces([exp_id], filter_string='trace.name LIKE "Generate%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # Test: LIKE with suffix
    traces, _ = store.search_traces([exp_id], filter_string='trace.name LIKE "%Database"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: ILIKE case-insensitive
    traces, _ = store.search_traces([exp_id], filter_string='trace.name ILIKE "%response%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: ILIKE with wildcard in middle
    traces, _ = store.search_traces([exp_id], filter_string='trace.name ILIKE "%generate%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}


def test_search_traces_with_tag_like_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_tag_like")

    # Create traces with different tag values
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id, tags={"environment": "production-us-east-1"})
    _create_trace(store, trace2_id, exp_id, tags={"environment": "production-us-west-2"})
    _create_trace(store, trace3_id, exp_id, tags={"environment": "staging-us-east-1"})

    # Test: LIKE with prefix
    traces, _ = store.search_traces([exp_id], filter_string='tag.environment LIKE "production%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: LIKE with suffix
    traces, _ = store.search_traces([exp_id], filter_string='tag.environment LIKE "%-us-east-1"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # Test: ILIKE case-insensitive
    traces, _ = store.search_traces([exp_id], filter_string='tag.environment ILIKE "%PRODUCTION%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}


def test_search_traces_with_feedback_like_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_feedback_like")

    # Create traces with different feedback values
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create feedback with string values that can be pattern matched
    feedback1 = Feedback(
        trace_id=trace1_id,
        name="comment",
        value="Great response! Very helpful.",
        source=AssessmentSource(source_type="HUMAN", source_id="user1@example.com"),
    )

    feedback2 = Feedback(
        trace_id=trace2_id,
        name="comment",
        value="Response was okay but could be better.",
        source=AssessmentSource(source_type="HUMAN", source_id="user2@example.com"),
    )

    feedback3 = Feedback(
        trace_id=trace3_id,
        name="comment",
        value="Not helpful at all.",
        source=AssessmentSource(source_type="HUMAN", source_id="user3@example.com"),
    )

    store.create_assessment(feedback1)
    store.create_assessment(feedback2)
    store.create_assessment(feedback3)

    # Test: LIKE pattern matching
    traces, _ = store.search_traces([exp_id], filter_string='feedback.comment LIKE "%helpful%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # Test: ILIKE case-insensitive pattern matching
    traces, _ = store.search_traces([exp_id], filter_string='feedback.comment ILIKE "%GREAT%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: LIKE with negation - response was okay
    traces, _ = store.search_traces([exp_id], filter_string='feedback.comment LIKE "%okay%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id


def test_search_traces_with_assessment_is_null_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_assessment_null_filters")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"
    trace5_id = "trace5"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)
    _create_trace(store, trace4_id, exp_id)
    _create_trace(store, trace5_id, exp_id)

    feedback1 = Feedback(
        trace_id=trace1_id,
        name="quality",
        value="good",
        source=AssessmentSource(source_type="HUMAN", source_id="user1@example.com"),
    )
    feedback2 = Feedback(
        trace_id=trace2_id,
        name="quality",
        value="bad",
        source=AssessmentSource(source_type="HUMAN", source_id="user2@example.com"),
    )

    expectation1 = Expectation(
        trace_id=trace4_id,
        name="score",
        value=85,
        source=AssessmentSource(source_type="CODE", source_id="scorer"),
    )

    store.create_assessment(feedback1)
    store.create_assessment(feedback2)
    store.create_assessment(expectation1)

    traces, _ = store.search_traces([exp_id], filter_string="feedback.quality IS NOT NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    traces, _ = store.search_traces([exp_id], filter_string="feedback.quality IS NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace4_id, trace5_id}

    traces, _ = store.search_traces([exp_id], filter_string="expectation.score IS NOT NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace4_id}

    traces, _ = store.search_traces([exp_id], filter_string="expectation.score IS NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id, trace5_id}

    traces, _ = store.search_traces(
        [exp_id],
        filter_string='feedback.quality IS NOT NULL AND feedback.quality = "good"',
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id


def test_search_traces_with_feedback_filters_excludes_invalid_assessments(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("test_feedback_filters_excludes_invalid")

    trace1_id = "trace1"
    trace2_id = "trace2"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)

    # trace1: overridden from "no" to "yes" - only "yes" is valid
    original_feedback = Feedback(
        trace_id=trace1_id,
        name="correctness",
        value="no",
        source=AssessmentSource(source_type="HUMAN", source_id="user@example.com"),
    )
    created_original = store.create_assessment(original_feedback)

    override_feedback = Feedback(
        trace_id=trace1_id,
        name="correctness",
        value="yes",
        source=AssessmentSource(source_type="HUMAN", source_id="user@example.com"),
        overrides=created_original.assessment_id,
    )
    store.create_assessment(override_feedback)

    # trace2: "no" assessment, never overridden
    feedback2 = Feedback(
        trace_id=trace2_id,
        name="correctness",
        value="no",
        source=AssessmentSource(source_type="HUMAN", source_id="user@example.com"),
    )
    store.create_assessment(feedback2)

    # Filtering by "yes" should return only trace1 (current valid assessment)
    traces, _ = store.search_traces([exp_id], filter_string='feedback.correctness = "yes"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Filtering by "no" should return only trace2 (trace1's "no" is invalid/overridden)
    traces, _ = store.search_traces([exp_id], filter_string='feedback.correctness = "no"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # IS NOT NULL should return both (both have a valid assessment)
    traces, _ = store.search_traces([exp_id], filter_string="feedback.correctness IS NOT NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}


def test_search_traces_session_scoped_assessment_expands_to_all_session_traces(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("test_session_assessment_expansion")

    # Session A: 3 traces
    _create_trace(
        store, "sa-t1", exp_id, trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"}
    )
    _create_trace(
        store, "sa-t2", exp_id, trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"}
    )
    _create_trace(
        store, "sa-t3", exp_id, trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"}
    )

    # Session B: 3 traces
    _create_trace(
        store, "sb-t1", exp_id, trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-b"}
    )
    _create_trace(
        store, "sb-t2", exp_id, trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-b"}
    )
    _create_trace(
        store, "sb-t3", exp_id, trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-b"}
    )

    # Add a session-scoped assessment on the first trace of session A
    session_feedback = Feedback(
        trace_id="sa-t1",
        name="session_quality",
        value="good",
        source=AssessmentSource(source_type="HUMAN", source_id="user@example.com"),
        metadata={TraceMetadataKey.TRACE_SESSION: "session-a"},
    )
    store.create_assessment(session_feedback)

    # Add a non-session assessment on a trace in session B (no session metadata)
    non_session_feedback = Feedback(
        trace_id="sb-t1",
        name="trace_quality",
        value="bad",
        source=AssessmentSource(source_type="HUMAN", source_id="user@example.com"),
    )
    store.create_assessment(non_session_feedback)

    # Searching with the session-scoped assessment filter should return all 3 traces
    # from session A (not just the one with the assessment)
    traces, _ = store.search_traces([exp_id], filter_string='feedback.session_quality = "good"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {"sa-t1", "sa-t2", "sa-t3"}

    # IS NOT NULL with session-scoped assessment should also expand
    traces, _ = store.search_traces([exp_id], filter_string="feedback.session_quality IS NOT NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {"sa-t1", "sa-t2", "sa-t3"}

    # Searching with non-session assessment should return only the single matching trace
    traces, _ = store.search_traces([exp_id], filter_string='feedback.trace_quality = "bad"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {"sb-t1"}

    # IS NOT NULL with non-session assessment should return only the single trace
    traces, _ = store.search_traces([exp_id], filter_string="feedback.trace_quality IS NOT NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {"sb-t1"}

    # IS NULL with session-scoped assessment should exclude all session siblings too
    traces, _ = store.search_traces([exp_id], filter_string="feedback.session_quality IS NULL")
    trace_ids = {t.request_id for t in traces}
    # All session-A traces are excluded (session-scoped assessment covers the whole session)
    assert trace_ids == {"sb-t1", "sb-t2", "sb-t3"}


@pytest.mark.parametrize(
    ("filter_string", "expected_trace_ids"),
    [
        ('feedback.session_quality = "good"', set()),
        ("feedback.session_quality IS NOT NULL", set()),
        ("feedback.session_quality IS NULL", {"searched-trace"}),
    ],
)
def test_search_traces_session_scoped_assessment_is_limited_to_requested_experiments(
    store: SqlAlchemyStore,
    filter_string: str,
    expected_trace_ids: set[str],
):
    searched_experiment_id = store.create_experiment("searched-experiment")
    other_experiment_id = store.create_experiment("other-experiment")
    session_metadata = {TraceMetadataKey.TRACE_SESSION: "shared-session"}
    _create_trace(store, "searched-trace", searched_experiment_id, trace_metadata=session_metadata)
    _create_trace(store, "other-trace", other_experiment_id, trace_metadata=session_metadata)
    store.create_assessment(
        Feedback(
            trace_id="other-trace",
            name="session_quality",
            value="good",
            source=AssessmentSource(source_type="HUMAN", source_id="user@example.com"),
            metadata=session_metadata,
        )
    )

    traces, _ = store.search_traces([searched_experiment_id], filter_string=filter_string)

    assert {trace.request_id for trace in traces} == expected_trace_ids


def test_search_traces_with_expectation_like_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_expectation_like")

    # Create traces with different expectation values
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create expectations with string values
    expectation1 = Expectation(
        trace_id=trace1_id,
        name="output_format",
        value="JSON with nested structure",
        source=AssessmentSource(source_type="CODE", source_id="validator"),
    )

    expectation2 = Expectation(
        trace_id=trace2_id,
        name="output_format",
        value="XML document",
        source=AssessmentSource(source_type="CODE", source_id="validator"),
    )

    expectation3 = Expectation(
        trace_id=trace3_id,
        name="output_format",
        value="JSON array",
        source=AssessmentSource(source_type="CODE", source_id="validator"),
    )

    store.create_assessment(expectation1)
    store.create_assessment(expectation2)
    store.create_assessment(expectation3)

    # Test: LIKE pattern matching
    traces, _ = store.search_traces(
        [exp_id], filter_string='expectation.output_format LIKE "%JSON%"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # Test: ILIKE case-insensitive
    traces, _ = store.search_traces(
        [exp_id], filter_string='expectation.output_format ILIKE "%xml%"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: LIKE with specific pattern
    traces, _ = store.search_traces(
        [exp_id], filter_string='expectation.output_format LIKE "%nested%"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id


def test_search_traces_with_metadata_like_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_metadata_like")

    # Create traces with different metadata values
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(
        store, trace1_id, exp_id, trace_metadata={"custom_field": "production-deployment-v1"}
    )
    _create_trace(
        store, trace2_id, exp_id, trace_metadata={"custom_field": "production-deployment-v2"}
    )
    _create_trace(
        store, trace3_id, exp_id, trace_metadata={"custom_field": "staging-deployment-v1"}
    )

    # Test: LIKE with prefix
    traces, _ = store.search_traces(
        [exp_id], filter_string='metadata.custom_field LIKE "production%"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: LIKE with suffix
    traces, _ = store.search_traces([exp_id], filter_string='metadata.custom_field LIKE "%-v1"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # Test: ILIKE case-insensitive
    traces, _ = store.search_traces(
        [exp_id], filter_string='metadata.custom_field ILIKE "%PRODUCTION%"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}


def test_search_traces_with_combined_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_combined_filters")

    # Create traces with various attributes
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    _create_trace(
        store,
        trace1_id,
        exp_id,
        tags={TraceTagKey.TRACE_NAME: "GenerateResponse", "env": "production"},
        client_request_id="req-prod-001",
    )
    _create_trace(
        store,
        trace2_id,
        exp_id,
        tags={TraceTagKey.TRACE_NAME: "GenerateResponse", "env": "staging"},
        client_request_id="req-staging-001",
    )
    _create_trace(
        store,
        trace3_id,
        exp_id,
        tags={TraceTagKey.TRACE_NAME: "QueryDatabase", "env": "production"},
        client_request_id="req-prod-002",
    )
    _create_trace(
        store,
        trace4_id,
        exp_id,
        tags={TraceTagKey.TRACE_NAME: "QueryDatabase", "env": "staging"},
        client_request_id="req-staging-002",
    )

    # Test: Combine LIKE filters with AND
    traces, _ = store.search_traces(
        [exp_id],
        filter_string='trace.name LIKE "Generate%" AND tag.env = "production"',
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: Combine ILIKE with exact match
    traces, _ = store.search_traces(
        [exp_id],
        filter_string='trace.client_request_id ILIKE "%PROD%" AND trace.name = "QueryDatabase"',
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test: Multiple LIKE conditions
    traces, _ = store.search_traces(
        [exp_id],
        filter_string='trace.name LIKE "%Response%" AND trace.client_request_id LIKE "%-staging-%"',
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: ILIKE on tag with exact match on another field
    traces, _ = store.search_traces(
        [exp_id],
        filter_string='tag.env ILIKE "%STAGING%" AND trace.name != "GenerateResponse"',
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id


def test_search_traces_with_client_request_id_edge_cases(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_client_request_id_edge")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    # Various client_request_id formats
    _create_trace(store, trace1_id, exp_id, client_request_id="simple")
    _create_trace(store, trace2_id, exp_id, client_request_id="with-dashes-123")
    _create_trace(store, trace3_id, exp_id, client_request_id="WITH_UNDERSCORES_456")
    _create_trace(store, trace4_id, exp_id, client_request_id=None)

    # Test: LIKE with wildcard at start
    traces, _ = store.search_traces([exp_id], filter_string='trace.client_request_id LIKE "%123"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: LIKE with wildcard at end
    traces, _ = store.search_traces([exp_id], filter_string='trace.client_request_id LIKE "WITH%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test: ILIKE finds case-insensitive match
    traces, _ = store.search_traces([exp_id], filter_string='trace.client_request_id ILIKE "with%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id}

    # Test: Exact match still works
    traces, _ = store.search_traces([exp_id], filter_string='trace.client_request_id = "simple"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: != excludes matched trace
    traces, _ = store.search_traces([exp_id], filter_string='trace.client_request_id != "simple"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id}


def test_search_traces_with_name_ilike_variations(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_name_ilike_variations")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    _create_trace(store, trace1_id, exp_id, tags={TraceTagKey.TRACE_NAME: "USER_LOGIN"})
    _create_trace(store, trace2_id, exp_id, tags={TraceTagKey.TRACE_NAME: "user_logout"})
    _create_trace(store, trace3_id, exp_id, tags={TraceTagKey.TRACE_NAME: "User_Profile_Update"})
    _create_trace(store, trace4_id, exp_id, tags={TraceTagKey.TRACE_NAME: "AdminDashboard"})

    # Test: ILIKE finds all user-related traces regardless of case
    traces, _ = store.search_traces([exp_id], filter_string='trace.name ILIKE "user%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id}

    # Test: ILIKE with wildcard in middle
    traces, _ = store.search_traces([exp_id], filter_string='trace.name ILIKE "%_log%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: LIKE is case-sensitive (should not match)
    traces, _ = store.search_traces([exp_id], filter_string='trace.name LIKE "user%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id}  # Only lowercase match

    # Test: Exact match with !=
    traces, _ = store.search_traces([exp_id], filter_string='trace.name != "USER_LOGIN"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id, trace4_id}


def test_search_traces_with_span_name_like_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_name_like")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create spans with different names
    span1 = create_test_span_with_content(
        trace1_id, name="llm.generate_response", span_id=111, span_type="LLM"
    )
    span2 = create_test_span_with_content(
        trace2_id, name="llm.generate_embedding", span_id=222, span_type="LLM"
    )
    span3 = create_test_span_with_content(
        trace3_id, name="database.query_users", span_id=333, span_type="TOOL"
    )

    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])

    # Test: LIKE with prefix
    traces, _ = store.search_traces([exp_id], filter_string='span.name LIKE "llm.%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: LIKE with suffix
    traces, _ = store.search_traces([exp_id], filter_string='span.name LIKE "%_response"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: ILIKE case-insensitive
    traces, _ = store.search_traces([exp_id], filter_string='span.name ILIKE "%GENERATE%"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: LIKE with wildcard in middle
    traces, _ = store.search_traces([exp_id], filter_string='span.name LIKE "%base.%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id


@pytest.mark.skipif(IS_MSSQL, reason="RLIKE is not supported for MSSQL database dialect.")
def test_search_traces_with_name_rlike_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_name_rlike")

    # Create traces with different names
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    _create_trace(store, trace1_id, exp_id, tags={TraceTagKey.TRACE_NAME: "GenerateResponse"})
    _create_trace(store, trace2_id, exp_id, tags={TraceTagKey.TRACE_NAME: "QueryDatabase"})
    _create_trace(store, trace3_id, exp_id, tags={TraceTagKey.TRACE_NAME: "GenerateEmbedding"})
    _create_trace(store, trace4_id, exp_id, tags={TraceTagKey.TRACE_NAME: "api_v1_call"})

    # Test: RLIKE with regex pattern matching "Generate" at start
    traces, _ = store.search_traces([exp_id], filter_string='trace.name RLIKE "^Generate"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # Test: RLIKE with regex pattern matching "Database" at end
    traces, _ = store.search_traces([exp_id], filter_string='trace.name RLIKE "Database$"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: RLIKE with character class [RE]
    traces, _ = store.search_traces([exp_id], filter_string='trace.name RLIKE "^Generate[RE]"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id}

    # Test: RLIKE with alternation (OR)
    traces, _ = store.search_traces([exp_id], filter_string='trace.name RLIKE "(Query|Embedding)"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id}

    # Test: RLIKE with digit pattern
    traces, _ = store.search_traces([exp_id], filter_string='trace.name RLIKE "v[0-9]+"')
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id


@pytest.mark.skipif(IS_MSSQL, reason="RLIKE is not supported for MSSQL database dialect.")
def test_search_traces_with_tag_rlike_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_tag_rlike")

    # Create traces with different tag values
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    _create_trace(store, trace1_id, exp_id, tags={"environment": "production-us-east-1"})
    _create_trace(store, trace2_id, exp_id, tags={"environment": "production-us-west-2"})
    _create_trace(store, trace3_id, exp_id, tags={"environment": "staging-us-east-1"})
    _create_trace(store, trace4_id, exp_id, tags={"environment": "dev-local"})

    # Test: RLIKE with regex pattern for production environments
    traces, _ = store.search_traces([exp_id], filter_string='tag.environment RLIKE "^production"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: RLIKE with pattern matching regions
    traces, _ = store.search_traces(
        [exp_id], filter_string='tag.environment RLIKE "us-(east|west)-[0-9]"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id}

    # Test: RLIKE with negation pattern (not starting with production/staging)
    traces, _ = store.search_traces([exp_id], filter_string='tag.environment RLIKE "^dev"')
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id


@pytest.mark.skipif(IS_MSSQL, reason="RLIKE is not supported for MSSQL database dialect.")
def test_search_traces_with_span_name_rlike_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_name_rlike")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"
    trace5_id = "trace5"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)
    _create_trace(store, trace4_id, exp_id)
    _create_trace(store, trace5_id, exp_id)

    # Create spans with different names
    span1 = create_test_span_with_content(
        trace1_id, name="llm.generate_response", span_id=111, span_type="LLM"
    )
    span2 = create_test_span_with_content(
        trace2_id, name="llm.generate_embedding", span_id=222, span_type="LLM"
    )
    span3 = create_test_span_with_content(
        trace3_id, name="database.query_users", span_id=333, span_type="TOOL"
    )
    span4 = create_test_span_with_content(
        trace4_id, name="api_v2_endpoint", span_id=444, span_type="TOOL"
    )
    span5 = create_test_span_with_content(
        trace5_id, name="base.query_users", span_id=444, span_type="TOOL"
    )

    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])
    store.log_spans(exp_id, [span4])
    store.log_spans(exp_id, [span5])

    # Test: RLIKE with pattern matching llm namespace
    traces, _ = store.search_traces([exp_id], filter_string='span.name RLIKE "^llm\\."')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: RLIKE with alternation for different operations
    traces, _ = store.search_traces([exp_id], filter_string='span.name RLIKE "(response|users)"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id, trace5_id}

    # Test: RLIKE with version pattern
    traces, _ = store.search_traces([exp_id], filter_string='span.name RLIKE "v[0-9]+_"')
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id

    # Test: RLIKE matching embedded substring
    traces, _ = store.search_traces([exp_id], filter_string='span.name RLIKE "query"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace5_id}

    traces, _ = store.search_traces([exp_id], filter_string='span.name RLIKE "query_users"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace5_id}

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.name RLIKE "^database\\.query_users$"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id


@pytest.mark.skipif(IS_MSSQL, reason="RLIKE is not supported for MSSQL database dialect.")
def test_search_traces_with_feedback_rlike_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_feedback_rlike")

    # Create traces with different feedback values
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)

    # Create feedback with string values that can be pattern matched
    from mlflow.entities.assessment import AssessmentSource, Feedback

    feedback1 = Feedback(
        trace_id=trace1_id,
        name="comment",
        value="Great response! Very helpful.",
        source=AssessmentSource(source_type="HUMAN", source_id="user1@example.com"),
    )

    feedback2 = Feedback(
        trace_id=trace2_id,
        name="comment",
        value="Response was okay but could be better.",
        source=AssessmentSource(source_type="HUMAN", source_id="user2@example.com"),
    )

    feedback3 = Feedback(
        trace_id=trace3_id,
        name="comment",
        value="Not helpful at all.",
        source=AssessmentSource(source_type="HUMAN", source_id="user3@example.com"),
    )

    store.create_assessment(feedback1)
    store.create_assessment(feedback2)
    store.create_assessment(feedback3)

    # Test: RLIKE pattern matching response patterns
    traces, _ = store.search_traces(
        [exp_id], filter_string='feedback.comment RLIKE "Great.*helpful"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: RLIKE with alternation
    traces, _ = store.search_traces(
        [exp_id], filter_string='feedback.comment RLIKE "(okay|better)"'
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: RLIKE matching negative feedback
    traces, _ = store.search_traces([exp_id], filter_string='feedback.comment RLIKE "Not.*all"')
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id


def test_search_traces_with_metadata_is_null_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_metadata_is_null")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id, trace_metadata={"env": "production", "region": "us"})
    _create_trace(store, trace2_id, exp_id, trace_metadata={"env": "staging"})
    _create_trace(store, trace3_id, exp_id, trace_metadata={})

    traces, _ = store.search_traces([exp_id], filter_string="metadata.region IS NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id}

    traces, _ = store.search_traces([exp_id], filter_string="metadata.env IS NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id}

    traces, _ = store.search_traces(
        [exp_id], filter_string='metadata.region IS NULL AND metadata.env = "staging"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id}


def test_search_traces_with_metadata_is_not_null_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_metadata_is_not_null")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id, trace_metadata={"env": "production", "region": "us"})
    _create_trace(store, trace2_id, exp_id, trace_metadata={"env": "staging"})
    _create_trace(store, trace3_id, exp_id, trace_metadata={})

    traces, _ = store.search_traces([exp_id], filter_string="metadata.region IS NOT NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id}

    traces, _ = store.search_traces([exp_id], filter_string="metadata.env IS NOT NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    traces, _ = store.search_traces(
        [exp_id], filter_string='metadata.region IS NOT NULL AND metadata.env = "production"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id}


def test_search_traces_with_tag_is_null_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_tag_is_null")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id, tags={"env": "production", "region": "us"})
    _create_trace(store, trace2_id, exp_id, tags={"env": "staging"})
    _create_trace(store, trace3_id, exp_id, tags={})

    traces, _ = store.search_traces([exp_id], filter_string="tag.region IS NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id}

    traces, _ = store.search_traces([exp_id], filter_string="tag.env IS NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id}

    traces, _ = store.search_traces(
        [exp_id], filter_string='tag.region IS NULL AND tag.env = "staging"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id}


def test_search_traces_with_tag_is_not_null_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_tag_is_not_null")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id, tags={"env": "production", "region": "us"})
    _create_trace(store, trace2_id, exp_id, tags={"env": "staging"})
    _create_trace(store, trace3_id, exp_id, tags={})

    traces, _ = store.search_traces([exp_id], filter_string="tag.region IS NOT NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id}

    traces, _ = store.search_traces([exp_id], filter_string="tag.env IS NOT NULL")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    traces, _ = store.search_traces(
        [exp_id], filter_string='tag.region IS NOT NULL AND tag.env = "production"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id}


@pytest.mark.skipif(IS_MSSQL, reason="RLIKE is not supported for MSSQL database dialect.")
def test_search_traces_with_metadata_rlike_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_metadata_rlike")

    # Create traces with different metadata values
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(store, trace1_id, exp_id, trace_metadata={"version": "v1.2.3"})
    _create_trace(store, trace2_id, exp_id, trace_metadata={"version": "v2.0.0-beta"})
    _create_trace(store, trace3_id, exp_id, trace_metadata={"version": "v2.1.5"})

    # Test: RLIKE with semantic version pattern (no anchors for SQLite compatibility)
    traces, _ = store.search_traces(
        [exp_id], filter_string='metadata.version RLIKE "v[0-9]+\\.[0-9]+\\.[0-9]"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id}

    # Test: RLIKE with version 2.x pattern
    traces, _ = store.search_traces([exp_id], filter_string='metadata.version RLIKE "v2\\.[0-9]"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id}

    # Test: RLIKE matching beta versions
    traces, _ = store.search_traces([exp_id], filter_string='metadata.version RLIKE "beta"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id


@pytest.mark.skipif(IS_MSSQL, reason="RLIKE is not supported for MSSQL database dialect.")
def test_search_traces_with_client_request_id_rlike_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_client_request_id_rlike")

    # Create traces with different client_request_id patterns
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    _create_trace(store, trace1_id, exp_id, client_request_id="req-prod-us-east-123")
    _create_trace(store, trace2_id, exp_id, client_request_id="req-prod-us-west-456")
    _create_trace(store, trace3_id, exp_id, client_request_id="req-staging-eu-789")
    _create_trace(store, trace4_id, exp_id, client_request_id="req-dev-local-001")

    # Test: RLIKE with pattern matching production requests
    traces, _ = store.search_traces(
        [exp_id], filter_string='trace.client_request_id RLIKE "^req-prod"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: RLIKE with pattern matching US regions
    traces, _ = store.search_traces(
        [exp_id], filter_string='trace.client_request_id RLIKE "us-(east|west)"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: RLIKE with digit pattern - all traces end with 3 digits
    traces, _ = store.search_traces(
        [exp_id], filter_string='trace.client_request_id RLIKE "[0-9]{3}$"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id, trace4_id}

    # Test: RLIKE matching staging or dev environments
    traces, _ = store.search_traces(
        [exp_id], filter_string='trace.client_request_id RLIKE "(staging|dev)"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace4_id}


@pytest.mark.skipif(IS_MSSQL, reason="RLIKE is not supported for MSSQL database dialect.")
def test_search_traces_with_span_type_rlike_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_type_rlike")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)
    _create_trace(store, trace4_id, exp_id)

    # Create spans with different types
    span1 = create_test_span_with_content(trace1_id, name="generate", span_id=111, span_type="LLM")
    span2 = create_test_span_with_content(
        trace2_id, name="embed", span_id=222, span_type="LLM_EMBEDDING"
    )
    span3 = create_test_span_with_content(
        trace3_id, name="retrieve", span_id=333, span_type="RETRIEVER"
    )
    span4 = create_test_span_with_content(
        trace4_id, name="chain", span_id=444, span_type="CHAIN_PARENT"
    )

    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])
    store.log_spans(exp_id, [span4])

    # Test: RLIKE with pattern matching LLM types (LLM or LLM_*)
    traces, _ = store.search_traces([exp_id], filter_string='span.type RLIKE "^LLM"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: RLIKE with pattern matching types ending with specific suffix
    traces, _ = store.search_traces([exp_id], filter_string='span.type RLIKE "PARENT$"')
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id

    # Test: RLIKE with character class for embedding or retriever
    traces, _ = store.search_traces(
        [exp_id], filter_string='span.type RLIKE "(EMBEDDING|RETRIEVER)"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id}

    # Test: RLIKE matching underscore patterns
    traces, _ = store.search_traces([exp_id], filter_string='span.type RLIKE "_"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace4_id}


@pytest.mark.skipif(IS_MSSQL, reason="RLIKE is not supported for MSSQL database dialect.")
def test_search_traces_with_span_attributes_rlike_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_attributes_rlike")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    _create_trace(store, trace1_id, exp_id)
    _create_trace(store, trace2_id, exp_id)
    _create_trace(store, trace3_id, exp_id)
    _create_trace(store, trace4_id, exp_id)

    # Create spans with different custom attributes
    span1 = create_test_span_with_content(
        trace1_id,
        name="call1",
        span_id=111,
        span_type="LLM",
        custom_attributes={"model": "gpt-4-turbo-preview", "provider": "openai"},
    )
    span2 = create_test_span_with_content(
        trace2_id,
        name="call2",
        span_id=222,
        span_type="LLM",
        custom_attributes={"model": "gpt-3.5-turbo", "provider": "openai"},
    )
    span3 = create_test_span_with_content(
        trace3_id,
        name="call3",
        span_id=333,
        span_type="LLM",
        custom_attributes={"model": "claude-3-opus-20240229", "provider": "anthropic"},
    )
    span4 = create_test_span_with_content(
        trace4_id,
        name="call4",
        span_id=444,
        span_type="LLM",
        custom_attributes={"model": "claude-3-sonnet-20240229", "provider": "anthropic"},
    )

    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])
    store.log_spans(exp_id, [span3])
    store.log_spans(exp_id, [span4])

    traces, _ = store.search_traces([exp_id], filter_string='span.attributes.model RLIKE "^gpt"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    traces, _ = store.search_traces([exp_id], filter_string='span.attributes.model RLIKE "^claude"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace4_id}

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.attributes.model RLIKE "(preview|[0-9]{8})"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id, trace4_id}

    traces, _ = store.search_traces(
        [exp_id], filter_string='span.attributes.provider RLIKE "^openai"'
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    traces, _ = store.search_traces([exp_id], filter_string='span.attributes.model RLIKE "turbo"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}


def test_search_traces_with_empty_and_special_characters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_special_chars")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"

    _create_trace(
        store,
        trace1_id,
        exp_id,
        tags={"special": "test@example.com"},
        client_request_id="req-123",
    )
    _create_trace(
        store,
        trace2_id,
        exp_id,
        tags={"special": "user#admin"},
        client_request_id="req-456",
    )
    _create_trace(
        store,
        trace3_id,
        exp_id,
        tags={"special": "path/to/file"},
        client_request_id="req-789",
    )

    # Test: LIKE with @ character
    traces, _ = store.search_traces([exp_id], filter_string='tag.special LIKE "%@%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: LIKE with # character
    traces, _ = store.search_traces([exp_id], filter_string='tag.special LIKE "%#%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: LIKE with / character
    traces, _ = store.search_traces([exp_id], filter_string='tag.special LIKE "%/%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test: ILIKE case-insensitive with special chars
    traces, _ = store.search_traces([exp_id], filter_string='tag.special ILIKE "%ADMIN%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id


def test_search_traces_with_timestamp_ms_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_timestamp_ms")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    base_time = 1000000  # Use a fixed base time for consistency

    _create_trace(store, trace1_id, exp_id, request_time=base_time)
    _create_trace(store, trace2_id, exp_id, request_time=base_time + 5000)
    _create_trace(store, trace3_id, exp_id, request_time=base_time + 10000)
    _create_trace(store, trace4_id, exp_id, request_time=base_time + 15000)

    # Test: = (equals)
    traces, _ = store.search_traces([exp_id], filter_string=f"trace.timestamp_ms = {base_time}")
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: != (not equals)
    traces, _ = store.search_traces([exp_id], filter_string=f"trace.timestamp_ms != {base_time}")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id, trace4_id}

    # Test: > (greater than)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.timestamp_ms > {base_time + 5000}"
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace4_id}

    # Test: >= (greater than or equal)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.timestamp_ms >= {base_time + 5000}"
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id, trace4_id}

    # Test: < (less than)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.timestamp_ms < {base_time + 10000}"
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: <= (less than or equal)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.timestamp_ms <= {base_time + 10000}"
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id}

    # Test: Combined conditions (range query)
    traces, _ = store.search_traces(
        [exp_id],
        filter_string=f"trace.timestamp_ms >= {base_time + 5000} "
        f"AND trace.timestamp_ms < {base_time + 15000}",
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id}


def test_search_traces_with_execution_time_ms_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_execution_time_ms")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"
    trace5_id = "trace5"

    base_time = 1000000

    # Create traces with different execution times
    _create_trace(store, trace1_id, exp_id, request_time=base_time, execution_duration=100)
    _create_trace(store, trace2_id, exp_id, request_time=base_time, execution_duration=500)
    _create_trace(store, trace3_id, exp_id, request_time=base_time, execution_duration=1000)
    _create_trace(store, trace4_id, exp_id, request_time=base_time, execution_duration=2000)
    _create_trace(store, trace5_id, exp_id, request_time=base_time, execution_duration=5000)

    # Test: = (equals)
    traces, _ = store.search_traces([exp_id], filter_string="trace.execution_time_ms = 1000")
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test: != (not equals)
    traces, _ = store.search_traces([exp_id], filter_string="trace.execution_time_ms != 1000")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace4_id, trace5_id}

    # Test: > (greater than)
    traces, _ = store.search_traces([exp_id], filter_string="trace.execution_time_ms > 1000")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace4_id, trace5_id}

    # Test: >= (greater than or equal)
    traces, _ = store.search_traces([exp_id], filter_string="trace.execution_time_ms >= 1000")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace4_id, trace5_id}

    # Test: < (less than)
    traces, _ = store.search_traces([exp_id], filter_string="trace.execution_time_ms < 1000")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: <= (less than or equal)
    traces, _ = store.search_traces([exp_id], filter_string="trace.execution_time_ms <= 1000")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id}

    # Test: Combined conditions (find traces with execution time between 500ms and 2000ms)
    traces, _ = store.search_traces(
        [exp_id],
        filter_string="trace.execution_time_ms >= 500 AND trace.execution_time_ms <= 2000",
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id, trace4_id}


def test_search_traces_with_end_time_ms_all_operators(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_end_time_ms_all_ops")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    base_time = 1000000

    # end_time_ms = timestamp_ms + execution_time_ms
    # trace1: starts at base_time, runs 1000ms -> ends at base_time + 1000
    # trace2: starts at base_time, runs 3000ms -> ends at base_time + 3000
    # trace3: starts at base_time, runs 5000ms -> ends at base_time + 5000
    # trace4: starts at base_time, runs 10000ms -> ends at base_time + 10000
    _create_trace(store, trace1_id, exp_id, request_time=base_time, execution_duration=1000)
    _create_trace(store, trace2_id, exp_id, request_time=base_time, execution_duration=3000)
    _create_trace(store, trace3_id, exp_id, request_time=base_time, execution_duration=5000)
    _create_trace(store, trace4_id, exp_id, request_time=base_time, execution_duration=10000)

    # Test: = (equals)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.end_time_ms = {base_time + 3000}"
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: != (not equals)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.end_time_ms != {base_time + 3000}"
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace3_id, trace4_id}

    # Test: > (greater than)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.end_time_ms > {base_time + 3000}"
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace4_id}

    # Test: >= (greater than or equal)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.end_time_ms >= {base_time + 3000}"
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id, trace4_id}

    # Test: < (less than)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.end_time_ms < {base_time + 5000}"
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: <= (less than or equal)
    traces, _ = store.search_traces(
        [exp_id], filter_string=f"trace.end_time_ms <= {base_time + 5000}"
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id}

    # Test: Combined conditions (range query)
    traces, _ = store.search_traces(
        [exp_id],
        filter_string=f"trace.end_time_ms > {base_time + 1000} "
        f"AND trace.end_time_ms < {base_time + 10000}",
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace2_id, trace3_id}


def test_search_traces_with_status_operators(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_status_operators")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    # Create traces with different statuses
    _create_trace(store, trace1_id, exp_id, state=TraceState.OK)
    _create_trace(store, trace2_id, exp_id, state=TraceState.OK)
    _create_trace(store, trace3_id, exp_id, state=TraceState.ERROR)
    _create_trace(store, trace4_id, exp_id, state=TraceState.IN_PROGRESS)

    # Test: = (equals) for OK status
    traces, _ = store.search_traces([exp_id], filter_string="trace.status = 'OK'")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: = (equals) for ERROR status
    traces, _ = store.search_traces([exp_id], filter_string="trace.status = 'ERROR'")
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test: != (not equals)
    traces, _ = store.search_traces([exp_id], filter_string="trace.status != 'OK'")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace4_id}

    # Test: LIKE operator
    traces, _ = store.search_traces([exp_id], filter_string="trace.status LIKE 'OK'")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: ILIKE operator
    traces, _ = store.search_traces([exp_id], filter_string="trace.status ILIKE 'error'")
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test: Using different aliases (attributes.status and status)
    traces, _ = store.search_traces([exp_id], filter_string="attributes.status = 'OK'")
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    traces, _ = store.search_traces([exp_id], filter_string="status = 'IN_PROGRESS'")
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id


def test_search_traces_with_combined_numeric_and_string_filters(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_combined_numeric_string")

    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    base_time = 1000000

    _create_trace(
        store,
        trace1_id,
        exp_id,
        request_time=base_time,
        execution_duration=100,
        tags={TraceTagKey.TRACE_NAME: "FastQuery"},
        state=TraceState.OK,
    )
    _create_trace(
        store,
        trace2_id,
        exp_id,
        request_time=base_time + 1000,
        execution_duration=500,
        tags={TraceTagKey.TRACE_NAME: "SlowQuery"},
        state=TraceState.OK,
    )
    _create_trace(
        store,
        trace3_id,
        exp_id,
        request_time=base_time + 2000,
        execution_duration=2000,
        tags={TraceTagKey.TRACE_NAME: "FastQuery"},
        state=TraceState.ERROR,
    )
    _create_trace(
        store,
        trace4_id,
        exp_id,
        request_time=base_time + 3000,
        execution_duration=5000,
        tags={TraceTagKey.TRACE_NAME: "SlowQuery"},
        state=TraceState.ERROR,
    )

    # Test: Fast queries (execution time < 1000ms) with OK status
    traces, _ = store.search_traces(
        [exp_id],
        filter_string="trace.execution_time_ms < 1000 AND trace.status = 'OK'",
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: Slow queries (execution time >= 2000ms)
    traces, _ = store.search_traces(
        [exp_id],
        filter_string="trace.execution_time_ms >= 2000",
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace4_id}

    # Test: Traces that started after base_time + 1000 with ERROR status
    traces, _ = store.search_traces(
        [exp_id],
        filter_string=f"trace.timestamp_ms > {base_time + 1000} AND trace.status = 'ERROR'",
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace3_id, trace4_id}

    # Test: FastQuery traces with execution time < 500ms
    traces, _ = store.search_traces(
        [exp_id],
        filter_string='trace.name = "FastQuery" AND trace.execution_time_ms < 500',
    )
    assert len(traces) == 1
    assert traces[0].request_id == trace1_id

    # Test: Complex query with time range and name pattern
    traces, _ = store.search_traces(
        [exp_id],
        filter_string=(
            f"trace.timestamp_ms >= {base_time} "
            f"AND trace.timestamp_ms <= {base_time + 2000} "
            'AND trace.name LIKE "%Query%"'
        ),
    )
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id, trace3_id}


def test_search_traces_with_prompts_filter(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_prompts_exact")

    # Create traces with different linked prompts
    trace1_id = "trace1"
    trace2_id = "trace2"
    trace3_id = "trace3"
    trace4_id = "trace4"

    # Trace 1: linked to qa-agent-system-prompt version 4
    _create_trace(store, trace1_id, exp_id)
    store.link_prompts_to_trace(
        trace1_id, [PromptVersion(name="qa-agent-system-prompt", version=4, template="")]
    )

    # Trace 2: linked to qa-agent-system-prompt version 5
    _create_trace(store, trace2_id, exp_id)
    store.link_prompts_to_trace(
        trace2_id, [PromptVersion(name="qa-agent-system-prompt", version=5, template="")]
    )

    # Trace 3: linked to chat-assistant-prompt version 1
    _create_trace(store, trace3_id, exp_id)
    store.link_prompts_to_trace(
        trace3_id, [PromptVersion(name="chat-assistant-prompt", version=1, template="")]
    )

    # Trace 4: linked to multiple prompts
    _create_trace(store, trace4_id, exp_id)
    store.link_prompts_to_trace(
        trace4_id,
        [
            PromptVersion(name="qa-agent-system-prompt", version=4, template=""),
            PromptVersion(name="chat-assistant-prompt", version=2, template=""),
        ],
    )

    # Test: Filter by exact prompt name/version
    traces, _ = store.search_traces([exp_id], filter_string='prompt = "qa-agent-system-prompt/4"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace4_id}

    # Test: Filter by another exact prompt name/version
    traces, _ = store.search_traces([exp_id], filter_string='prompt = "qa-agent-system-prompt/5"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: Filter by chat assistant prompt
    traces, _ = store.search_traces([exp_id], filter_string='prompt = "chat-assistant-prompt/1"')
    assert len(traces) == 1
    assert traces[0].request_id == trace3_id

    # Test: Filter by prompt that appears in multiple trace
    traces, _ = store.search_traces([exp_id], filter_string='prompt = "chat-assistant-prompt/2"')
    assert len(traces) == 1
    assert traces[0].request_id == trace4_id


@pytest.mark.parametrize(
    ("comparator", "filter_string"),
    [
        ("LIKE", 'prompt LIKE "%qa-agent%"'),
        ("ILIKE", 'prompt ILIKE "%CHAT%"'),
        ("RLIKE", 'prompt RLIKE "version.*1"'),
        ("!=", 'prompt != "test/1"'),
    ],
)
def test_search_traces_with_prompts_filter_invalid_comparator(
    store: SqlAlchemyStore, comparator: str, filter_string: str
):
    exp_id = store.create_experiment("test_prompts_invalid")

    with pytest.raises(
        MlflowException,
        match=f"Invalid comparator '{comparator}' for prompts filter. "
        "Only '=' is supported with format: prompt = \"name/version\"",
    ):
        store.search_traces([exp_id], filter_string=filter_string)


@pytest.mark.parametrize(
    ("filter_string", "invalid_value"),
    [
        ('prompt = "qa-agent-system-prompt"', "qa-agent-system-prompt"),
        ('prompt = "foo/1/baz"', "foo/1/baz"),
        ('prompt = ""', ""),
    ],
)
def test_search_traces_with_prompts_filter_invalid_format(
    store: SqlAlchemyStore, filter_string: str, invalid_value: str
):
    exp_id = store.create_experiment("test_prompts_invalid_format")

    with pytest.raises(
        MlflowException,
        match=f"Invalid prompts filter value '{invalid_value}'. "
        'Expected format: prompt = "name/version"',
    ):
        store.search_traces([exp_id], filter_string=filter_string)


def test_search_traces_with_prompts_filter_no_matches(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_prompts_no_match")

    # Create traces with linked prompts
    trace1_id = "trace1"
    _create_trace(store, trace1_id, exp_id)
    store.link_prompts_to_trace(
        trace1_id, [PromptVersion(name="qa-agent-system-prompt", version=4, template="")]
    )

    # Test: Filter by non-existent prompt
    traces, _ = store.search_traces([exp_id], filter_string='prompt = "non-existent-prompt/999"')
    assert len(traces) == 0

    # Test: Filter by correct name but wrong version
    traces, _ = store.search_traces([exp_id], filter_string='prompt = "qa-agent-system-prompt/999"')
    assert len(traces) == 0


def test_search_traces_with_prompts_filter_multiple_prompts(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_prompts_multiple")

    # Create traces with multiple linked prompts
    trace1_id = "trace1"
    trace2_id = "trace2"

    # Trace 1: Single prompt
    _create_trace(store, trace1_id, exp_id)
    store.link_prompts_to_trace(trace1_id, [PromptVersion(name="prompt-a", version=1, template="")])

    # Trace 2: Multiple prompts
    _create_trace(store, trace2_id, exp_id)
    store.link_prompts_to_trace(
        trace2_id,
        [
            PromptVersion(name="prompt-a", version=1, template=""),
            PromptVersion(name="prompt-b", version=2, template=""),
            PromptVersion(name="prompt-c", version=3, template=""),
        ],
    )

    # Test: Filter by first prompt - should match both
    traces, _ = store.search_traces([exp_id], filter_string='prompt = "prompt-a/1"')
    trace_ids = {t.request_id for t in traces}
    assert trace_ids == {trace1_id, trace2_id}

    # Test: Filter by second prompt - should only match trace2
    traces, _ = store.search_traces([exp_id], filter_string='prompt = "prompt-b/2"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id

    # Test: Filter by third prompt - should only match trace2
    traces, _ = store.search_traces([exp_id], filter_string='prompt = "prompt-c/3"')
    assert len(traces) == 1
    assert traces[0].request_id == trace2_id


def _span_skill_link(**kwargs):
    return SpanSkillLink(**{
        "span_id": "skill-span",
        "skill_workspace": "shared",
        "skill_name": "review",
        "skill_version": 1,
        **kwargs,
    })


def _stored_skill_links(store, trace_id):
    with store.ManagedSessionMaker() as session:
        return [
            dict(row)
            for row in session.execute(
                sqlalchemy
                .select(SqlSpanSkillLink.__table__)
                .where(SqlSpanSkillLink.trace_id == trace_id)
                .order_by(SqlSpanSkillLink.span_id)
            ).mappings()
        ]


def test_upsert_span_skill_links_identity_and_trace_unchanged(store_and_trace_info):
    store, trace = store_and_trace_info
    before = store.get_trace_info(trace.trace_id).to_dict()
    link = _span_skill_link()
    links = [
        link,
        replace(link, span_id="other-span"),
        replace(link, skill_workspace="other-workspace"),
        replace(link, skill_organization="acme"),
        replace(link, skill_name="other-skill"),
        replace(link, skill_version=2),
        replace(
            link,
            span_id="s" * 50,
            skill_workspace="w" * 63,
            skill_name="n" * 128,
            skill_organization="o" * 64,
        ),
    ]
    assert store.trace_store.upsert_span_skill_links(trace.trace_id, links) is None
    rows = _stored_skill_links(store, trace.trace_id)
    assert len(rows) == len(links)
    assert all(row["role"] == "activation" and row["created_at"] > 0 for row in rows)
    after = store.get_trace_info(trace.trace_id).to_dict()
    assert len(json.loads(after["tags"].pop(MLFLOW_LINKED_SKILLS))) == len(links) - 1
    assert after["tags"].pop(MLFLOW_LINKED_SKILLS_TOTAL) == str(len(links) - 1)
    assert after == before
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlSpan).filter_by(trace_id=trace.trace_id).count() == 0

    other = _create_trace(store, "other-skill-trace", trace.experiment_id)
    store.trace_store.upsert_span_skill_links(other.trace_id, [link])
    assert len(_stored_skill_links(store, other.trace_id)) == 1


@pytest.fixture(params=["default", "without-window-functions"])
def skill_summary_backend(request):
    if request.param == "default":
        yield
        return
    with (
        mock.patch.object(
            sqlalchemy_store_module, "_supports_window_functions", return_value=False
        ) as supports,
        mock.patch.object(
            sqlalchemy.sql.functions.FunctionElement,
            "over",
            side_effect=AssertionError("Window functions are unavailable"),
        ),
    ):
        yield
    supports.assert_called()


@pytest.mark.usefixtures("skill_summary_backend")
def test_linked_skills_across_trace_reads(store):
    experiment_id = store.create_experiment("linked-skills")
    activation = create_test_span("tr-linked", span_id=1)
    usage = create_test_span("tr-linked", span_id=2, parent_id=1)
    ordinary = create_test_span("tr-ordinary")
    store.log_spans(experiment_id, [activation, usage, ordinary])

    first = _span_skill_link(span_id=activation.span_id)
    second = replace(first, span_id=usage.span_id, role=SkillLinkRole.USAGE)
    store.trace_store.upsert_span_skill_links(
        activation.trace_id, [second, first, replace(first, skill_organization="acme")]
    )
    store.trace_store.upsert_span_skill_links(activation.trace_id, [second])

    expected = [
        {"workspace": "shared", "organization": org, "name": "review", "version": 1}
        for org in ("", "acme")
    ]
    trace_ids = [ordinary.trace_id, activation.trace_id]
    results, token = store.search_traces(locations=[experiment_id])
    assert token is None
    for info in [
        store.get_trace_info(activation.trace_id),
        store.get_trace(activation.trace_id).info,
        *store.batch_get_trace_infos(trace_ids),
        *(t.info for t in store.batch_get_traces(trace_ids)),
        *results,
    ]:
        if info.trace_id == ordinary.trace_id:
            assert MLFLOW_LINKED_SKILLS not in info.tags
            assert MLFLOW_LINKED_SKILLS_TOTAL not in info.tags
        else:
            assert json.loads(info.tags[MLFLOW_LINKED_SKILLS]) == expected
            assert info.tags[MLFLOW_LINKED_SKILLS_TOTAL] == "2"
            assert TraceInfo.from_dict(info.to_dict()) == info


def test_skill_summary_tags_cannot_be_supplied_via_trace_or_span(store):
    experiment_id = store.create_experiment("client-supplied-skill-tags")
    trace_id = "tr-read-only-skill-tags"
    forged = {MLFLOW_LINKED_SKILLS: "[]", MLFLOW_LINKED_SKILLS_TOTAL: "42"}
    span = create_test_span(
        trace_id,
        attributes={
            SpanAttributeKey.TRACE_TAG_PREFIX + key: value for key, value in forged.items()
        },
    )
    store.log_spans(experiment_id, [span])
    info = store.get_trace_info(trace_id)
    info.tags.update(forged)
    store.start_trace(info)
    for key, value in forged.items():
        with pytest.raises(MlflowException, match="derived from skill links"):
            store.set_trace_tag(trace_id, key, value)
        assert key not in store.get_trace_info(trace_id).tags


@pytest.mark.usefixtures("skill_summary_backend")
@pytest.mark.parametrize("long_names", [False, True], ids=["version-limit", "json-limit"])
def test_linked_skill_tag_is_a_bounded_prefix_with_exact_total(store_and_trace_info, long_names):
    store, trace = store_and_trace_info
    name = "s" * 128 if long_names else "review"
    org = "o" * 64 if long_names else ""
    links = [
        replace(_span_skill_link(), skill_name=name, skill_organization=org, skill_version=n)
        for n in range(27, 0, -1)
    ]
    store.trace_store.upsert_span_skill_links(trace.trace_id, links)
    info = store.get_trace_info(trace.trace_id)
    encoded = info.tags[MLFLOW_LINKED_SKILLS]
    visible = json.loads(encoded)
    assert info.tags[MLFLOW_LINKED_SKILLS_TOTAL] == "27"
    assert len(encoded) <= 3800
    assert [item["version"] for item in visible] == list(range(1, len(visible) + 1))
    if long_names:
        assert 0 < len(visible) < 20
        next_item = {**visible[-1], "version": len(visible) + 1}
        assert len(json.dumps([*visible, next_item], separators=(",", ":"))) > 3800
    else:
        assert len(visible) == 20
    assert len(_stored_skill_links(store, trace.trace_id)) == 27


@pytest.mark.parametrize("role", list(SkillLinkRole))
def test_upsert_span_skill_links_role_inputs(store_and_trace_info, role):
    store, trace = store_and_trace_info
    link = _span_skill_link(role=role)
    store.trace_store.upsert_span_skill_links(trace.trace_id, [link])
    (row,) = _stored_skill_links(store, trace.trace_id)
    assert type(row["role"]) is str
    assert row["role"] == role.value
    assert link.role is role


@pytest.mark.parametrize(
    "roles",
    [
        (SkillLinkRole.USAGE, SkillLinkRole.USAGE),
        (SkillLinkRole.USAGE, SkillLinkRole.ACTIVATION),
        (SkillLinkRole.ACTIVATION, SkillLinkRole.USAGE),
        (SkillLinkRole.ACTIVATION, SkillLinkRole.ACTIVATION),
    ],
)
@pytest.mark.parametrize("single_batch", [False, True])
def test_upsert_span_skill_links_role_conflicts(store_and_trace_info, roles, single_batch):
    store, trace = store_and_trace_info
    links = [_span_skill_link(role=role) for role in roles]
    with mock.patch.object(sqlalchemy_store_module, "get_current_time_millis", return_value=1000):
        store.trace_store.upsert_span_skill_links(
            trace.trace_id, links if single_batch else links[:1]
        )
    with mock.patch.object(sqlalchemy_store_module, "get_current_time_millis", return_value=2000):
        store.trace_store.upsert_span_skill_links(trace.trace_id, links)
        store.trace_store.upsert_span_skill_links(trace.trace_id, links[::-1])
    (row,) = _stored_skill_links(store, trace.trace_id)
    assert row["role"] == ("activation" if SkillLinkRole.ACTIVATION in roles else "usage")
    assert row["created_at"] == 1000
    assert row["skill_organization"] == ""


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("span_id", ""),
        ("span_id", "s" * 51),
        ("span_id", None),
        pytest.param("span_id", "span\x00id", id="nul-span-id"),
        ("skill_workspace", ""),
        ("skill_workspace", "w" * 64),
        pytest.param("skill_workspace", "sha\x00red", id="nul-workspace"),
        ("skill_organization", None),
        ("skill_organization", "o" * 65),
        pytest.param("skill_organization", "ac\x00me", id="nul-organization"),
        ("skill_name", ""),
        ("skill_name", "n" * 129),
        ("skill_name", 1),
        pytest.param("skill_name", "code\x00review", id="nul-name"),
        ("skill_version", 0),
        ("skill_version", -1),
        ("skill_version", True),
        ("skill_version", 1.0),
        ("skill_version", "1"),
        ("skill_version", 2**31),
        ("role", "activation"),
        ("role", "usage"),
        ("role", "invalid"),
        ("role", "ACTIVATION"),
        ("role", ""),
        ("role", None),
        ("role", 1),
        ("role", True),
        ("role", []),
        ("role", {}),
    ],
)
def test_upsert_span_skill_links_invalid_batch(store_and_trace_info, field, value):
    store, trace = store_and_trace_info
    with pytest.raises(MlflowException, match="must be") as exc:
        store.trace_store.upsert_span_skill_links(
            trace.trace_id, [_span_skill_link(), _span_skill_link(**{field: value})]
        )
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"
    assert _stored_skill_links(store, trace.trace_id) == []


@pytest.mark.parametrize("role", ["activation", "usage", "invalid"])
def test_upsert_span_skill_links_invalid_role_preserves_existing_links(store_and_trace_info, role):
    store, trace = store_and_trace_info
    link = _span_skill_link(role=SkillLinkRole.USAGE)
    store.trace_store.upsert_span_skill_links(trace.trace_id, [link])
    before = _stored_skill_links(store, trace.trace_id)

    with pytest.raises(MlflowException, match="role must be") as exc:
        store.trace_store.upsert_span_skill_links(
            trace.trace_id,
            [
                replace(link, role=SkillLinkRole.ACTIVATION),
                replace(link, span_id="invalid-role", role=role),
            ],
        )
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"
    assert all(repr(role.value) in str(exc.value) for role in SkillLinkRole)
    assert _stored_skill_links(store, trace.trace_id) == before


@pytest.mark.parametrize(
    "trace_id", ["", None, "t" * 51, pytest.param("tr-\x00", id="nul-trace-id")]
)
def test_upsert_span_skill_links_invalid_trace_id(store, trace_id):
    with pytest.raises(MlflowException, match="trace_id must be") as exc:
        store.trace_store.upsert_span_skill_links(trace_id, [])
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize("links", [None, {}, [{}]])
def test_upsert_span_skill_links_invalid_payload(store_and_trace_info, links):
    store, trace = store_and_trace_info
    with pytest.raises(MlflowException, match="list of SpanSkillLink") as exc:
        store.trace_store.upsert_span_skill_links(trace.trace_id, links)
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize("links", [[], [_span_skill_link()]])
def test_upsert_span_skill_links_missing_trace(store, links):
    with pytest.raises(MlflowException, match="Trace with ID .* not found") as exc:
        store.trace_store.upsert_span_skill_links("missing-trace", links)
    assert exc.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_upsert_span_skill_links_empty_batch(store_and_trace_info):
    store, trace = store_and_trace_info
    assert store.trace_store.upsert_span_skill_links(trace.trace_id, []) is None
    assert _stored_skill_links(store, trace.trace_id) == []


@pytest.mark.parametrize("workspaces_enabled", [True], indirect=True)
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("empty_batch", [False, True])
def test_upsert_span_skill_links_is_workspace_scoped(store, existing, empty_batch):
    link = _span_skill_link(skill_workspace="team-skill-b", role=SkillLinkRole.USAGE)
    with WorkspaceContext("team-skill-a"):
        exp_id = store.create_experiment("skill-trace")
        trace = _create_trace(store, f"tr-{uuid.uuid4().hex}", exp_id)
        if existing:
            store.trace_store.upsert_span_skill_links(trace.trace_id, [link])
        before_trace = store.get_trace_info(trace.trace_id).to_dict()
        before_links = _stored_skill_links(store, trace.trace_id)

    with WorkspaceContext("team-skill-b"):
        store.create_experiment("other-skill-trace")
        # Access to the skill's workspace does not grant access to the owning trace.
        links = (
            []
            if empty_batch
            else [
                replace(link, role=SkillLinkRole.ACTIVATION),
                replace(link, span_id="new-span"),
            ]
        )
        with pytest.raises(MlflowException, match="Trace with ID .* not found") as exc:
            store.trace_store.upsert_span_skill_links(trace.trace_id, links)
        assert exc.value.error_code == "RESOURCE_DOES_NOT_EXIST"
        with pytest.raises(MlflowException, match="not found"):
            store.get_trace_info(trace.trace_id)
        assert store.batch_get_trace_infos([trace.trace_id]) == []

    with WorkspaceContext("team-skill-a"):
        assert store.get_trace_info(trace.trace_id).to_dict() == before_trace
        assert _stored_skill_links(store, trace.trace_id) == before_links
        # The owner can still write links referring to another workspace after the denial.
        store.trace_store.upsert_span_skill_links(
            trace.trace_id, [replace(link, role=SkillLinkRole.ACTIVATION)]
        )
        (row,) = _stored_skill_links(store, trace.trace_id)
        assert row["skill_workspace"] == "team-skill-b"
        assert row["role"] == "activation"


def test_get_query_span_skill_links_uses_trace_workspace(store, workspaces_enabled):
    trace_ids = {}
    skill_workspaces = ("team-skill-a", "team-skill-b", "unregistered-workspace")
    for workspace in ("team-skill-a", "team-skill-b"):
        with WorkspaceContext(workspace):
            exp_id = store.create_experiment(f"{workspace}-skill-trace")
            trace = _create_trace(store, f"tr-{uuid.uuid4().hex}", exp_id)
            trace_ids[workspace] = trace.trace_id
            store.trace_store.upsert_span_skill_links(
                trace.trace_id,
                [
                    _span_skill_link(skill_workspace=skill_workspace)
                    for skill_workspace in skill_workspaces
                ],
            )

    for workspace in (*skill_workspaces, "unrelated-workspace"):
        with WorkspaceContext(workspace), store.ManagedSessionMaker() as session:
            rows = store._get_query(session, SqlSpanSkillLink).all()
            assert {(row.trace_id, row.skill_workspace) for row in rows} == {
                (trace_id, skill_workspace)
                for trace_workspace, trace_id in trace_ids.items()
                for skill_workspace in skill_workspaces
                if not workspaces_enabled or trace_workspace == workspace
            }


def test_upsert_span_skill_links_rolls_back_write_failure(store_and_trace_info):
    store, trace = store_and_trace_info
    link = _span_skill_link(role=SkillLinkRole.USAGE)
    store.trace_store.upsert_span_skill_links(trace.trace_id, [link])
    before = _stored_skill_links(store, trace.trace_id)
    inserted = []

    def fail_second_insert(mapper, connection, target):
        inserted.append(target.span_id)
        if target.span_id == "failure":
            raise SQLAlchemyError("injected skill-link write failure")

    sqlalchemy.event.listen(SqlSpanSkillLink, "before_insert", fail_second_insert)
    try:
        with pytest.raises(MlflowException, match="injected skill-link write failure"):
            store.trace_store.upsert_span_skill_links(
                trace.trace_id,
                [
                    replace(link, role=SkillLinkRole.ACTIVATION),
                    replace(link, span_id="inserted-before-failure"),
                    replace(link, span_id="failure"),
                ],
            )
    finally:
        sqlalchemy.event.remove(SqlSpanSkillLink, "before_insert", fail_second_insert)
    assert inserted == ["inserted-before-failure", "failure"]
    assert _stored_skill_links(store, trace.trace_id) == before


@pytest.mark.parametrize("existing", [False, True])
def test_upsert_span_skill_links_concurrent(store_and_trace_info, existing):
    store, trace = store_and_trace_info
    link = _span_skill_link(role=SkillLinkRole.USAGE)
    if existing:
        with mock.patch.object(
            sqlalchemy_store_module, "get_current_time_millis", return_value=1000
        ):
            store.trace_store.upsert_span_skill_links(trace.trace_id, [link])
    barrier = threading.Barrier(4)

    def write(index):
        with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
            barrier.wait(timeout=10)
            links = [
                replace(link, role=SkillLinkRole.ACTIVATION if index % 2 else SkillLinkRole.USAGE),
                replace(link, span_id="other-span"),
            ]
            store.trace_store.upsert_span_skill_links(
                trace.trace_id, links if index % 2 else links[::-1]
            )

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="skill-link-writer") as executor:
        futures = [executor.submit(write, index) for index in range(4)]
        for future in futures:
            future.result(timeout=30)
    rows = _stored_skill_links(store, trace.trace_id)
    assert len(rows) == 2
    row = next(row for row in rows if row["span_id"] == link.span_id)
    assert row["role"] == "activation"
    if existing:
        assert row["created_at"] == 1000


def test_upsert_span_skill_links_survive_registry_deletion(store_and_trace_info):
    store, trace = store_and_trace_info
    store.create_skill("review")
    store.create_skill_version("review")
    link = _span_skill_link(skill_workspace=DEFAULT_WORKSPACE_NAME)
    store.trace_store.upsert_span_skill_links(trace.trace_id, [link])
    before = _stored_skill_links(store, trace.trace_id)
    store.update_skill("review", description="updated")
    store.delete_skill("review")
    tags = store.get_trace_info(trace.trace_id).tags
    assert json.loads(tags[MLFLOW_LINKED_SKILLS]) == [
        {"workspace": DEFAULT_WORKSPACE_NAME, "organization": "", "name": "review", "version": 1}
    ]
    assert tags[MLFLOW_LINKED_SKILLS_TOTAL] == "1"
    store.trace_store.upsert_span_skill_links(trace.trace_id, [link])
    assert _stored_skill_links(store, trace.trace_id) == before
    assert store.delete_traces(trace.experiment_id, trace_ids=[trace.trace_id]) == 1
    assert _stored_skill_links(store, trace.trace_id) == []


def test_upsert_span_skill_links_respects_database_identity(store_and_trace_info):
    store, trace = store_and_trace_info
    link = _span_skill_link(role=SkillLinkRole.USAGE)
    store.trace_store.upsert_span_skill_links(trace.trace_id, [link])
    before = _stored_skill_links(store, trace.trace_id)
    differently_cased = replace(link, span_id=link.span_id.upper(), role=SkillLinkRole.ACTIVATION)
    with store.ManagedSessionMaker() as session:
        same_identity = (
            session
            .query(SqlSpanSkillLink)
            .filter_by(trace_id=trace.trace_id, span_id=differently_cased.span_id)
            .count()
            == 1
        )

    store.trace_store.upsert_span_skill_links(trace.trace_id, [differently_cased])
    rows = _stored_skill_links(store, trace.trace_id)
    # Collated primary keys on MySQL/MSSQL must not bypass conflict handling.
    if same_identity:
        assert rows == [{**before[0], "role": "activation"}]
    else:
        assert len(rows) == 2
        assert {row["role"] for row in rows} == {"activation", "usage"}


def test_link_prompts_to_trace_nonexistent_trace_raises(store: SqlAlchemyStore):
    trace_id = "tr-does-not-exist"
    with pytest.raises(MlflowException, match=f"Trace with ID '{trace_id}' not found.") as exc_info:
        store.link_prompts_to_trace(
            trace_id,
            [PromptVersion(name="my-prompt", version=1, template="Hello {{name}}")],
        )
    assert exc_info.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


def test_search_traces_with_span_attributute_backticks(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_span_attribute_backticks")
    trace_info_1 = _create_trace(store, "trace_1", exp_id)
    trace_info_2 = _create_trace(store, "trace_2", exp_id)

    span1 = create_mlflow_span(
        OTelReadableSpan(
            name="span_trace1",
            context=trace_api.SpanContext(
                trace_id=12345,
                span_id=111,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={
                "mlflow.traceRequestId": json.dumps(trace_info_1.trace_id, cls=TraceJSONEncoder),
                "mlflow.experimentId": json.dumps(exp_id, cls=TraceJSONEncoder),
                "mlflow.spanInputs": json.dumps({"input": "test1"}, cls=TraceJSONEncoder),
            },
            start_time=1000000000,
            end_time=2000000000,
            resource=_OTelResource.get_empty(),
        ),
        trace_info_1.trace_id,
        "LLM",
    )

    span2 = create_mlflow_span(
        OTelReadableSpan(
            name="span_trace2",
            context=trace_api.SpanContext(
                trace_id=12345,
                span_id=111,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={
                "mlflow.traceRequestId": json.dumps(trace_info_2.trace_id, cls=TraceJSONEncoder),
                "mlflow.experimentId": json.dumps(exp_id, cls=TraceJSONEncoder),
                "mlflow.spanInputs": json.dumps({"input": "test2"}, cls=TraceJSONEncoder),
            },
            start_time=1000000000,
            end_time=2000000000,
            resource=_OTelResource.get_empty(),
        ),
        trace_info_2.trace_id,
        "LLM",
    )

    store.log_spans(exp_id, [span1])
    store.log_spans(exp_id, [span2])

    traces, _ = store.search_traces([exp_id], filter_string='trace.text ILIKE "%test1%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace_info_1.trace_id

    traces, _ = store.search_traces([exp_id], filter_string='trace.text ILIKE "%test2%"')
    assert len(traces) == 1
    assert traces[0].request_id == trace_info_2.trace_id


def test_set_and_delete_tags(store: SqlAlchemyStore):
    exp1 = store.create_experiment("exp1")
    trace_id = "tr-123"
    _create_trace(store, trace_id, experiment_id=exp1)

    # Delete system tag for easier testing
    store.delete_trace_tag(trace_id, MLFLOW_ARTIFACT_LOCATION)

    assert store.get_trace_info(trace_id).tags == {}

    store.set_trace_tag(trace_id, TraceTagKey.TRACE_NAME, "trace-name")
    assert store.get_trace_info(trace_id).tags == {TraceTagKey.TRACE_NAME: "trace-name"}
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlTraceInfo, trace_id).trace_name == "trace-name"
        assert (
            session
            .query(SqlTraceTag)
            .filter_by(request_id=trace_id, key=TraceTagKey.TRACE_NAME)
            .count()
            == 0
        )
    store.delete_trace_tag(trace_id, TraceTagKey.TRACE_NAME)
    assert store.get_trace_info(trace_id).tags == {}

    store.set_trace_tag(trace_id, "tag1", "apple")
    assert store.get_trace_info(trace_id).tags == {"tag1": "apple"}

    store.set_trace_tag(trace_id, "tag1", "grape")
    assert store.get_trace_info(trace_id).tags == {"tag1": "grape"}

    store.set_trace_tag(trace_id, "tag2", "orange")
    assert store.get_trace_info(trace_id).tags == {"tag1": "grape", "tag2": "orange"}

    store.delete_trace_tag(trace_id, "tag1")
    assert store.get_trace_info(trace_id).tags == {"tag2": "orange"}

    # test value length
    store.set_trace_tag(trace_id, "key", "v" * MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE)
    assert store.get_trace_info(trace_id).tags["key"] == "v" * MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE

    with pytest.raises(MlflowException, match="No trace tag with key 'tag1'"):
        store.delete_trace_tag(trace_id, "tag1")


@pytest.mark.parametrize(
    ("key", "value", "expected_error"),
    [
        (None, "value", "Missing value for required parameter 'key'"),
        (
            "invalid?tag!name:(",
            "value",
            "Invalid value \"invalid\\?tag!name:\\(\" for parameter 'key' supplied",
        ),
        (
            "/.:\\.",
            "value",
            "Invalid value \"/\\.:\\\\\\\\.\" for parameter 'key' supplied",
        ),
        ("../", "value", "Invalid value \"\\.\\./\" for parameter 'key' supplied"),
        ("a" * 251, "value", "'key' exceeds the maximum length of 250 characters"),
    ],
    # Name each test case too avoid including the long string arguments in the test name
    ids=["null-key", "bad-key-1", "bad-key-2", "bad-key-3", "too-long-key"],
)
def test_set_invalid_tag(key, value, expected_error, store: SqlAlchemyStore):
    with pytest.raises(MlflowException, match=expected_error):
        store.set_trace_tag("tr-123", key, value)


def test_set_tag_truncate_too_long_tag(store: SqlAlchemyStore):
    exp1 = store.create_experiment("exp1")
    trace_id = "tr-123"
    _create_trace(store, trace_id, experiment_id=exp1)

    store.set_trace_tag(trace_id, "key", "123" + "a" * 8000)
    tags = store.get_trace_info(trace_id).tags
    assert len(tags["key"]) == 8000
    assert tags["key"] == "123" + "a" * 7997


def test_delete_traces(store):
    exp1 = store.create_experiment("exp1")
    exp2 = store.create_experiment("exp2")
    now = int(time.time() * 1000)

    for i in range(10):
        _create_trace(
            store,
            f"tr-exp1-{i}",
            exp1,
            tags={"tag": "apple"},
            trace_metadata={"rq": "foo"},
        )
        _create_trace(
            store,
            f"tr-exp2-{i}",
            exp2,
            tags={"tag": "orange"},
            trace_metadata={"rq": "bar"},
        )

    traces, _ = store.search_traces([exp1, exp2])
    assert len(traces) == 20

    deleted = store.delete_traces(experiment_id=exp1, max_timestamp_millis=now)
    assert deleted == 10
    traces, _ = store.search_traces([exp1, exp2])
    assert len(traces) == 10
    for trace in traces:
        assert trace.experiment_id == exp2

    deleted = store.delete_traces(experiment_id=exp2, max_timestamp_millis=now)
    assert deleted == 10
    traces, _ = store.search_traces([exp1, exp2])
    assert len(traces) == 0

    deleted = store.delete_traces(experiment_id=exp1, max_timestamp_millis=now)
    assert deleted == 0


def test_delete_traces_with_max_timestamp(store):
    exp1 = store.create_experiment("exp1")
    for i in range(10):
        _create_trace(store, f"tr-{i}", exp1, request_time=i)

    deleted = store.delete_traces(exp1, max_timestamp_millis=3)
    assert deleted == 4  # inclusive (0, 1, 2, 3)
    traces, _ = store.search_traces([exp1])
    assert len(traces) == 6
    for trace in traces:
        assert trace.timestamp_ms >= 4

    deleted = store.delete_traces(exp1, max_timestamp_millis=10)
    assert deleted == 6
    traces, _ = store.search_traces([exp1])
    assert len(traces) == 0


def test_delete_traces_with_max_count(store):
    exp1 = store.create_experiment("exp1")
    for i in range(10):
        _create_trace(store, f"tr-{i}", exp1, request_time=i)

    deleted = store.delete_traces(exp1, max_traces=4, max_timestamp_millis=10)
    assert deleted == 4
    traces, _ = store.search_traces([exp1])
    assert len(traces) == 6
    # Traces should be deleted from the oldest
    for trace in traces:
        assert trace.timestamp_ms >= 4

    deleted = store.delete_traces(exp1, max_traces=10, max_timestamp_millis=8)
    assert deleted == 5
    traces, _ = store.search_traces([exp1])
    assert len(traces) == 1


def test_delete_traces_with_trace_ids(store):
    exp1 = store.create_experiment("exp1")
    for i in range(10):
        _create_trace(store, f"tr-{i}", exp1, request_time=i)

    deleted = store.delete_traces(exp1, trace_ids=[f"tr-{i}" for i in range(8)])
    assert deleted == 8
    traces, _ = store.search_traces([exp1])
    assert len(traces) == 2
    assert [trace.trace_id for trace in traces] == ["tr-9", "tr-8"]


def test_delete_traces_raises_error(store):
    exp_id = store.create_experiment("test")

    with pytest.raises(
        MlflowException,
        match=r"Either `max_timestamp_millis` or `trace_ids` must be specified.",
    ):
        store.delete_traces(exp_id)
    with pytest.raises(
        MlflowException,
        match=r"Only one of `max_timestamp_millis` and `trace_ids` can be specified.",
    ):
        store.delete_traces(exp_id, max_timestamp_millis=100, trace_ids=["trace_id"])
    with pytest.raises(
        MlflowException,
        match=r"`max_traces` can't be specified if `trace_ids` is specified.",
    ):
        store.delete_traces(exp_id, max_traces=2, trace_ids=["trace_id"])
    with pytest.raises(
        MlflowException, match=r"`max_traces` must be a positive integer, received 0"
    ):
        store.delete_traces(exp_id, 100, max_traces=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_log_spans(store: SqlAlchemyStore, is_async: bool):
    # Create an experiment and trace first
    experiment_id = store.create_experiment("test_span_experiment")
    trace_info = TraceInfo(
        trace_id="tr-span-test-123",
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1234,
        execution_duration=100,
        state=TraceState.OK,
    )
    trace_info = store.start_trace(trace_info)

    # Create a mock OpenTelemetry span

    # Create mock context
    mock_context = mock.Mock()
    mock_context.trace_id = 12345
    mock_context.span_id = 222 if not is_async else 333
    mock_context.is_remote = False
    mock_context.trace_flags = trace_api.TraceFlags(1)
    mock_context.trace_state = trace_api.TraceState()  # Empty TraceState

    parent_mock_context = mock.Mock()
    parent_mock_context.trace_id = 12345
    parent_mock_context.span_id = 111
    parent_mock_context.is_remote = False
    parent_mock_context.trace_flags = trace_api.TraceFlags(1)
    parent_mock_context.trace_state = trace_api.TraceState()  # Empty TraceState

    readable_span = OTelReadableSpan(
        name="test_span",
        context=mock_context,
        parent=parent_mock_context if not is_async else None,
        attributes={
            "mlflow.traceRequestId": json.dumps(trace_info.trace_id),
            "mlflow.spanInputs": json.dumps({"input": "test_input"}, cls=TraceJSONEncoder),
            "mlflow.spanOutputs": json.dumps({"output": "test_output"}, cls=TraceJSONEncoder),
            "mlflow.spanType": json.dumps("LLM" if not is_async else "CHAIN", cls=TraceJSONEncoder),
            "custom_attr": json.dumps("custom_value", cls=TraceJSONEncoder),
        },
        start_time=1000000000 if not is_async else 3000000000,
        end_time=2000000000 if not is_async else 4000000000,
        resource=_OTelResource.get_empty(),
    )

    # Create MLflow span from OpenTelemetry span
    span = create_mlflow_span(readable_span, trace_info.trace_id, "LLM")
    assert isinstance(span, Span)

    # Test logging the span using sync or async method
    if is_async:
        logged_spans = await store.log_spans_async(experiment_id, [span])
    else:
        logged_spans = store.log_spans(experiment_id, [span])

    # Verify the returned spans are the same
    assert len(logged_spans) == 1
    assert logged_spans[0] == span
    assert logged_spans[0].trace_id == trace_info.trace_id
    assert logged_spans[0].span_id == span.span_id

    # Verify the span was saved to the database
    with store.ManagedSessionMaker() as session:
        saved_span = (
            session
            .query(SqlSpan)
            .filter(SqlSpan.trace_id == trace_info.trace_id, SqlSpan.span_id == span.span_id)
            .first()
        )

        assert saved_span is not None
        assert saved_span.experiment_id == int(experiment_id)
        assert saved_span.parent_span_id == span.parent_id
        assert saved_span.status == "UNSET"  # Default OpenTelemetry status
        assert saved_span.status == span.status.status_code
        assert saved_span.start_time_unix_nano == span.start_time_ns
        assert saved_span.end_time_unix_nano == span.end_time_ns
        # Check the computed duration
        assert saved_span.duration_ns == (span.end_time_ns - span.start_time_ns)

        # Verify the content is properly serialized
        content_dict = json.loads(saved_span.content)
        assert content_dict["name"] == "test_span"
        # Inputs and outputs are stored in attributes as strings
        assert content_dict["attributes"]["mlflow.spanInputs"] == json.dumps(
            {"input": "test_input"}, cls=TraceJSONEncoder
        )
        assert content_dict["attributes"]["mlflow.spanOutputs"] == json.dumps(
            {"output": "test_output"}, cls=TraceJSONEncoder
        )
        expected_type = "LLM" if not is_async else "CHAIN"
        assert content_dict["attributes"]["mlflow.spanType"] == json.dumps(
            expected_type, cls=TraceJSONEncoder
        )


@pytest.mark.parametrize(
    ("operation", "original_type", "expected_type"),
    [
        ("execute_tool", None, SpanType.TOOL),
        ("generate_content", None, SpanType.LLM),
        ("chat", None, SpanType.CHAT_MODEL),
        ("execute_tool", SpanType.UNKNOWN, SpanType.TOOL),
        ("execute_tool", SpanType.CHAIN, SpanType.CHAIN),
        (None, SpanType.TOOL, SpanType.TOOL),
        (None, None, SpanType.UNKNOWN),
        (None, "", SpanType.UNKNOWN),
    ],
)
def test_log_spans_persists_translated_otel_span_type(
    store: SqlAlchemyStore, operation, original_type, expected_type
):
    experiment_id = store.create_experiment("translated_otel_span_type")
    proto_span = OTelProtoSpan(
        trace_id=bytes.fromhex("0123456789abcdef0123456789abcdef"),
        span_id=bytes.fromhex("0123456789abcdef"),
        name="otel_operation",
        start_time_unix_nano=1_000_000_000,
        end_time_unix_nano=2_000_000_000,
    )
    if operation is not None:
        proto_span.attributes.add(key="gen_ai.operation.name").value.string_value = operation
    if original_type is not None:
        proto_span.attributes.add(key=SpanAttributeKey.SPAN_TYPE).value.string_value = original_type
    span = Span.from_otel_proto(proto_span)
    assert span.span_type == original_type

    store.log_spans(experiment_id, [span])

    with store.ManagedSessionMaker() as session:
        saved_span = session.query(SqlSpan).filter_by(trace_id=span.trace_id).one()
        assert saved_span.type == expected_type
        if operation is not None:
            attributes = json.loads(saved_span.content)["attributes"]
            assert json.loads(attributes[SpanAttributeKey.SPAN_TYPE]) == expected_type
            assert json.loads(attributes["gen_ai.operation.name"]) == operation
    assert span.span_type == original_type


@pytest.mark.parametrize("output", ["hello", '"quoted"', '{"a": 1}', "[1, 2]"])
def test_log_spans_preserves_json_looking_string_outputs(store: SqlAlchemyStore, output: str):
    experiment_id = store.create_experiment("test_json_looking_string_outputs")
    trace_id = "tr-json-string-outputs"
    span = create_test_span_with_content(trace_id, inputs=output, outputs=output)

    store.log_spans(experiment_id, [span])

    stored_span = store.get_trace(trace_id).data.spans[0]
    assert stored_span.inputs == output
    assert stored_span.outputs == output


@pytest.mark.asyncio
async def test_log_spans_async_offloads_to_worker_thread(store: SqlAlchemyStore):
    event_loop_ident = threading.get_ident()
    worker_idents = []

    def fake_log_spans(location, spans, tracking_uri=None):
        worker_idents.append(threading.get_ident())
        return spans

    with mock.patch.object(store.trace_store, "log_spans", side_effect=fake_log_spans):
        result = await store.log_spans_async("1", [])

    assert result == []
    assert worker_idents
    assert worker_idents[0] != event_loop_ident


@pytest.mark.asyncio
async def test_log_spans_async_allows_concurrent_store_calls(store: SqlAlchemyStore):
    barrier = threading.Barrier(2, timeout=5)

    def fake_log_spans(location, spans, tracking_uri=None):
        barrier.wait()
        return spans

    with mock.patch.object(store.trace_store, "log_spans", side_effect=fake_log_spans):
        results = await asyncio.gather(
            store.log_spans_async("1", []),
            store.log_spans_async("1", []),
        )

    assert results == [[], []]


@pytest.mark.parametrize("rollups_enabled", [False, True])
def test_log_spans_with_single_connection_pool(
    store: SqlAlchemyStore, monkeypatch, rollups_enabled
):
    monkeypatch.setenv(MLFLOW_SQL_TRACE_ROLLUPS_ENABLED.name, str(rollups_enabled).lower())
    experiment_id = store.create_experiment("single_connection_pool")
    artifact_location = store.get_experiment(experiment_id).artifact_location
    spans = [create_test_span(f"tr-single-connection-{i}", span_id=i, trace_num=i) for i in (1, 2)]
    engine = sqlalchemy.create_engine(
        store.engine.url,
        poolclass=sqlalchemy.pool.QueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=0.1,
    )
    try:
        managed_session_maker = _get_managed_session_maker(
            sqlalchemy.orm.sessionmaker(bind=engine), store.db_type
        )
        with mock.patch.object(store, "ManagedSessionMaker", managed_session_maker):
            assert store.log_spans(experiment_id, spans) == spans

            for span in spans:
                info = store.get_trace_info(span.trace_id)
                assert info.experiment_id == experiment_id
                assert info.tags[MLFLOW_ARTIFACT_LOCATION] == append_to_uri_path(
                    artifact_location, "traces", span.trace_id, "artifacts"
                )

            with store.ManagedSessionMaker() as session:
                assert {(row.trace_id, row.span_id) for row in session.query(SqlSpan).all()} == {
                    (span.trace_id, span.span_id) for span in spans
                }
    finally:
        engine.dispose()


def test_log_spans_multiple_traces(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_multi_trace_experiment")

    span1 = create_mlflow_span(
        OTelReadableSpan(
            name="span_trace1",
            context=trace_api.SpanContext(
                trace_id=12345,
                span_id=111,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={"mlflow.traceRequestId": json.dumps("tr-multi-1", cls=TraceJSONEncoder)},
            start_time=1000000000,
            end_time=2000000000,
            resource=_OTelResource.get_empty(),
        ),
        "tr-multi-1",
    )

    span2 = create_mlflow_span(
        OTelReadableSpan(
            name="span_trace2",
            context=trace_api.SpanContext(
                trace_id=67890,
                span_id=222,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={"mlflow.traceRequestId": json.dumps("tr-multi-2", cls=TraceJSONEncoder)},
            start_time=3000000000,
            end_time=4000000000,
            resource=_OTelResource.get_empty(),
        ),
        "tr-multi-2",
    )

    # Multi-trace log_spans should succeed in a single call
    result = store.log_spans(experiment_id, [span1, span2])
    assert len(result) == 2

    # Verify both traces were created with correct spans in the database
    with store.ManagedSessionMaker() as session:
        trace1 = session.query(SqlTraceInfo).filter_by(request_id="tr-multi-1").one()
        assert trace1.experiment_id == int(experiment_id)

        trace2 = session.query(SqlTraceInfo).filter_by(request_id="tr-multi-2").one()
        assert trace2.experiment_id == int(experiment_id)

        span_row1 = session.query(SqlSpan).filter_by(trace_id="tr-multi-1").one()
        assert span_row1.name == "span_trace1"

        span_row2 = session.query(SqlSpan).filter_by(trace_id="tr-multi-2").one()
        assert span_row2.name == "span_trace2"


def test_log_spans_persists_resource_attributes_as_tags(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_resource_attrs")

    resource = _OTelResource({
        "service.name": "my-service",
        "deployment.environment": "staging",
        "host.arch": "amd64",
        # telemetry.sdk.* should be filtered out
        "telemetry.sdk.language": "python",
        "telemetry.sdk.name": "opentelemetry",
        # mlflow.* namespace should be filtered out to prevent clobbering reserved tags
        "mlflow.evil": "should-be-dropped",
        # non-string values should be serialized via json.dumps
        "process.pid": 12345,
        "k8s.pod.ready": True,
        "host.cpu.count": 4.0,
    })

    span = create_mlflow_span(
        OTelReadableSpan(
            name="span_with_resource",
            context=trace_api.SpanContext(
                trace_id=99999,
                span_id=111,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={
                "mlflow.traceRequestId": json.dumps("tr-resource-test"),
            },
            start_time=1000000000,
            end_time=2000000000,
            resource=resource,
        ),
        "tr-resource-test",
    )

    store.log_spans(experiment_id, [span])

    with store.ManagedSessionMaker() as session:
        tags = {
            row.key: row.value
            for row in session
            .query(SqlTraceTag)
            .filter(SqlTraceTag.request_id == "tr-resource-test")
            .all()
        }

    # Resource attributes should be persisted
    assert tags["service.name"] == "my-service"
    assert tags["deployment.environment"] == "staging"
    assert tags["host.arch"] == "amd64"
    # Non-string values should be serialized via json.dumps
    assert tags["process.pid"] == "12345"
    assert tags["k8s.pod.ready"] == "true"  # json.dumps lowercases booleans
    assert tags["host.cpu.count"] == "4.0"
    # telemetry.sdk.* should be filtered out
    assert "telemetry.sdk.language" not in tags
    assert "telemetry.sdk.name" not in tags
    # mlflow.* namespace should be filtered out
    assert "mlflow.evil" not in tags


def test_log_spans_resource_tags_do_not_overwrite_user_tags(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_resource_tag_priority")

    resource = _OTelResource({"service.name": "from-resource"})

    span = create_mlflow_span(
        OTelReadableSpan(
            name="span_tag_priority",
            context=trace_api.SpanContext(
                trace_id=88888,
                span_id=111,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={
                "mlflow.traceRequestId": json.dumps("tr-tag-priority"),
                # User-defined trace tag via mlflow.traceTag.* attribute
                f"{SpanAttributeKey.TRACE_TAG_PREFIX}service.name": json.dumps("from-user"),
            },
            start_time=1000000000,
            end_time=2000000000,
            resource=resource,
        ),
        "tr-tag-priority",
    )

    store.log_spans(experiment_id, [span])

    with store.ManagedSessionMaker() as session:
        tags = {
            row.key: row.value
            for row in session
            .query(SqlTraceTag)
            .filter(SqlTraceTag.request_id == "tr-tag-priority")
            .all()
        }

    # User-defined tag should take precedence over resource attribute
    assert tags["service.name"] == "from-user"


def test_log_spans_persists_empty_trace_name_from_otel_attribute(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_empty_otel_trace_name")
    trace_id = "tr-empty-name"
    span = create_mlflow_span(
        OTelReadableSpan(
            name="span_with_empty_trace_name",
            context=trace_api.SpanContext(
                trace_id=77777,
                span_id=111,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={
                "mlflow.traceRequestId": json.dumps(trace_id),
                f"{SpanAttributeKey.TRACE_TAG_PREFIX}{TraceTagKey.TRACE_NAME}": json.dumps(""),
            },
            start_time=1000000000,
            end_time=2000000000,
            resource=_OTelResource.get_empty(),
        ),
        trace_id,
    )

    store.log_spans(experiment_id, [span])

    assert store.get_trace_info(trace_id).tags[TraceTagKey.TRACE_NAME] == ""
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlTraceInfo, trace_id).trace_name == ""
        assert (
            session
            .query(SqlTraceTag)
            .filter_by(request_id=trace_id, key=TraceTagKey.TRACE_NAME)
            .count()
            == 0
        )


@pytest.mark.parametrize(
    ("attribute_key", "value", "limit"),
    [
        (
            SpanAttributeKey.SESSION_ID,
            "s" * (MAX_CHARS_IN_TRACE_INFO_METADATA + 1),
            MAX_CHARS_IN_TRACE_INFO_METADATA,
        ),
        (
            f"{SpanAttributeKey.TRACE_TAG_PREFIX}{TraceTagKey.TRACE_NAME}",
            "n" * (MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE + 1),
            MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE,
        ),
    ],
    ids=["session-id", "trace-name"],
)
def test_log_spans_rejects_oversized_promoted_dimensions(
    store: SqlAlchemyStore, attribute_key, value, limit
):
    experiment_id = store.create_experiment(f"test_oversized_span_dimension_{limit}")
    trace_id = f"tr-oversized-span-{limit}"
    span = create_mlflow_span(
        OTelReadableSpan(
            name="span_with_oversized_dimension",
            context=trace_api.SpanContext(
                trace_id=88888,
                span_id=222,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={
                "mlflow.traceRequestId": json.dumps(trace_id),
                attribute_key: json.dumps(value),
            },
            start_time=1000000000,
            end_time=2000000000,
            resource=_OTelResource.get_empty(),
        ),
        trace_id,
    )

    with pytest.raises(MlflowException, match=rf"maximum length of {limit}"):
        store.log_spans(experiment_id, [span])


def test_log_spans_persists_links(store: SqlAlchemyStore):
    trace_id = "tr-links-test"
    experiment_id = store.create_experiment("test_links_experiment")

    span = create_test_span(
        trace_id=trace_id,
        links=[
            Link(trace_id="tr-abc123", span_id="aabbccddeeff0011", attributes={"type": "causal"}),
            Link(trace_id="tr-def456", span_id="1122334455667788"),
        ],
    )

    store.log_spans(experiment_id, [span])

    # Verify links survive the full round-trip via get_trace
    trace = store.get_trace(trace_id)
    retrieved_span = trace.data.spans[0]
    assert len(retrieved_span.links) == 2
    assert retrieved_span.links[0].trace_id == "tr-abc123"
    assert retrieved_span.links[0].span_id == "aabbccddeeff0011"
    assert retrieved_span.links[0].attributes == {"type": "causal"}
    assert retrieved_span.links[1].trace_id == "tr-def456"
    assert retrieved_span.links[1].span_id == "1122334455667788"
    assert retrieved_span.links[1].attributes is None


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_log_spans_creates_trace_if_not_exists(store: SqlAlchemyStore, is_async: bool):
    # Create an experiment but no trace
    experiment_id = store.create_experiment("test_auto_trace_experiment")

    # Create a span without a pre-existing trace
    trace_id = "tr-auto-created-trace"
    readable_span = OTelReadableSpan(
        name="auto_trace_span",
        context=trace_api.SpanContext(
            trace_id=98765,
            span_id=555,
            is_remote=False,
            trace_flags=trace_api.TraceFlags(1),
        ),
        parent=None,
        attributes={
            "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
            "mlflow.experimentId": json.dumps(experiment_id, cls=TraceJSONEncoder),
        },
        start_time=5000000000,
        end_time=6000000000,
        resource=_OTelResource.get_empty(),
    )

    span = create_mlflow_span(readable_span, trace_id)

    # Log the span - should create the trace automatically
    if is_async:
        logged_spans = await store.log_spans_async(experiment_id, [span])
    else:
        logged_spans = store.log_spans(experiment_id, [span])

    assert len(logged_spans) == 1
    assert logged_spans[0] == span

    # Verify the trace was created
    with store.ManagedSessionMaker() as session:
        created_trace = (
            session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).first()
        )

        assert created_trace is not None
        assert created_trace.experiment_id == int(experiment_id)
        assert created_trace.timestamp_ms == 5000000000 // 1_000_000
        assert created_trace.execution_time_ms == 1000000000 // 1_000_000
        # When root span status is UNSET (unexpected), we assume trace status is OK
        assert created_trace.status == "OK"


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_log_spans_empty_list(store: SqlAlchemyStore, is_async: bool):
    experiment_id = store.create_experiment("test_empty_experiment")

    if is_async:
        result = await store.log_spans_async(experiment_id, [])
    else:
        result = store.log_spans(experiment_id, [])
    assert result == []


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_log_spans_concurrent_trace_creation(store: SqlAlchemyStore, is_async: bool):
    # Create an experiment
    experiment_id = store.create_experiment("test_concurrent_trace")
    trace_id = "tr-concurrent-test"

    # Create a span
    readable_span = OTelReadableSpan(
        name="concurrent_span",
        context=trace_api.SpanContext(
            trace_id=12345,
            span_id=999,
            is_remote=False,
            trace_flags=trace_api.TraceFlags(1),
        ),
        parent=None,
        resource=_OTelResource.get_empty(),
        attributes={
            "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        },
        start_time=1000000000,
        end_time=2000000000,
        status=trace_api.Status(trace_api.StatusCode.OK),
        events=[],
        links=[],
    )

    span = create_mlflow_span(readable_span, trace_id)

    # Simulate a race condition where flush() raises IntegrityError
    # This tests that the code properly handles concurrent trace creation
    original_flush = None
    call_count = 0

    def mock_flush(self):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First call to flush (for trace creation) raises IntegrityError
            raise IntegrityError("UNIQUE constraint failed", None, None)
        else:
            # Subsequent calls work normally
            return original_flush()

    with store.ManagedSessionMaker() as session:
        original_flush = session.flush
        with mock.patch.object(session, "flush", mock_flush):
            # This should handle the IntegrityError and still succeed
            if is_async:
                result = await store.log_spans_async(experiment_id, [span])
            else:
                result = store.log_spans(experiment_id, [span])

    # Verify the span was logged successfully despite the race condition
    assert len(result) == 1
    assert result[0] == span

    # Verify the trace and span exist in the database
    with store.ManagedSessionMaker() as session:
        trace = session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        assert trace.experiment_id == int(experiment_id)

        saved_span = (
            session
            .query(SqlSpan)
            .filter(SqlSpan.trace_id == trace_id, SqlSpan.span_id == span.span_id)
            .one()
        )
        assert saved_span is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_log_spans_updates_trace_time_range(store: SqlAlchemyStore, is_async: bool):
    experiment_id = _create_experiments(store, "test_log_spans_updates_trace")
    trace_id = "tr-time-update-test-123"

    # Create first span from 1s to 2s
    span1 = create_mlflow_span(
        OTelReadableSpan(
            name="early_span",
            context=trace_api.SpanContext(
                trace_id=12345,
                span_id=111,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={"mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder)},
            start_time=1_000_000_000,  # 1 second in nanoseconds
            end_time=2_000_000_000,  # 2 seconds
            resource=_OTelResource.get_empty(),
        ),
        trace_id,
    )

    # Log first span - creates trace with 1s start, 1s duration
    if is_async:
        await store.log_spans_async(experiment_id, [span1])
    else:
        store.log_spans(experiment_id, [span1])

    # Verify initial trace times
    with store.ManagedSessionMaker() as session:
        trace = session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        assert trace.timestamp_ms == 1_000  # 1 second
        assert trace.execution_time_ms == 1_000  # 1 second duration

    # Create second span that starts earlier (0.5s) and ends later (3s)
    span2 = create_mlflow_span(
        OTelReadableSpan(
            name="extended_span",
            context=trace_api.SpanContext(
                trace_id=12345,
                span_id=222,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={"mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder)},
            start_time=500_000_000,  # 0.5 seconds
            end_time=3_000_000_000,  # 3 seconds
            resource=_OTelResource.get_empty(),
        ),
        trace_id,
    )

    # Log second span - should update trace to 0.5s start, 2.5s duration
    if is_async:
        await store.log_spans_async(experiment_id, [span2])
    else:
        store.log_spans(experiment_id, [span2])

    # Verify trace times were updated
    with store.ManagedSessionMaker() as session:
        trace = session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        assert trace.timestamp_ms == 500  # 0.5 seconds (earlier start)
        assert trace.execution_time_ms == 2_500  # 2.5 seconds duration (0.5s to 3s)

    # Create third span that only extends the end time (2.5s to 4s)
    span3 = create_mlflow_span(
        OTelReadableSpan(
            name="later_span",
            context=trace_api.SpanContext(
                trace_id=12345,
                span_id=333,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={"mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder)},
            start_time=2_500_000_000,  # 2.5 seconds
            end_time=4_000_000_000,  # 4 seconds
            resource=_OTelResource.get_empty(),
        ),
        trace_id,
    )

    # Log third span - should only update end time
    if is_async:
        await store.log_spans_async(experiment_id, [span3])
    else:
        store.log_spans(experiment_id, [span3])

    # Verify trace times were updated again
    with store.ManagedSessionMaker() as session:
        trace = session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        assert trace.timestamp_ms == 500  # Still 0.5 seconds (no earlier start)
        assert trace.execution_time_ms == 3_500  # 3.5 seconds duration (0.5s to 4s)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_log_spans_no_end_time(store: SqlAlchemyStore, is_async: bool):
    experiment_id = _create_experiments(store, "test_log_spans_no_end_time")
    trace_id = "tr-no-end-time-test-123"

    # Create span without end time (in-progress span)
    span1 = create_mlflow_span(
        OTelReadableSpan(
            name="in_progress_span",
            context=trace_api.SpanContext(
                trace_id=12345,
                span_id=111,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={"mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder)},
            start_time=1_000_000_000,  # 1 second in nanoseconds
            end_time=None,  # No end time - span still in progress
            resource=_OTelResource.get_empty(),
        ),
        trace_id,
    )

    # Log span with no end time
    if is_async:
        await store.log_spans_async(experiment_id, [span1])
    else:
        store.log_spans(experiment_id, [span1])

    # Verify trace has timestamp but no execution_time
    with store.ManagedSessionMaker() as session:
        trace = session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        assert trace.timestamp_ms == 1_000  # 1 second
        assert trace.execution_time_ms is None  # No execution time since span not ended

    # Add a second span that also has no end time
    span2 = create_mlflow_span(
        OTelReadableSpan(
            name="another_in_progress_span",
            context=trace_api.SpanContext(
                trace_id=12345,
                span_id=222,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={"mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder)},
            start_time=500_000_000,  # 0.5 seconds - earlier start
            end_time=None,  # No end time
            resource=_OTelResource.get_empty(),
        ),
        trace_id,
    )

    # Log second span with no end time
    if is_async:
        await store.log_spans_async(experiment_id, [span2])
    else:
        store.log_spans(experiment_id, [span2])

    # Verify trace timestamp updated but execution_time still None
    with store.ManagedSessionMaker() as session:
        trace = session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        assert trace.timestamp_ms == 500  # Updated to earlier time
        assert trace.execution_time_ms is None  # Still no execution time

    # Now add a span with an end time
    span3 = create_mlflow_span(
        OTelReadableSpan(
            name="completed_span",
            context=trace_api.SpanContext(
                trace_id=12345,
                span_id=333,
                is_remote=False,
                trace_flags=trace_api.TraceFlags(1),
            ),
            parent=None,
            attributes={"mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder)},
            start_time=2_000_000_000,  # 2 seconds
            end_time=3_000_000_000,  # 3 seconds
            resource=_OTelResource.get_empty(),
        ),
        trace_id,
    )

    # Log span with end time
    if is_async:
        await store.log_spans_async(experiment_id, [span3])
    else:
        store.log_spans(experiment_id, [span3])

    # Verify trace now has execution_time
    with store.ManagedSessionMaker() as session:
        trace = session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        assert trace.timestamp_ms == 500  # Still earliest start
        assert trace.execution_time_ms == 2_500  # 3s - 0.5s = 2.5s


def test_batch_get_traces_basic(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_batch_get_traces")
    trace_id = f"tr-{uuid.uuid4().hex}"

    spans = [
        create_test_span(
            trace_id=trace_id,
            name="root_span",
            span_id=111,
            status=trace_api.StatusCode.OK,
            start_ns=1_000_000_000,
            end_ns=2_000_000_000,
            trace_num=12345,
        ),
        create_test_span(
            trace_id=trace_id,
            name="child_span",
            span_id=222,
            parent_id=111,
            status=trace_api.StatusCode.UNSET,
            start_ns=1_500_000_000,
            end_ns=1_800_000_000,
            trace_num=12345,
        ),
    ]

    store.log_spans(experiment_id, spans)
    traces = store.batch_get_traces([trace_id])

    assert len(traces) == 1
    loaded_spans = traces[0].data.spans

    assert len(loaded_spans) == 2

    root_span = next(s for s in loaded_spans if s.name == "root_span")
    child_span = next(s for s in loaded_spans if s.name == "child_span")

    assert root_span.trace_id == trace_id
    assert root_span.span_id == "000000000000006f"
    assert root_span.parent_id is None
    assert root_span.start_time_ns == 1_000_000_000
    assert root_span.end_time_ns == 2_000_000_000

    assert child_span.trace_id == trace_id
    assert child_span.span_id == "00000000000000de"
    assert child_span.parent_id == "000000000000006f"
    assert child_span.start_time_ns == 1_500_000_000
    assert child_span.end_time_ns == 1_800_000_000


def test_batch_get_traces_empty_trace(store: SqlAlchemyStore) -> None:
    trace_id = f"tr-{uuid.uuid4().hex}"
    traces = store.batch_get_traces([trace_id])
    assert traces == []


def test_batch_get_traces_ordering(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_load_spans_ordering")
    trace_id = f"tr-{uuid.uuid4().hex}"

    spans = [
        create_test_span(
            trace_id=trace_id,
            name="second_span",
            span_id=222,
            start_ns=2_000_000_000,
            end_ns=3_000_000_000,
            trace_num=12345,
        ),
        create_test_span(
            trace_id=trace_id,
            name="first_span",
            span_id=111,
            start_ns=1_000_000_000,
            end_ns=2_000_000_000,
            trace_num=12345,
        ),
        create_test_span(
            trace_id=trace_id,
            name="third_span",
            span_id=333,
            start_ns=3_000_000_000,
            end_ns=4_000_000_000,
            trace_num=12345,
        ),
    ]

    store.log_spans(experiment_id, spans)
    traces = store.batch_get_traces([trace_id])

    assert len(traces) == 1
    loaded_spans = traces[0].data.spans

    assert len(loaded_spans) == 3
    assert loaded_spans[0].name == "first_span"
    assert loaded_spans[1].name == "second_span"
    assert loaded_spans[2].name == "third_span"

    assert loaded_spans[0].start_time_ns == 1_000_000_000
    assert loaded_spans[1].start_time_ns == 2_000_000_000
    assert loaded_spans[2].start_time_ns == 3_000_000_000


def test_batch_get_traces_with_complex_attributes(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_load_spans_complex")
    trace_id = f"tr-{uuid.uuid4().hex}"

    otel_span = create_test_otel_span(
        trace_id=trace_id,
        name="complex_span",
        status_code=trace_api.StatusCode.ERROR,
        status_description="Test error",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )

    otel_span._attributes = {
        "llm.model_name": "gpt-4",
        "llm.model_provider": "openai",
        "llm.input_tokens": 100,
        "llm.output_tokens": 50,
        "custom.key": "custom_value",
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
    }

    span = create_mlflow_span(otel_span, trace_id, "LLM")

    store.log_spans(experiment_id, [span])
    traces = store.batch_get_traces([trace_id])

    assert len(traces) == 1
    loaded_spans = traces[0].data.spans

    assert len(loaded_spans) == 1
    loaded_span = loaded_spans[0]

    assert loaded_span.status.status_code == "ERROR"
    assert loaded_span.status.description == "Test error"

    assert loaded_span.attributes.get("llm.model_name") == "gpt-4"
    assert loaded_span.attributes.get("llm.model_provider") == "openai"
    assert loaded_span.attributes.get("llm.input_tokens") == 100
    assert loaded_span.attributes.get("llm.output_tokens") == 50
    assert loaded_span.attributes.get("custom.key") == "custom_value"


def test_batch_get_traces_multiple_traces(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_load_spans_multiple")
    trace_id_1 = f"tr-{uuid.uuid4().hex}"
    trace_id_2 = f"tr-{uuid.uuid4().hex}"

    spans_trace_1 = [
        create_test_span(
            trace_id=trace_id_1,
            name="trace1_span1",
            span_id=111,
            trace_num=12345,
        ),
        create_test_span(
            trace_id=trace_id_1,
            name="trace1_span2",
            span_id=112,
            trace_num=12345,
        ),
    ]

    spans_trace_2 = [
        create_test_span(
            trace_id=trace_id_2,
            name="trace2_span1",
            span_id=221,
            trace_num=67890,
        ),
    ]

    store.log_spans(experiment_id, spans_trace_1)
    store.log_spans(experiment_id, spans_trace_2)
    traces = store.batch_get_traces([trace_id_1, trace_id_2])

    assert len(traces) == 2

    # Find traces by ID since order might not be guaranteed
    trace_1 = next(t for t in traces if t.info.trace_id == trace_id_1)
    trace_2 = next(t for t in traces if t.info.trace_id == trace_id_2)

    loaded_spans_1 = trace_1.data.spans
    loaded_spans_2 = trace_2.data.spans

    assert len(loaded_spans_1) == 2
    assert len(loaded_spans_2) == 1

    trace_1_spans = [span.to_dict() for span in loaded_spans_1]
    trace_2_spans = [span.to_dict() for span in loaded_spans_2]

    assert [span.to_dict() for span in loaded_spans_1] == trace_1_spans
    assert [span.to_dict() for span in loaded_spans_2] == trace_2_spans


def test_batch_get_traces_preserves_json_serialization(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_load_spans_json")
    trace_id = f"tr-{uuid.uuid4().hex}"

    original_span = create_test_span(
        trace_id=trace_id,
        name="json_test_span",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
        trace_num=12345,
    )

    store.log_spans(experiment_id, [original_span])
    traces = store.batch_get_traces([trace_id])

    assert len(traces) == 1
    loaded_spans = traces[0].data.spans

    assert len(loaded_spans) == 1
    loaded_span = loaded_spans[0]

    assert loaded_span.name == original_span.name
    assert loaded_span.trace_id == original_span.trace_id
    assert loaded_span.span_id == original_span.span_id
    assert loaded_span.start_time_ns == original_span.start_time_ns
    assert loaded_span.end_time_ns == original_span.end_time_ns


def test_batch_get_traces_integration_with_trace_handler(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_integration")
    trace_id = f"tr-{uuid.uuid4().hex}"

    spans = [
        create_test_span(
            trace_id=trace_id,
            name="integration_span",
            span_id=111,
            status=trace_api.StatusCode.OK,
            trace_num=12345,
        ),
    ]

    store.log_spans(experiment_id, spans)

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags.get(TraceTagKey.SPANS_LOCATION) == SpansLocation.TRACKING_STORE.value

    traces = store.batch_get_traces([trace_id])
    assert len(traces) == 1
    loaded_spans = traces[0].data.spans
    assert len(loaded_spans) == 1
    assert loaded_spans[0].name == "integration_span"


def test_batch_get_traces_with_incomplete_trace(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_incomplete_trace")
    trace_id = f"tr-{uuid.uuid4().hex}"

    spans = [
        create_test_span(
            trace_id=trace_id,
            name="incomplete_span",
            span_id=111,
            status=trace_api.StatusCode.OK,
            trace_num=12345,
        ),
    ]

    store.log_spans(experiment_id, spans)
    store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
            request_time=1234,
            execution_duration=100,
            state=TraceState.OK,
            trace_metadata={
                TraceMetadataKey.SIZE_STATS: json.dumps({
                    TraceSizeStatsKey.NUM_SPANS: 2,
                }),
            },
        )
    )
    traces = store.batch_get_traces([trace_id])
    assert len(traces) == 0

    # add another complete trace
    trace_id_2 = f"tr-{uuid.uuid4().hex}"
    spans = [
        create_test_span(
            trace_id=trace_id_2,
            name="incomplete_span",
            span_id=111,
            status=trace_api.StatusCode.OK,
            trace_num=12345,
        ),
    ]
    store.log_spans(experiment_id, spans)
    store.start_trace(
        TraceInfo(
            trace_id=trace_id_2,
            trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
            request_time=1234,
            execution_duration=100,
            state=TraceState.OK,
        )
    )
    traces = store.batch_get_traces([trace_id, trace_id_2])
    assert len(traces) == 1
    assert traces[0].info.trace_id == trace_id_2
    assert traces[0].info.status == TraceState.OK
    assert len(traces[0].data.spans) == 1
    assert traces[0].data.spans[0].name == "incomplete_span"
    assert traces[0].data.spans[0].status.status_code == "OK"


def test_batch_get_traces_raises_for_artifact_repo_traces(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_artifact_repo_traces")

    # Create a trace via start_trace only (no log_spans call),
    # so it has no SPANS_LOCATION tag — simulating spans stored in artifact repo.
    artifact_trace_id = f"tr-{uuid.uuid4().hex}"
    store.start_trace(
        TraceInfo(
            trace_id=artifact_trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
            request_time=1000,
            execution_duration=500,
            state=TraceState.OK,
        )
    )

    with pytest.raises(MlflowTracingException, match="not stored in tracking store"):
        store.batch_get_traces([artifact_trace_id])


def test_log_spans_token_usage(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_log_spans_token_usage")
    trace_id = f"tr-{uuid.uuid4().hex}"

    otel_span = create_test_otel_span(
        trace_id=trace_id,
        name="llm_call",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )

    otel_span._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }),
    }

    span = create_mlflow_span(otel_span, trace_id, "LLM")
    store.log_spans(experiment_id, [span])

    # verify token usage is stored in the trace info
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }
    assert all(type(value) is int for value in trace_info.token_usage.values())

    # verify loaded trace has same token usage
    traces = store.batch_get_traces([trace_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.token_usage is not None
    assert trace.info.token_usage["input_tokens"] == 100
    assert trace.info.token_usage["output_tokens"] == 50
    assert trace.info.token_usage["total_tokens"] == 150


def test_log_spans_update_token_usage_incrementally(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_log_spans_update_token_usage")
    trace_id = f"tr-{uuid.uuid4().hex}"

    otel_span1 = create_test_otel_span(
        trace_id=trace_id,
        name="first_llm_call",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )
    otel_span1._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }),
    }
    span1 = create_mlflow_span(otel_span1, trace_id, "LLM")
    store.log_spans(experiment_id, [span1])

    traces = store.batch_get_traces([trace_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.token_usage["input_tokens"] == 100
    assert trace.info.token_usage["output_tokens"] == 50
    assert trace.info.token_usage["total_tokens"] == 150

    otel_span2 = create_test_otel_span(
        trace_id=trace_id,
        name="second_llm_call",
        start_time=3_000_000_000,
        end_time=4_000_000_000,
        trace_id_num=12345,
        span_id_num=222,
    )
    otel_span2._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 200,
            "output_tokens": 75,
            "total_tokens": 275,
        }),
    }
    span2 = create_mlflow_span(otel_span2, trace_id, "LLM")
    store.log_spans(experiment_id, [span2])

    traces = store.batch_get_traces([trace_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.token_usage["input_tokens"] == 300
    assert trace.info.token_usage["output_tokens"] == 125
    assert trace.info.token_usage["total_tokens"] == 425


def test_log_spans_cost(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_log_spans_cost")
    trace_id = f"tr-{uuid.uuid4().hex}"

    otel_span = create_test_otel_span(
        trace_id=trace_id,
        name="llm_call",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )

    otel_span._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.LLM_COST: json.dumps({
            "input_cost": 0.01,
            "output_cost": 0.02,
            "total_cost": 0.03,
        }),
    }

    span = create_mlflow_span(otel_span, trace_id, "LLM")
    store.log_spans(experiment_id, [span])

    # verify cost is stored in the trace info
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.cost == {
        "input_cost": 0.01,
        "output_cost": 0.02,
        "total_cost": 0.03,
    }

    # verify loaded trace has same cost
    traces = store.batch_get_traces([trace_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.cost is not None
    assert trace.info.cost["input_cost"] == 0.01
    assert trace.info.cost["output_cost"] == 0.02
    assert trace.info.cost["total_cost"] == 0.03


def test_log_spans_update_cost_incrementally(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_log_spans_update_cost")
    trace_id = f"tr-{uuid.uuid4().hex}"

    otel_span1 = create_test_otel_span(
        trace_id=trace_id,
        name="first_llm_call",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )
    otel_span1._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.LLM_COST: json.dumps({
            "input_cost": 0.01,
            "output_cost": 0.02,
            "total_cost": 0.03,
        }),
    }
    span1 = create_mlflow_span(otel_span1, trace_id, "LLM")
    store.log_spans(experiment_id, [span1])

    traces = store.batch_get_traces([trace_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.cost["input_cost"] == 0.01
    assert trace.info.cost["output_cost"] == 0.02
    assert trace.info.cost["total_cost"] == 0.03

    otel_span2 = create_test_otel_span(
        trace_id=trace_id,
        name="second_llm_call",
        start_time=3_000_000_000,
        end_time=4_000_000_000,
        trace_id_num=12345,
        span_id_num=222,
    )
    otel_span2._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.LLM_COST: json.dumps({
            "input_cost": 0.005,
            "output_cost": 0.01,
            "total_cost": 0.015,
        }),
    }
    span2 = create_mlflow_span(otel_span2, trace_id, "LLM")
    store.log_spans(experiment_id, [span2])

    traces = store.batch_get_traces([trace_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.cost["input_cost"] == 0.015
    assert trace.info.cost["output_cost"] == 0.03
    assert trace.info.cost["total_cost"] == 0.045


def _rollup_trace_spans(trace_id: str) -> tuple[Span, list[Span]]:
    """Span tree shaped like rollup autologgers (pydantic_ai, agno, dspy): the parent
    AGENT span carries the cumulative usage of its LLM children.
    """
    parent = create_test_span(
        trace_id,
        name="agent",
        span_id=1,
        parent_id=None,
        span_type="AGENT",
        attributes={
            SpanAttributeKey.CHAT_USAGE: {
                "input_tokens": 120,
                "output_tokens": 15,
                "total_tokens": 135,
            }
        },
    )
    children = [
        create_test_span(
            trace_id,
            name=f"llm_{i}",
            span_id=10 + i,
            parent_id=1,
            span_type="LLM",
            attributes={
                SpanAttributeKey.CHAT_USAGE: {
                    "input_tokens": 40,
                    "output_tokens": 5,
                    "total_tokens": 45,
                }
            },
        )
        for i in range(3)
    ]
    return parent, children


def test_log_spans_token_usage_dedups_rollup_parent(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_log_spans_token_usage_dedup")
    trace_id = f"tr-{uuid.uuid4().hex}"
    parent, children = _rollup_trace_spans(trace_id)

    store.log_spans(experiment_id, [parent, *children])

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == {
        "input_tokens": 120,
        "output_tokens": 15,
        "total_tokens": 135,
    }


@pytest.mark.parametrize("parent_first", [True, False])
def test_log_spans_token_usage_dedups_rollup_parent_across_batches(
    store: SqlAlchemyStore, parent_first: bool
) -> None:
    experiment_id = store.create_experiment(
        f"test_log_spans_token_usage_dedup_batches_{parent_first}"
    )
    trace_id = f"tr-{uuid.uuid4().hex}"
    parent, children = _rollup_trace_spans(trace_id)

    batches = [[parent], children] if parent_first else [children, [parent]]
    for batch in batches:
        store.log_spans(experiment_id, batch)

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == {
        "input_tokens": 120,
        "output_tokens": 15,
        "total_tokens": 135,
    }


def test_log_spans_token_usage_dedups_nested_rollup_chain(store: SqlAlchemyStore) -> None:
    # pydantic_ai emits Agent.run_sync wrapping Agent.run, both carrying the same cumulative
    # usage as the LLM leaf. Only the topmost value must be counted.
    experiment_id = store.create_experiment("test_log_spans_token_usage_dedup_chain")
    trace_id = f"tr-{uuid.uuid4().hex}"
    usage = {"input_tokens": 150, "output_tokens": 27, "total_tokens": 177}

    spans = [
        create_test_span(
            trace_id,
            name=name,
            span_id=span_id,
            parent_id=parent_id,
            span_type=span_type,
            attributes={SpanAttributeKey.CHAT_USAGE: usage},
        )
        for name, span_id, parent_id, span_type in [
            ("Agent.run_sync", 1, None, "AGENT"),
            ("Agent.run", 2, 1, "AGENT"),
            ("chat_completion", 3, 2, "LLM"),
        ]
    ]
    store.log_spans(experiment_id, spans)

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == usage


@pytest.mark.parametrize("single_batch", [True, False])
def test_log_spans_cost_dedups_rollup_parent(store: SqlAlchemyStore, single_batch: bool) -> None:
    experiment_id = store.create_experiment(f"test_log_spans_cost_dedup_{single_batch}")
    trace_id = f"tr-{uuid.uuid4().hex}"

    parent = create_test_span(
        trace_id,
        name="agent",
        span_id=1,
        parent_id=None,
        span_type="AGENT",
        attributes={
            SpanAttributeKey.LLM_COST: {
                "input_cost": 0.02,
                "output_cost": 0.01,
                "total_cost": 0.03,
            }
        },
    )
    children = [
        create_test_span(
            trace_id,
            name=f"llm_{i}",
            span_id=10 + i,
            parent_id=1,
            span_type="LLM",
            attributes={
                SpanAttributeKey.LLM_COST: {
                    "input_cost": 0.01,
                    "output_cost": 0.005,
                    "total_cost": 0.015,
                }
            },
        )
        for i in range(2)
    ]

    if single_batch:
        store.log_spans(experiment_id, [parent, *children])
    else:
        store.log_spans(experiment_id, children)
        store.log_spans(experiment_id, [parent])

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.cost == {
        "input_cost": 0.02,
        "output_cost": 0.01,
        "total_cost": 0.03,
    }


def _price_per_token_by_model(model_name, token_usage, model_provider=None):
    rate = {"gpt-4o": 10.0, "gpt-4o-mini": 1.0}[model_name]
    input_cost = token_usage["input_tokens"] * rate
    output_cost = token_usage["output_tokens"] * rate * 2
    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


@pytest.mark.parametrize("single_batch", [True, False])
def test_log_spans_cost_skips_agent_rollup_and_sums_llm_children(
    store: SqlAlchemyStore, single_batch: bool
) -> None:
    experiment_id = store.create_experiment(f"test_log_spans_cost_agent_rollup_{single_batch}")
    trace_id = f"tr-{uuid.uuid4().hex}"

    parent = create_test_span(
        trace_id,
        name="agent",
        span_id=1,
        parent_id=None,
        span_type="AGENT",
        attributes={
            SpanAttributeKey.MODEL: "gpt-4o",
            SpanAttributeKey.CHAT_USAGE: {
                "input_tokens": 80,
                "output_tokens": 10,
                "total_tokens": 90,
            },
        },
    )
    children = [
        create_test_span(
            trace_id,
            name=f"llm_{i}",
            span_id=10 + i,
            parent_id=1,
            span_type="LLM",
            attributes={
                SpanAttributeKey.MODEL: "gpt-4o-mini",
                SpanAttributeKey.CHAT_USAGE: {
                    "input_tokens": 40,
                    "output_tokens": 5,
                    "total_tokens": 45,
                },
            },
        )
        for i in range(2)
    ]

    with mock.patch(
        "mlflow.tracing.otel.translation.calculate_cost_by_model_and_token_usage",
        side_effect=_price_per_token_by_model,
    ):
        if single_batch:
            store.log_spans(experiment_id, [parent, *children])
        else:
            store.log_spans(experiment_id, children)
            store.log_spans(experiment_id, [parent])

    trace = store.batch_get_traces([trace_id])[0]
    assert trace.info.cost == {
        "input_cost": 80.0,
        "output_cost": 20.0,
        "total_cost": 100.0,
    }
    agent_span = next(span for span in trace.data.spans if span.span_type == SpanType.AGENT)
    assert SpanAttributeKey.LLM_COST not in agent_span.attributes


def test_log_spans_token_usage_deep_trace(store: SqlAlchemyStore) -> None:
    # A span chain deeper than Python's recursion limit (default 1000) must not blow up
    # the tree-aware aggregation (see #24344 for the client-side counterpart).
    experiment_id = store.create_experiment("test_log_spans_token_usage_deep_trace")
    trace_id = f"tr-{uuid.uuid4().hex}"
    depth = 1200

    spans = [create_test_span(trace_id, name="root", span_id=1, parent_id=None)]
    spans.extend(
        create_test_span(trace_id, name=f"level_{i}", span_id=i, parent_id=i - 1)
        for i in range(2, depth + 1)
    )
    spans.append(
        create_test_span(
            trace_id,
            name="leaf_llm",
            span_id=depth + 1,
            parent_id=depth,
            span_type="LLM",
            attributes={
                SpanAttributeKey.CHAT_USAGE: {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                }
            },
        )
    )
    store.log_spans(experiment_id, spans)

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }


def test_log_spans_token_usage_redelivered_span_not_double_counted(
    store: SqlAlchemyStore,
) -> None:
    # A span re-sent in a later batch (same span_id, upserted content) must be counted from its
    # batch version only, not once from the stored row and once from the batch.
    experiment_id = store.create_experiment("test_log_spans_token_usage_redelivery")
    trace_id = f"tr-{uuid.uuid4().hex}"

    store.log_spans(
        experiment_id,
        [
            create_test_span(
                trace_id,
                name="llm",
                span_id=1,
                parent_id=None,
                attributes={
                    SpanAttributeKey.CHAT_USAGE: {
                        "input_tokens": 100,
                        "output_tokens": 50,
                        "total_tokens": 150,
                    }
                },
            )
        ],
    )
    assert store.get_trace_info(trace_id).token_usage["total_tokens"] == 150

    # Re-deliver the same span with updated usage alongside a new sibling span.
    store.log_spans(
        experiment_id,
        [
            create_test_span(
                trace_id,
                name="llm",
                span_id=1,
                parent_id=None,
                attributes={
                    SpanAttributeKey.CHAT_USAGE: {
                        "input_tokens": 300,
                        "output_tokens": 100,
                        "total_tokens": 400,
                    }
                },
            ),
            create_test_span(
                trace_id,
                name="llm_2",
                span_id=2,
                parent_id=None,
                attributes={
                    SpanAttributeKey.CHAT_USAGE: {
                        "input_tokens": 20,
                        "output_tokens": 10,
                        "total_tokens": 30,
                    }
                },
            ),
        ],
    )

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == {
        "input_tokens": 320,
        "output_tokens": 110,
        "total_tokens": 430,
    }


@contextlib.contextmanager
def _capture_stored_span_content_queries(store: SqlAlchemyStore):
    queries = []

    def capture_query(_conn, _cursor, statement, parameters, _context, _executemany):
        normalized_statement = " ".join(statement.upper().split())
        if (
            normalized_statement.startswith("SELECT")
            and "SPANS.CONTENT" in normalized_statement
            and "FROM SPANS" in normalized_statement
        ):
            queries.append((normalized_statement, parameters))

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", capture_query)
    try:
        yield queries
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", capture_query)


def _span_with_usage_and_cost(trace_id: str, span_id: int, value: int) -> Span:
    return create_test_span(
        trace_id,
        name=f"llm-{span_id}",
        span_id=span_id,
        parent_id=None,
        attributes={
            SpanAttributeKey.CHAT_USAGE: {
                "input_tokens": value,
                "output_tokens": value,
                "total_tokens": value * 2,
            },
            SpanAttributeKey.LLM_COST: {
                "input_cost": value / 10,
                "output_cost": value / 10,
                "total_cost": value / 5,
            },
        },
    )


@pytest.mark.parametrize(
    ("db_type", "expected_clause"),
    [
        (POSTGRES, "FOR UPDATE"),
        (MYSQL, "FOR UPDATE"),
        (MSSQL, "WITH (UPDLOCK, ROWLOCK)"),
    ],
)
def test_trace_row_lock_query_locks_only_trace_rows(
    store: SqlAlchemyStore, db_type: str, expected_clause: str
) -> None:
    # The lock log_spans() takes must compile to the backend's row-lock clause. It must not join
    # experiments the way the workspace-aware _trace_query() does, because locking through that
    # join would also lock the experiment row and serialize every trace in the experiment.
    dialects = {POSTGRES: postgresql, MYSQL: mysql, MSSQL: mssql}
    exp_id = store.create_experiment(f"trace-row-lock-{db_type}")
    trace_id = f"tr-{uuid.uuid4().hex}"
    _create_trace(store, trace_id, exp_id)

    with store.ManagedSessionMaker() as session:
        with mock.patch.object(store, "db_type", db_type):
            sql = str(
                store.trace_store._trace_row_lock_query(session, [trace_id]).statement.compile(
                    dialect=dialects[db_type].dialect(),
                    compile_kwargs={"literal_binds": True},
                )
            )

    assert expected_clause in sql
    assert "JOIN" not in sql
    assert "ORDER BY" in sql


def test_log_spans_locks_preexisting_trace_rows_only(store: SqlAlchemyStore) -> None:
    # Concurrent log_spans() calls for the same trace must serialize on the trace row, so the
    # recompute-and-overwrite of the trace-level token usage cannot lose an update. Traces
    # created by the same call are not visible to other transactions and need no lock.
    experiment_id = store.create_experiment("test_log_spans_locks_preexisting_traces")
    trace_id = f"tr-{uuid.uuid4().hex}"

    def _span(span_id: int, total: int):
        return create_test_span(
            trace_id,
            name=f"llm_{span_id}",
            span_id=span_id,
            parent_id=None,
            attributes={
                SpanAttributeKey.CHAT_USAGE: {
                    "input_tokens": total,
                    "output_tokens": 0,
                    "total_tokens": total,
                }
            },
        )

    with mock.patch.object(
        store.trace_store,
        "_trace_row_lock_query",
        wraps=store.trace_store._trace_row_lock_query,
    ) as mock_lock:
        # The trace does not exist yet: it is created by this call, so no lock is taken.
        store.log_spans(experiment_id, [_span(1, 100)])
        mock_lock.assert_not_called()

        # The trace now pre-exists: the next batch must lock its row before writing spans.
        store.log_spans(experiment_id, [_span(2, 200)])
        mock_lock.assert_called_once()
        assert mock_lock.call_args.args[1] == [trace_id]

    assert store.get_trace_info(trace_id).token_usage["total_tokens"] == 300


@pytest.mark.parametrize(
    ("db_type", "locking"),
    [
        (POSTGRES, False),
        (MYSQL, True),
        (MSSQL, False),
    ],
)
def test_stored_span_rows_query_locking_read_only_on_mysql(
    store: SqlAlchemyStore, db_type: str, locking: bool
) -> None:
    # Under MySQL REPEATABLE READ a plain SELECT reads from the snapshot taken at the
    # transaction's first read, which predates the trace row lock, so the recompute must be a
    # locking read there. The other backends read committed data once the lock wait ends.
    dialects = {POSTGRES: postgresql, MYSQL: mysql, MSSQL: mssql}
    trace_id = f"tr-{uuid.uuid4().hex}"

    with store.ManagedSessionMaker() as session:
        with mock.patch.object(store, "db_type", db_type):
            sqls = [
                str(
                    query.statement.compile(
                        dialect=dialects[db_type].dialect(),
                        compile_kwargs={"literal_binds": True},
                    )
                )
                for query in [
                    store.trace_store._stored_span_rows_query(session, [trace_id]),
                    store.trace_store._stored_child_span_rows_query(session, [trace_id], ["span"]),
                ]
            ]

    assert [("FOR UPDATE" in sql) for sql in sqls] == [locking, locking]


def test_log_spans_concurrent_calls_do_not_lose_token_usage(store: SqlAlchemyStore) -> None:
    # Two log_spans() calls for the same pre-existing trace, held at a barrier inside the lock
    # helper so both take their transaction snapshot before either acquires the trace row lock.
    # The call that loses the lock race must still see the winner's committed span in its
    # recompute, otherwise the last write drops the other batch's usage.
    experiment_id = store.create_experiment("test_log_spans_concurrent_token_usage")
    trace_id = f"tr-{uuid.uuid4().hex}"

    def _span(span_id: int, total: int):
        return create_test_span(
            trace_id,
            name=f"llm_{span_id}",
            span_id=span_id,
            parent_id=None,
            attributes={
                SpanAttributeKey.CHAT_USAGE: {
                    "input_tokens": total,
                    "output_tokens": 0,
                    "total_tokens": total,
                }
            },
        )

    store.log_spans(experiment_id, [_span(1, 100)])

    barrier = threading.Barrier(2, timeout=30)
    original = SqlAlchemyTraceStore._trace_row_lock_query

    def synchronized(self, session, trace_ids):
        barrier.wait()
        return original(self, session, trace_ids)

    with mock.patch.object(SqlAlchemyTraceStore, "_trace_row_lock_query", synchronized):
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="log_spans_race") as executor:
            futures = [
                executor.submit(store.log_spans, experiment_id, [_span(2, 200)]),
                executor.submit(store.log_spans, experiment_id, [_span(3, 300)]),
            ]
            for future in futures:
                future.result(timeout=60)

    assert store.get_trace_info(trace_id).token_usage["total_tokens"] == 600


def test_log_spans_creates_new_traces_in_request_id_order(store: SqlAlchemyStore) -> None:
    # Concurrent calls creating the same new traces must insert them in one global order, otherwise
    # each holds a trace_info_pk entry the other waits on and the database reports a deadlock.
    experiment_id = store.create_experiment("test_log_spans_new_trace_insert_order")
    suffix = uuid.uuid4().hex
    trace_ids = [f"tr-c{suffix}", f"tr-a{suffix}", f"tr-b{suffix}"]
    spans = [
        create_test_span(trace_id, span_id=i, trace_num=i)
        for i, trace_id in enumerate(trace_ids, start=1)
    ]

    inserted = []

    def record_insert(mapper, connection, target):
        inserted.append(target.request_id)

    sqlalchemy.event.listen(SqlTraceInfo, "after_insert", record_insert)
    try:
        store.log_spans(experiment_id, spans)
    finally:
        sqlalchemy.event.remove(SqlTraceInfo, "after_insert", record_insert)

    assert inserted == sorted(trace_ids)


def test_log_spans_recompute_reads_only_locked_traces(store: SqlAlchemyStore) -> None:
    # The usage recompute must only read spans for traces whose row this call locked, otherwise
    # it can observe a concurrent log_spans() call's uncommitted spans. Guards the derivation of
    # the recompute trace IDs from the locked pre-existing ones against a future refactor.
    experiment_id = store.create_experiment("test_log_spans_recompute_reads_locked_traces")
    preexisting_trace_id = f"tr-{uuid.uuid4().hex}"
    new_trace_id = f"tr-{uuid.uuid4().hex}"

    def _span(trace_id: str, span_id: int, total: int, trace_num: int):
        return create_test_span(
            trace_id,
            name=f"llm_{span_id}",
            span_id=span_id,
            parent_id=None,
            trace_num=trace_num,
            attributes={
                SpanAttributeKey.CHAT_USAGE: {
                    "input_tokens": total,
                    "output_tokens": 0,
                    "total_tokens": total,
                }
            },
        )

    store.log_spans(experiment_id, [_span(preexisting_trace_id, 1, 100, 111)])

    with (
        mock.patch.object(
            store.trace_store,
            "_trace_row_lock_query",
            wraps=store.trace_store._trace_row_lock_query,
        ) as mock_lock,
        mock.patch.object(
            store.trace_store,
            "_stored_span_rows_query",
            wraps=store.trace_store._stored_span_rows_query,
        ) as mock_stored,
    ):
        # The trace created by this call carries usage too, so a recompute derived from every
        # trace in the batch would read its spans without having locked its row.
        store.log_spans(
            experiment_id,
            [_span(preexisting_trace_id, 2, 200, 111), _span(new_trace_id, 3, 300, 222)],
        )

    mock_lock.assert_called_once()
    mock_stored.assert_called_once()
    locked_trace_ids = set(mock_lock.call_args.args[1])
    assert locked_trace_ids == {preexisting_trace_id}
    assert set(mock_stored.call_args.args[1]) <= locked_trace_ids

    assert store.get_trace_info(preexisting_trace_id).token_usage["total_tokens"] == 300
    assert store.get_trace_info(new_trace_id).token_usage["total_tokens"] == 300


def test_log_spans_recompute_does_not_hold_all_stored_spans(store: SqlAlchemyStore) -> None:
    # The usage recompute reads every stored span of the trace, and each row carries the full
    # span content. Adding one small span must not hold all of that content in memory at once.
    experiment_id = store.create_experiment("test_log_spans_recompute_memory")
    trace_id = f"tr-{uuid.uuid4().hex}"
    num_stored = 128
    payload = "x" * (64 * 1024)
    usage = {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}

    store.log_spans(experiment_id, [create_test_span(trace_id, name="agent", span_id=1)])
    store.log_spans(
        experiment_id,
        [
            create_test_span(
                trace_id,
                name=f"llm_{span_id}",
                span_id=span_id,
                parent_id=1,
                attributes={SpanAttributeKey.INPUTS: payload, SpanAttributeKey.CHAT_USAGE: usage},
            )
            for span_id in range(2, num_stored + 2)
        ],
    )
    new_span = create_test_span(
        trace_id,
        name="llm_new",
        span_id=num_stored + 2,
        parent_id=1,
        attributes={SpanAttributeKey.CHAT_USAGE: usage},
    )

    tracemalloc.start()
    try:
        store.log_spans(experiment_id, [new_span])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < num_stored * len(payload) / 2
    assert store.get_trace_info(trace_id).token_usage == {
        "input_tokens": 10 * (num_stored + 1),
        "output_tokens": num_stored + 1,
        "total_tokens": 11 * (num_stored + 1),
    }


def test_log_spans_does_not_overwrite_finalized_trace_info(store: SqlAlchemyStore) -> None:
    """start_trace() sets TRACE_INFO_FINALIZED; subsequent log_spans() must not overwrite
    request_time, execution_duration, or session_id. Token usage and cost are recomputed from
    the spans.
    """
    experiment_id = store.create_experiment("test_trace_info_finalized")
    trace_id = f"tr-{uuid.uuid4().hex}"

    # start_trace() writes authoritative trace-level values and sets TRACE_INFO_FINALIZED.
    authoritative_request_time = 1_000
    authoritative_duration = 500
    authoritative_session = "session-from-start-trace"
    authoritative_token_usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    authoritative_cost = {"input_cost": 0.001, "output_cost": 0.0005, "total_cost": 0.0015}

    _create_trace(
        store,
        trace_id,
        experiment_id,
        request_time=authoritative_request_time,
        execution_duration=authoritative_duration,
        trace_metadata={
            TraceMetadataKey.TRACE_SESSION: authoritative_session,
            TraceMetadataKey.TOKEN_USAGE: json.dumps(authoritative_token_usage),
            TraceMetadataKey.COST: json.dumps(authoritative_cost),
        },
    )

    # log_spans() arrives with different values.
    otel_span = create_test_otel_span(
        trace_id=trace_id,
        name="llm_call",
        start_time=1_000_000,  # earlier start (ms=1) — should NOT update request_time
        end_time=9_000_000_000,  # later end — should NOT update execution_duration
        trace_id_num=99999,
        span_id_num=1,
    )
    otel_span._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        "session.id": json.dumps("session-from-log-spans"),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 999,
            "output_tokens": 999,
            "total_tokens": 1998,
        }),
        SpanAttributeKey.LLM_COST: json.dumps({
            "input_cost": 9.99,
            "output_cost": 9.99,
            "total_cost": 19.98,
        }),
    }
    span = create_mlflow_span(otel_span, trace_id, "LLM")
    store.log_spans(experiment_id, [span])

    trace_info = store.get_trace_info(trace_id)

    # Timestamp and duration unchanged
    assert trace_info.request_time == authoritative_request_time
    assert trace_info.execution_duration == authoritative_duration

    # Session ID unchanged
    assert trace_info.trace_metadata.get(TraceMetadataKey.TRACE_SESSION) == authoritative_session

    # Token usage and cost recomputed from the spans
    assert trace_info.token_usage == {
        "input_tokens": 999,
        "output_tokens": 999,
        "total_tokens": 1998,
    }
    stored_cost = json.loads(trace_info.trace_metadata[TraceMetadataKey.COST])
    assert stored_cost == {"input_cost": 9.99, "output_cost": 9.99, "total_cost": 19.98}


@pytest.mark.parametrize("start_trace_group", ["token_usage", "cost", None])
def test_log_spans_recomputes_finalized_analytics_from_spans(
    store: SqlAlchemyStore, start_trace_group: str | None
) -> None:
    experiment_id = store.create_experiment(
        f"test_recompute_finalized_analytics_{start_trace_group}"
    )
    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_metadata = {}
    if start_trace_group == "token_usage":
        trace_metadata[TraceMetadataKey.TOKEN_USAGE] = json.dumps({
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        })
    elif start_trace_group == "cost":
        trace_metadata[TraceMetadataKey.COST] = json.dumps({
            "input_cost": 0.1,
            "output_cost": 0.05,
            "total_cost": 0.15,
        })
    _create_trace(store, trace_id, experiment_id, trace_metadata=trace_metadata)

    with _capture_stored_span_content_queries(store) as queries:
        store.log_spans(experiment_id, [_span_with_usage_and_cost(trace_id, 1, 2)])

    assert len(queries) == 1
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == {"input_tokens": 2, "output_tokens": 2, "total_tokens": 4}
    assert json.loads(trace_info.trace_metadata[TraceMetadataKey.COST]) == {
        "input_cost": 0.2,
        "output_cost": 0.2,
        "total_cost": 0.4,
    }


def test_log_spans_infers_session_missing_from_finalized_trace(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_finalized_trace_without_session")
    trace_id = f"tr-{uuid.uuid4().hex}"
    _create_trace(store, trace_id, experiment_id)
    span = create_test_span(
        trace_id,
        name="root",
        span_id=1,
        parent_id=None,
        attributes={SpanAttributeKey.SESSION_ID: "session-from-span"},
    )

    store.log_spans(experiment_id, [span])

    assert (
        store.get_trace_info(trace_id).trace_metadata[TraceMetadataKey.TRACE_SESSION]
        == "session-from-span"
    )


def test_log_spans_infers_usage_missing_from_finalized_trace(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_finalized_trace_without_usage")
    trace_id = f"tr-{uuid.uuid4().hex}"
    _create_trace(store, trace_id, experiment_id)
    otel_span = create_test_otel_span(
        trace_id=trace_id,
        name="llm_call",
        start_time=1_000_000,
        end_time=2_000_000,
        trace_id_num=99999,
        span_id_num=1,
    )
    otel_span._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 3,
            "output_tokens": 2,
            "total_tokens": 5,
        }),
        SpanAttributeKey.LLM_COST: json.dumps({
            "input_cost": 0.03,
            "output_cost": 0.02,
            "total_cost": 0.05,
        }),
    }

    store.log_spans(experiment_id, [create_mlflow_span(otel_span, trace_id, "LLM")])

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 5,
    }
    assert json.loads(trace_info.trace_metadata[TraceMetadataKey.COST]) == {
        "input_cost": 0.03,
        "output_cost": 0.02,
        "total_cost": 0.05,
    }


@pytest.mark.parametrize("start_trace_first", [True, False])
def test_log_spans_aggregates_spans_logged_after_start_trace(
    store: SqlAlchemyStore, start_trace_first: bool
) -> None:
    # With async trace logging, start_trace() and each span's log_spans() can be stored in any
    # order. A span logged after start_trace() must still count toward the trace's analytics.
    experiment_id = store.create_experiment(f"test_spans_after_start_trace_{start_trace_first}")
    trace_id = f"tr-{uuid.uuid4().hex}"
    if start_trace_first:
        _create_trace(store, trace_id, experiment_id)
        store.log_spans(experiment_id, [_span_with_usage_and_cost(trace_id, 1, 1)])
    else:
        store.log_spans(experiment_id, [_span_with_usage_and_cost(trace_id, 1, 1)])
        _create_trace(store, trace_id, experiment_id)

    store.log_spans(experiment_id, [_span_with_usage_and_cost(trace_id, 2, 2)])

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == {"input_tokens": 3, "output_tokens": 3, "total_tokens": 6}
    assert json.loads(trace_info.trace_metadata[TraceMetadataKey.COST]) == {
        "input_cost": pytest.approx(0.3),
        "output_cost": pytest.approx(0.3),
        "total_cost": pytest.approx(0.6),
    }


@pytest.mark.parametrize("start_trace_first", [True, False])
def test_log_spans_recomputes_analytics_when_usage_free_span_connects_rollup(
    store: SqlAlchemyStore, start_trace_first: bool
) -> None:
    # A rollup parent (span 1) carries the cumulative usage/cost of its descendant LLM span (3),
    # linked through a span without usage/cost (2). Until span 2 is stored, span 3 is a separate
    # root and both values are counted, so span 2 arriving last must trigger a recompute.
    # Span 3 also reports cache tokens that span 1 omits; the recompute must clear them.
    experiment_id = store.create_experiment(f"test_usage_free_connecting_span_{start_trace_first}")
    trace_id = f"tr-{uuid.uuid4().hex}"
    usage = {"input_tokens": 60, "output_tokens": 40, "total_tokens": 100}
    cost = {"input_cost": 0.6, "output_cost": 0.4, "total_cost": 1.0}
    analytics = {SpanAttributeKey.CHAT_USAGE: usage, SpanAttributeKey.LLM_COST: cost}
    llm_analytics = {
        **analytics,
        SpanAttributeKey.CHAT_USAGE: {**usage, "cache_read_input_tokens": 20},
    }
    rollup_parent, connecting_span, llm_span = (
        create_test_span(
            trace_id,
            name=name,
            span_id=span_id,
            parent_id=parent_id,
            span_type=span_type,
            attributes=attributes,
        )
        for name, span_id, parent_id, span_type, attributes in [
            ("agent", 1, None, "AGENT", analytics),
            ("tool", 2, 1, "TOOL", {}),
            ("llm", 3, 2, "LLM", llm_analytics),
        ]
    )

    if start_trace_first:
        _create_trace(
            store,
            trace_id,
            experiment_id,
            trace_metadata={
                TraceMetadataKey.TOKEN_USAGE: json.dumps(usage),
                TraceMetadataKey.COST: json.dumps(cost),
            },
        )
    store.log_spans(experiment_id, [rollup_parent])
    store.log_spans(experiment_id, [llm_span])
    store.log_spans(experiment_id, [connecting_span])

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == usage
    assert json.loads(trace_info.trace_metadata[TraceMetadataKey.COST]) == cost


def test_log_spans_chunks_connecting_span_lookup(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sqlalchemy_store_module, "_TRACE_CHILD_QUERY_BATCH_SIZE", 1)
    experiment_id = store.create_experiment("test_chunked_connecting_span_lookup")
    trace_id = f"tr-{uuid.uuid4().hex}"
    usage = {"input_tokens": 60, "output_tokens": 40, "total_tokens": 100}
    cost = {"input_cost": 0.6, "output_cost": 0.4, "total_cost": 1.0}
    analytics = {SpanAttributeKey.CHAT_USAGE: usage, SpanAttributeKey.LLM_COST: cost}
    rollup_parent, connecting_span, llm_span, *other_spans = (
        create_test_span(
            trace_id,
            name=name,
            span_id=span_id,
            parent_id=parent_id,
            span_type=span_type,
            attributes=attributes,
        )
        for name, span_id, parent_id, span_type, attributes in [
            ("agent", 1, None, "AGENT", analytics),
            ("tool", 2, 1, "TOOL", {}),
            ("llm", 3, 2, "LLM", analytics),
            ("other_1", 4, 1, "TOOL", {}),
            ("other_2", 5, 1, "TOOL", {}),
        ]
    )
    store.log_spans(experiment_id, [rollup_parent])
    store.log_spans(experiment_id, [llm_span])

    with mock.patch.object(
        store.trace_store,
        "_stored_child_span_rows_query",
        wraps=store.trace_store._stored_child_span_rows_query,
    ) as child_query:
        store.log_spans(experiment_id, [*other_spans, connecting_span])

    assert child_query.call_count == 3
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.token_usage == usage
    assert json.loads(trace_info.trace_metadata[TraceMetadataKey.COST]) == cost


def test_batch_get_traces_token_usage(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_batch_get_traces_token_usage")

    trace_id_1 = f"tr-{uuid.uuid4().hex}"
    otel_span1 = create_test_otel_span(
        trace_id=trace_id_1,
        name="trace1_span",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )
    otel_span1._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id_1, cls=TraceJSONEncoder),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }),
    }
    span1 = create_mlflow_span(otel_span1, trace_id_1, "LLM")
    store.log_spans(experiment_id, [span1])

    trace_id_2 = f"tr-{uuid.uuid4().hex}"
    otel_span2 = create_test_otel_span(
        trace_id=trace_id_2,
        name="trace2_span",
        start_time=3_000_000_000,
        end_time=4_000_000_000,
        trace_id_num=67890,
        span_id_num=222,
    )
    otel_span2._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id_2, cls=TraceJSONEncoder),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 200,
            "output_tokens": 100,
            "total_tokens": 300,
        }),
    }
    span2 = create_mlflow_span(otel_span2, trace_id_2, "LLM")
    store.log_spans(experiment_id, [span2])

    trace_id_3 = f"tr-{uuid.uuid4().hex}"
    otel_span3 = create_test_otel_span(
        trace_id=trace_id_3,
        name="trace3_span",
        start_time=5_000_000_000,
        end_time=6_000_000_000,
        trace_id_num=11111,
        span_id_num=333,
    )
    otel_span3._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id_3, cls=TraceJSONEncoder),
    }
    span3 = create_mlflow_span(otel_span3, trace_id_3, "UNKNOWN")
    store.log_spans(experiment_id, [span3])

    trace_infos = [
        store.get_trace_info(trace_id) for trace_id in [trace_id_1, trace_id_2, trace_id_3]
    ]
    assert trace_infos[0].token_usage == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }
    assert trace_infos[1].token_usage == {
        "input_tokens": 200,
        "output_tokens": 100,
        "total_tokens": 300,
    }
    assert trace_infos[2].token_usage is None

    traces = store.batch_get_traces([trace_id_1, trace_id_2, trace_id_3])
    assert len(traces) == 3

    traces_by_id = {trace.info.trace_id: trace for trace in traces}

    trace1 = traces_by_id[trace_id_1]
    assert trace1.info.token_usage is not None
    assert trace1.info.token_usage["input_tokens"] == 100
    assert trace1.info.token_usage["output_tokens"] == 50
    assert trace1.info.token_usage["total_tokens"] == 150

    trace2 = traces_by_id[trace_id_2]
    assert trace2.info.token_usage is not None
    assert trace2.info.token_usage["input_tokens"] == 200
    assert trace2.info.token_usage["output_tokens"] == 100
    assert trace2.info.token_usage["total_tokens"] == 300

    trace3 = traces_by_id[trace_id_3]
    assert trace3.info.token_usage is None


def test_batch_get_trace_infos_basic(store: SqlAlchemyStore) -> None:
    from mlflow.tracing.constant import TraceMetadataKey

    experiment_id = store.create_experiment("test_batch_get_trace_infos")
    trace_id_1 = f"tr-{uuid.uuid4().hex}"
    trace_id_2 = f"tr-{uuid.uuid4().hex}"
    session_id = "session-123"

    # Create traces with session metadata
    trace_info_1 = TraceInfo(
        trace_id=trace_id_1,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceState.OK,
        trace_metadata={TraceMetadataKey.TRACE_SESSION: session_id},
    )
    store.start_trace(trace_info_1)

    trace_info_2 = TraceInfo(
        trace_id=trace_id_2,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=get_current_time_millis(),
        execution_duration=200,
        state=TraceState.OK,
        trace_metadata={TraceMetadataKey.TRACE_SESSION: session_id},
    )
    store.start_trace(trace_info_2)

    # Batch fetch trace infos
    trace_infos = store.batch_get_trace_infos([trace_id_1, trace_id_2])

    assert len(trace_infos) == 2
    trace_infos_by_id = {ti.trace_id: ti for ti in trace_infos}

    # Verify we got the trace infos
    assert trace_id_1 in trace_infos_by_id
    assert trace_id_2 in trace_infos_by_id

    # Verify metadata is present
    ti1 = trace_infos_by_id[trace_id_1]
    assert ti1.trace_id == trace_id_1
    assert ti1.timestamp_ms is not None
    assert ti1.trace_metadata.get(TraceMetadataKey.TRACE_SESSION) == session_id

    ti2 = trace_infos_by_id[trace_id_2]
    assert ti2.trace_id == trace_id_2
    assert ti2.timestamp_ms is not None
    assert ti2.trace_metadata.get(TraceMetadataKey.TRACE_SESSION) == session_id


def test_batch_get_trace_infos_empty(store: SqlAlchemyStore) -> None:
    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_infos = store.batch_get_trace_infos([trace_id])
    assert trace_infos == []


def test_batch_get_trace_infos_ordering(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_batch_get_trace_infos_ordering")
    trace_ids = [f"tr-{uuid.uuid4().hex}" for _ in range(3)]

    # Create traces in reverse order
    for i, trace_id in enumerate(reversed(trace_ids)):
        spans = [
            create_test_span(
                trace_id=trace_id,
                name=f"span_{i}",
                span_id=100 + i,
                status=trace_api.StatusCode.OK,
                start_ns=1_000_000_000 + i * 1_000_000_000,
                end_ns=2_000_000_000 + i * 1_000_000_000,
                trace_num=12345 + i,
            ),
        ]
        store.log_spans(experiment_id, spans)

    # Fetch in original order
    trace_infos = store.batch_get_trace_infos(trace_ids)

    # Verify order is preserved
    assert len(trace_infos) == 3
    for i, trace_info in enumerate(trace_infos):
        assert trace_info.trace_id == trace_ids[i]


def test_batch_get_traces_with_experiment_ids_filter(store: SqlAlchemyStore) -> None:
    exp1_id = store.create_experiment("test_batch_traces_exp_filter_1")
    exp2_id = store.create_experiment("test_batch_traces_exp_filter_2")

    trace_id_1 = f"tr-{uuid.uuid4().hex}"
    trace_id_2 = f"tr-{uuid.uuid4().hex}"

    span1 = create_test_span(trace_id=trace_id_1, name="span_exp1", span_id=101, trace_num=90001)
    store.log_spans(exp1_id, [span1])

    span2 = create_test_span(trace_id=trace_id_2, name="span_exp2", span_id=102, trace_num=90002)
    store.log_spans(exp2_id, [span2])

    traces = store.batch_get_traces([trace_id_1, trace_id_2], experiment_ids=[exp1_id])
    assert len(traces) == 1
    assert traces[0].info.trace_id == trace_id_1


def test_batch_get_traces_with_empty_experiment_ids(store: SqlAlchemyStore) -> None:
    exp_id = store.create_experiment("test_batch_traces_empty_exp_ids")
    trace_id = f"tr-{uuid.uuid4().hex}"

    span = create_test_span(trace_id=trace_id, name="span", span_id=103, trace_num=90003)
    store.log_spans(exp_id, [span])

    traces = store.batch_get_traces([trace_id], experiment_ids=[])
    assert traces == []


def test_batch_get_traces_with_invalid_experiment_id(store: SqlAlchemyStore) -> None:
    trace_id = f"tr-{uuid.uuid4().hex}"
    with pytest.raises(
        MlflowException,
        match=r"Invalid experiment ID 'invalid_id'\. Experiment ID must be a valid integer\.",
        check=lambda e: e.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE),
    ):
        store.batch_get_traces([trace_id], experiment_ids=["invalid_id"])


def test_batch_get_traces_with_experiment_ids_chunking(store: SqlAlchemyStore, monkeypatch) -> None:
    """
    Force tiny trace and experiment ID chunks to exercise every cross-product
    query and the final global re-sort end-to-end.
    """
    exp_ids = [store.create_experiment(f"test_batch_traces_chunk_{i}") for i in range(3)]
    trace_ids = [f"tr-{uuid.uuid4().hex}" for _ in range(3)]
    for i, (exp_id, trace_id) in enumerate(zip(exp_ids, trace_ids)):
        span = create_test_span(
            trace_id=trace_id, name=f"span_{i}", span_id=901 + i, trace_num=91000 + i
        )
        store.log_spans(exp_id, [span])

    monkeypatch.setattr(SqlAlchemyTraceStore, "_TRACE_BATCH_QUERY_ID_CHUNK_SIZE", 1)

    # Request order deliberately doesn't match experiment/chunk order.
    requested_trace_ids = [trace_ids[2], trace_ids[0], trace_ids[1]]
    traces = store.batch_get_traces(requested_trace_ids, experiment_ids=[*exp_ids, exp_ids[0]])
    assert [t.info.trace_id for t in traces] == requested_trace_ids


def test_batch_get_trace_infos_with_experiment_ids_filter(store: SqlAlchemyStore) -> None:
    exp1_id = store.create_experiment("test_batch_infos_exp_filter_1")
    exp2_id = store.create_experiment("test_batch_infos_exp_filter_2")

    trace_id_1 = f"tr-{uuid.uuid4().hex}"
    trace_id_2 = f"tr-{uuid.uuid4().hex}"

    span1 = create_test_span(trace_id=trace_id_1, name="span_exp1", span_id=201, trace_num=90011)
    store.log_spans(exp1_id, [span1])

    span2 = create_test_span(trace_id=trace_id_2, name="span_exp2", span_id=202, trace_num=90012)
    store.log_spans(exp2_id, [span2])

    trace_infos = store.batch_get_trace_infos([trace_id_1, trace_id_2], experiment_ids=[exp1_id])
    assert len(trace_infos) == 1
    assert trace_infos[0].trace_id == trace_id_1


def test_batch_get_trace_infos_with_empty_experiment_ids(store: SqlAlchemyStore) -> None:
    exp_id = store.create_experiment("test_batch_infos_empty_exp_ids")
    trace_id = f"tr-{uuid.uuid4().hex}"

    span = create_test_span(trace_id=trace_id, name="span", span_id=203, trace_num=90013)
    store.log_spans(exp_id, [span])

    trace_infos = store.batch_get_trace_infos([trace_id], experiment_ids=[])
    assert trace_infos == []


def test_batch_get_trace_infos_with_invalid_experiment_id(store: SqlAlchemyStore) -> None:
    trace_id = f"tr-{uuid.uuid4().hex}"
    with pytest.raises(
        MlflowException,
        match=r"Invalid experiment ID 'invalid_id'\. Experiment ID must be a valid integer\.",
        check=lambda e: e.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE),
    ):
        store.batch_get_trace_infos([trace_id], experiment_ids=["invalid_id"])


def test_batch_get_trace_infos_with_experiment_ids_chunking(
    store: SqlAlchemyStore, monkeypatch
) -> None:
    exp_ids = [store.create_experiment(f"test_batch_infos_chunk_{i}") for i in range(3)]
    trace_ids = [f"tr-{uuid.uuid4().hex}" for _ in range(3)]
    for i, (exp_id, trace_id) in enumerate(zip(exp_ids, trace_ids)):
        span = create_test_span(
            trace_id=trace_id, name=f"span_{i}", span_id=911 + i, trace_num=91010 + i
        )
        store.log_spans(exp_id, [span])

    monkeypatch.setattr(SqlAlchemyTraceStore, "_TRACE_BATCH_QUERY_ID_CHUNK_SIZE", 1)

    requested_trace_ids = [trace_ids[2], trace_ids[0], trace_ids[1]]
    trace_infos = store.batch_get_trace_infos(
        requested_trace_ids, experiment_ids=[*exp_ids, exp_ids[0]]
    )
    assert [ti.trace_id for ti in trace_infos] == requested_trace_ids


def test_batch_get_trace_ids_chunking_without_experiment_ids(
    store: SqlAlchemyStore, monkeypatch
) -> None:
    experiment_id = store.create_experiment("test_batch_trace_ids_chunking")
    trace_ids = [f"tr-{uuid.uuid4().hex}" for _ in range(3)]
    for i, trace_id in enumerate(trace_ids):
        store.log_spans(
            experiment_id,
            [
                create_test_span(
                    trace_id=trace_id, name=f"span_{i}", span_id=921 + i, trace_num=91020 + i
                )
            ],
        )

    monkeypatch.setattr(SqlAlchemyTraceStore, "_TRACE_BATCH_QUERY_ID_CHUNK_SIZE", 1)
    requested_trace_ids = [trace_ids[2], trace_ids[0], trace_ids[1]]

    traces = store.batch_get_traces(requested_trace_ids)
    trace_infos = store.batch_get_trace_infos(requested_trace_ids)

    assert [trace.info.trace_id for trace in traces] == requested_trace_ids
    assert [trace_info.trace_id for trace_info in trace_infos] == requested_trace_ids


def test_start_trace_writes_authoritative_token_columns(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_start_trace_metrics")
    trace_id = f"tr-{uuid.uuid4().hex}"

    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=get_current_time_millis(),
        execution_duration=100,
        state=TraceStatus.OK,
        trace_metadata={
            TraceMetadataKey.TOKEN_USAGE: json.dumps({
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            })
        },
    )
    store.start_trace(trace_info)

    with store.ManagedSessionMaker() as session:
        sql_trace_info = session.get(SqlTraceInfo, trace_id)
        assert (
            sql_trace_info.input_tokens,
            sql_trace_info.output_tokens,
            sql_trace_info.total_tokens,
        ) == (100, 50, 150)
        assert all(
            type(value) is int
            for value in (
                sql_trace_info.input_tokens,
                sql_trace_info.output_tokens,
                sql_trace_info.total_tokens,
            )
        )
        assert (
            session.query(SqlTraceMetrics).filter(SqlTraceMetrics.request_id == trace_id).count()
            == 0
        )


def test_trace_info_synthesizes_reserved_fields_from_authoritative_columns(
    store: SqlAlchemyStore,
) -> None:
    experiment_id = store.create_experiment("test_authoritative_trace_info")
    trace_id = f"tr-{uuid.uuid4().hex}"
    store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "authoritative-name", "custom-tag": "custom-value"},
            trace_metadata={
                TraceMetadataKey.TRACE_SESSION: "authoritative-session",
                TraceMetadataKey.TOKEN_USAGE: json.dumps({"total_tokens": 12}),
                TraceMetadataKey.COST: json.dumps({CostKey.TOTAL_COST: 0.25}),
                "custom-metadata": "custom-value",
            },
        )
    )

    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlTraceTag(
                request_id=trace_id,
                key=TraceTagKey.TRACE_NAME,
                value="stale-name",
            )
        )
        session.add_all([
            SqlTraceMetadata(
                request_id=trace_id,
                key=TraceMetadataKey.TRACE_SESSION,
                value="stale-session",
            ),
            SqlTraceMetadata(
                request_id=trace_id,
                key=TraceMetadataKey.TOKEN_USAGE,
                value=json.dumps({"total_tokens": 999}),
            ),
            SqlTraceMetadata(
                request_id=trace_id,
                key=TraceMetadataKey.COST,
                value=json.dumps({CostKey.TOTAL_COST: 999}),
            ),
            SqlTraceMetrics(request_id=trace_id, key="total_tokens", value=999),
        ])

    result = store.get_trace_info(trace_id)
    assert result.tags[TraceTagKey.TRACE_NAME] == "authoritative-name"
    assert result.tags["custom-tag"] == "custom-value"
    assert result.trace_metadata[TraceMetadataKey.TRACE_SESSION] == "authoritative-session"
    assert result.trace_metadata[TraceMetadataKey.TOKEN_USAGE] == '{"total_tokens": 12}'
    assert json.loads(result.trace_metadata[TraceMetadataKey.COST]) == {CostKey.TOTAL_COST: 0.25}
    assert result.trace_metadata["custom-metadata"] == "custom-value"


def test_start_trace_merge_preserves_authoritative_trace_name_when_omitted(
    store: SqlAlchemyStore,
) -> None:
    experiment_id = store.create_experiment("test_merge_preserves_authoritative_trace_name")
    trace_id = f"tr-{uuid.uuid4().hex}"
    location = trace_location.TraceLocation.from_experiment_id(experiment_id)
    timestamp = get_current_time_millis()
    store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=location,
            request_time=timestamp,
            execution_duration=100,
            state=TraceStatus.OK,
            tags={TraceTagKey.TRACE_NAME: "existing-name"},
        )
    )

    result = store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=location,
            request_time=timestamp,
            execution_duration=200,
            state=TraceStatus.OK,
            trace_metadata={"custom-metadata": "custom-value"},
        )
    )

    assert result.tags[TraceTagKey.TRACE_NAME] == "existing-name"
    assert result.trace_metadata["custom-metadata"] == "custom-value"
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlTraceInfo, trace_id).trace_name == "existing-name"


def test_start_trace_merge_preserves_omitted_authoritative_analytics_columns(
    store: SqlAlchemyStore,
) -> None:
    experiment_id = store.create_experiment("test_merge_preserves_analytics_columns")
    trace_id = f"tr-{uuid.uuid4().hex}"
    loc = trace_location.TraceLocation.from_experiment_id(experiment_id)
    ts = get_current_time_millis()

    store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=loc,
            request_time=ts,
            execution_duration=100,
            state=TraceStatus.OK,
            trace_metadata={
                TraceMetadataKey.TRACE_SESSION: "existing-session",
                TraceMetadataKey.TOKEN_USAGE: json.dumps({
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "total_tokens": 30,
                }),
                TraceMetadataKey.COST: json.dumps({
                    CostKey.INPUT_COST: 0.1,
                    CostKey.OUTPUT_COST: 0.2,
                    CostKey.TOTAL_COST: 0.3,
                }),
            },
        )
    )

    # Second start_trace with a subset of token keys triggers the merge path.
    result = store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=loc,
            request_time=ts,
            execution_duration=200,
            state=TraceStatus.OK,
            trace_metadata={
                TraceMetadataKey.TOKEN_USAGE: json.dumps({
                    "total_tokens": 110,
                    "cache_read_input_tokens": 5,
                }),
                TraceMetadataKey.COST: json.dumps({CostKey.TOTAL_COST: 0.4}),
            },
        )
    )

    assert result.trace_id == trace_id

    with store.ManagedSessionMaker() as session:
        sql_trace_info = session.get(SqlTraceInfo, trace_id)
        assert sql_trace_info.input_tokens == 10
        assert sql_trace_info.output_tokens == 20
        assert sql_trace_info.total_tokens == 110
        assert sql_trace_info.cache_read_input_tokens == 5
        assert sql_trace_info.session_id == "existing-session"
        assert sql_trace_info.input_cost == 0.1
        assert sql_trace_info.output_cost == 0.2
        assert sql_trace_info.total_cost == 0.4
        assert (
            session.query(SqlTraceMetrics).filter(SqlTraceMetrics.request_id == trace_id).count()
            == 0
        )


def test_start_trace_merge_preserves_inferred_analytics_for_partial_metadata(
    store: SqlAlchemyStore,
) -> None:
    experiment_id = store.create_experiment("test_merge_preserves_inferred_analytics")
    trace_id = f"tr-{uuid.uuid4().hex}"
    otel_span = create_test_otel_span(
        trace_id=trace_id,
        name="llm_call",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )
    otel_span._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.SESSION_ID: json.dumps("session-from-span"),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            TokenUsageKey.INPUT_TOKENS: 3,
            TokenUsageKey.OUTPUT_TOKENS: 2,
            TokenUsageKey.TOTAL_TOKENS: 5,
        }),
        SpanAttributeKey.LLM_COST: json.dumps({
            CostKey.INPUT_COST: 0.1,
            CostKey.OUTPUT_COST: 0.2,
            CostKey.TOTAL_COST: 0.3,
        }),
    }
    store.log_spans(
        experiment_id,
        [create_mlflow_span(otel_span, trace_id, "LLM")],
    )

    result = store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
            request_time=get_current_time_millis(),
            execution_duration=100,
            state=TraceStatus.OK,
            trace_metadata={
                TraceMetadataKey.TOKEN_USAGE: json.dumps({TokenUsageKey.TOTAL_TOKENS: 10}),
                TraceMetadataKey.COST: json.dumps({CostKey.TOTAL_COST: 0.4}),
                "custom-metadata": "custom-value",
            },
        )
    )

    assert result.trace_metadata[TraceMetadataKey.TRACE_SESSION] == "session-from-span"
    assert result.token_usage == {
        TokenUsageKey.INPUT_TOKENS: 3,
        TokenUsageKey.OUTPUT_TOKENS: 2,
        TokenUsageKey.TOTAL_TOKENS: 10,
    }
    assert result.cost == {
        CostKey.INPUT_COST: 0.1,
        CostKey.OUTPUT_COST: 0.2,
        CostKey.TOTAL_COST: 0.4,
    }
    assert result.trace_metadata["custom-metadata"] == "custom-value"


def test_start_trace_preserves_extended_cache_creation_token_usage(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_extended_cache_creation_token_usage")
    trace_id = f"tr-{uuid.uuid4().hex}"

    result = store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
            request_time=get_current_time_millis(),
            state=TraceStatus.OK,
            trace_metadata={
                TraceMetadataKey.TOKEN_USAGE: json.dumps({
                    TokenUsageKey.CACHE_CREATION_INPUT_TOKENS_ABOVE_1HR: 300,
                }),
            },
        )
    )

    assert result.token_usage == {
        TokenUsageKey.CACHE_CREATION_INPUT_TOKENS_ABOVE_1HR: 300,
    }
    with store.ManagedSessionMaker() as session:
        assert session.get(SqlTraceInfo, trace_id).cache_creation_input_tokens_above_1hr == 300


def test_log_spans_writes_authoritative_cost_and_model_columns(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_log_spans_authoritative_cost_and_model_columns")
    trace_id = f"tr-{uuid.uuid4().hex}"

    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=get_current_time_millis(),
        state=TraceStatus.OK,
    )
    store.start_trace(trace_info)

    otel_span = create_test_otel_span(
        trace_id=trace_id,
        name="llm_call",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )
    otel_span._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.LLM_COST: json.dumps({
            CostKey.INPUT_COST: 0.01,
            CostKey.OUTPUT_COST: 0.02,
            CostKey.TOTAL_COST: 0.03,
        }),
        SpanAttributeKey.MODEL: json.dumps("gpt-4-turbo"),
        SpanAttributeKey.MODEL_PROVIDER: json.dumps("openai"),
    }
    span = create_mlflow_span(otel_span, trace_id, "LLM")
    store.log_spans(experiment_id, [span])

    with store.ManagedSessionMaker() as session:
        sql_span = (
            session
            .query(SqlSpan)
            .filter(SqlSpan.trace_id == trace_id, SqlSpan.span_id == span.span_id)
            .one()
        )
        assert (sql_span.input_cost, sql_span.output_cost, sql_span.total_cost) == (
            0.01,
            0.02,
            0.03,
        )
        assert sql_span.model_name == "gpt-4-turbo"
        assert sql_span.model_provider == "openai"
        assert (
            session
            .query(SqlSpanMetrics)
            .filter(SqlSpanMetrics.trace_id == trace_id, SqlSpanMetrics.span_id == span.span_id)
            .count()
            == 0
        )


def test_log_spans_updates_authoritative_trace_tokens_incrementally(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_log_spans_updates_trace_tokens")
    trace_id = f"tr-{uuid.uuid4().hex}"

    otel_span1 = create_test_otel_span(
        trace_id=trace_id,
        name="first_llm_call",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )
    otel_span1._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }),
    }
    span1 = create_mlflow_span(otel_span1, trace_id, "LLM")
    store.log_spans(experiment_id, [span1])

    with store.ManagedSessionMaker() as session:
        sql_trace_info = session.get(SqlTraceInfo, trace_id)
        assert (
            sql_trace_info.input_tokens,
            sql_trace_info.output_tokens,
            sql_trace_info.total_tokens,
        ) == (100, 50, 150)

    otel_span2 = create_test_otel_span(
        trace_id=trace_id,
        name="second_llm_call",
        start_time=3_000_000_000,
        end_time=4_000_000_000,
        trace_id_num=12345,
        span_id_num=222,
    )
    otel_span2._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 200,
            "output_tokens": 75,
            "total_tokens": 275,
        }),
    }
    span2 = create_mlflow_span(otel_span2, trace_id, "LLM")
    store.log_spans(experiment_id, [span2])

    with store.ManagedSessionMaker() as session:
        sql_trace_info = session.get(SqlTraceInfo, trace_id)
        assert (
            sql_trace_info.input_tokens,
            sql_trace_info.output_tokens,
            sql_trace_info.total_tokens,
        ) == (300, 125, 425)


def test_log_spans_stores_cost_columns_per_span(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_log_spans_cost_columns_per_span")
    trace_id = f"tr-{uuid.uuid4().hex}"

    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=get_current_time_millis(),
        state=TraceStatus.OK,
    )
    store.start_trace(trace_info)

    otel_span1 = create_test_otel_span(
        trace_id=trace_id,
        name="first_llm_call",
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        trace_id_num=12345,
        span_id_num=111,
    )
    otel_span1._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.LLM_COST: json.dumps({
            CostKey.INPUT_COST: 0.001,
            CostKey.OUTPUT_COST: 0.002,
            CostKey.TOTAL_COST: 0.003,
        }),
    }
    span1 = create_mlflow_span(otel_span1, trace_id, "LLM")

    otel_span2 = create_test_otel_span(
        trace_id=trace_id,
        name="second_llm_call",
        start_time=3_000_000_000,
        end_time=4_000_000_000,
        trace_id_num=12345,
        span_id_num=222,
    )
    otel_span2._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.LLM_COST: json.dumps({
            CostKey.INPUT_COST: 0.01,
            CostKey.OUTPUT_COST: 0.02,
            CostKey.TOTAL_COST: 0.03,
        }),
    }
    span2 = create_mlflow_span(otel_span2, trace_id, "LLM")

    store.log_spans(experiment_id, [span1, span2])

    with store.ManagedSessionMaker() as session:
        sql_spans = (
            session
            .query(SqlSpan)
            .filter(SqlSpan.trace_id == trace_id)
            .order_by(SqlSpan.span_id)
            .all()
        )
        assert [(s.input_cost, s.output_cost, s.total_cost) for s in sql_spans] == [
            (0.001, 0.002, 0.003),
            (0.01, 0.02, 0.03),
        ]
        assert (
            session.query(SqlSpanMetrics).filter(SqlSpanMetrics.trace_id == trace_id).count() == 0
        )


def test_get_trace_basic(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_get_trace")
    trace_id = f"tr-{uuid.uuid4().hex}"

    spans = [
        create_test_span(
            trace_id=trace_id,
            name="root_span",
            span_id=111,
            status=trace_api.StatusCode.OK,
            start_ns=1_000_000_000,
            end_ns=2_000_000_000,
            trace_num=12345,
        ),
        create_test_span(
            trace_id=trace_id,
            name="child_span",
            span_id=222,
            parent_id=111,
            status=trace_api.StatusCode.UNSET,
            start_ns=1_500_000_000,
            end_ns=1_800_000_000,
            trace_num=12345,
        ),
    ]

    store.log_spans(experiment_id, spans)
    trace = store.get_trace(trace_id)

    assert trace is not None
    loaded_spans = trace.data.spans

    assert len(loaded_spans) == 2

    root_span = next(s for s in loaded_spans if s.name == "root_span")
    child_span = next(s for s in loaded_spans if s.name == "child_span")

    assert root_span.trace_id == trace_id
    assert root_span.span_id == "000000000000006f"
    assert root_span.parent_id is None
    assert root_span.start_time_ns == 1_000_000_000
    assert root_span.end_time_ns == 2_000_000_000

    assert child_span.trace_id == trace_id
    assert child_span.span_id == "00000000000000de"
    assert child_span.parent_id == "000000000000006f"
    assert child_span.start_time_ns == 1_500_000_000
    assert child_span.end_time_ns == 1_800_000_000


def test_get_trace_returns_lazy_spans_that_skip_materialization_on_to_dict(
    store: SqlAlchemyStore,
) -> None:
    from mlflow.entities.span import LazySpan

    experiment_id = store.create_experiment("test_get_trace_lazy")
    trace_id = f"tr-{uuid.uuid4().hex}"
    spans = [
        create_test_span(
            trace_id=trace_id,
            name="root_span",
            span_id=111,
            status=trace_api.StatusCode.OK,
            start_ns=1_000_000_000,
            end_ns=2_000_000_000,
            trace_num=12345,
        ),
    ]
    store.log_spans(experiment_id, spans)

    trace = store.get_trace(trace_id)
    assert all(isinstance(span, LazySpan) for span in trace.data.spans)
    assert all(span.__dict__["_materialized"] is False for span in trace.data.spans)
    assert all(span.__dict__["_raw_json"] is not None for span in trace.data.spans)

    dumped = trace.data.to_dict()
    assert dumped["spans"][0]["name"] == "root_span"
    assert all(span.__dict__["_materialized"] is False for span in trace.data.spans)

    payload = trace.data.to_json_bytes()
    assert payload.startswith(b'{"spans":[')
    assert all(span.__dict__["_materialized"] is False for span in trace.data.spans)
    assert json.loads(payload)["spans"][0]["name"] == "root_span"

    # Property access still works and materializes only when needed.
    assert trace.data.spans[0].name == "root_span"
    assert trace.data.spans[0].__dict__["_materialized"] is True


def test_get_trace_not_found(store: SqlAlchemyStore) -> None:
    trace_id = f"tr-{uuid.uuid4().hex}"
    with pytest.raises(MlflowException, match=f"Trace with ID {trace_id} is not found."):
        store.get_trace(trace_id)


def test_start_trace_only_no_spans_location_tag(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_start_trace_only")
    trace_id = f"tr-{uuid.uuid4().hex}"

    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        tags={"custom_tag": "value"},
        trace_metadata={"source": "test"},
    )
    created_trace_info = store.start_trace(trace_info)

    assert TraceTagKey.SPANS_LOCATION not in created_trace_info.tags


def test_start_trace_then_log_spans_adds_tag(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_start_trace_then_log_spans")
    trace_id = f"tr-{uuid.uuid4().hex}"

    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        tags={"custom_tag": "value"},
        trace_metadata={"source": "test"},
    )
    store.start_trace(trace_info)

    span = create_test_span(
        trace_id=trace_id,
        name="test_span",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
        trace_num=12345,
    )
    store.log_spans(experiment_id, [span])

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value


def test_log_spans_then_start_trace_preserves_tag(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_log_spans_then_start_trace")
    trace_id = f"tr-{uuid.uuid4().hex}"

    span = create_test_span(
        trace_id=trace_id,
        name="test_span",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
        trace_num=12345,
    )
    store.log_spans(experiment_id, [span])

    trace_info_for_start = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        tags={"custom_tag": "value"},
        trace_metadata={"source": "test"},
    )
    store.start_trace(trace_info_for_start)

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value


def test_log_spans_then_start_trace_preserves_preview(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_preview_preserved")
    trace_id = f"tr-{uuid.uuid4().hex}"

    span = create_test_span(
        trace_id=trace_id,
        name="llm_call",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
        trace_num=12345,
        attributes={
            "input.value": '{"messages": [{"role": "user", "content": "Hello"}]}',
            "output.value": '{"choices": [{"message": {"role": "assistant", "content": "Hi"}}]}',
            "openinference.span.kind": "LLM",
        },
    )
    store.log_spans(experiment_id, [span])

    trace_info_for_start = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        tags={"custom_tag": "value"},
        trace_metadata={"source": "test"},
    )
    store.start_trace(trace_info_for_start)

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.request_preview is not None
    assert trace_info.response_preview is not None
    assert "Hello" in trace_info.request_preview
    assert "Hi" in trace_info.response_preview


def test_start_trace_rejects_experiment_change(store: SqlAlchemyStore):
    exp1 = store.create_experiment("exp1")
    exp2 = store.create_experiment("exp2")
    trace_id = f"tr-{uuid.uuid4().hex}"

    span = create_test_span(
        trace_id=trace_id,
        name="test_span",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
    )
    store.log_spans(exp1, [span])

    trace_info_for_start = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp1),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        trace_metadata={},
    )
    store.start_trace(trace_info_for_start)

    trace_info_same_exp = store.get_trace_info(trace_id)
    assert trace_info_same_exp.experiment_id == exp1

    trace_info_different_exp = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(exp2),
        request_time=2000,
        execution_duration=2000,
        state=TraceState.OK,
        trace_metadata={},
    )
    with pytest.raises(MlflowException, match="already exists in another experiment"):
        store.start_trace(trace_info_different_exp)

    trace_info_final = store.get_trace_info(trace_id)
    assert trace_info_final.experiment_id == exp1


def test_log_spans_rejects_trace_in_another_experiment(store: SqlAlchemyStore):
    exp1 = store.create_experiment("log_spans_owner")
    exp2 = store.create_experiment("log_spans_other")
    trace_id = f"tr-{uuid.uuid4().hex}"
    store.log_spans(exp1, [create_test_span(trace_id=trace_id, name="original", span_id=1)])

    with pytest.raises(MlflowException, match="already exists in another experiment"):
        store.log_spans(exp2, [create_test_span(trace_id=trace_id, name="injected", span_id=2)])

    trace = store.get_trace(trace_id, allow_partial=True)
    assert trace.info.experiment_id == exp1
    assert [span.name for span in trace.data.spans] == ["original"]


def test_start_trace_replaces_nul_in_preview(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_start_trace_nul_preview")
    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        request_preview="file contents: \x00",
        response_preview="ok\x00",
    )
    store.start_trace(trace_info)

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.request_preview == "file contents: \ufffd"
    assert trace_info.response_preview == "ok\ufffd"


def test_log_spans_replaces_nul_in_preview(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_log_spans_nul_preview")
    trace_id = f"tr-{uuid.uuid4().hex}"
    span = create_test_span(
        trace_id=trace_id,
        name="llm_call",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
        trace_num=12345,
        attributes={
            "mlflow.spanInputs": {"messages": [{"role": "user", "content": "file contents: \x00"}]},
            "mlflow.spanOutputs": {
                "choices": [{"message": {"role": "assistant", "content": "ok\x00"}}]
            },
        },
    )
    store.log_spans(experiment_id, [span])

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.request_preview == "file contents: \ufffd"
    assert trace_info.response_preview == "ok\ufffd"


@pytest.mark.skipif(
    mlflow.get_tracking_uri().startswith("mysql"),
    reason="MySQL does not support concurrent log_spans calls for now",
)
def test_concurrent_log_spans_spans_location_tag(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_concurrent_log_spans")
    trace_id = f"tr-{uuid.uuid4().hex}"

    def log_span_worker(span_id):
        span = create_test_span(
            trace_id=trace_id,
            name=f"concurrent_span_{span_id}",
            span_id=span_id,
            parent_id=111 if span_id != 111 else None,
            status=trace_api.StatusCode.OK,
            start_ns=1_000_000_000 + span_id * 1000,
            end_ns=2_000_000_000 + span_id * 1000,
            trace_num=12345,
        )
        store.log_spans(experiment_id, [span])
        return span_id

    # Simulate client-side workspace selection and ensure it propagates to worker threads.
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        # Launch multiple concurrent log_spans calls
        with ThreadPoolExecutor(
            max_workers=5, thread_name_prefix="test-sqlalchemy-log-spans"
        ) as executor:
            futures = [executor.submit(log_span_worker, i) for i in range(111, 116)]

            # Wait for all to complete
            results = [future.result() for future in futures]

        # All workers should complete successfully
        assert len(results) == 5
        assert set(results) == {111, 112, 113, 114, 115}

        # Verify the SPANS_LOCATION tag was created correctly
        trace_info = store.get_trace_info(trace_id)
        assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value

        # Verify all spans were logged
        trace = store.get_trace(trace_id)
        assert len(trace.data.spans) == 5
        span_names = {span.name for span in trace.data.spans}
        expected_names = {f"concurrent_span_{i}" for i in range(111, 116)}
        assert span_names == expected_names


@pytest.mark.parametrize("allow_partial", [True, False])
def test_get_trace_with_partial_trace(store: SqlAlchemyStore, allow_partial: bool) -> None:
    experiment_id = store.create_experiment("test_partial_trace")
    trace_id = f"tr-{uuid.uuid4().hex}"

    # Log only 1 span but indicate trace should have 2 spans
    spans = [
        create_test_span(
            trace_id=trace_id,
            name="span_1",
            span_id=111,
            status=trace_api.StatusCode.OK,
            trace_num=12345,
        ),
    ]

    store.log_spans(experiment_id, spans)
    store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
            request_time=1234,
            execution_duration=100,
            state=TraceState.OK,
            trace_metadata={
                TraceMetadataKey.SIZE_STATS: json.dumps({
                    TraceSizeStatsKey.NUM_SPANS: 2,  # Expecting 2 spans
                }),
            },
        )
    )

    if allow_partial:
        trace = store.get_trace(trace_id, allow_partial=allow_partial)
        assert trace is not None
        assert len(trace.data.spans) == 1
        assert trace.data.spans[0].name == "span_1"
    else:
        with pytest.raises(
            MlflowException,
            match=f"Trace with ID {trace_id} is not fully exported yet",
        ):
            store.get_trace(trace_id, allow_partial=allow_partial)


@pytest.mark.parametrize("allow_partial", [True, False])
def test_get_trace_with_complete_trace(store: SqlAlchemyStore, allow_partial: bool) -> None:
    experiment_id = store.create_experiment("test_complete_trace")
    trace_id = f"tr-{uuid.uuid4().hex}"

    # Log 2 spans matching the expected count
    spans = [
        create_test_span(
            trace_id=trace_id,
            name="span_1",
            span_id=111,
            status=trace_api.StatusCode.OK,
            trace_num=12345,
        ),
        create_test_span(
            trace_id=trace_id,
            name="span_2",
            span_id=222,
            parent_id=111,
            status=trace_api.StatusCode.OK,
            trace_num=12345,
        ),
    ]

    store.log_spans(experiment_id, spans)
    store.start_trace(
        TraceInfo(
            trace_id=trace_id,
            trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
            request_time=1234,
            execution_duration=100,
            state=TraceState.OK,
            trace_metadata={
                TraceMetadataKey.SIZE_STATS: json.dumps({
                    TraceSizeStatsKey.NUM_SPANS: 2,  # Expecting 2 spans
                }),
            },
        )
    )

    # should always return the trace
    trace = store.get_trace(trace_id, allow_partial=allow_partial)
    assert trace is not None
    assert len(trace.data.spans) == 2


def test_log_spans_session_id_handling(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_session_id")

    # Session ID gets stored from span attributes
    trace_id1 = f"tr-{uuid.uuid4().hex}"
    otel_span1 = create_test_otel_span(trace_id=trace_id1)
    otel_span1._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id1, cls=TraceJSONEncoder),
        "session.id": json.dumps("session-123"),
    }
    span1 = create_mlflow_span(otel_span1, trace_id1, "LLM")
    store.log_spans(experiment_id, [span1])

    trace_info1 = store.get_trace_info(trace_id1)
    assert trace_info1.trace_metadata.get(TraceMetadataKey.TRACE_SESSION) == "session-123"

    # Session ID gets stored from gen_ai.conversation.id attribute
    trace_id1_gen_ai = f"tr-{uuid.uuid4().hex}"
    otel_span1_gen_ai = create_test_otel_span(trace_id=trace_id1_gen_ai)
    otel_span1_gen_ai._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id1_gen_ai, cls=TraceJSONEncoder),
        "gen_ai.conversation.id": "conv-123",
    }
    span1_gen_ai = create_mlflow_span(otel_span1_gen_ai, trace_id1_gen_ai, "LLM")
    store.log_spans(experiment_id, [span1_gen_ai])

    trace_info1_gen_ai = store.get_trace_info(trace_id1_gen_ai)
    assert trace_info1_gen_ai.trace_metadata.get(TraceMetadataKey.TRACE_SESSION) == "conv-123"

    trace_id1_precedence = f"tr-{uuid.uuid4().hex}"
    otel_span1_precedence = create_test_otel_span(trace_id=trace_id1_precedence)
    otel_span1_precedence._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id1_precedence, cls=TraceJSONEncoder),
        "session.id": "session-456",
        "gen_ai.conversation.id": "conv-456",
    }
    span1_precedence = create_mlflow_span(otel_span1_precedence, trace_id1_precedence, "LLM")
    store.log_spans(experiment_id, [span1_precedence])

    trace_info1_precedence = store.get_trace_info(trace_id1_precedence)
    assert (
        trace_info1_precedence.trace_metadata.get(TraceMetadataKey.TRACE_SESSION) == "session-456"
    )

    # Existing session ID is preserved
    trace_id2 = f"tr-{uuid.uuid4().hex}"
    trace_with_session = TraceInfo(
        trace_id=trace_id2,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1234,
        execution_duration=100,
        state=TraceState.IN_PROGRESS,
        trace_metadata={TraceMetadataKey.TRACE_SESSION: "existing-session"},
    )
    store.start_trace(trace_with_session)

    otel_span2 = create_test_otel_span(trace_id=trace_id2)
    otel_span2._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id2, cls=TraceJSONEncoder),
        "session.id": json.dumps("different-session"),
    }
    span2 = create_mlflow_span(otel_span2, trace_id2, "LLM")
    store.log_spans(experiment_id, [span2])

    trace_info2 = store.get_trace_info(trace_id2)
    assert trace_info2.trace_metadata.get(TraceMetadataKey.TRACE_SESSION) == "existing-session"

    # No session ID means no metadata
    trace_id3 = f"tr-{uuid.uuid4().hex}"
    otel_span3 = create_test_otel_span(trace_id=trace_id3)
    span3 = create_mlflow_span(otel_span3, trace_id3, "LLM")
    store.log_spans(experiment_id, [span3])

    trace_info3 = store.get_trace_info(trace_id3)
    assert TraceMetadataKey.TRACE_SESSION not in trace_info3.trace_metadata


def test_log_spans_user_id_handling(store: SqlAlchemyStore) -> None:
    experiment_id = store.create_experiment("test_user_id")

    # User ID gets stored from span attributes
    trace_id1 = f"tr-{uuid.uuid4().hex}"
    otel_span1 = create_test_otel_span(trace_id=trace_id1)
    otel_span1._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id1, cls=TraceJSONEncoder),
        "user.id": json.dumps("alice"),
    }
    span1 = create_mlflow_span(otel_span1, trace_id1, "LLM")
    store.log_spans(experiment_id, [span1])

    trace_info1 = store.get_trace_info(trace_id1)
    assert trace_info1.trace_metadata.get(TraceMetadataKey.TRACE_USER) == "alice"

    # Existing user ID is preserved
    trace_id2 = f"tr-{uuid.uuid4().hex}"
    trace_with_user = TraceInfo(
        trace_id=trace_id2,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1234,
        execution_duration=100,
        state=TraceState.IN_PROGRESS,
        trace_metadata={TraceMetadataKey.TRACE_USER: "existing-user"},
    )
    store.start_trace(trace_with_user)

    otel_span2 = create_test_otel_span(trace_id=trace_id2)
    otel_span2._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id2, cls=TraceJSONEncoder),
        "user.id": json.dumps("different-user"),
    }
    span2 = create_mlflow_span(otel_span2, trace_id2, "LLM")
    store.log_spans(experiment_id, [span2])

    trace_info2 = store.get_trace_info(trace_id2)
    assert trace_info2.trace_metadata.get(TraceMetadataKey.TRACE_USER) == "existing-user"

    # No user ID means no metadata
    trace_id3 = f"tr-{uuid.uuid4().hex}"
    otel_span3 = create_test_otel_span(trace_id=trace_id3)
    span3 = create_mlflow_span(otel_span3, trace_id3, "LLM")
    store.log_spans(experiment_id, [span3])

    trace_info3 = store.get_trace_info(trace_id3)
    assert TraceMetadataKey.TRACE_USER not in trace_info3.trace_metadata

    # Both session and user ID work together
    trace_id4 = f"tr-{uuid.uuid4().hex}"
    otel_span4 = create_test_otel_span(trace_id=trace_id4)
    otel_span4._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id4, cls=TraceJSONEncoder),
        "session.id": json.dumps("session-456"),
        "user.id": json.dumps("bob"),
    }
    span4 = create_mlflow_span(otel_span4, trace_id4, "LLM")
    store.log_spans(experiment_id, [span4])

    trace_info4 = store.get_trace_info(trace_id4)
    assert trace_info4.trace_metadata.get(TraceMetadataKey.TRACE_SESSION) == "session-456"
    assert trace_info4.trace_metadata.get(TraceMetadataKey.TRACE_USER) == "bob"


@pytest.mark.parametrize(
    ("attribute_value", "expected"),
    [
        pytest.param("session-123", "session-123", id="raw_string"),
        pytest.param(json.dumps("session-123"), "session-123", id="json_encoded_string"),
        pytest.param("12345", "12345", id="numeric_looking_raw_string"),
    ],
)
@pytest.mark.parametrize(
    ("span_attr_key", "metadata_key"),
    [
        ("session.id", TraceMetadataKey.TRACE_SESSION),
        ("user.id", TraceMetadataKey.TRACE_USER),
    ],
)
def test_log_spans_normalizes_session_and_user_id_attributes(
    store: SqlAlchemyStore,
    span_attr_key: str,
    metadata_key: str,
    attribute_value: str,
    expected: str,
) -> None:
    experiment_id = store.create_experiment(f"normalize_{uuid.uuid4().hex[:8]}")
    trace_id = f"tr-{uuid.uuid4().hex}"
    otel_span = create_test_otel_span(trace_id=trace_id)
    otel_span._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        span_attr_key: attribute_value,
    }
    span = create_mlflow_span(otel_span, trace_id, "LLM")
    store.log_spans(experiment_id, [span])

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.trace_metadata.get(metadata_key) == expected


def test_find_completed_sessions(store: SqlAlchemyStore):
    """
    Test finding completed sessions based on their last trace timestamp.
    Sessions with last trace in time window are returned, ordered by last_trace_timestamp.
    """
    exp_id = store.create_experiment("test_find_completed_sessions")

    # Session A: last trace at t=2000
    for timestamp, trace_id in [(1000, "trace_a1"), (2000, "trace_a2")]:
        _create_trace(
            store,
            trace_id,
            exp_id,
            request_time=timestamp,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"},
        )

    # Session B: last trace at t=4000
    for timestamp, trace_id in [(3000, "trace_b1"), (4000, "trace_b2")]:
        _create_trace(
            store,
            trace_id,
            exp_id,
            request_time=timestamp,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-b"},
        )

    # Session C: last trace at t=10000 (outside query window)
    for timestamp, trace_id in [(5000, "trace_c1"), (10000, "trace_c2")]:
        _create_trace(
            store,
            trace_id,
            exp_id,
            request_time=timestamp,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-c"},
        )

    _create_trace(store, "trace_no_session", exp_id, request_time=2500)

    # Query window [0, 5000] should return session-a and session-b
    completed = store.find_completed_sessions(
        experiment_id=exp_id,
        min_last_trace_timestamp_ms=0,
        max_last_trace_timestamp_ms=5000,
    )

    assert len(completed) == 2
    assert {s.session_id for s in completed} == {"session-a", "session-b"}
    assert completed[0].session_id == "session-a"
    assert completed[0].first_trace_timestamp_ms == 1000
    assert completed[0].last_trace_timestamp_ms == 2000
    assert completed[1].session_id == "session-b"
    assert completed[1].first_trace_timestamp_ms == 3000
    assert completed[1].last_trace_timestamp_ms == 4000

    # Narrower window [3000, 5000] should only return session-b
    completed = store.find_completed_sessions(
        experiment_id=exp_id,
        min_last_trace_timestamp_ms=3000,
        max_last_trace_timestamp_ms=5000,
    )
    assert len(completed) == 1
    assert completed[0].session_id == "session-b"

    # Test max_results pagination
    completed = store.find_completed_sessions(
        experiment_id=exp_id,
        min_last_trace_timestamp_ms=0,
        max_last_trace_timestamp_ms=5000,
        max_results=1,
    )
    assert len(completed) == 1
    assert completed[0].session_id == "session-a"


def test_find_completed_sessions_aggregates_across_all_traces(store: SqlAlchemyStore):
    """
    Regression test: first/last timestamps should be computed across ALL session traces,
    not just those matching the min_last_trace_timestamp_ms filter.
    """
    exp_id = store.create_experiment("test_session_timestamp_aggregation")

    _create_trace(
        store,
        "trace1",
        exp_id,
        request_time=1000,
        trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"},
    )
    _create_trace(
        store,
        "trace2",
        exp_id,
        request_time=3000,
        trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"},
    )

    completed = store.find_completed_sessions(
        experiment_id=exp_id, min_last_trace_timestamp_ms=2000, max_last_trace_timestamp_ms=4000
    )

    assert len(completed) == 1
    assert completed[0].first_trace_timestamp_ms == 1000
    assert completed[0].last_trace_timestamp_ms == 3000


def test_find_completed_sessions_with_filter_string(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_find_completed_sessions_with_filter")

    # Session A: first trace env="prod", second env="dev" - should match prod filter
    # Session B: first trace env="dev", second env="prod" - should NOT match prod filter
    for session_id, times, envs in [
        ("session-a", [1000, 2000], ["prod", "dev"]),
        ("session-b", [3000, 4000], ["dev", "prod"]),
    ]:
        for timestamp, env in zip(times, envs):
            _create_trace(
                store,
                f"trace_{session_id}_{timestamp}",
                exp_id,
                request_time=timestamp,
                trace_metadata={TraceMetadataKey.TRACE_SESSION: session_id},
                tags={"env": env},
            )

    # Tag filter should only match session-a (first trace has env=prod)
    completed = store.find_completed_sessions(
        experiment_id=exp_id,
        min_last_trace_timestamp_ms=0,
        max_last_trace_timestamp_ms=10000,
        filter_string="tag.env = 'prod'",
    )
    assert len(completed) == 1
    assert completed[0].session_id == "session-a"
    assert completed[0].first_trace_timestamp_ms == 1000
    assert completed[0].last_trace_timestamp_ms == 2000

    # Session C: test metadata filter (first trace user_id="alice", second user_id="bob")
    for timestamp, user in [(5000, "alice"), (6000, "bob")]:
        _create_trace(
            store,
            f"trace_c_{timestamp}",
            exp_id,
            request_time=timestamp,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-c", "user_id": user},
        )

    # Metadata filter should match session-c (first trace has user_id=alice)
    completed = store.find_completed_sessions(
        experiment_id=exp_id,
        min_last_trace_timestamp_ms=0,
        max_last_trace_timestamp_ms=10000,
        filter_string="metadata.user_id = 'alice'",
    )
    assert len(completed) == 1
    assert completed[0].session_id == "session-c"


def test_find_completed_sessions_with_span_filter_string(store: SqlAlchemyStore):
    exp_id = store.create_experiment("test_find_completed_sessions_with_span_filter")

    # Session A should match, and duplicate matching spans on the first trace
    # should not duplicate the returned session.
    _create_trace(
        store,
        "trace_a1",
        exp_id,
        request_time=1000,
        trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"},
    )
    _create_trace(
        store,
        "trace_a2",
        exp_id,
        request_time=2000,
        trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"},
    )
    span_a1 = create_test_span_with_content(
        "trace_a1",
        name="first_match",
        span_id=111,
        custom_attributes={"prompt": "needle"},
    )
    span_a2 = create_test_span_with_content(
        "trace_a1",
        name="second_match",
        span_id=112,
        custom_attributes={"response": "needle again"},
    )
    store.log_spans(exp_id, [span_a1, span_a2])

    completed = store.find_completed_sessions(
        experiment_id=exp_id,
        min_last_trace_timestamp_ms=0,
        max_last_trace_timestamp_ms=10000,
        filter_string='trace.text ILIKE "%needle%"',
    )

    assert len(completed) == 1
    assert completed[0].session_id == "session-a"
    assert completed[0].first_trace_timestamp_ms == 1000
    assert completed[0].last_trace_timestamp_ms == 2000


def _archive_traces(
    store: SqlAlchemyStore,
    *,
    default_trace_archival_location: str,
    default_retention: str,
    long_retention_allowlist: set[str] | list[str] | None = None,
    max_traces_per_pass: int | None = 100,
    now_millis: int | None = None,
) -> int:
    resolved_trace_archival_config = (
        trace_archival_service_module._resolve_scheduler_trace_archival_config(
            store,
            default_trace_archival_location=default_trace_archival_location,
            default_retention=default_retention,
        )
    )
    kwargs = {
        "resolved_trace_archival_location": resolved_trace_archival_config.location,
        "broader_retention": resolved_trace_archival_config.retention,
        "long_retention_allowlist": long_retention_allowlist,
        "max_traces_per_pass": max_traces_per_pass,
    }
    if now_millis is None:
        return store.archive_traces(**kwargs)

    with mock.patch.object(
        store.trace_store, "_get_archive_traces_now_millis", return_value=now_millis
    ):
        return store.archive_traces(**kwargs)


@pytest.fixture
def test_log_spans_rejects_archived_trace_in_multi_trace_batch(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_multi_trace_archived_experiment")
    archived_trace_id = "tr-multi-archived"
    fresh_trace_id = "tr-multi-fresh"

    store.log_spans(
        experiment_id,
        [
            create_test_span(
                archived_trace_id,
                span_id=1,
                start_ns=1_000_000_000,
                end_ns=2_000_000_000,
            )
        ],
    )
    store.set_trace_tag(
        archived_trace_id, TraceTagKey.SPANS_LOCATION, SpansLocation.ARCHIVE_REPO.value
    )
    store.set_trace_tag(archived_trace_id, TraceTagKey.ARCHIVE_LOCATION, "dbfs:/archive/tr-multi")

    with pytest.raises(
        MlflowException, match=f"Cannot log spans to archived traces: '{archived_trace_id}'"
    ) as exc_info:
        store.log_spans(
            experiment_id,
            [
                create_test_span(
                    archived_trace_id,
                    span_id=2,
                    start_ns=3_000_000_000,
                    end_ns=4_000_000_000,
                ),
                create_test_span(
                    fresh_trace_id,
                    span_id=3,
                    start_ns=5_000_000_000,
                    end_ns=6_000_000_000,
                ),
            ],
        )

    assert exc_info.value.error_code == ErrorCode.Name(INVALID_STATE)
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlSpan).filter_by(trace_id=fresh_trace_id).count() == 0


def test_log_spans_then_start_trace_preserves_archival_failure_tag(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_preserve_archival_failure_tag")
    trace_id = f"tr-{uuid.uuid4().hex}"

    span = create_test_span(
        trace_id=trace_id,
        name="test_span",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
        trace_num=12345,
    )
    store.log_spans(experiment_id, [span])
    store.set_trace_tag(
        trace_id,
        TraceTagKey.ARCHIVAL_FAILURE,
        TraceArchivalFailureReason.MALFORMED_TRACE.value,
    )

    trace_info_for_start = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        tags={"custom_tag": "value"},
        trace_metadata={"source": "test"},
    )
    store.start_trace(trace_info_for_start)

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value
    assert trace_info.tags[TraceTagKey.ARCHIVAL_FAILURE] == (
        TraceArchivalFailureReason.MALFORMED_TRACE.value
    )


def test_archive_traces_archives_db_backed_trace_payloads(
    store: SqlAlchemyStore, workspaces_enabled: bool
):
    exp_id = store.create_experiment("archive-db-backed")
    now_millis = 10 * 24 * 60 * 60 * 1000
    old_trace_id = "tr-archive-old"
    new_trace_id = "tr-archive-new"
    old_request_time = now_millis - 3 * 24 * 60 * 60 * 1000  # 3 days old
    new_request_time = now_millis - 60 * 60 * 1000  # 1 hour old

    _create_trace(store, old_trace_id, exp_id, request_time=old_request_time)
    _create_trace(store, new_trace_id, exp_id, request_time=new_request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                old_trace_id,
                span_id=111,
                start_ns=old_request_time * 1_000_000,
                end_ns=(old_request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.log_spans(
        exp_id,
        [
            create_test_span(
                new_trace_id,
                span_id=222,
                start_ns=new_request_time * 1_000_000,
                end_ns=(new_request_time + 1_000) * 1_000_000,
            )
        ],
    )
    original_trace_artifact_uri = store.get_trace_info(old_trace_id).tags[MLFLOW_ARTIFACT_LOCATION]

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="1d",
            now_millis=now_millis,
        )
        assert archived == 1

        trace_info = store.get_trace_info(old_trace_id)
        assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
        if workspaces_enabled:
            expected_archive_uri = append_to_uri_path(
                archive_root.as_uri(),
                WORKSPACES_DIR_NAME,
                DEFAULT_WORKSPACE_NAME,
                exp_id,
                SqlAlchemyStore.TRACE_FOLDER_NAME,
                old_trace_id,
                SqlAlchemyStore.ARTIFACTS_FOLDER_NAME,
            )
            expected_archive_path = (
                archive_root
                / WORKSPACES_DIR_NAME
                / DEFAULT_WORKSPACE_NAME
                / exp_id
                / SqlAlchemyStore.TRACE_FOLDER_NAME
                / old_trace_id
                / SqlAlchemyStore.ARTIFACTS_FOLDER_NAME
                / "traces.pb"
            )
        else:
            expected_archive_uri = append_to_uri_path(
                archive_root.as_uri(),
                exp_id,
                SqlAlchemyStore.TRACE_FOLDER_NAME,
                old_trace_id,
                SqlAlchemyStore.ARTIFACTS_FOLDER_NAME,
            )
            expected_archive_path = (
                archive_root
                / exp_id
                / SqlAlchemyStore.TRACE_FOLDER_NAME
                / old_trace_id
                / SqlAlchemyStore.ARTIFACTS_FOLDER_NAME
                / "traces.pb"
            )
        assert trace_info.tags[MLFLOW_ARTIFACT_LOCATION] == original_trace_artifact_uri
        assert trace_info.tags[TraceTagKey.ARCHIVE_LOCATION] == expected_archive_uri
        assert expected_archive_path.is_file()

        with store.ManagedSessionMaker() as session:
            archived_span = session.query(SqlSpan).filter(SqlSpan.trace_id == old_trace_id).one()
            fresh_span = session.query(SqlSpan).filter(SqlSpan.trace_id == new_trace_id).one()
            assert archived_span.content == ""
            assert fresh_span.content != ""

        from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository

        archived_trace_data = get_artifact_repository(
            trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]
        ).download_archived_trace_data()
        assert len(archived_trace_data.spans) == 1
        assert archived_trace_data.spans[0].name == "test_span"
        assert store.get_trace(old_trace_id).data.spans[0].name == "test_span"
        assert store.batch_get_traces([old_trace_id])[0].data.spans[0].name == "test_span"

        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 0
        )


def test_archived_trace_with_spanless_payload_raises_corruption(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-spanless-payload")
    trace_id = "tr-archive-spanless-payload"
    now_millis = 25 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=151,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        from opentelemetry.proto.trace.v1.trace_pb2 import TracesData

        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="1d",
            now_millis=now_millis,
        )

        assert archived == 1
        archived_trace_info = store.get_trace_info(trace_id)
        archive_payload_path = (
            Path(local_file_uri_to_path(archived_trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]))
            / TRACE_ARCHIVAL_FILENAME
        )
        assert archive_payload_path.is_file()

        traces_data = TracesData()
        traces_data.resource_spans.add().scope_spans.add()
        archive_payload_path.write_bytes(traces_data.SerializeToString())

        with pytest.raises(MlflowTraceDataCorrupted, match="Trace data is corrupted"):
            store.get_trace(trace_id)
        with pytest.raises(MlflowTraceDataCorrupted, match="Trace data is corrupted"):
            store.batch_get_traces([trace_id])


def test_archive_traces_preserve_root_first_span_order(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-span-order")
    trace_id = "tr-archive-span-order"
    now_millis = 12 * 24 * 60 * 60 * 1000
    request_time = now_millis - 3 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                name="root",
                span_id=999,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            ),
            create_test_span(
                trace_id,
                name="child",
                span_id=111,
                parent_id=999,
                start_ns=(request_time + 1) * 1_000_000,
                end_ns=(request_time + 900) * 1_000_000,
            ),
        ],
    )

    assert [span.name for span in store.get_trace(trace_id).data.spans] == ["root", "child"]

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="1d",
            now_millis=now_millis,
        )
        assert archived == 1
        assert [span.name for span in store.get_trace(trace_id).data.spans] == ["root", "child"]
        assert [span.name for span in store.batch_get_traces([trace_id])[0].data.spans] == [
            "root",
            "child",
        ]


def test_archive_traces_preserves_trace_attachment_location(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-attachments")
    trace_id = "tr-archive-attachments"
    now_millis = 25 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000
    attachment_id = str(uuid.uuid4())
    attachment_bytes = b"attachment-bytes"

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=919,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )
    trace_info = store.get_trace_info(trace_id)

    from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository

    get_artifact_repository(trace_info.tags[MLFLOW_ARTIFACT_LOCATION]).upload_attachment(
        attachment_id, attachment_bytes
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="1d",
            now_millis=now_millis,
        )

    assert archived == 1
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[MLFLOW_ARTIFACT_LOCATION].endswith(
        f"/{exp_id}/traces/{trace_id}/artifacts"
    )
    assert TraceTagKey.ARCHIVE_LOCATION in trace_info.tags
    assert (
        get_artifact_repository(
            trace_info.tags[MLFLOW_ARTIFACT_LOCATION]
        ).download_trace_attachment(attachment_id)
        == attachment_bytes
    )


def test_archive_traces_rejects_proxy_only_default_root(store: SqlAlchemyStore):
    with pytest.raises(MlflowException, match="proxy-only `mlflow-artifacts:` scheme") as exc_info:
        _archive_traces(
            store=store,
            default_trace_archival_location="mlflow-artifacts:/archive/default",
            default_retention="1d",
        )
    assert exc_info.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_archive_traces_rejects_unregistered_archive_scheme_before_processing_candidates(
    store: SqlAlchemyStore,
):
    with pytest.raises(MlflowException, match="Could not find a registered artifact repository"):
        _archive_traces(
            store=store,
            default_trace_archival_location="unknown-scheme://archive/default",
            default_retention="1d",
        )


def test_archive_traces_raises_when_default_retention_exceeds_max_length(
    store: SqlAlchemyStore,
):
    with pytest.raises(MlflowException, match="at most 32 characters") as exc_info:
        _archive_traces(
            store=store,
            default_trace_archival_location="s3://archive/default",
            default_retention=f"{'1' * 32}d",
        )
    assert exc_info.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_archive_traces_treats_unset_max_traces_per_pass_as_unbounded(
    store: SqlAlchemyStore, monkeypatch
):
    store.create_experiment("archive-unbounded")
    archived_trace_ids = []
    candidates = [
        _TraceArchiveCandidate(
            trace_id=f"tr-unbounded-{idx}",
            experiment_id="0",
            timestamp_ms=idx,
        )
        for idx in range(101)
    ]

    def _capture_find_archivable_trace_candidates_for_experiments(
        *, session, experiment_ids, max_timestamp_millis, limit
    ):
        assert limit is None
        return candidates

    def _capture_archive_trace_candidate(*, trace_id, resolved_trace_archival_location):
        archived_trace_ids.append(trace_id)
        return True

    monkeypatch.setattr(
        store.trace_store,
        "_find_archivable_trace_candidates_for_experiments",
        _capture_find_archivable_trace_candidates_for_experiments,
    )
    monkeypatch.setattr(
        store.trace_store,
        "_archive_trace_candidate",
        _capture_archive_trace_candidate,
    )

    archived = _archive_traces(
        store=store,
        default_trace_archival_location="s3://archive/default",
        default_retention="30d",
        max_traces_per_pass=None,
    )

    assert archived == len(candidates)
    assert archived_trace_ids == [candidate.trace_id for candidate in candidates]


def test_archive_traces_falls_back_to_default_location_when_resolution_returns_no_location(
    store: SqlAlchemyStore, monkeypatch
):
    def _broken_resolve_trace_archival_config(
        *, default_trace_archival_location, default_retention
    ):
        return ResolvedTraceArchivalConfig(
            config=TraceArchivalConfig(location=None, retention=default_retention),
            append_workspace_prefix=False,
        )

    monkeypatch.setattr(
        store,
        "resolve_trace_archival_config",
        _broken_resolve_trace_archival_config,
    )
    archive_traces_mock = mock.Mock(return_value=0)
    monkeypatch.setattr(store, "archive_traces", archive_traces_mock)

    archived = _archive_traces(
        store=store,
        default_trace_archival_location="s3://archive/default",
        default_retention="1d",
    )

    assert archived == 0
    archive_traces_mock.assert_called_once_with(
        resolved_trace_archival_location="s3://archive/default",
        broader_retention="1d",
        long_retention_allowlist=None,
        max_traces_per_pass=100,
    )


def test_archive_traces_falls_back_to_default_retention_when_resolution_returns_no_retention(
    store: SqlAlchemyStore, monkeypatch
):
    def _broken_resolve_trace_archival_config(
        *, default_trace_archival_location, default_retention
    ):
        return ResolvedTraceArchivalConfig(
            config=TraceArchivalConfig(
                location=default_trace_archival_location,
                retention=None,
            ),
            append_workspace_prefix=False,
        )

    monkeypatch.setattr(
        store,
        "resolve_trace_archival_config",
        _broken_resolve_trace_archival_config,
    )
    archive_traces_mock = mock.Mock(return_value=0)
    monkeypatch.setattr(store, "archive_traces", archive_traces_mock)

    archived = _archive_traces(
        store=store,
        default_trace_archival_location="s3://archive/default",
        default_retention="1d",
    )

    assert archived == 0
    archive_traces_mock.assert_called_once_with(
        resolved_trace_archival_location="s3://archive/default",
        broader_retention="1d",
        long_retention_allowlist=None,
        max_traces_per_pass=100,
    )


def test_archive_traces_respects_experiment_retention_and_archive_now(store: SqlAlchemyStore):
    now_millis = 20 * 24 * 60 * 60 * 1000
    exp_short_retention = store.create_experiment("archive-short-retention")
    exp_archive_now = store.create_experiment("archive-now")
    short_old_request_time = now_millis - 2 * 24 * 60 * 60 * 1000  # 2 days old
    short_new_request_time = now_millis - 12 * 60 * 60 * 1000  # 12 hours old
    now_old_request_time = now_millis - 2 * 24 * 60 * 60 * 1000  # 2 days old
    now_new_request_time = now_millis - 2 * 60 * 60 * 1000  # 2 hours old

    store.set_experiment_tag(
        exp_short_retention,
        ExperimentTag(
            TraceExperimentTagKey.ARCHIVAL_RETENTION,
            json.dumps({"type": "duration", "value": "1d"}),
        ),
    )
    store.set_experiment_tag(
        exp_archive_now,
        ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({"older_than": "1d"})),
    )

    _create_trace(
        store,
        "tr-short-old",
        exp_short_retention,
        request_time=short_old_request_time,
    )
    _create_trace(
        store,
        "tr-short-new",
        exp_short_retention,
        request_time=short_new_request_time,
    )
    _create_trace(
        store,
        "tr-now-old",
        exp_archive_now,
        request_time=now_old_request_time,
    )
    _create_trace(
        store,
        "tr-now-new",
        exp_archive_now,
        request_time=now_new_request_time,
    )
    store.log_spans(
        exp_short_retention,
        [
            create_test_span(
                "tr-short-old",
                span_id=111,
                start_ns=short_old_request_time * 1_000_000,
                end_ns=(short_old_request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.log_spans(
        exp_short_retention,
        [
            create_test_span(
                "tr-short-new",
                span_id=112,
                start_ns=short_new_request_time * 1_000_000,
                end_ns=(short_new_request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.log_spans(
        exp_archive_now,
        [
            create_test_span(
                "tr-now-old",
                span_id=211,
                start_ns=now_old_request_time * 1_000_000,
                end_ns=(now_old_request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.log_spans(
        exp_archive_now,
        [
            create_test_span(
                "tr-now-new",
                span_id=212,
                start_ns=now_new_request_time * 1_000_000,
                end_ns=(now_new_request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="30d",
            now_millis=now_millis,
        )

    assert archived == 2
    assert store.get_trace_info("tr-short-old").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.ARCHIVE_REPO.value
    )
    assert store.get_trace_info("tr-now-old").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.ARCHIVE_REPO.value
    )
    assert store.get_trace_info("tr-short-new").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )
    assert store.get_trace_info("tr-now-new").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )
    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_archive_now).tags


def test_archive_traces_skips_regular_pass_when_archive_now_covers_retention(
    store: SqlAlchemyStore, monkeypatch
):
    now_millis = 20 * 24 * 60 * 60 * 1000
    day_millis = 24 * 60 * 60 * 1000
    exp_id = store.create_experiment("archive-now-covers-retention")
    find_calls = []

    store.set_experiment_tag(
        exp_id,
        ExperimentTag(
            TraceExperimentTagKey.ARCHIVAL_RETENTION,
            json.dumps({"type": "duration", "value": "7d"}),
        ),
    )
    store.set_experiment_tag(
        exp_id,
        ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({"older_than": "1d"})),
    )

    def _capture_find_archivable_trace_candidates_for_experiments(
        *, session, experiment_ids, max_timestamp_millis, limit
    ):
        find_calls.append((tuple(experiment_ids), max_timestamp_millis, limit))
        return []

    monkeypatch.setattr(
        store.trace_store,
        "_find_archivable_trace_candidates_for_experiments",
        _capture_find_archivable_trace_candidates_for_experiments,
    )

    archived = _archive_traces(
        store,
        default_trace_archival_location="s3://archive/default",
        default_retention="30d",
        now_millis=now_millis,
    )

    assert archived == 0
    assert ((exp_id,), now_millis - day_millis, 100) in find_calls
    assert all(
        exp_id not in experiment_ids or max_timestamp_millis != now_millis - 7 * day_millis
        for experiment_ids, max_timestamp_millis, _ in find_calls
    )


def test_archive_traces_keeps_oldest_archive_now_candidates_when_bounded(
    store: SqlAlchemyStore, monkeypatch
):
    exp_older = store.create_experiment("archive-now-bounded-older")
    exp_newer = store.create_experiment("archive-now-bounded-newer")
    archived_trace_ids = []

    for exp_id in (exp_older, exp_newer):
        store.set_experiment_tag(
            exp_id,
            ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({})),
        )

    grouped_candidates = [
        _TraceArchiveCandidate(
            trace_id="tr-oldest",
            experiment_id=exp_newer,
            timestamp_ms=10,
        ),
        _TraceArchiveCandidate(
            trace_id="tr-second-oldest",
            experiment_id=exp_older,
            timestamp_ms=20,
        ),
        _TraceArchiveCandidate(
            trace_id="tr-third-oldest",
            experiment_id=exp_newer,
            timestamp_ms=30,
        ),
        _TraceArchiveCandidate(
            trace_id="tr-fourth-oldest",
            experiment_id=exp_older,
            timestamp_ms=40,
        ),
    ]

    def _capture_find_archivable_trace_candidates_for_experiments(
        *, session, experiment_ids, max_timestamp_millis, limit
    ):
        assert experiment_ids == [exp_older, exp_newer]
        assert max_timestamp_millis is None
        assert limit == 2
        return grouped_candidates

    def _capture_archive_trace_candidate(*, trace_id, resolved_trace_archival_location):
        archived_trace_ids.append(trace_id)
        return True

    monkeypatch.setattr(
        store.trace_store,
        "_find_archivable_trace_candidates_for_experiments",
        _capture_find_archivable_trace_candidates_for_experiments,
    )
    monkeypatch.setattr(
        store.trace_store,
        "_archive_trace_candidate",
        _capture_archive_trace_candidate,
    )

    archived = _archive_traces(
        store=store,
        default_trace_archival_location="s3://archive/default",
        default_retention="30d",
        max_traces_per_pass=2,
    )

    assert archived == 2
    assert archived_trace_ids == ["tr-oldest", "tr-second-oldest"]


def test_archive_traces_groups_regular_candidate_queries_by_shared_cutoff(
    store: SqlAlchemyStore, monkeypatch
):
    now_millis = 20 * 24 * 60 * 60 * 1000
    exp_first = store.create_experiment("archive-regular-grouped-first")
    exp_second = store.create_experiment("archive-regular-grouped-second")
    find_calls = []

    def _capture_find_archivable_trace_candidates_for_experiments(
        *, session, experiment_ids, max_timestamp_millis, limit
    ):
        find_calls.append((tuple(experiment_ids), max_timestamp_millis, limit))
        return []

    monkeypatch.setattr(
        store.trace_store,
        "_find_archivable_trace_candidates_for_experiments",
        _capture_find_archivable_trace_candidates_for_experiments,
    )

    archived = _archive_traces(
        store,
        default_trace_archival_location="s3://archive/default",
        default_retention="30d",
        now_millis=now_millis,
    )

    assert archived == 0
    assert len(find_calls) == 1
    experiment_ids, max_timestamp_millis, limit = find_calls[0]
    assert set(experiment_ids) == {"0", exp_first, exp_second}
    assert max_timestamp_millis == now_millis - 30 * 24 * 60 * 60 * 1000
    assert limit == 100


def test_archive_traces_chunks_large_experiment_groups_and_keeps_oldest_candidates(
    store: SqlAlchemyStore, monkeypatch
):
    monkeypatch.setattr(sqlalchemy_store_module, "_TRACE_ARCHIVAL_EXPERIMENT_ID_CHUNK_SIZE", 2)

    now_millis = 40 * 24 * 60 * 60 * 1000
    exp_recent = store.create_experiment("archive-chunked-recent")
    exp_oldest = store.create_experiment("archive-chunked-oldest")
    exp_second_oldest = store.create_experiment("archive-chunked-second-oldest")

    trace_configs = [
        (exp_recent, "tr-chunked-recent", now_millis - 3 * 24 * 60 * 60 * 1000, 811),
        (exp_oldest, "tr-chunked-oldest", now_millis - 5 * 24 * 60 * 60 * 1000, 812),
        (
            exp_second_oldest,
            "tr-chunked-second-oldest",
            now_millis - 4 * 24 * 60 * 60 * 1000,
            813,
        ),
    ]
    for exp_id, trace_id, request_time, span_id in trace_configs:
        _create_trace(store, trace_id, exp_id, request_time=request_time)
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    span_id=span_id,
                    start_ns=request_time * 1_000_000,
                    end_ns=(request_time + 1_000) * 1_000_000,
                )
            ],
        )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="1d",
            max_traces_per_pass=2,
            now_millis=now_millis,
        )

    assert archived == 2
    assert store.get_trace_info("tr-chunked-oldest").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.ARCHIVE_REPO.value
    )
    assert store.get_trace_info("tr-chunked-second-oldest").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.ARCHIVE_REPO.value
    )
    assert store.get_trace_info("tr-chunked-recent").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )


def test_archive_traces_keeps_regular_pass_when_archive_now_is_narrower(
    store: SqlAlchemyStore,
):
    day_millis = 24 * 60 * 60 * 1000
    now_millis = 60 * day_millis
    exp_id = store.create_experiment("archive-now-narrower-than-retention")
    archive_now_trace_time = now_millis - 40 * day_millis
    retention_trace_time = now_millis - 10 * day_millis
    recent_trace_time = now_millis - 2 * day_millis

    store.set_experiment_tag(
        exp_id,
        ExperimentTag(
            TraceExperimentTagKey.ARCHIVAL_RETENTION,
            json.dumps({"type": "duration", "value": "7d"}),
        ),
    )
    store.set_experiment_tag(
        exp_id,
        ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({"older_than": "30d"})),
    )

    for trace_id, request_time in (
        ("tr-now-priority", archive_now_trace_time),
        ("tr-now-retention", retention_trace_time),
        ("tr-now-recent", recent_trace_time),
    ):
        _create_trace(store, trace_id, exp_id, request_time=request_time)
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    span_id=request_time,
                    start_ns=request_time * 1_000_000,
                    end_ns=(request_time + 1_000) * 1_000_000,
                )
            ],
        )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="30d",
            now_millis=now_millis,
        )

    assert archived == 2
    assert store.get_trace_info("tr-now-priority").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.ARCHIVE_REPO.value
    )
    assert store.get_trace_info("tr-now-retention").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.ARCHIVE_REPO.value
    )
    assert store.get_trace_info("tr-now-recent").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )
    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_id).tags


def test_archive_traces_queries_all_archive_now_groups_before_selecting_bounded_batch(
    store: SqlAlchemyStore,
):
    exp_first = store.create_experiment("archive-now-first-group")
    exp_second = store.create_experiment("archive-now-second-group")
    for experiment_id, older_than in ((exp_first, "1d"), (exp_second, "2d")):
        store.set_experiment_tag(
            experiment_id,
            ExperimentTag(
                TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({"older_than": older_than})
            ),
        )

    first_candidate = sqlalchemy_store_module._TraceArchiveCandidate(
        trace_id="tr-archive-now-newer",
        experiment_id=exp_first,
        timestamp_ms=10,
    )
    second_candidate = sqlalchemy_store_module._TraceArchiveCandidate(
        trace_id="tr-archive-now-older",
        experiment_id=exp_second,
        timestamp_ms=1,
    )
    archived_trace_ids = []

    def record_archive_candidate(*, trace_id, resolved_trace_archival_location):
        archived_trace_ids.append(trace_id)
        return True

    with (
        mock.patch.object(
            store.trace_store,
            "_find_archivable_trace_candidates_for_experiments",
            side_effect=[[first_candidate], [second_candidate]],
        ) as mock_find_candidates,
        mock.patch.object(
            store.trace_store, "_archive_trace_candidate", side_effect=record_archive_candidate
        ) as mock_archive_candidate,
    ):
        archived = _archive_traces(
            store,
            default_trace_archival_location="file:///unused-archive-root",
            default_retention="30d",
            max_traces_per_pass=1,
            now_millis=40 * 24 * 60 * 60 * 1000,
        )

    assert archived == 1
    assert mock_find_candidates.call_count == 2
    assert archived_trace_ids == ["tr-archive-now-older"]
    mock_archive_candidate.assert_called_once()


def test_archive_traces_queries_all_regular_groups_before_selecting_bounded_batch(
    store: SqlAlchemyStore,
):
    exp_first = store.create_experiment("archive-regular-first-group")
    exp_second = store.create_experiment("archive-regular-second-group")
    for experiment_id, retention in ((exp_first, "1d"), (exp_second, "2d")):
        store.set_experiment_tag(
            experiment_id,
            ExperimentTag(
                TraceExperimentTagKey.ARCHIVAL_RETENTION,
                json.dumps({"type": "duration", "value": retention}),
            ),
        )

    first_candidate = sqlalchemy_store_module._TraceArchiveCandidate(
        trace_id="tr-regular-newer",
        experiment_id=exp_first,
        timestamp_ms=10,
    )
    second_candidate = sqlalchemy_store_module._TraceArchiveCandidate(
        trace_id="tr-regular-older",
        experiment_id=exp_second,
        timestamp_ms=1,
    )
    archived_trace_ids = []
    queried_experiment_ids = []

    def record_archive_candidate(*, trace_id, resolved_trace_archival_location):
        archived_trace_ids.append(trace_id)
        return True

    def find_candidates(*, experiment_ids, session, max_timestamp_millis, limit):
        queried_experiment_ids.append(tuple(experiment_ids))
        if experiment_ids == [exp_first]:
            return [first_candidate]
        if experiment_ids == [exp_second]:
            return [second_candidate]
        return []

    with (
        mock.patch.object(
            store.trace_store,
            "_find_archivable_trace_candidates_for_experiments",
            side_effect=find_candidates,
        ) as mock_find_candidates,
        mock.patch.object(
            store.trace_store, "_archive_trace_candidate", side_effect=record_archive_candidate
        ) as mock_archive_candidate,
    ):
        archived = _archive_traces(
            store,
            default_trace_archival_location="file:///unused-archive-root",
            default_retention="30d",
            max_traces_per_pass=1,
            now_millis=40 * 24 * 60 * 60 * 1000,
        )

    assert archived == 1
    assert (exp_first,) in queried_experiment_ids
    assert (exp_second,) in queried_experiment_ids
    assert mock_find_candidates.call_count >= 2
    assert archived_trace_ids == ["tr-regular-older"]
    mock_archive_candidate.assert_called_once()


def test_archive_traces_respects_workspace_trace_archival_location_overrides(
    store: SqlAlchemyStore, workspaces_enabled: bool
):
    if not workspaces_enabled:
        pytest.skip("Workspace root override behavior only applies when workspaces are enabled.")

    workspace_store = store._get_workspace_provider_instance()
    exp_id = store.create_experiment("archive-workspace-override")
    now_millis = 30 * 24 * 60 * 60 * 1000
    old_request_time = now_millis - 2 * 24 * 60 * 60 * 1000  # 2 days old
    new_request_time = now_millis - 12 * 60 * 60 * 1000  # 12 hours old

    with TempDir() as tmp:
        server_archive_root = Path(tmp.path("server-archive"))
        workspace_artifact_root = Path(tmp.path("workspace-artifacts"))
        workspace_archive_root = Path(tmp.path("workspace-archive"))
        server_archive_root.mkdir()
        workspace_artifact_root.mkdir()
        workspace_archive_root.mkdir()
        workspace_store.update_workspace(
            Workspace(
                name=DEFAULT_WORKSPACE_NAME,
                default_artifact_root=workspace_artifact_root.as_uri(),
                trace_archival_location=workspace_archive_root.as_uri(),
            )
        )

        _create_trace(
            store,
            "tr-workspace-old",
            exp_id,
            request_time=old_request_time,
        )
        _create_trace(
            store,
            "tr-workspace-new",
            exp_id,
            request_time=new_request_time,
        )
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    "tr-workspace-old",
                    span_id=311,
                    start_ns=old_request_time * 1_000_000,
                    end_ns=(old_request_time + 1_000) * 1_000_000,
                )
            ],
        )
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    "tr-workspace-new",
                    span_id=312,
                    start_ns=new_request_time * 1_000_000,
                    end_ns=(new_request_time + 1_000) * 1_000_000,
                )
            ],
        )

        archived = _archive_traces(
            store,
            default_trace_archival_location=server_archive_root.as_uri(),
            default_retention="1d",
            now_millis=now_millis,
        )

        assert archived == 1
        archived_trace_info = store.get_trace_info("tr-workspace-old")
        expected_workspace_archive_uri = append_to_uri_path(
            workspace_archive_root.as_uri(),
            exp_id,
            SqlAlchemyStore.TRACE_FOLDER_NAME,
            "tr-workspace-old",
            SqlAlchemyStore.ARTIFACTS_FOLDER_NAME,
        )
        assert archived_trace_info.tags[TraceTagKey.ARCHIVE_LOCATION] == (
            expected_workspace_archive_uri
        )
        assert (
            workspace_archive_root
            / exp_id
            / SqlAlchemyStore.TRACE_FOLDER_NAME
            / "tr-workspace-old"
            / SqlAlchemyStore.ARTIFACTS_FOLDER_NAME
            / "traces.pb"
        ).is_file()
        assert not (
            workspace_artifact_root
            / exp_id
            / SqlAlchemyStore.TRACE_FOLDER_NAME
            / "tr-workspace-old"
            / SqlAlchemyStore.ARTIFACTS_FOLDER_NAME
            / "traces.pb"
        ).exists()
        assert not (
            server_archive_root
            / WORKSPACES_DIR_NAME
            / DEFAULT_WORKSPACE_NAME
            / exp_id
            / SqlAlchemyStore.TRACE_FOLDER_NAME
            / "tr-workspace-old"
            / SqlAlchemyStore.ARTIFACTS_FOLDER_NAME
            / "traces.pb"
        ).exists()

    assert store.get_trace_info("tr-workspace-new").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )


def test_archive_traces_respects_workspace_trace_archival_retention(
    store: SqlAlchemyStore, workspaces_enabled: bool
):
    if not workspaces_enabled:
        pytest.skip("Workspace retention behavior only applies when workspaces are enabled.")

    workspace_store = store._get_workspace_provider_instance()
    workspace_store.update_workspace(
        Workspace(name=DEFAULT_WORKSPACE_NAME, trace_archival_retention="1d")
    )
    exp_id = store.create_experiment("archive-workspace-retention")
    now_millis = 35 * 24 * 60 * 60 * 1000
    old_request_time = now_millis - 2 * 24 * 60 * 60 * 1000  # 2 days old
    new_request_time = now_millis - 12 * 60 * 60 * 1000  # 12 hours old

    _create_trace(store, "tr-workspace-retention-old", exp_id, request_time=old_request_time)
    _create_trace(store, "tr-workspace-retention-new", exp_id, request_time=new_request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                "tr-workspace-retention-old",
                span_id=321,
                start_ns=old_request_time * 1_000_000,
                end_ns=(old_request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.log_spans(
        exp_id,
        [
            create_test_span(
                "tr-workspace-retention-new",
                span_id=322,
                start_ns=new_request_time * 1_000_000,
                end_ns=(new_request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="30d",
            now_millis=now_millis,
        )

    assert archived == 1
    assert store.get_trace_info("tr-workspace-retention-old").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.ARCHIVE_REPO.value
    )
    assert store.get_trace_info("tr-workspace-retention-new").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )


def test_archive_traces_respects_workspace_retention_long_retention_allowlist(
    store: SqlAlchemyStore, workspaces_enabled: bool
):
    if not workspaces_enabled:
        pytest.skip("Workspace retention behavior only applies when workspaces are enabled.")

    workspace_store = store._get_workspace_provider_instance()
    workspace_store.update_workspace(
        Workspace(name=DEFAULT_WORKSPACE_NAME, trace_archival_retention="30d")
    )
    exp_allowlisted = store.create_experiment("archive-workspace-allowlisted")
    exp_not_allowlisted = store.create_experiment("archive-workspace-not-allowlisted")
    now_millis = 180 * 24 * 60 * 60 * 1000
    request_time = now_millis - 45 * 24 * 60 * 60 * 1000  # 45 days old

    for exp_id in (exp_allowlisted, exp_not_allowlisted):
        store.set_experiment_tag(
            exp_id,
            ExperimentTag(
                TraceExperimentTagKey.ARCHIVAL_RETENTION,
                json.dumps({"type": "duration", "value": "90d"}),
            ),
        )

    _create_trace(store, "tr-workspace-allowlisted", exp_allowlisted, request_time=request_time)
    _create_trace(
        store,
        "tr-workspace-not-allowlisted",
        exp_not_allowlisted,
        request_time=request_time,
    )
    store.log_spans(
        exp_allowlisted,
        [
            create_test_span(
                "tr-workspace-allowlisted",
                span_id=331,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.log_spans(
        exp_not_allowlisted,
        [
            create_test_span(
                "tr-workspace-not-allowlisted",
                span_id=332,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="120d",
            long_retention_allowlist={exp_allowlisted},
            now_millis=now_millis,
        )

    assert archived == 1
    assert store.get_trace_info("tr-workspace-allowlisted").tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )
    assert (
        store.get_trace_info("tr-workspace-not-allowlisted").tags[TraceTagKey.SPANS_LOCATION]
        == SpansLocation.ARCHIVE_REPO.value
    )


def test_archive_traces_noops_when_candidate_becomes_stale(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-stale-candidate")
    trace_id = "tr-stale-candidate"
    now_millis = 40 * 24 * 60 * 60 * 1000
    _create_trace(store, trace_id, exp_id, request_time=now_millis - 2 * 24 * 60 * 60 * 1000)
    store.log_spans(exp_id, [create_test_span(trace_id, span_id=411)])

    from mlflow.store.artifact.artifact_repo import ArtifactRepository

    original_upload_archived_trace_data_bytes = ArtifactRepository.upload_archived_trace_data_bytes

    def upload_bytes_and_mutate(self, data):
        original_upload_archived_trace_data_bytes(self, data)
        store.log_spans(exp_id, [create_test_span(trace_id, span_id=412)])

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archive_payload_path = (
            archive_root
            / exp_id
            / SqlAlchemyStore.TRACE_FOLDER_NAME
            / trace_id
            / SqlAlchemyStore.ARTIFACTS_FOLDER_NAME
            / "traces.pb"
        )
        with mock.patch.object(
            ArtifactRepository, "upload_archived_trace_data_bytes", new=upload_bytes_and_mutate
        ):
            archived = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
        assert not archive_payload_path.exists()

    assert archived == 0
    assert store.get_trace_info(trace_id).tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )
    with store.ManagedSessionMaker() as session:
        contents = (
            session
            .query(SqlSpan.content)
            .filter(SqlSpan.trace_id == trace_id)
            .order_by(SqlSpan.span_id.asc())
            .all()
        )
        assert all(content for (content,) in contents)


def test_log_spans_rejects_archived_trace(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-reject-log-spans")
    trace_id = "tr-archive-reject-log-spans"
    now_millis = 42 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=421,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="1d",
            now_millis=now_millis,
        )

        assert archived == 1
        archived_trace_info = store.get_trace_info(trace_id)
        assert (
            archived_trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
        )
        archived_trace = store.get_trace(trace_id)

        with pytest.raises(
            MlflowException, match=f"Cannot log spans to archived traces: '{trace_id}'"
        ) as exc_info:
            store.log_spans(
                exp_id,
                [
                    create_test_span(
                        trace_id,
                        span_id=422,
                        start_ns=(request_time + 2_000) * 1_000_000,
                        end_ns=(request_time + 3_000) * 1_000_000,
                    )
                ],
            )

        assert exc_info.value.error_code == ErrorCode.Name(INVALID_STATE)
        trace_info = store.get_trace_info(trace_id)
        assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
        assert (
            trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]
            == archived_trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]
        )
        assert [span.span_id for span in store.get_trace(trace_id).data.spans] == [
            span.span_id for span in archived_trace.data.spans
        ]
        with store.ManagedSessionMaker() as session:
            contents = (
                session
                .query(SqlSpan.content)
                .filter(SqlSpan.trace_id == trace_id)
                .order_by(SqlSpan.span_id.asc())
                .all()
            )
            assert contents == [("",)]


def test_archive_traces_continues_after_upload_failure_and_cleans_up_completed_archive_now_requests(
    store: SqlAlchemyStore,
):
    exp_fail = store.create_experiment("archive-upload-failure")
    exp_success = store.create_experiment("archive-upload-success")
    fail_trace_id = "tr-upload-failure"
    success_trace_id = "tr-upload-success"
    now_millis = 45 * 24 * 60 * 60 * 1000
    fail_request_time = now_millis - 3 * 24 * 60 * 60 * 1000
    success_request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    for exp_id in (exp_fail, exp_success):
        store.set_experiment_tag(
            exp_id,
            ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({})),
        )

    _create_trace(store, fail_trace_id, exp_fail, request_time=fail_request_time)
    _create_trace(store, success_trace_id, exp_success, request_time=success_request_time)
    store.log_spans(
        exp_fail,
        [
            create_test_span(
                fail_trace_id,
                span_id=711,
                start_ns=fail_request_time * 1_000_000,
                end_ns=(fail_request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.log_spans(
        exp_success,
        [
            create_test_span(
                success_trace_id,
                span_id=712,
                start_ns=success_request_time * 1_000_000,
                end_ns=(success_request_time + 1_000) * 1_000_000,
            )
        ],
    )

    from mlflow.store.artifact.artifact_repo import ArtifactRepository

    original_upload_archived_trace_data_bytes = ArtifactRepository.upload_archived_trace_data_bytes
    call_count = [0]

    def upload_bytes_with_failure(self, data):
        call_count[0] += 1
        if call_count[0] == 1:
            raise RuntimeError("simulated archive upload failure")
        return original_upload_archived_trace_data_bytes(self, data)

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        with mock.patch.object(
            ArtifactRepository,
            "upload_archived_trace_data_bytes",
            new=upload_bytes_with_failure,
        ):
            archived = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="365d",
                now_millis=now_millis,
            )

    assert archived == 1
    assert store.get_trace_info(fail_trace_id).tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )
    assert store.get_trace_info(success_trace_id).tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.ARCHIVE_REPO.value
    )
    assert TraceExperimentTagKey.ARCHIVE_NOW in store.get_experiment(exp_fail).tags
    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_success).tags


def test_archive_traces_keeps_new_archive_now_request_added_mid_pass(
    store: SqlAlchemyStore, monkeypatch
):
    now_millis = 62 * 24 * 60 * 60 * 1000
    exp_id = store.create_experiment("archive-now-tag-replaced-mid-pass")
    original_request = json.dumps({"older_than": "30d"})
    replacement_request = json.dumps({"older_than": "1h"})
    archived_trace_ids = []

    store.set_experiment_tag(
        exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, original_request)
    )

    def _find_candidates(*, session, experiment_ids, max_timestamp_millis, limit):
        if exp_id in experiment_ids:
            return [
                _TraceArchiveCandidate(
                    trace_id="tr-replaced-request",
                    experiment_id=exp_id,
                    timestamp_ms=1,
                )
            ]
        return []

    def _archive_candidate(*, trace_id, resolved_trace_archival_location):
        archived_trace_ids.append(trace_id)
        store.set_experiment_tag(
            exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, replacement_request)
        )
        return True

    monkeypatch.setattr(
        store.trace_store,
        "_find_archivable_trace_candidates_for_experiments",
        _find_candidates,
    )
    monkeypatch.setattr(store.trace_store, "_archive_trace_candidate", _archive_candidate)
    monkeypatch.setattr(store.trace_store, "_get_archive_now_remaining_state", lambda **_: "done")

    archived = _archive_traces(
        store,
        default_trace_archival_location="file:///unused-archive-root",
        default_retention="365d",
        max_traces_per_pass=1,
        now_millis=now_millis,
    )

    assert archived == 1
    assert archived_trace_ids == ["tr-replaced-request"]
    assert (
        store.get_experiment(exp_id).tags[TraceExperimentTagKey.ARCHIVE_NOW] == replacement_request
    )


@pytest.mark.parametrize("invalid_content", ["not-json", "[]"], ids=["invalid-json", "wrong-shape"])
def test_archive_traces_marks_malformed_traces_and_excludes_retries(
    store: SqlAlchemyStore, invalid_content: str
):
    exp_id = store.create_experiment("archive-malformed-trace")
    trace_id = "tr-malformed"
    now_millis = 50 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=now_millis - 2 * 24 * 60 * 60 * 1000)
    store.log_spans(exp_id, [create_test_span(trace_id, span_id=511)])
    store.set_experiment_tag(
        exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({}))
    )

    with store.ManagedSessionMaker() as session:
        (
            session
            .query(SqlSpan)
            .filter(SqlSpan.trace_id == trace_id)
            .update({SqlSpan.content: invalid_content}, synchronize_session=False)
        )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="365d",
            now_millis=now_millis,
        )
        archived_again = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="365d",
            now_millis=now_millis,
        )

    assert archived == 0
    assert archived_again == 0
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value
    assert trace_info.tags[TraceTagKey.ARCHIVAL_FAILURE] == (
        TraceArchivalFailureReason.MALFORMED_TRACE.value
    )
    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_id).tags


def test_archive_traces_marks_serializer_failures_as_malformed_and_excludes_retries(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-serializer-malformed-trace")
    trace_id = "tr-serializer-malformed"
    now_millis = 55 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=now_millis - 2 * 24 * 60 * 60 * 1000)
    store.log_spans(exp_id, [create_test_span(trace_id, span_id=561)])
    store.set_experiment_tag(
        exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({}))
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        with mock.patch(
            "mlflow.store.tracing.sqlalchemy_store.spans_to_traces_data_pb",
            side_effect=MlflowException.invalid_parameter_value("simulated malformed trace"),
        ):
            archived = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="365d",
                now_millis=now_millis,
            )
            archived_again = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="365d",
                now_millis=now_millis,
            )

    assert archived == 0
    assert archived_again == 0
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value
    assert trace_info.tags[TraceTagKey.ARCHIVAL_FAILURE] == (
        TraceArchivalFailureReason.MALFORMED_TRACE.value
    )
    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_id).tags


def test_archive_traces_clears_archive_now_when_only_unmarked_non_archivable_traces_remain(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-now-terminal-non-archivable")
    trace_id = "tr-terminal-non-archivable"
    now_millis = 58 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=now_millis - 2 * 24 * 60 * 60 * 1000)
    store.set_experiment_tag(
        exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({}))
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        with mock.patch.object(sqlalchemy_store_module._logger, "warning") as mock_warning:
            archived = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="365d",
                now_millis=now_millis,
            )

    assert archived == 0
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags.get(TraceTagKey.SPANS_LOCATION) is None
    assert TraceTagKey.ARCHIVAL_FAILURE not in trace_info.tags
    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_id).tags
    mock_warning.assert_called_once_with(
        "Clearing archive-now request %r on experiment %s. Some matching traces "
        "still remain in the tracking store but are not currently archivable "
        "and are not marked with an archival failure.",
        "{}",
        exp_id,
    )


def test_archive_traces_raises_unexpected_deserialization_errors(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-unexpected-deserialize-error")
    trace_id = "tr-unexpected-deserialize-error"
    now_millis = 59 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=581,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.set_experiment_tag(
        exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({}))
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        with mock.patch.object(
            store.trace_store,
            "_serialize_trace_archival_span_rows_to_pb",
            side_effect=RuntimeError("simulated unexpected serialize failure"),
        ):
            with pytest.raises(RuntimeError, match="simulated unexpected serialize failure"):
                _archive_traces(
                    store,
                    default_trace_archival_location=archive_root.as_uri(),
                    default_retention="365d",
                    now_millis=now_millis,
                )

    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value
    assert TraceTagKey.ARCHIVAL_FAILURE not in trace_info.tags
    assert TraceExperimentTagKey.ARCHIVE_NOW in store.get_experiment(exp_id).tags


@pytest.mark.parametrize(
    "error",
    [
        MlflowException("simulated retryable archival failure"),
        OSError("simulated storage error"),
    ],
    ids=["mlflow-error", "os-error"],
)
def test_archive_traces_leaves_retryable_errors_retryable(store: SqlAlchemyStore, error: Exception):
    exp_id = store.create_experiment("archive-retryable-mlflow-error")
    trace_id = "tr-retryable-mlflow-error"
    now_millis = 60 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=582,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.set_experiment_tag(
        exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({}))
    )

    with TempDir() as tmp:
        from mlflow.store.artifact.artifact_repo import ArtifactRepository

        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        with mock.patch.object(
            ArtifactRepository,
            "upload_archived_trace_data_bytes",
            side_effect=error,
        ):
            archived = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="365d",
                now_millis=now_millis,
            )

        assert archived == 0
        assert TraceExperimentTagKey.ARCHIVE_NOW in store.get_experiment(exp_id).tags

        archived_again = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="365d",
            now_millis=now_millis,
        )

    assert archived_again == 1
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
    assert TraceTagKey.ARCHIVAL_FAILURE not in trace_info.tags
    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_id).tags


def test_archive_traces_leaves_sqlalchemy_errors_retryable(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-retryable-sqlalchemy-error")
    trace_id = "tr-retryable-sqlalchemy-error"
    now_millis = 61 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=583,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.set_experiment_tag(
        exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({}))
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        with mock.patch.object(
            store.trace_store,
            "_load_trace_archival_data",
            side_effect=SQLAlchemyError("simulated retryable db failure"),
        ):
            archived = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="365d",
                now_millis=now_millis,
            )

        assert archived == 0
        assert TraceExperimentTagKey.ARCHIVE_NOW in store.get_experiment(exp_id).tags

        archived_again = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="365d",
            now_millis=now_millis,
        )

    assert archived_again == 1
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
    assert TraceTagKey.ARCHIVAL_FAILURE not in trace_info.tags
    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_id).tags


def test_archive_traces_keeps_archive_now_when_matching_traces_are_transiently_blocked(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-now-transiently-blocked")
    now_millis = 60 * 24 * 60 * 60 * 1000
    archivable_trace_id = "tr-now-archivable"
    in_progress_trace_id = "tr-now-in-progress"
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000  # 2 days old

    store.set_experiment_tag(
        exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({}))
    )
    _create_trace(store, archivable_trace_id, exp_id, request_time=request_time)
    _create_trace(
        store,
        in_progress_trace_id,
        exp_id,
        request_time=request_time,
        state=TraceState.IN_PROGRESS,
    )
    store.log_spans(
        exp_id,
        [
            create_test_span(
                archivable_trace_id,
                span_id=611,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="365d",
            now_millis=now_millis,
        )

    assert archived == 1
    assert store.get_trace_info(archivable_trace_id).tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.ARCHIVE_REPO.value
    )
    assert TraceExperimentTagKey.ARCHIVE_NOW in store.get_experiment(exp_id).tags


def test_log_spans_then_start_trace_advances_db_payload_generation(store: SqlAlchemyStore):
    """
    A stale archival snapshot taken after log_spans() must lose once start_trace() updates the
    same DB-backed trace and advances its db_payload_generation.
    """
    experiment_id = store.create_experiment("test_log_spans_then_start_trace_db_payload_generation")
    trace_id = f"tr-{uuid.uuid4().hex}"

    span = create_test_span(
        trace_id=trace_id,
        name="test_span",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
        trace_num=12345,
    )
    store.log_spans(experiment_id, [span])
    snapshot = store.trace_store._load_trace_archival_data(trace_id)
    assert snapshot is not None
    _, db_payload_generation, _ = snapshot
    assert db_payload_generation == 1

    trace_info_for_start = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        tags={"custom_tag": "value"},
        trace_metadata={"source": "test"},
    )
    store.start_trace(trace_info_for_start)

    with store.ManagedSessionMaker() as session:
        sql_trace_info = (
            session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        )
        assert sql_trace_info.db_payload_generation == 2

    assert not store.trace_store._finalize_archived_trace(
        trace_id=trace_id,
        artifact_uri="file:///unused-archive-root",
        db_payload_generation=db_payload_generation,
    )
    assert store.get_trace_info(trace_id).tags[TraceTagKey.SPANS_LOCATION] == (
        SpansLocation.TRACKING_STORE.value
    )


def test_log_spans_then_start_trace_rejects_archived_trace(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_preserve_archived_trace_tags")
    trace_id = f"tr-{uuid.uuid4().hex}"
    archive_location = "s3://bucket/archive/traces.pb"

    span = create_test_span(
        trace_id=trace_id,
        name="test_span",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
        trace_num=12345,
    )
    store.log_spans(experiment_id, [span])
    store.set_trace_tag(trace_id, TraceTagKey.SPANS_LOCATION, SpansLocation.ARCHIVE_REPO.value)
    store.set_trace_tag(trace_id, TraceTagKey.ARCHIVE_LOCATION, archive_location)

    trace_info_for_start = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        tags={"custom_tag": "value"},
        trace_metadata={"source": "test"},
    )
    with pytest.raises(
        MlflowException, match=f"Cannot update traces that are no longer DB-backed: '{trace_id}'"
    ) as exc_info:
        store.start_trace(trace_info_for_start)

    assert exc_info.value.error_code == ErrorCode.Name(INVALID_STATE)
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
    assert trace_info.tags[TraceTagKey.ARCHIVE_LOCATION] == archive_location


def test_advance_db_payload_generations_reports_deleted_traces(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_deleted_db_payload_generation_bump")
    trace_id = f"tr-{uuid.uuid4().hex}"

    _create_trace(store, trace_id, experiment_id, request_time=1_000)
    store.delete_traces(experiment_id=experiment_id, trace_ids=[trace_id])

    with store.ManagedSessionMaker() as session:
        with pytest.raises(
            MlflowException,
            match=f"Cannot log spans to traces that no longer exist: '{trace_id}'",
        ) as exc_info:
            store.trace_store._advance_db_payload_generations_for_db_span_writes(
                session, [trace_id]
            )

    assert exc_info.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


def test_log_spans_then_start_trace_reports_deleted_conflicting_trace(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_start_trace_deleted_conflicting_trace")
    trace_id = f"tr-{uuid.uuid4().hex}"

    span = create_test_span(
        trace_id=trace_id,
        name="test_span",
        span_id=111,
        status=trace_api.StatusCode.OK,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
        trace_num=12345,
    )
    store.log_spans(experiment_id, [span])

    trace_info_for_start = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        tags={"custom_tag": "value"},
        trace_metadata={"source": "test"},
    )

    original_trace_query = store.trace_store._trace_query

    class DeletingQuery:
        def __init__(self, query):
            self._query = query

        def filter(self, *args, **kwargs):
            self._query = self._query.filter(*args, **kwargs)
            return self

        def one_or_none(self):
            with mock.patch.object(store.trace_store, "_trace_query", original_trace_query):
                store.delete_traces(experiment_id=experiment_id, trace_ids=[trace_id])
            return self._query.one_or_none()

    def deleting_trace_query(session, for_update_or_delete=False, workspace=None):
        query = original_trace_query(
            session,
            for_update_or_delete=for_update_or_delete,
            workspace=workspace,
        )
        if for_update_or_delete:
            return DeletingQuery(query)
        return query

    with mock.patch.object(store.trace_store, "_trace_query", side_effect=deleting_trace_query):
        with pytest.raises(
            MlflowException,
            match=f"Trace with ID '{trace_id}' no longer exists.",
        ) as exc_info:
            store.start_trace(trace_info_for_start)

    assert exc_info.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


def test_log_spans_then_start_trace_uses_locking_reread(store: SqlAlchemyStore):
    experiment_id = store.create_experiment("test_start_trace_locking_reread")
    trace_id = f"tr-{uuid.uuid4().hex}"

    store.log_spans(
        experiment_id,
        [
            create_test_span(
                trace_id=trace_id,
                name="llm_call",
                span_id=111,
                status=trace_api.StatusCode.OK,
                start_ns=1_000_000_000,
                end_ns=2_000_000_000,
                trace_num=12345,
            )
        ],
    )

    trace_info_for_start = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=1000,
        execution_duration=1000,
        state=TraceState.OK,
        tags={"custom_tag": "value"},
        trace_metadata={"source": "test"},
    )

    original_trace_query = store.trace_store._trace_query
    seen_locking_calls = []

    def tracked_trace_query(session, for_update_or_delete=False, workspace=None):
        seen_locking_calls.append(for_update_or_delete)
        return original_trace_query(
            session,
            for_update_or_delete=for_update_or_delete,
            workspace=workspace,
        )

    with mock.patch.object(store.trace_store, "_trace_query", side_effect=tracked_trace_query):
        store.start_trace(trace_info_for_start)

    assert True in seen_locking_calls


@pytest.mark.skipif(
    mlflow.get_tracking_uri().startswith("mysql"),
    reason="MySQL does not support concurrent log_spans calls for now",
)
def test_finalize_archived_trace_rejects_stale_snapshot_generation(store: SqlAlchemyStore):
    """
    Finalization must reject an archival snapshot when a later DB-backed write advances the same
    db_payload_generation before finalize runs.
    """
    exp_id = store.create_experiment("archive-stale-generation")
    trace_id = "tr-stale-generation"
    request_time = 40 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    with store.ManagedSessionMaker() as session:
        sql_trace_info = (
            session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        )
        assert sql_trace_info.db_payload_generation == 0

    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=411,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )
    with store.ManagedSessionMaker() as session:
        (
            session
            .query(SqlTraceInfo)
            .filter(SqlTraceInfo.request_id == trace_id)
            .update({SqlTraceInfo.db_payload_generation: 0}, synchronize_session=False)
        )

    snapshot = store.trace_store._load_trace_archival_data(trace_id)
    assert snapshot is not None
    _, db_payload_generation, _ = snapshot
    assert db_payload_generation == 0

    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=412,
                start_ns=(request_time + 2_000) * 1_000_000,
                end_ns=(request_time + 3_000) * 1_000_000,
            )
        ],
    )

    assert not store.trace_store._finalize_archived_trace(
        trace_id=trace_id,
        artifact_uri="file:///unused-archive-root",
        db_payload_generation=db_payload_generation,
    )
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value
    assert TraceTagKey.ARCHIVE_LOCATION not in trace_info.tags
    with store.ManagedSessionMaker() as session:
        sql_trace_info = (
            session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        )
        assert sql_trace_info.db_payload_generation == 1
        contents = (
            session
            .query(SqlSpan.content)
            .filter(SqlSpan.trace_id == trace_id)
            .order_by(SqlSpan.span_id.asc())
            .all()
        )
        assert len(contents) == 2
        assert all(content != "" for (content,) in contents)


def test_archive_traces_upload_race_cleans_payload_and_retries_safely(store: SqlAlchemyStore):
    """
    If archival uploads a payload and then loses the finalize race to a later DB-backed write, the
    pass must delete the uploaded payload, leave the trace in TRACKING_STORE, and succeed on retry.
    """
    exp_id = store.create_experiment("archive-upload-race")
    trace_id = "tr-upload-race"
    now_millis = 41 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=420,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    from mlflow.store.artifact.artifact_repo import ArtifactRepository
    from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
    from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

    original_upload_archived_trace_data_bytes = ArtifactRepository.upload_archived_trace_data_bytes
    uploaded_uris = []

    def upload_bytes_and_mutate(self, data):
        uploaded_uris.append(self.artifact_uri)
        original_upload_archived_trace_data_bytes(self, data)
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    span_id=421,
                    start_ns=(request_time + 2_000) * 1_000_000,
                    end_ns=(request_time + 3_000) * 1_000_000,
                )
            ],
        )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        with mock.patch.object(
            ArtifactRepository, "upload_archived_trace_data_bytes", new=upload_bytes_and_mutate
        ):
            archived = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )

        assert archived == 0
        trace_info = store.get_trace_info(trace_id)
        assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value
        assert TraceTagKey.ARCHIVE_LOCATION not in trace_info.tags
        assert len(uploaded_uris) == 1
        staged_payload_path = (
            Path(local_file_uri_to_path(uploaded_uris[0])) / TRACE_ARCHIVAL_FILENAME
        )
        assert not staged_payload_path.exists()
        assert len(store.get_trace(trace_id).data.spans) == 2

        archived_retry = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="1d",
            now_millis=now_millis,
        )

        assert archived_retry == 1
        archived_trace_info = store.get_trace_info(trace_id)
        assert (
            archived_trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
        )
        assert archived_trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]
        assert archived_trace_info.tags[TraceTagKey.ARCHIVE_LOCATION] == uploaded_uris[0]
        archived_trace_data = get_artifact_repository(
            archived_trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]
        ).download_archived_trace_data()
        assert len(archived_trace_data.spans) == 2


def test_trace_query_for_update_uses_backend_specific_lock_clause(store: SqlAlchemyStore):
    """
    Locking trace queries should compile to the backend-specific row-lock clause used by the
    archival finalize/failure paths.
    """
    exp_id = store.create_experiment("archive-trace-query-lock")
    trace_id = "tr-archive-trace-query-lock"
    _create_trace(store, trace_id, exp_id, request_time=42 * 24 * 60 * 60 * 1000)

    with store.ManagedSessionMaker() as session:
        with mock.patch.object(store, "db_type", POSTGRES):
            postgres_sql = str(
                store.trace_store
                ._trace_query(session, for_update_or_delete=True)
                .filter(SqlTraceInfo.request_id == trace_id)
                .statement.compile(
                    dialect=postgresql.dialect(),
                    compile_kwargs={"literal_binds": True},
                )
            )

        with mock.patch.object(store, "db_type", MYSQL):
            mysql_sql = str(
                store.trace_store
                ._trace_query(session, for_update_or_delete=True)
                .filter(SqlTraceInfo.request_id == trace_id)
                .statement.compile(
                    dialect=mysql.dialect(),
                    compile_kwargs={"literal_binds": True},
                )
            )

        with mock.patch.object(store, "db_type", MSSQL):
            mssql_sql = str(
                store.trace_store
                ._trace_query(session, for_update_or_delete=True)
                .filter(SqlTraceInfo.request_id == trace_id)
                .statement.compile(
                    dialect=mssql.dialect(),
                    compile_kwargs={"literal_binds": True},
                )
            )

    assert "FOR UPDATE" in postgres_sql
    assert "FOR UPDATE" in mysql_sql
    assert "WITH (UPDLOCK, ROWLOCK)" in mssql_sql


def test_mark_trace_archival_failure_keeps_joined_tags_out_of_postgres_lock_query(
    store: SqlAlchemyStore,
):
    """
    The archival-failure locking query must avoid a joined tag load so PostgreSQL can apply
    FOR UPDATE without rejecting a LEFT OUTER JOIN on the nullable collection side.
    """
    exp_id = store.create_experiment("archive-trace-failure-lock")
    trace_id = "tr-archive-trace-failure-lock"
    _create_trace(store, trace_id, exp_id, request_time=45 * 24 * 60 * 60 * 1000)

    with store.ManagedSessionMaker() as session:
        with mock.patch.object(store, "db_type", POSTGRES):
            postgres_sql = str(
                store.trace_store
                ._trace_query(session, for_update_or_delete=True)
                .options(sqlalchemy.orm.selectinload(SqlTraceInfo.tags))
                .filter(SqlTraceInfo.request_id == trace_id)
                .statement.compile(
                    dialect=postgresql.dialect(),
                    compile_kwargs={"literal_binds": True},
                )
            )

    assert "FOR UPDATE" in postgres_sql
    assert "LEFT OUTER JOIN" not in postgres_sql


def test_log_spans_advances_db_payload_generation_for_multi_trace_batch(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-log-spans-generation-batch")
    first_trace_id = "tr-generation-batch-1"
    second_trace_id = "tr-generation-batch-2"
    request_time = 44 * 24 * 60 * 60 * 1000

    store.log_spans(
        exp_id,
        [
            create_test_span(
                first_trace_id,
                span_id=432,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            ),
            create_test_span(
                second_trace_id,
                span_id=433,
                start_ns=(request_time + 1_000) * 1_000_000,
                end_ns=(request_time + 2_000) * 1_000_000,
            ),
        ],
    )

    with store.ManagedSessionMaker() as session:
        db_payload_generations = dict(
            session
            .query(SqlTraceInfo.request_id, SqlTraceInfo.db_payload_generation)
            .filter(SqlTraceInfo.request_id.in_([first_trace_id, second_trace_id]))
            .all()
        )
    assert db_payload_generations == {first_trace_id: 1, second_trace_id: 1}

    store.log_spans(
        exp_id,
        [
            create_test_span(
                first_trace_id,
                span_id=434,
                start_ns=(request_time + 2_000) * 1_000_000,
                end_ns=(request_time + 3_000) * 1_000_000,
            ),
            create_test_span(
                second_trace_id,
                span_id=435,
                start_ns=(request_time + 3_000) * 1_000_000,
                end_ns=(request_time + 4_000) * 1_000_000,
            ),
        ],
    )

    with store.ManagedSessionMaker() as session:
        db_payload_generations = dict(
            session
            .query(SqlTraceInfo.request_id, SqlTraceInfo.db_payload_generation)
            .filter(SqlTraceInfo.request_id.in_([first_trace_id, second_trace_id]))
            .all()
        )
    assert db_payload_generations == {first_trace_id: 2, second_trace_id: 2}


def test_finalize_archived_trace_rejects_writer_after_finalization(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-reject-log-spans-after-finalize")
    trace_id = "tr-archive-reject-log-spans-after-finalize"
    request_time = 43 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=430,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    snapshot = store.trace_store._load_trace_archival_data(trace_id)
    assert snapshot is not None
    _, db_payload_generation, _ = snapshot
    assert store.trace_store._finalize_archived_trace(
        trace_id=trace_id,
        artifact_uri="file:///unused-archive-root",
        db_payload_generation=db_payload_generation,
    )

    with pytest.raises(
        MlflowException, match=f"Cannot log spans to archived traces: '{trace_id}'"
    ) as exc_info:
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    span_id=431,
                    start_ns=(request_time + 2_000) * 1_000_000,
                    end_ns=(request_time + 3_000) * 1_000_000,
                )
            ],
        )

    assert exc_info.value.error_code == ErrorCode.Name(INVALID_STATE)
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
    assert trace_info.tags[TraceTagKey.ARCHIVE_LOCATION] == "file:///unused-archive-root"


def test_archive_traces_stale_malformed_snapshot_does_not_mark_new_generation_terminal(
    store: SqlAlchemyStore,
):
    """
    A malformed archival snapshot must not mark the trace terminal once a later DB-backed write
    repairs the trace and advances its db_payload_generation before failure marking runs.
    """
    exp_id = store.create_experiment("archive-stale-malformed-snapshot")
    trace_id = "tr-stale-malformed-snapshot"
    now_millis = 51 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=531,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with store.ManagedSessionMaker() as session:
        (
            session
            .query(SqlSpan)
            .filter(SqlSpan.trace_id == trace_id, SqlSpan.span_id == "0000000000000213")
            .update({SqlSpan.content: "not-json"}, synchronize_session=False)
        )

    original_serialize = store.trace_store._serialize_trace_archival_span_rows_to_pb

    def serialize_after_repair(span_rows):
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    span_id=531,
                    start_ns=request_time * 1_000_000,
                    end_ns=(request_time + 2_000) * 1_000_000,
                )
            ],
        )
        return original_serialize(span_rows)

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        with mock.patch.object(
            store.trace_store,
            "_serialize_trace_archival_span_rows_to_pb",
            side_effect=serialize_after_repair,
        ):
            archived = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )

    assert archived == 0
    trace_info = store.get_trace_info(trace_id)
    assert trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value
    assert TraceTagKey.ARCHIVAL_FAILURE not in trace_info.tags
    with store.ManagedSessionMaker() as session:
        sql_trace_info = (
            session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).one()
        )
        assert sql_trace_info.db_payload_generation == 2


def test_archive_traces_keeps_unsupported_archive_repository_retryable(
    store: SqlAlchemyStore,
):
    exp_fail = store.create_experiment("archive-unsupported-repository")
    exp_success = store.create_experiment("archive-supported-repository")
    fail_trace_id = "tr-unsupported-repository"
    success_trace_id = "tr-supported-repository"
    now_millis = 57 * 24 * 60 * 60 * 1000

    _create_trace(store, fail_trace_id, exp_fail, request_time=now_millis - 2 * 24 * 60 * 60 * 1000)
    _create_trace(
        store, success_trace_id, exp_success, request_time=now_millis - 24 * 60 * 60 * 1000
    )
    store.log_spans(exp_fail, [create_test_span(fail_trace_id, span_id=571)])
    store.log_spans(exp_success, [create_test_span(success_trace_id, span_id=572)])
    for exp_id in (exp_fail, exp_success):
        store.set_experiment_tag(
            exp_id, ExperimentTag(TraceExperimentTagKey.ARCHIVE_NOW, json.dumps({}))
        )

    from mlflow.store.artifact.artifact_repo import ArtifactRepository

    original_upload_archived_trace_data_bytes = ArtifactRepository.upload_archived_trace_data_bytes

    def upload_bytes_unsupported(self, data):
        if fail_trace_id in self.artifact_uri:
            raise MlflowNotImplementedException(
                "Databricks trace artifact repositories do not yet support ARCHIVE_REPO trace "
                "payloads."
            )
        return original_upload_archived_trace_data_bytes(self, data)

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        with mock.patch.object(
            ArtifactRepository,
            "upload_archived_trace_data_bytes",
            new=upload_bytes_unsupported,
        ):
            archived = _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="365d",
                now_millis=now_millis,
            )

    assert archived == 1
    fail_trace_info = store.get_trace_info(fail_trace_id)
    assert fail_trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.TRACKING_STORE.value
    assert TraceTagKey.ARCHIVAL_FAILURE not in fail_trace_info.tags
    success_trace_info = store.get_trace_info(success_trace_id)
    assert success_trace_info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
    assert TraceExperimentTagKey.ARCHIVE_NOW in store.get_experiment(exp_fail).tags
    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_success).tags


def _set_trace_archival_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    location: str = "s3://archive/default",
    retention: str = "30d",
    allowlist: list[str] | None = None,
    enabled: bool = True,
):
    allowlist_yaml = ""
    if allowlist is not None:
        entries = "\n".join(f'    - "{experiment_id}"' for experiment_id in allowlist)
        allowlist_yaml = f"\n  long_retention_allowlist:\n{entries}"

    config_path = tmp_path / "trace-archival.yaml"
    config_path.write_text(
        (
            "trace_archival:\n"
            f"  enabled: {'true' if enabled else 'false'}\n"
            f"  location: {location}\n"
            f"  retention: {retention}{allowlist_yaml}\n"
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(MLFLOW_TRACE_ARCHIVAL_CONFIG.name, str(config_path))


def test_get_experiment_effective_trace_archival_retention_uses_broader_scope_default(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _set_trace_archival_config(monkeypatch, tmp_path)

    experiment_id = _create_experiments(store, "goku")
    actual = store.get_experiment(experiment_id)
    assert actual.effective_trace_archival_retention == "30d"

    actual_by_name = store.get_experiment_by_name("goku")
    assert actual_by_name.effective_trace_archival_retention == "30d"

    searched = next(
        exp
        for exp in store.search_experiments(view_type=ViewType.ALL)
        if exp.experiment_id == experiment_id
    )
    assert searched.effective_trace_archival_retention == "30d"


def test_get_experiment_effective_trace_archival_retention_uses_shorter_experiment_override(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _set_trace_archival_config(monkeypatch, tmp_path)

    experiment_id = _create_experiments(store, "gohan")
    store.set_experiment_tag(
        experiment_id,
        ExperimentTag(
            TraceExperimentTagKey.ARCHIVAL_RETENTION,
            json.dumps({"type": "duration", "value": "7d"}),
        ),
    )

    actual = store.get_experiment(experiment_id)
    assert actual.effective_trace_archival_retention == "7d"


def test_get_experiment_effective_trace_archival_retention_uses_workspace_override(
    store: SqlAlchemyStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workspaces_enabled: bool,
):
    if not workspaces_enabled:
        pytest.skip("Workspace retention behavior only applies when workspaces are enabled.")

    _set_trace_archival_config(monkeypatch, tmp_path)
    workspace_store = store._get_workspace_provider_instance()
    workspace_store.update_workspace(
        Workspace(name=DEFAULT_WORKSPACE_NAME, trace_archival_retention="14d")
    )

    experiment_id = _create_experiments(store, "piccolo")
    actual = store.get_experiment(experiment_id)
    assert actual.effective_trace_archival_retention == "14d"


def test_get_experiment_effective_trace_archival_retention_respects_long_retention_allowlist(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    allowlisted_experiment_id = _create_experiments(store, "vegeta")
    blocked_experiment_id = _create_experiments(store, "krillin")
    _set_trace_archival_config(
        monkeypatch,
        tmp_path,
        allowlist=[allowlisted_experiment_id],
    )

    for experiment_id in (allowlisted_experiment_id, blocked_experiment_id):
        store.set_experiment_tag(
            experiment_id,
            ExperimentTag(
                TraceExperimentTagKey.ARCHIVAL_RETENTION,
                json.dumps({"type": "duration", "value": "90d"}),
            ),
        )

    allowlisted = store.get_experiment(allowlisted_experiment_id)
    blocked = store.get_experiment(blocked_experiment_id)

    assert allowlisted.effective_trace_archival_retention == "90d"
    assert blocked.effective_trace_archival_retention == "30d"


def test_get_experiment_effective_trace_archival_retention_is_unset_without_archival_location(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _set_trace_archival_config(monkeypatch, tmp_path, enabled=False)

    experiment_id = _create_experiments(store, "bulma")
    actual = store.get_experiment(experiment_id)
    assert actual.effective_trace_archival_retention is None


def test_get_experiment_effective_trace_archival_retention_ignores_invalid_config(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _set_trace_archival_config(monkeypatch, tmp_path, retention="thirty-days")

    experiment_id = _create_experiments(store, "future-trunks")
    actual = store.get_experiment(experiment_id)
    assert actual.effective_trace_archival_retention is None

    searched = next(
        exp
        for exp in store.search_experiments(view_type=ViewType.ALL)
        if exp.experiment_id == experiment_id
    )
    assert searched.effective_trace_archival_retention is None


def test_get_experiment_effective_trace_archival_retention_falls_back_to_broader_default(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _set_trace_archival_config(monkeypatch, tmp_path, retention="30d")

    def _broken_resolve_trace_archival_config(
        *, default_trace_archival_location, default_retention
    ):
        return ResolvedTraceArchivalConfig(
            config=TraceArchivalConfig(
                location=default_trace_archival_location,
                retention=None,
            ),
            append_workspace_prefix=False,
        )

    monkeypatch.setattr(
        store,
        "resolve_trace_archival_config",
        _broken_resolve_trace_archival_config,
    )

    experiment_id = _create_experiments(store, "trunks")
    actual = store.get_experiment(experiment_id)
    assert actual.effective_trace_archival_retention == "30d"


def test_create_experiment_rejects_invalid_trace_archival_retention_tag(store: SqlAlchemyStore):
    with pytest.raises(MlflowException, match="type 'duration'"):
        store.create_experiment(
            "invalid-trace-archival-retention",
            tags=[
                ExperimentTag(
                    TraceExperimentTagKey.ARCHIVAL_RETENTION,
                    json.dumps({"type": "not-duration", "value": "30d"}),
                )
            ],
        )


def test_set_experiment_tag_rejects_invalid_trace_archive_now_tag(store: SqlAlchemyStore):
    exp_id = _create_experiments(store, "invalid-trace-archive-now")

    with pytest.raises(MlflowException, match="Trace archival retention must be in the form"):
        store.set_experiment_tag(
            exp_id,
            ExperimentTag(
                TraceExperimentTagKey.ARCHIVE_NOW,
                json.dumps({"older_than": "0d"}),
            ),
        )

    assert TraceExperimentTagKey.ARCHIVE_NOW not in store.get_experiment(exp_id).tags


def test_delete_traces_with_zero_timestamp_cutoff(store):
    exp1 = store.create_experiment("exp-zero-cutoff")
    _create_trace(store, "tr-zero", exp1, request_time=0)
    _create_trace(store, "tr-one", exp1, request_time=1)

    deleted = store.delete_traces(exp1, max_timestamp_millis=0)
    assert deleted == 1
    traces, _ = store.search_traces([exp1])
    assert [trace.trace_id for trace in traces] == ["tr-one"]


def test_archived_trace_downloads_happen_after_session_close(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-read-session-boundary")
    trace_id = "tr-archive-session-boundary"
    now_millis = 18 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=311,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 1
        )

        from mlflow.store.artifact.artifact_repo import ArtifactRepository

        original_managed_session_maker = store.ManagedSessionMaker
        original_download_archived_trace_data = ArtifactRepository.download_archived_trace_data
        inside_session = False

        @contextlib.contextmanager
        def tracked_managed_session_maker():
            nonlocal inside_session
            with original_managed_session_maker() as session:
                inside_session = True
                try:
                    yield session
                finally:
                    inside_session = False

        def assert_session_closed_during_download(self):
            assert not inside_session
            return original_download_archived_trace_data(self)

        with (
            mock.patch.object(
                store,
                "ManagedSessionMaker",
                tracked_managed_session_maker,
            ),
            mock.patch.object(
                ArtifactRepository,
                "download_archived_trace_data",
                new=assert_session_closed_during_download,
            ),
        ):
            assert store.get_trace(trace_id).info.trace_id == trace_id
            assert [trace.info.trace_id for trace in store.batch_get_traces([trace_id])] == [
                trace_id
            ]


def test_archived_trace_reads_recover_when_metadata_still_points_to_tracking_store(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-read-transition-fallback")
    trace_id = "tr-archive-read-transition-fallback"
    now_millis = 24 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=511,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 1
        )

        original_to_mlflow_entity = SqlTraceInfo.to_mlflow_entity

        def stale_first_trace_read(self):
            trace_info = original_to_mlflow_entity(self)
            if self.request_id == trace_id and stale_first_trace_read.remaining > 0:
                stale_first_trace_read.remaining -= 1
                trace_info.tags[TraceTagKey.SPANS_LOCATION] = SpansLocation.TRACKING_STORE.value
            return trace_info

        stale_first_trace_read.remaining = 1
        with mock.patch.object(SqlTraceInfo, "to_mlflow_entity", new=stale_first_trace_read):
            trace = store.get_trace(trace_id)
        assert trace.info.tags[TraceTagKey.SPANS_LOCATION] == SpansLocation.ARCHIVE_REPO.value
        assert [span.name for span in trace.data.spans] == ["test_span"]

        stale_first_trace_read.remaining = 1
        with mock.patch.object(SqlTraceInfo, "to_mlflow_entity", new=stale_first_trace_read):
            traces = store.batch_get_traces([trace_id])
        assert [trace.info.tags[TraceTagKey.SPANS_LOCATION] for trace in traces] == [
            SpansLocation.ARCHIVE_REPO.value
        ]
        assert [span.name for span in traces[0].data.spans] == ["test_span"]


def test_archived_trace_reads_skip_tracking_store_span_queries(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-read-no-span-query")
    trace_id = "tr-archive-read-no-span-query"
    now_millis = 18 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=511,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 1
        )

        span_statements = []

        def capture_statement(_conn, _cursor, statement, _parameters, _context, _executemany):
            if re.search(r"\b(from|join)\s+spans\b", statement, re.IGNORECASE):
                span_statements.append(statement)

        sqlalchemy.event.listen(store.engine, "before_cursor_execute", capture_statement)
        try:
            assert store.get_trace(trace_id).info.trace_id == trace_id
            assert [trace.info.trace_id for trace in store.batch_get_traces([trace_id])] == [
                trace_id
            ]
        finally:
            sqlalchemy.event.remove(store.engine, "before_cursor_execute", capture_statement)

    assert span_statements == []


def test_search_traces_respects_archived_trace_filter_semantics(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-search-semantics")
    archived_trace_id = "tr-archive-search-archived"
    fresh_trace_id = "tr-archive-search-fresh"
    now_millis = 22 * 24 * 60 * 60 * 1000
    archived_request_time = now_millis - 2 * 24 * 60 * 60 * 1000
    fresh_request_time = now_millis - 60 * 60 * 1000

    _create_trace(
        store,
        archived_trace_id,
        exp_id,
        request_time=archived_request_time,
        tags={"group": "archive-search"},
    )
    _create_trace(
        store,
        fresh_trace_id,
        exp_id,
        request_time=fresh_request_time,
        tags={"group": "archive-search"},
    )
    store.log_spans(
        exp_id,
        [
            create_test_span_with_content(
                archived_trace_id,
                name="shared_span",
                span_id=411,
                span_type="LLM",
                start_ns=archived_request_time * 1_000_000,
                end_ns=(archived_request_time + 1_000) * 1_000_000,
                custom_attributes={"model": "gpt-4"},
            )
        ],
    )
    store.log_spans(
        exp_id,
        [
            create_test_span_with_content(
                fresh_trace_id,
                name="shared_span",
                span_id=412,
                span_type="LLM",
                start_ns=fresh_request_time * 1_000_000,
                end_ns=(fresh_request_time + 1_000) * 1_000_000,
                custom_attributes={"model": "gpt-4"},
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 1
        )

        traces, _ = store.search_traces([exp_id], filter_string='tags.group = "archive-search"')
        assert {trace.trace_id for trace in traces} == {archived_trace_id, fresh_trace_id}

        traces, _ = store.search_traces([exp_id], filter_string='span.name = "shared_span"')
        assert {trace.trace_id for trace in traces} == {archived_trace_id, fresh_trace_id}

        traces, _ = store.search_traces(
            [exp_id], filter_string='span.attributes.model LIKE "%gpt-4%"'
        )
        assert {trace.trace_id for trace in traces} == {fresh_trace_id}

        traces, _ = store.search_traces([exp_id], filter_string='trace.text LIKE "%gpt-4%"')
        assert {trace.trace_id for trace in traces} == {fresh_trace_id}


def test_delete_traces_cleans_up_archived_payloads(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-delete-cleanup")
    trace_id = "tr-archive-delete-cleanup"
    now_millis = 26 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=511,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 1
        )

        trace_info = store.get_trace_info(trace_id)
        archive_payload_path = (
            Path(local_file_uri_to_path(trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]))
            / TRACE_ARCHIVAL_FILENAME
        )
        assert archive_payload_path.is_file()

        assert store.delete_traces(exp_id, trace_ids=[trace_id]) == 1
        assert not archive_payload_path.exists()


def _rebuild_sqlite_trace_tags(conn: sqlalchemy.engine.Connection, ddl: list[str]) -> None:
    conn.exec_driver_sql("ALTER TABLE trace_tags RENAME TO trace_tags_old")
    conn.exec_driver_sql(ddl[0])
    conn.exec_driver_sql(
        "INSERT INTO trace_tags (key, value, request_id) "
        "SELECT key, value, request_id FROM trace_tags_old"
    )
    conn.exec_driver_sql("DROP TABLE trace_tags_old")
    for statement in ddl[1:]:
        conn.exec_driver_sql(statement)


@pytest.fixture
def case_insensitive_trace_tag_keys(store: SqlAlchemyStore):
    # Mimic the case-insensitive default collations of MySQL and SQL Server on SQLite.
    if store.db_type != SQLITE:
        yield
        return
    with store.engine.begin() as conn:
        # The table DDL comes first (type DESC), followed by its index definitions.
        original_ddl = list(
            conn.exec_driver_sql(
                "SELECT sql FROM sqlite_master WHERE tbl_name = 'trace_tags' "
                "AND type IN ('table', 'index') AND sql IS NOT NULL "
                "ORDER BY type DESC, name"
            ).scalars()
        )
        _rebuild_sqlite_trace_tags(
            conn,
            [
                "CREATE TABLE trace_tags ("
                "key VARCHAR(250) COLLATE NOCASE NOT NULL, "
                "value VARCHAR(8000), "
                "request_id VARCHAR(50) NOT NULL "
                "REFERENCES trace_info (request_id) ON DELETE CASCADE, "
                "CONSTRAINT trace_tag_pk PRIMARY KEY (request_id, key))"
            ],
        )
    yield
    # Restore the original schema so a shared database (MLFLOW_TRACKING_URI) stays intact.
    with store.engine.begin() as conn:
        _rebuild_sqlite_trace_tags(conn, original_ddl)


@pytest.mark.usefixtures("case_insensitive_trace_tag_keys")
@pytest.mark.parametrize(
    ("spans_location_key", "archive_location_key"),
    [
        (TraceTagKey.SPANS_LOCATION.upper(), TraceTagKey.ARCHIVE_LOCATION.upper()),
        (TraceTagKey.SPANS_LOCATION, TraceTagKey.ARCHIVE_LOCATION.upper()),
        (TraceTagKey.SPANS_LOCATION.upper(), TraceTagKey.ARCHIVE_LOCATION),
    ],
)
def test_delete_traces_ignores_archive_tags_with_non_exact_keys(
    store: SqlAlchemyStore, spans_location_key: str, archive_location_key: str
):
    archived_exp_id = store.create_experiment("archive-delete-exact-keys")
    other_exp_id = store.create_experiment("archive-delete-exact-keys-other")
    archived_trace_id = "tr-archive-delete-exact-keys"
    other_trace_id = "tr-archive-delete-exact-keys-other"
    now_millis = 26 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, archived_trace_id, archived_exp_id, request_time=request_time)
    store.log_spans(
        archived_exp_id,
        [
            create_test_span(
                archived_trace_id,
                span_id=521,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 1
        )
        archive_uri = store.get_trace_info(archived_trace_id).tags[TraceTagKey.ARCHIVE_LOCATION]
        archive_payload_path = Path(local_file_uri_to_path(archive_uri)) / TRACE_ARCHIVAL_FILENAME
        assert archive_payload_path.is_file()

        _create_trace(store, other_trace_id, other_exp_id, request_time=now_millis)
        store.set_trace_tag(other_trace_id, spans_location_key, SpansLocation.ARCHIVE_REPO.value)
        store.set_trace_tag(other_trace_id, archive_location_key, archive_uri)

        assert store.delete_traces(other_exp_id, trace_ids=[other_trace_id]) == 1
        assert archive_payload_path.is_file()
        with pytest.raises(MlflowException, match="not found"):
            store.get_trace_info(other_trace_id)

        assert store.delete_traces(archived_exp_id, trace_ids=[archived_trace_id]) == 1
        assert not archive_payload_path.exists()


@pytest.mark.usefixtures("case_insensitive_trace_tag_keys")
@pytest.mark.parametrize(
    "aliased_key",
    [TraceTagKey.SPANS_LOCATION.upper(), TraceTagKey.ARCHIVE_LOCATION.upper()],
)
def test_trace_tag_mutations_cannot_alias_archive_tags_on_archived_trace(
    store: SqlAlchemyStore, tmp_path: Path, aliased_key: str
):
    exp_id = store.create_experiment("archive-tag-alias")
    trace_id = "tr-archive-tag-alias"
    now_millis = 26 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000
    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=522,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )
    archive_root = tmp_path / "archive"
    archive_root.mkdir()
    assert (
        _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="1d",
            now_millis=now_millis,
        )
        == 1
    )
    tags = store.get_trace_info(trace_id).tags
    archive_uri = tags[TraceTagKey.ARCHIVE_LOCATION]
    archive_payload_path = Path(local_file_uri_to_path(archive_uri)) / TRACE_ARCHIVAL_FILENAME
    assert archive_payload_path.is_file()

    with store.ManagedSessionMaker(read_only=True) as session:
        collation_aliases_key = (
            session
            .query(SqlTraceTag.key)
            .filter(SqlTraceTag.request_id == trace_id, SqlTraceTag.key == aliased_key)
            .first()
            is not None
        )

    if collation_aliases_key:
        with pytest.raises(MlflowException, match="conflict with the reserved tag"):
            store.set_trace_tag(trace_id, aliased_key, "value")
        with pytest.raises(MlflowException, match="conflict with the reserved tag"):
            store.delete_trace_tag(trace_id, aliased_key)
        with pytest.raises(MlflowException, match="conflict with the reserved tag"):
            store.deprecated_end_trace_v2(
                trace_id,
                timestamp_ms=request_time + 1_000,
                status=TraceStatus.OK,
                request_metadata={},
                tags={"user.tag": "value", aliased_key: "value"},
            )
    else:
        # Case-sensitive collations (e.g., PostgreSQL) store the key as an independent tag.
        store.set_trace_tag(trace_id, aliased_key, "value")
        assert store.get_trace_info(trace_id).tags == {**tags, aliased_key: "value"}
        store.delete_trace_tag(trace_id, aliased_key)
    assert store.get_trace_info(trace_id).tags == tags

    assert store.delete_traces(exp_id, trace_ids=[trace_id]) == 1
    assert not archive_payload_path.exists()


def test_trace_tag_mutations_lock_trace_row_on_row_locking_backends(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-tag-alias-lock")
    trace_id = "tr-archive-tag-alias-lock"
    _create_trace(store, trace_id, exp_id)

    with mock.patch.object(
        store.trace_store, "_trace_row_lock_query", wraps=store.trace_store._trace_row_lock_query
    ) as mock_lock:
        store.set_trace_tag(trace_id, "user.tag", "value")
        store.delete_trace_tag(trace_id, "user.tag")
        store.deprecated_end_trace_v2(
            trace_id,
            timestamp_ms=1_000,
            status=TraceStatus.OK,
            request_metadata={},
            tags={"user.tag": "value"},
        )

    if store.db_type == SQLITE:
        mock_lock.assert_not_called()
    else:
        assert [call.args[1] for call in mock_lock.call_args_list] == [[trace_id]] * 3


@pytest.mark.parametrize(
    ("mutation", "error_match"),
    [
        # The INSERT's primary key check sees the committed reserved row.
        ("set", "Duplicate entry"),
        # The snapshot has the user's look-alike tag, which archival has since rewritten to the
        # reserved key. `merge()` would update that row in place, so the locking re-read of the
        # row must see the reserved key.
        ("set_over_existing_tag", "conflict with the reserved tag"),
        # The locking read sees the committed reserved row.
        ("delete", "conflict with the reserved tag"),
    ],
)
def test_trace_tag_alias_check_sees_archive_tags_committed_after_snapshot(
    store: SqlAlchemyStore, mutation: str, error_match: str
):
    if store.db_type != MYSQL:
        pytest.skip("Requires MySQL REPEATABLE READ snapshots and a case-insensitive collation")
    exp_id = store.create_experiment(f"archive-tag-alias-snapshot-{mutation}")
    trace_id = f"tr-alias-snapshot-{mutation}"
    _create_trace(store, trace_id, exp_id)
    archive_uri = "file:///archive/payload"
    aliased_key = TraceTagKey.ARCHIVE_LOCATION.upper()
    if mutation == "set_over_existing_tag":
        # Allowed while the trace has no reserved `archiveLocation` row yet.
        store.set_trace_tag(trace_id, aliased_key, "user-value")
    trace_store = store.trace_store
    validate_trace_accessible = trace_store._validate_trace_accessible

    def commit_archive_tag_after_snapshot(session, trace_id):
        validate_trace_accessible(session, trace_id)
        # Take the mutation's snapshot before archival commits the reserved row.
        session.query(SqlTraceTag.key).filter(SqlTraceTag.request_id == trace_id).all()
        # Write the row the way `_finalize_archived_trace()` does.
        with store.ManagedSessionMaker(read_only=False) as archival_session:
            archival_session.merge(
                SqlTraceTag(
                    request_id=trace_id, key=TraceTagKey.ARCHIVE_LOCATION, value=archive_uri
                )
            )

    mutate = {
        "set": lambda: store.set_trace_tag(trace_id, aliased_key, "file:///elsewhere"),
        "set_over_existing_tag": lambda: store.set_trace_tag(
            trace_id, aliased_key, "file:///elsewhere"
        ),
        "delete": lambda: store.delete_trace_tag(trace_id, aliased_key),
    }[mutation]
    with (
        mock.patch.object(
            trace_store,
            "_validate_trace_accessible",
            side_effect=commit_archive_tag_after_snapshot,
        ),
        pytest.raises(MlflowException, match=error_match),
    ):
        mutate()

    assert store.get_trace_info(trace_id).tags[TraceTagKey.ARCHIVE_LOCATION] == archive_uri


@pytest.fixture
def sqlite_variable_limit_999(store: SqlAlchemyStore):
    # Some SQLite builds limit a statement to 999 bound parameters (SQL Server allows 2,100).
    if store.db_type != SQLITE:
        yield
        return

    def limit_variables(dbapi_connection, connection_record):
        dbapi_connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)

    sqlalchemy.event.listen(store.engine, "connect", limit_variables)
    store.engine.dispose()
    yield
    sqlalchemy.event.remove(store.engine, "connect", limit_variables)
    store.engine.dispose()


@pytest.mark.usefixtures("sqlite_variable_limit_999")
def test_deprecated_end_trace_v2_accepts_more_tags_than_bound_parameter_limit(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("end-trace-v2-many-tags")
    trace_id = "tr-end-trace-v2-many-tags"
    _create_trace(store, trace_id, exp_id)
    tags = {f"user.tag.{i}": "value" for i in range(1_000)}

    store.deprecated_end_trace_v2(
        trace_id,
        timestamp_ms=1_000,
        status=TraceStatus.OK,
        request_metadata={},
        tags=tags,
    )

    assert tags.items() <= store.get_trace_info(trace_id).tags.items()


@pytest.mark.parametrize("overwrite", [False, True])
def test_concurrent_trace_tag_sets_with_same_key_do_not_deadlock(
    store: SqlAlchemyStore, overwrite: bool
):
    if store.db_type != MYSQL:
        pytest.skip("Exercises InnoDB gap locks")
    exp_id = store.create_experiment(f"trace-tag-same-key-concurrency-{overwrite}")
    trace_ids = [f"tr-trace-tag-same-key-{overwrite}-a0", f"tr-trace-tag-same-key-{overwrite}-a1"]
    for trace_id in trace_ids:
        _create_trace(store, trace_id, exp_id)
        if overwrite:
            store.set_trace_tag(trace_id, "eval.status", "pending")
    trace_store = store.trace_store
    validate_aliases = trace_store._validate_trace_tag_keys_do_not_alias_archive_tags
    barrier = threading.Barrier(len(trace_ids), timeout=10)

    def validate_then_wait(*args, **kwargs):
        validate_aliases(*args, **kwargs)
        # Hold both transactions after the alias check so that their inserts overlap.
        barrier.wait()

    errors = []

    def set_tag(trace_id):
        try:
            store.set_trace_tag(trace_id, "eval.status", "done")
        except Exception as e:
            errors.append(e)

    with mock.patch.object(
        trace_store,
        "_validate_trace_tag_keys_do_not_alias_archive_tags",
        side_effect=validate_then_wait,
    ):
        threads = [
            threading.Thread(target=set_tag, args=(trace_id,), name=f"set-trace-tag-{trace_id}")
            for trace_id in trace_ids
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert errors == []
    for trace_id in trace_ids:
        assert store.get_trace_info(trace_id).tags["eval.status"] == "done"


@pytest.mark.parametrize("max_workers", [None, 1, 2, 20])
def test_delete_traces_cleans_up_archived_payloads_concurrently(
    store: SqlAlchemyStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_workers: int | None
):
    exp_id = store.create_experiment("archive-delete-concurrently")
    trace_ids = [f"tr-concurrent-delete-{index}" for index in range(6)]
    now_millis = 26 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000
    for index, trace_id in enumerate(trace_ids):
        _create_trace(store, trace_id, exp_id, request_time=request_time)
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    span_id=index + 1,
                    start_ns=request_time * 1_000_000,
                    end_ns=(request_time + 1_000) * 1_000_000,
                )
            ],
        )
    archive_root = tmp_path / "archive"
    archive_root.mkdir()
    assert _archive_traces(
        store,
        default_trace_archival_location=archive_root.as_uri(),
        default_retention="1d",
        now_millis=now_millis,
    ) == len(trace_ids)

    active_deletes = 0
    peak_deletes = 0
    worker_contexts = []
    lock = threading.Lock()

    def slow_delete(artifact_path):
        nonlocal active_deletes, peak_deletes
        with lock:
            active_deletes += 1
            peak_deletes = max(peak_deletes, active_deletes)
            worker_contexts.append((get_request_workspace(), is_request_workspace_resolved()))
        try:
            time.sleep(0.05)
        finally:
            with lock:
                active_deletes -= 1

    cleanup_repo = mock.Mock(
        spec=ArtifactRepository, delete_artifacts=mock.Mock(side_effect=slow_delete)
    )
    expected_workspace = get_request_workspace()
    with (
        monkeypatch.context() as patch,
        ServerWorkspaceContext(expected_workspace),
        mock.patch(
            "mlflow.store.tracing.sqlalchemy_store.get_artifact_repository",
            return_value=cleanup_repo,
        ) as get_repo,
    ):
        patch.delenv("MLFLOW_WORKSPACE", raising=False)
        patch.delenv(MLFLOW_TRACE_DELETE_MAX_WORKERS.name, raising=False)
        if max_workers is not None:
            patch.setenv(MLFLOW_TRACE_DELETE_MAX_WORKERS.name, str(max_workers))
        assert store.delete_traces(exp_id, trace_ids=trace_ids) == len(trace_ids)
        assert get_repo.call_count == len(trace_ids)

    expected_limit = min(max_workers if max_workers is not None else 8, len(trace_ids))
    assert 1 <= peak_deletes <= expected_limit
    if expected_limit > 1:
        assert peak_deletes > 1
    assert active_deletes == 0
    assert worker_contexts == [(expected_workspace, True)] * len(trace_ids)
    cleanup_repo.delete_artifacts.assert_has_calls(
        [mock.call(TRACE_ARCHIVAL_FILENAME)] * len(trace_ids)
    )
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlTraceInfo).filter_by(experiment_id=int(exp_id)).count() == 0


@pytest.mark.parametrize(
    ("trace_count", "max_workers", "expected_workers"),
    [
        (0, None, None),
        (1, None, None),
        (2, None, 2),
        (12, None, 8),
        (4, 1, 1),
        (4, 2, 2),
        (4, 20, 4),
    ],
)
def test_delete_archived_trace_payloads_limits_workers(
    store: SqlAlchemyStore,
    monkeypatch: pytest.MonkeyPatch,
    trace_count,
    max_workers,
    expected_workers,
):
    monkeypatch.delenv(MLFLOW_TRACE_DELETE_MAX_WORKERS.name, raising=False)
    if max_workers is not None:
        monkeypatch.setenv(MLFLOW_TRACE_DELETE_MAX_WORKERS.name, str(max_workers))
    selections = [_TraceDeleteSelection(trace_id=f"tr-{index}") for index in range(trace_count)]
    with mock.patch.object(
        sqlalchemy_store_module, "ThreadPoolExecutor", wraps=ThreadPoolExecutor
    ) as pool:
        assert store.trace_store._delete_archived_trace_payloads(selections) == [
            selection.trace_id for selection in selections
        ]
    if expected_workers is None:
        pool.assert_not_called()
    else:
        pool.assert_called_once()
        assert pool.call_args.kwargs["max_workers"] == expected_workers


def test_delete_archived_trace_payloads_keeps_order_and_continues_after_errors(
    store: SqlAlchemyStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv(MLFLOW_TRACE_DELETE_MAX_WORKERS.name, "4")
    fast_deleted = threading.Event()

    def delete_slow(artifact_path):
        assert fast_deleted.wait(timeout=5)

    repositories = {
        "file:///archive/slow": mock.Mock(delete_artifacts=mock.Mock(side_effect=delete_slow)),
        "file:///archive/missing": mock.Mock(
            delete_artifacts=mock.Mock(side_effect=FileNotFoundError("payload already deleted"))
        ),
        "file:///archive/failed": mock.Mock(
            delete_artifacts=mock.Mock(side_effect=PermissionError("access denied"))
        ),
        "file:///archive/fast": mock.Mock(
            delete_artifacts=mock.Mock(side_effect=lambda artifact_path: fast_deleted.set())
        ),
    }
    selections = [
        _TraceDeleteSelection(trace_id="tr-slow", archived_artifact_uri="file:///archive/slow"),
        _TraceDeleteSelection(
            trace_id="tr-missing", archived_artifact_uri="file:///archive/missing"
        ),
        _TraceDeleteSelection(trace_id="tr-failed", archived_artifact_uri="file:///archive/failed"),
        _TraceDeleteSelection(trace_id="tr-fast", archived_artifact_uri="file:///archive/fast"),
        _TraceDeleteSelection(trace_id="tr-no-payload"),
    ]
    with mock.patch(
        "mlflow.store.tracing.sqlalchemy_store.get_artifact_repository",
        side_effect=repositories.__getitem__,
    ) as get_repo:
        assert store.trace_store._delete_archived_trace_payloads(selections) == [
            "tr-slow",
            "tr-missing",
            "tr-fast",
            "tr-no-payload",
        ]
    get_repo.assert_has_calls([mock.call(uri) for uri in repositories], any_order=True)
    assert get_repo.call_count == len(repositories)
    for repo in repositories.values():
        repo.delete_artifacts.assert_called_once_with(TRACE_ARCHIVAL_FILENAME)
    assert "Failed to clean up archived payload for trace tr-failed" in caplog.text


def test_delete_traces_removes_db_backed_rows_before_archived_payload_cleanup(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-delete-db-first")
    archived_trace_id = "tr-archive-delete-db-first-archived"
    db_backed_trace_id = "tr-archive-delete-db-first-db"
    now_millis = 27 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    for trace_id, span_id in [(archived_trace_id, 581), (db_backed_trace_id, 582)]:
        _create_trace(store, trace_id, exp_id, request_time=request_time)
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    span_id=span_id,
                    start_ns=request_time * 1_000_000,
                    end_ns=(request_time + 1_000) * 1_000_000,
                )
            ],
        )

    with TempDir() as tmp:
        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
                max_traces_per_pass=1,
            )
            == 1
        )

        trace_info = store.get_trace_info(archived_trace_id)
        archive_payload_path = (
            Path(local_file_uri_to_path(trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]))
            / TRACE_ARCHIVAL_FILENAME
        )
        assert archive_payload_path.is_file()

        def delete_artifacts_side_effect(path: str):
            assert path == TRACE_ARCHIVAL_FILENAME
            with store.ManagedSessionMaker() as session:
                remaining_trace_ids = {
                    trace_id
                    for (trace_id,) in (
                        session
                        .query(SqlTraceInfo.request_id)
                        .filter(SqlTraceInfo.experiment_id == int(exp_id))
                        .all()
                    )
                }
            assert remaining_trace_ids == {archived_trace_id}
            archive_payload_path.unlink()

        cleanup_repo = mock.Mock()
        cleanup_repo.delete_artifacts.side_effect = delete_artifacts_side_effect
        with mock.patch(
            "mlflow.store.tracing.sqlalchemy_store.get_artifact_repository",
            return_value=cleanup_repo,
        ):
            assert (
                store.delete_traces(exp_id, trace_ids=[archived_trace_id, db_backed_trace_id]) == 2
            )

        cleanup_repo.delete_artifacts.assert_called_once_with(TRACE_ARCHIVAL_FILENAME)
        traces, _ = store.search_traces([exp_id])
        assert traces == []
        assert not archive_payload_path.exists()


def test_delete_traces_keeps_trace_when_archived_cleanup_fails(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-delete-payload-first")
    trace_id = "tr-archive-delete-payload-first"
    now_millis = 27 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=611,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 1
        )

        trace_info = store.get_trace_info(trace_id)
        archive_payload_path = (
            Path(local_file_uri_to_path(trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]))
            / TRACE_ARCHIVAL_FILENAME
        )
        assert archive_payload_path.is_file()

        failing_artifact_repo = mock.Mock()
        failing_artifact_repo.delete_artifacts.side_effect = RuntimeError("boom")
        with mock.patch(
            "mlflow.store.tracing.sqlalchemy_store.get_artifact_repository",
            return_value=failing_artifact_repo,
        ):
            assert store.delete_traces(exp_id, trace_ids=[trace_id]) == 0

        traces, _ = store.search_traces([exp_id])
        assert [trace.trace_id for trace in traces] == [trace_id]
        assert archive_payload_path.is_file()


def test_delete_traces_treats_missing_archived_payload_as_already_deleted(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-delete-missing-payload")
    trace_id = "tr-archive-delete-missing-payload"
    now_millis = 28 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    _create_trace(store, trace_id, exp_id, request_time=request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                trace_id,
                span_id=711,
                start_ns=request_time * 1_000_000,
                end_ns=(request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 1
        )

        trace_info = store.get_trace_info(trace_id)
        archive_payload_path = (
            Path(local_file_uri_to_path(trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]))
            / TRACE_ARCHIVAL_FILENAME
        )
        assert archive_payload_path.is_file()
        archive_payload_path.unlink()

        missing_artifact_repo = mock.Mock()
        missing_artifact_repo.delete_artifacts.side_effect = MlflowException(
            f"No such file or directory: '{TRACE_ARCHIVAL_FILENAME}'",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
        with mock.patch(
            "mlflow.store.tracing.sqlalchemy_store.get_artifact_repository",
            return_value=missing_artifact_repo,
        ):
            assert store.delete_traces(exp_id, trace_ids=[trace_id]) == 1

        traces, _ = store.search_traces([exp_id])
        assert traces == []
        assert not archive_payload_path.exists()


def test_delete_traces_cleans_up_archived_payloads_with_bounded_ties(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-delete-bounded-ties")
    old_trace_id = "tr-archive-delete-a"
    other_trace_id = "tr-archive-delete-b"
    now_millis = 29 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    for trace_id, span_id in [(old_trace_id, 811), (other_trace_id, 812)]:
        _create_trace(store, trace_id, exp_id, request_time=request_time)
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    span_id=span_id,
                    start_ns=request_time * 1_000_000,
                    end_ns=(request_time + 1_000) * 1_000_000,
                )
            ],
        )

    with TempDir() as tmp:
        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        assert (
            _archive_traces(
                store,
                default_trace_archival_location=archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 2
        )

        old_payload_path = (
            Path(
                local_file_uri_to_path(
                    store.get_trace_info(old_trace_id).tags[TraceTagKey.ARCHIVE_LOCATION]
                )
            )
            / TRACE_ARCHIVAL_FILENAME
        )
        other_payload_path = (
            Path(
                local_file_uri_to_path(
                    store.get_trace_info(other_trace_id).tags[TraceTagKey.ARCHIVE_LOCATION]
                )
            )
            / TRACE_ARCHIVAL_FILENAME
        )
        assert old_payload_path.is_file()
        assert other_payload_path.is_file()

        assert store.delete_traces(exp_id, max_timestamp_millis=now_millis, max_traces=1) == 1

        traces, _ = store.search_traces([exp_id])
        assert [trace.trace_id for trace in traces] == [other_trace_id]
        assert not old_payload_path.exists()
        assert other_payload_path.is_file()


def test_delete_traces_deletes_preselected_trace_ids(store: SqlAlchemyStore):
    exp_id = store.create_experiment("archive-delete-preselected")
    trace_id = "tr-archive-delete-preselected"
    _create_trace(store, trace_id, exp_id, request_time=10)

    # The timestamp filter would not match this trace, so this verifies the final DB delete
    # uses the preselected ID set directly instead of re-evaluating the original filters.
    with mock.patch.object(
        store.trace_store, "_select_trace_ids_for_delete", return_value=[trace_id]
    ):
        assert store.delete_traces(exp_id, max_timestamp_millis=0) == 1

    traces, _ = store.search_traces([exp_id])
    assert traces == []


def test_delete_traces_cleans_up_workspace_archived_payloads(
    store: SqlAlchemyStore, workspaces_enabled: bool
):
    if not workspaces_enabled:
        pytest.skip("Workspace archive cleanup behavior only applies when workspaces are enabled.")

    workspace_store = store._get_workspace_provider_instance()
    exp_id = store.create_experiment("archive-workspace-delete-cleanup")
    trace_id = "tr-workspace-delete-cleanup"
    now_millis = 31 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    with TempDir() as tmp:
        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        server_archive_root = Path(tmp.path("server-archive"))
        workspace_artifact_root = Path(tmp.path("workspace-artifacts"))
        workspace_archive_root = Path(tmp.path("workspace-archive"))
        server_archive_root.mkdir()
        workspace_artifact_root.mkdir()
        workspace_archive_root.mkdir()
        workspace_store.update_workspace(
            Workspace(
                name=DEFAULT_WORKSPACE_NAME,
                default_artifact_root=workspace_artifact_root.as_uri(),
                trace_archival_location=workspace_archive_root.as_uri(),
            )
        )

        _create_trace(store, trace_id, exp_id, request_time=request_time)
        store.log_spans(
            exp_id,
            [
                create_test_span(
                    trace_id,
                    span_id=813,
                    start_ns=request_time * 1_000_000,
                    end_ns=(request_time + 1_000) * 1_000_000,
                )
            ],
        )

        assert (
            _archive_traces(
                store,
                default_trace_archival_location=server_archive_root.as_uri(),
                default_retention="1d",
                now_millis=now_millis,
            )
            == 1
        )

        trace_info = store.get_trace_info(trace_id)
        expected_workspace_archive_uri = append_to_uri_path(
            workspace_archive_root.as_uri(),
            exp_id,
            SqlAlchemyStore.TRACE_FOLDER_NAME,
            trace_id,
            SqlAlchemyStore.ARTIFACTS_FOLDER_NAME,
        )
        assert trace_info.tags[TraceTagKey.ARCHIVE_LOCATION] == expected_workspace_archive_uri

        archive_payload_path = (
            Path(local_file_uri_to_path(trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]))
            / TRACE_ARCHIVAL_FILENAME
        )
        assert archive_payload_path.is_file()

        assert store.delete_traces(exp_id, trace_ids=[trace_id]) == 1
        assert not archive_payload_path.exists()


def test_delete_traces_workspace_cleanup_selection_respects_active_workspace(
    store: SqlAlchemyStore, workspaces_enabled: bool
):
    if not workspaces_enabled:
        pytest.skip("Workspace cleanup scoping only applies when workspaces are enabled.")

    workspace_store = store._get_workspace_provider_instance()
    workspace_store.create_workspace(Workspace(name="team-b", description="other workspace"))

    trace_id = "tr-workspace-delete-scope"
    now_millis = 33 * 24 * 60 * 60 * 1000
    request_time = now_millis - 2 * 24 * 60 * 60 * 1000

    with TempDir() as tmp:
        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        default_archive_root = Path(tmp.path("default-archive"))
        team_b_archive_root = Path(tmp.path("team-b-archive"))
        default_archive_root.mkdir()
        team_b_archive_root.mkdir()
        workspace_store.update_workspace(
            Workspace(name="team-b", trace_archival_location=team_b_archive_root.as_uri())
        )

        with WorkspaceContext("team-b"):
            exp_id = store.create_experiment("archive-workspace-delete-scope")
            _create_trace(store, trace_id, exp_id, request_time=request_time)
            store.log_spans(
                exp_id,
                [
                    create_test_span(
                        trace_id,
                        span_id=911,
                        start_ns=request_time * 1_000_000,
                        end_ns=(request_time + 1_000) * 1_000_000,
                    )
                ],
            )

            assert (
                _archive_traces(
                    store,
                    default_trace_archival_location=default_archive_root.as_uri(),
                    default_retention="1d",
                    now_millis=now_millis,
                )
                == 1
            )
            archived_trace_info = store.get_trace_info(trace_id)

        archive_payload_path = (
            Path(local_file_uri_to_path(archived_trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]))
            / TRACE_ARCHIVAL_FILENAME
        )
        assert archive_payload_path.is_file()

        assert store.delete_traces(exp_id, trace_ids=[trace_id]) == 0
        assert archive_payload_path.is_file()

        with WorkspaceContext("team-b"):
            assert store.get_trace_info(trace_id).trace_id == trace_id


def test_archived_traces_with_missing_payload_return_empty_spans(
    store: SqlAlchemyStore,
):
    exp_id = store.create_experiment("archive-batch-get-missing-payload")
    archived_trace_id = "tr-archive-missing-payload"
    healthy_trace_id = "tr-archive-batch-healthy"
    now_millis = 25 * 24 * 60 * 60 * 1000
    archived_request_time = now_millis - 2 * 24 * 60 * 60 * 1000
    healthy_request_time = now_millis - 12 * 60 * 60 * 1000

    _create_trace(store, archived_trace_id, exp_id, request_time=archived_request_time)
    _create_trace(store, healthy_trace_id, exp_id, request_time=healthy_request_time)
    store.log_spans(
        exp_id,
        [
            create_test_span(
                archived_trace_id,
                span_id=151,
                start_ns=archived_request_time * 1_000_000,
                end_ns=(archived_request_time + 1_000) * 1_000_000,
            )
        ],
    )
    store.log_spans(
        exp_id,
        [
            create_test_span(
                healthy_trace_id,
                span_id=152,
                start_ns=healthy_request_time * 1_000_000,
                end_ns=(healthy_request_time + 1_000) * 1_000_000,
            )
        ],
    )

    with TempDir() as tmp:
        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        archive_root = Path(tmp.path("archive"))
        archive_root.mkdir()
        archived = _archive_traces(
            store,
            default_trace_archival_location=archive_root.as_uri(),
            default_retention="1d",
            now_millis=now_millis,
        )

        assert archived == 1
        archived_trace_info = store.get_trace_info(archived_trace_id)
        archive_payload_path = (
            Path(local_file_uri_to_path(archived_trace_info.tags[TraceTagKey.ARCHIVE_LOCATION]))
            / TRACE_ARCHIVAL_FILENAME
        )
        assert archive_payload_path.is_file()
        archive_payload_path.unlink()

        archived_trace = store.get_trace(archived_trace_id)
        assert archived_trace.info.trace_id == archived_trace_id
        assert archived_trace.data.spans == []

        batched_traces = store.batch_get_traces([archived_trace_id, healthy_trace_id])
        assert [trace.info.trace_id for trace in batched_traces] == [
            archived_trace_id,
            healthy_trace_id,
        ]
        assert batched_traces[0].data.spans == []
        assert [span.name for span in batched_traces[1].data.spans] == ["test_span"]


def test_archive_traces_rejects_unsupported_default_root_repository(store: SqlAlchemyStore):
    class UnsupportedArchiveRepo(ArtifactRepository):
        def log_artifact(self, local_file, artifact_path=None):
            raise NotImplementedError

        def list_artifacts(self, path=None):
            raise NotImplementedError

    with mock.patch(
        "mlflow.store.artifact.artifact_repository_registry.get_artifact_repository",
        return_value=UnsupportedArchiveRepo("dbfs:/archive/default"),
    ):
        with pytest.raises(
            MlflowException,
            match="does not support deleting archived payloads",
        ) as exc_info:
            _archive_traces(
                store=store,
                default_trace_archival_location="dbfs:/archive/default",
                default_retention="1d",
            )
    assert exc_info.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_archive_traces_rejects_unsupported_resolved_root_override(store: SqlAlchemyStore):
    class UnsupportedArchiveRepo(ArtifactRepository):
        def log_artifact(self, local_file, artifact_path=None):
            raise NotImplementedError

        def list_artifacts(self, path=None):
            raise NotImplementedError

    with (
        mock.patch.object(
            store,
            "resolve_trace_archival_config",
            return_value=ResolvedTraceArchivalConfig(
                config=TraceArchivalConfig(location="dbfs:/archive/override", retention="1d"),
                append_workspace_prefix=False,
            ),
        ),
        mock.patch(
            "mlflow.store.artifact.artifact_repository_registry.get_artifact_repository",
            return_value=UnsupportedArchiveRepo("dbfs:/archive/override"),
        ),
    ):
        with pytest.raises(
            MlflowException,
            match="resolved_trace_archival_location",
        ) as exc_info:
            _archive_traces(
                store=store,
                default_trace_archival_location="s3://archive/default",
                default_retention="1d",
            )
    assert exc_info.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def _extract_metadata_write_pairs(statement, parameters):
    """Extract (request_id, key) pairs written to trace_request_metadata, in order.

    Handles both dict-bound params (named placeholders) and positional tuple params
    (executemany), across dialects, by parsing the INSERT column list to locate the
    `key` and `request_id` positions.
    """
    if not re.search(r"\btrace_request_metadata\b", statement, re.IGNORECASE):
        return []
    if not re.search(r"\b(insert|update)\b", statement, re.IGNORECASE):
        return []

    # Normalize params into a list of rows. SQLAlchemy passes either a single dict,
    # a single positional tuple (one row), or a list of dicts/tuples (executemany).
    if isinstance(parameters, dict):
        param_rows = [parameters]
    elif (
        isinstance(parameters, (list, tuple))
        and parameters
        and isinstance(parameters[0], (dict, list, tuple))
    ):
        param_rows = list(parameters)
    elif isinstance(parameters, (list, tuple)):
        # A flat single row of scalar values, e.g. ("key", "value", "request_id").
        param_rows = [parameters]
    else:
        param_rows = [parameters]

    # Determine positional column order from the INSERT (…cols…) VALUES clause. The table
    # name may be quoted or schema-qualified by the dialect (e.g. "trace_request_metadata",
    # `trace_request_metadata`, [dbo].[trace_request_metadata]), so match the bare identifier
    # via a word boundary and allow any quoting/qualifier around it.
    col_order = None
    if m := re.search(
        r"insert\s+into\s+[^(]*\btrace_request_metadata\b[^(]*\(([^)]*)\)",
        statement,
        re.IGNORECASE,
    ):
        col_order = [c.strip().strip('"').strip("`").strip("[]") for c in m.group(1).split(",")]

    pairs = []
    for row in param_rows:
        if isinstance(row, dict):
            if "key" in row and "request_id" in row:
                # Single-row named params: {"key": ..., "value": ..., "request_id": ...}
                pairs.append((row["request_id"], row["key"]))
            elif any(k.startswith("key__") for k in row):
                # Multi-row cascade INSERT flattened into one dict with suffixed keys:
                # {"key__0": ..., "request_id__0": ..., "key__1": ..., ...}. Preserve N order.
                indices = sorted(
                    int(k.split("__", 1)[1]) for k in row if re.fullmatch(r"key__\d+", k)
                )
                pairs.extend(
                    (row[f"request_id__{i}"], row[f"key__{i}"])
                    for i in indices
                    if f"request_id__{i}" in row
                )
        elif isinstance(row, (list, tuple)) and col_order:
            try:
                key_idx = col_order.index("key")
                rid_idx = col_order.index("request_id")
            except ValueError:
                continue
            if len(row) > max(key_idx, rid_idx):
                pairs.append((row[rid_idx], row[key_idx]))
    return pairs


def _capture_trace_metadata_write_keys(
    store: SqlAlchemyStore,
) -> tuple[list[str], Callable[[], None]]:
    """Capture, in execution order, the `key` values written to trace_request_metadata."""
    captured: list[str] = []

    def _listener(_conn, _cursor, statement, parameters, _context, _executemany):
        captured.extend(key for _rid, key in _extract_metadata_write_pairs(statement, parameters))

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", _listener)
    return captured, lambda: sqlalchemy.event.remove(
        store.engine, "before_cursor_execute", _listener
    )


def test_start_trace_writes_metadata_in_sorted_key_order(store: SqlAlchemyStore):
    """start_trace() must write trace_request_metadata rows in a deterministic, sorted
    key order so that two concurrent transactions acquire the PK-index locks in the same
    order and cannot deadlock (issue #24332).
    """
    experiment_id = store.create_experiment("sorted-order-start-trace")
    trace_id = f"tr-{uuid.uuid4().hex}"
    # Deliberately supply metadata whose natural dict order is NOT sorted.
    trace_metadata = {
        "mlflow.trace.tokenUsage": json.dumps({"input_tokens": 10}),
        "mlflow.traceInputs": "in",
        "mlflow.trace.cost": json.dumps({"total": 0.1}),
        "mlflow.traceOutputs": "out",
    }
    captured, remove = _capture_trace_metadata_write_keys(store)
    try:
        _create_trace(store, trace_id, experiment_id, trace_metadata=trace_metadata)
    finally:
        remove()

    metadata_keys = [k for k in captured if k in trace_metadata]
    assert metadata_keys, "expected trace_request_metadata writes to be captured"
    assert metadata_keys == sorted(metadata_keys)


def test_deprecated_start_trace_v2_writes_metadata_in_sorted_key_order(store: SqlAlchemyStore):
    """The legacy V2 start-trace path must also write metadata in sorted key order, so it
    keeps a consistent PK-index lock order with the other writers (issue #24332).
    """
    experiment_id = store.create_experiment("sorted-order-v2")
    # Metadata whose natural dict order is NOT sorted.
    request_metadata = {"rq_z": "z", "rq_a": "a", "rq_m": "m"}
    captured, remove = _capture_trace_metadata_write_keys(store)
    try:
        store.deprecated_start_trace_v2(
            experiment_id=experiment_id,
            timestamp_ms=1234,
            request_metadata=request_metadata,
            tags={},
        )
    finally:
        remove()

    metadata_keys = [k for k in captured if k in request_metadata]
    assert metadata_keys, "expected trace_request_metadata writes to be captured"
    assert metadata_keys == sorted(metadata_keys)


def test_log_spans_writes_metadata_in_sorted_key_order(store: SqlAlchemyStore):
    """log_spans() must write trace_request_metadata rows in a deterministic, sorted
    key order (both across trace_ids and across keys within a trace) so concurrent
    log_spans/start_trace transactions cannot deadlock (issue #24332).
    """
    experiment_id = store.create_experiment("sorted-order-log-spans")
    # Two trace_ids in a single batch, deliberately in non-sorted order, each carrying
    # token-usage + session so multiple metadata keys are written per trace.
    trace_id_b = "tr-bbbb" + uuid.uuid4().hex
    trace_id_a = "tr-aaaa" + uuid.uuid4().hex

    def _usage_span(trace_id, span_id_num, session_id):
        otel_span = create_test_otel_span(
            trace_id=trace_id,
            name="llm_call",
            trace_id_num=span_id_num,
            span_id_num=span_id_num,
        )
        otel_span._attributes = {
            "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
            SpanAttributeKey.SESSION_ID: json.dumps(session_id, cls=TraceJSONEncoder),
            "user.id": json.dumps(f"user-{session_id}", cls=TraceJSONEncoder),
            SpanAttributeKey.CHAT_USAGE: json.dumps({
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }),
        }
        return create_mlflow_span(otel_span, trace_id, "LLM")

    # Pass trace_id_b's span first so the defaultdict order is [b, a] (not sorted).
    spans = [
        _usage_span(trace_id_b, 222, "sess-b"),
        _usage_span(trace_id_a, 111, "sess-a"),
    ]

    captured_pairs: list[tuple[str, str]] = []

    def _listener(_conn, _cursor, statement, parameters, _context, _executemany):
        captured_pairs.extend(_extract_metadata_write_pairs(statement, parameters))

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", _listener)
    try:
        store.log_spans(experiment_id, spans)
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", _listener)

    assert captured_pairs, "expected trace_request_metadata writes to be captured"
    captured_request_ids = [rid for rid, _key in captured_pairs]

    # Both traces must actually have been written, else the ordering assertions are vacuous.
    assert {trace_id_a, trace_id_b} <= set(captured_request_ids)

    # request_ids must be written in a deterministic (sorted) order across traces.
    seen_request_ids = list(dict.fromkeys(captured_request_ids))
    assert seen_request_ids == sorted(seen_request_ids)

    # Within each trace_id, keys must be written in sorted order.
    keys_by_request: dict[str, list[str]] = {}
    for rid, key in captured_pairs:
        keys_by_request.setdefault(rid, []).append(key)
    for rid, keys in keys_by_request.items():
        assert keys == sorted(keys), f"keys for {rid} not sorted: {keys}"


def test_start_trace_conflict_path_merges_metadata_in_sorted_key_order(
    store: SqlAlchemyStore,
):
    """The IntegrityError conflict path is where the reported start_trace()/log_spans()
    race actually occurs (issue #24332): log_spans() creates the trace first, then
    start_trace() hits IntegrityError and upserts custom metadata via per-row
    session.merge(). This test forces that branch and asserts merges emit keys in sorted
    order — the happy-path tests never execute these lines, so a regression that dropped
    the sort there would otherwise pass CI silently.

    We spy on Session.merge (the ORM operation the conflict branch actually uses) rather
    than the SQL cursor, because the merges here emit UPDATE statements (the keys were
    already inserted by log_spans) whose positional params carry no parseable column list.
    """
    experiment_id = store.create_experiment("sorted-order-conflict-path")
    trace_id = f"tr-{uuid.uuid4().hex}"

    # 1. Create the trace via log_spans() first so start_trace() below collides on the PK
    # and takes the IntegrityError conflict path.
    otel_span = create_test_otel_span(
        trace_id=trace_id, name="llm_call", trace_id_num=111, span_id_num=111
    )
    otel_span._attributes = {
        "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
        SpanAttributeKey.CHAT_USAGE: json.dumps({
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }),
    }
    store.log_spans(experiment_id, [create_mlflow_span(otel_span, trace_id, "LLM")])

    # 2. Record the key order of every metadata row merged during start_trace().
    merged_metadata_keys: list[str] = []
    real_merge = sqlalchemy.orm.Session.merge

    def _spy_merge(self, instance, *args, **kwargs):
        if isinstance(instance, SqlTraceMetadata) and instance.request_id == trace_id:
            merged_metadata_keys.append(instance.key)
        return real_merge(self, instance, *args, **kwargs)

    # Metadata whose natural dict order is not sorted. Token usage differs from the
    # log_spans value so the conflict path also has to replace authoritative columns.
    trace_metadata = {
        "mlflow.traceOutputs": "out",
        "mlflow.trace.tokenUsage": json.dumps({
            "input_tokens": 200,
            "output_tokens": 70,
            "total_tokens": 270,
        }),
        "mlflow.traceInputs": "in",
    }
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=0,
        execution_duration=1,
        state=TraceState.OK,
        tags={},
        trace_metadata=trace_metadata,
    )

    with mock.patch.object(sqlalchemy.orm.Session, "merge", _spy_merge):
        store.start_trace(trace_info)

    # Multiple keys must be merged, else the ordering assertion is vacuous.
    assert len(merged_metadata_keys) >= 2, merged_metadata_keys
    assert merged_metadata_keys == sorted(merged_metadata_keys)
    with store.ManagedSessionMaker() as session:
        sql_trace_info = session.get(SqlTraceInfo, trace_id)
        assert (
            sql_trace_info.input_tokens,
            sql_trace_info.output_tokens,
            sql_trace_info.total_tokens,
        ) == (200, 70, 270)
        assert (
            session.query(SqlTraceMetrics).filter(SqlTraceMetrics.request_id == trace_id).count()
            == 0
        )


@pytest.mark.parametrize(
    "table_ref",
    [
        "trace_request_metadata",
        '"trace_request_metadata"',
        "`trace_request_metadata`",
        "[trace_request_metadata]",
        "[dbo].[trace_request_metadata]",
        'public."trace_request_metadata"',
    ],
)
def test_extract_metadata_write_pairs_parses_quoted_and_qualified_table_names(table_ref):
    """The INSERT column-list parser must recover positional (request_id, key) tuples
    regardless of how the dialect quotes or schema-qualifies the table name. If the
    column order can't be parsed, tuple-param writes are silently dropped and the
    sorted-order assertions become vacuous across backends.
    """
    statement = f"INSERT INTO {table_ref} (request_id, key, value) VALUES (?, ?, ?)"
    # Positional tuple params (executemany-style), two rows.
    parameters = [("tr-1", "alpha", "v1"), ("tr-1", "beta", "v2")]

    pairs = _extract_metadata_write_pairs(statement, parameters)

    assert pairs == [("tr-1", "alpha"), ("tr-1", "beta")]


def _make_deadlock_exception() -> MlflowException:
    # Mirrors exactly what mlflow.store.db.utils re-raises a psycopg2 DeadlockDetected /
    # sqlalchemy OperationalError as when a transaction is killed by the DB:
    # MlflowException(message=..., error_code=TEMPORARILY_UNAVAILABLE) (int error code).
    return MlflowException(
        "(psycopg2.errors.DeadlockDetected) deadlock detected",
        error_code=TEMPORARILY_UNAVAILABLE,
    )


def test_start_trace_retries_on_deadlock(store: SqlAlchemyStore):
    """start_trace() must retry (not silently drop the trace) when the DB kills its
    transaction with a deadlock, and ultimately persist the trace (#24332).

    A genuine ``sqlalchemy.exc.OperationalError`` is raised from inside the managed
    session (via ``Session.flush``) rather than a pre-built ``MlflowException``, so the
    full production seam is exercised end-to-end: ``make_managed_session`` wraps it to
    ``TEMPORARILY_UNAVAILABLE`` (`db/utils.py`), then ``_run_with_deadlock_retry`` matches
    the error code + "deadlock" substring and retries. If either half of that seam drifts,
    the safety net silently stops retrying and this test fails.
    """
    experiment_id = store.create_experiment("start-trace-deadlock-retry")
    trace_id = f"tr-{uuid.uuid4().hex}"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=0,
        execution_duration=1,
        state=TraceState.OK,
        tags={},
        trace_metadata={},
    )

    real_flush = sqlalchemy.orm.Session.flush
    flush_calls = {"n": 0}

    def _flaky_flush(self, *args, **kwargs):
        flush_calls["n"] += 1
        if flush_calls["n"] == 1:
            raise sqlalchemy.exc.OperationalError(
                "INSERT INTO trace_request_metadata ...",
                {},
                Exception("deadlock detected"),
            )
        return real_flush(self, *args, **kwargs)

    with (
        mock.patch.object(sqlalchemy.orm.Session, "flush", _flaky_flush),
        mock.patch("mlflow.store.tracking.sqlalchemy_store.time.sleep"),
    ):
        result = store.start_trace(trace_info)

    assert flush_calls["n"] >= 2  # first flush deadlocked, retry re-ran and succeeded
    assert result.trace_id == trace_id
    assert store.get_trace_info(trace_id).trace_id == trace_id


def test_start_trace_gives_up_after_max_deadlock_retries(store: SqlAlchemyStore):
    # A persistent deadlock must eventually surface (bounded retry), not loop forever.
    experiment_id = store.create_experiment("start-trace-deadlock-giveup")
    trace_info = TraceInfo(
        trace_id=f"tr-{uuid.uuid4().hex}",
        trace_location=trace_location.TraceLocation.from_experiment_id(experiment_id),
        request_time=0,
        execution_duration=1,
        state=TraceState.OK,
        tags={},
        trace_metadata={},
    )

    with (
        mock.patch.object(
            SqlAlchemyTraceStore, "_start_trace_once", side_effect=_make_deadlock_exception()
        ),
        mock.patch("mlflow.store.tracking.sqlalchemy_store.time.sleep"),
        pytest.raises(MlflowException, match="deadlock"),
    ):
        store.start_trace(trace_info)


def test_log_spans_retries_on_deadlock(store: SqlAlchemyStore):
    # log_spans() must retry when the DB kills its transaction with a deadlock (#24332).
    experiment_id = store.create_experiment("log-spans-deadlock-retry")
    trace_id = f"tr-{uuid.uuid4().hex}"
    span = create_test_span(trace_id, name="llm_call", span_id=111, span_type="LLM")

    real_log_spans = SqlAlchemyTraceStore._log_spans_once
    calls = {"n": 0}

    def _flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _make_deadlock_exception()
        return real_log_spans(self, *args, **kwargs)

    with (
        mock.patch.object(SqlAlchemyTraceStore, "_log_spans_once", _flaky),
        mock.patch("mlflow.store.tracking.sqlalchemy_store.time.sleep"),
    ):
        store.log_spans(experiment_id, [span])

    assert calls["n"] == 2
    assert store.get_trace_info(trace_id).trace_id == trace_id
