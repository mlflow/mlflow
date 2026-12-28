import logging
from unittest import mock

import pytest

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.store.tracking.dbmodels.models import SqlSpanSkillLink
from mlflow.store.tracking.utils.skill_links import extract_span_skill_links
from mlflow.tracking._tracking_service.utils import _use_tracking_uri
from mlflow.utils.validation import MAX_SKILL_VERSION
from mlflow.utils.workspace_context import WorkspaceContext

from tests.store.tracking.sqlalchemy_store.conftest import create_test_span

pytestmark = pytest.mark.notrackingurimock


def _attributes(**overrides):
    values = {"workspace": "shared", "name": "code-review", "version": 3}
    values.update(overrides)
    return {f"mlflow.skill.{key}": value for key, value in values.items()}


def _links(store):
    with store.ManagedSessionMaker() as session:
        return {
            (
                row.trace_id,
                row.span_id,
                row.skill_workspace,
                row.skill_organization,
                row.skill_name,
                row.skill_version,
                row.role,
            ): row.created_at
            for row in store._get_query(session, SqlSpanSkillLink).all()
        }


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_log_spans_materializes_skill_links(store, is_async):
    experiment_id = store.create_experiment("skill-links")
    spans = [
        create_test_span("tr-first", span_id=1, attributes=_attributes()),
        create_test_span("tr-first", span_id=2, attributes=_attributes(role="usage")),
        create_test_span(
            "tr-second",
            span_id=3,
            attributes=_attributes(name="another", organization="acme.ai-tools"),
        ),
    ]

    with mock.patch(
        "mlflow.MlflowClient", side_effect=RuntimeError("Registry unavailable")
    ) as client:
        if is_async:
            assert await store.log_spans_async(experiment_id, spans) == spans
        else:
            assert store.log_spans(experiment_id, spans) == spans
    client.assert_not_called()

    expected = {
        ("tr-first", spans[0].span_id, "shared", "", "code-review", 3, "activation"),
        ("tr-first", spans[1].span_id, "shared", "", "code-review", 3, "usage"),
        ("tr-second", spans[2].span_id, "shared", "acme.ai-tools", "another", 3, "activation"),
    }
    assert _links(store).keys() == expected
    assert len(store.get_trace("tr-first").data.spans) == 2
    assert len(store.get_trace("tr-second").data.spans) == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("workspace", None),
        ("workspace", ""),
        ("workspace", 1),
        ("workspace", "w" * 64),
        pytest.param("workspace", "sha\x00red", id="nul-workspace"),
        pytest.param("workspace", "team_a", id="search-workspace-underscore"),
        pytest.param("workspace", "Shared", id="search-workspace-uppercase"),
        pytest.param("workspace", "x", id="search-workspace-length"),
        ("name", None),
        ("name", ""),
        ("name", ["code-review"]),
        ("name", "n" * 129),
        pytest.param("name", "n" * 65, id="registry-name-length"),
        pytest.param("name", "Code-Review", id="registry-name-uppercase"),
        pytest.param("name", "code review", id="registry-name-whitespace"),
        pytest.param("name", "review-🤖", id="registry-name-emoji"),
        pytest.param("name", "code\x00review", id="nul-name"),
        ("version", None),
        ("version", "0"),
        ("version", str(MAX_SKILL_VERSION + 1)),
        ("version", "latest"),
        ("version", True),
        ("version", 3.0),
        ("version", 0),
        ("version", -1),
        ("version", MAX_SKILL_VERSION + 1),
        ("organization", None),
        ("organization", 1),
        ("organization", "o" * 65),
        pytest.param("organization", "Acme", id="registry-organization-uppercase"),
        pytest.param("organization", "acme team", id="registry-organization-whitespace"),
        pytest.param("organization", "acme🤖", id="registry-organization-emoji"),
        pytest.param("organization", "acme..ai", id="registry-organization-periods"),
        pytest.param("organization", "ac\x00me", id="nul-organization"),
        ("role", None),
        ("role", ""),
        ("role", "unknown"),
        ("role", ["activation"]),
    ],
)
def test_log_spans_skips_invalid_skill_observations(store, caplog, field, value):
    experiment_id = store.create_experiment("invalid-skill-links")
    spans = [
        create_test_span("tr-mixed", span_id=1, attributes=_attributes(**{field: value})),
        create_test_span("tr-mixed", span_id=2, attributes=_attributes()),
        create_test_span("tr-ordinary", span_id=3),
    ]

    with caplog.at_level(logging.WARNING):
        assert store.log_spans(experiment_id, spans) == spans

    assert len(store.get_trace("tr-mixed").data.spans) == 2
    assert len(store.get_trace("tr-ordinary").data.spans) == 1
    assert _links(store).keys() == {
        ("tr-mixed", spans[1].span_id, "shared", "", "code-review", 3, "activation")
    }
    assert "Ignoring invalid skill attributes" in caplog.text
    assert spans[0].span_id in caplog.text


@pytest.mark.parametrize("field", ["workspace", "name", "version"])
def test_log_spans_skips_incomplete_skill_attributes(store, caplog, field):
    experiment_id = store.create_experiment("incomplete-skill-links")
    attributes = _attributes()
    del attributes[f"mlflow.skill.{field}"]
    span = create_test_span("tr-incomplete", attributes=attributes)

    store.log_spans(experiment_id, [span])

    assert store.get_trace_info(span.trace_id).trace_id == span.trace_id
    assert _links(store) == {}
    assert "Ignoring invalid skill attributes" in caplog.text


@pytest.mark.parametrize("attributes", [{}, {"mlflow.skill.digest": "unused"}])
def test_log_spans_without_skill_declarations_does_not_write_links(store, caplog, attributes):
    experiment_id = store.create_experiment("ordinary-trace")
    span = create_test_span("tr-ordinary", attributes=attributes)

    with mock.patch.object(store.trace_store, "upsert_span_skill_links") as upsert:
        assert store.log_spans(experiment_id, [span]) == [span]
    upsert.assert_not_called()

    assert store.get_trace_info(span.trace_id).trace_id == span.trace_id
    assert "skill" not in caplog.text.lower()


def test_log_spans_skill_links_are_idempotent_and_activation_wins(store):
    experiment_id = store.create_experiment("retry-skill-links")
    usage = create_test_span("tr-retry", attributes=_attributes(role="usage"))
    activation = create_test_span("tr-retry", attributes=_attributes())

    store.log_spans(experiment_id, [usage])
    (created_at,) = _links(store).values()
    store.log_spans(experiment_id, [usage, activation, usage])
    store.log_spans(experiment_id, [usage])

    assert _links(store) == {
        ("tr-retry", usage.span_id, "shared", "", "code-review", 3, "activation"): created_at
    }


def test_log_spans_skill_write_failure_is_isolated_and_retryable(store, caplog):
    experiment_id = store.create_experiment("skill-write-failure")
    spans = [
        create_test_span("tr-failed-link", attributes=_attributes()),
        create_test_span("tr-good-link", attributes=_attributes()),
    ]
    original_upsert = store.trace_store.upsert_span_skill_links

    def upsert(trace_id, links):
        assert store.get_trace_info(trace_id).trace_id == trace_id
        if trace_id == "tr-failed-link":
            raise RuntimeError("Link storage unavailable")
        return original_upsert(trace_id, links)

    with mock.patch.object(
        store.trace_store, "upsert_span_skill_links", side_effect=upsert
    ) as write:
        assert store.log_spans(experiment_id, spans) == spans
    assert write.call_count == 2
    assert {key[0] for key in _links(store)} == {"tr-good-link"}
    assert "Failed to persist skill links for trace tr-failed-link" in caplog.text
    assert len(store.get_trace("tr-failed-link").data.spans) == 1

    store.log_spans(experiment_id, spans)
    assert {key[0] for key in _links(store)} == {"tr-good-link", "tr-failed-link"}


def test_log_spans_skill_extraction_failure_is_isolated(store, caplog):
    experiment_id = store.create_experiment("skill-extraction-failure")
    spans = [
        create_test_span("tr-extraction", span_id=1, attributes=_attributes()),
        create_test_span("tr-extraction", span_id=2, attributes=_attributes()),
    ]

    def extract(span):
        if span is spans[0]:
            raise RuntimeError("Decode failed")
        return extract_span_skill_links(span)

    with mock.patch(
        "mlflow.store.tracing.sqlalchemy_store.extract_span_skill_links", side_effect=extract
    ) as get:
        assert store.log_spans(experiment_id, spans) == spans
    assert get.call_args_list == [mock.call(span) for span in spans]

    assert {key[1] for key in _links(store)} == {spans[1].span_id}
    assert len(store.get_trace("tr-extraction").data.spans) == 2
    assert "Failed to extract skill links" in caplog.text


def test_failed_span_ingestion_never_writes_skill_links(store):
    first = store.create_experiment("first")
    second = store.create_experiment("second")
    span = create_test_span("tr-owned", attributes=_attributes())
    store.log_spans(first, [span])
    before = _links(store)

    with (
        mock.patch.object(store.trace_store, "upsert_span_skill_links") as upsert,
        pytest.raises(MlflowException, match="another experiment"),
    ):
        store.log_spans(second, [span])
    upsert.assert_not_called()
    assert _links(store) == before


@pytest.mark.parametrize("workspaces_enabled", [True], indirect=True)
def test_ingested_skill_links_follow_the_trace_workspace(store):
    with WorkspaceContext("trace-owner"):
        experiment_id = store.create_experiment("owner")
        span = create_test_span("tr-owned", attributes=_attributes(workspace="skill-owner"))
        store.log_spans(experiment_id, [span])
        assert len(_links(store)) == 1

    with WorkspaceContext("skill-owner"):
        experiment_id = store.create_experiment("other")
        assert _links(store) == {}
        foreign_span = create_test_span(
            "tr-owned", span_id=2, attributes=_attributes(name="foreign")
        )
        store.log_spans(experiment_id, [foreign_span])
        assert _links(store) == {}

    with WorkspaceContext("trace-owner"):
        assert len(_links(store)) == 1
        assert [s.span_id for s in store.get_trace("tr-owned").data.spans] == [span.span_id]


def test_sdk_link_skill_persists_through_normal_export(store, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")
    # _use_tracking_uri restores the global override, but can unset CI's environment-only URI.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", store.db_uri)
    with _use_tracking_uri(store.db_uri):
        experiment_id = store.create_experiment("sdk-skill-link")
        mlflow.set_experiment(experiment_id=experiment_id)

        with mlflow.start_span("review") as span:
            span.link_skill(name="code-review", version=3, workspace="shared")

        mlflow.flush_trace_async_logging()
        assert _links(store).keys() == {
            (span.trace_id, span.span_id, "shared", "", "code-review", 3, "activation")
        }


@pytest.mark.parametrize(
    ("version", "name", "organization"),
    [(1, "a", ""), (MAX_SKILL_VERSION, "n" * 64, "o" * 64)],
)
def test_log_spans_accepts_skill_identity_boundaries(store, version, name, organization):
    experiment_id = store.create_experiment("skill-version-boundaries")
    span = create_test_span(
        "tr-boundary", attributes=_attributes(version=version, name=name, organization=organization)
    )

    store.log_spans(experiment_id, [span])

    assert _links(store).keys() == {
        (span.trace_id, span.span_id, "shared", organization, name, version, "activation")
    }
