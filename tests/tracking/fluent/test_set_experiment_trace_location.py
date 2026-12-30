import logging
from unittest import mock

import pytest

import mlflow
from mlflow.entities import Experiment
from mlflow.entities.experiment_tag import ExperimentTag
from mlflow.entities.trace_location import UnityCatalog
from mlflow.exceptions import MlflowException
from mlflow.tracking._uc_upsell import show_existing_experiment_upsell, show_new_experiment_upsell
from mlflow.tracking.fluent import (
    _resolve_experiment_to_trace_location,
    _sync_trace_destination_and_provider,
)
from mlflow.utils.mlflow_tags import (
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_ANNOTATIONS_TABLE,
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_ATTACHMENT_VOLUME,
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH,
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_LOG_STORAGE_TABLE,
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_SPAN_STORAGE_TABLE,
)


def _experiment(tags=None):
    tag_entities = [ExperimentTag(k, v) for k, v in (tags or {}).items()]
    return Experiment(
        experiment_id="123",
        name="test-experiment",
        artifact_location="file:/tmp",
        lifecycle_stage="active",
        tags=tag_entities,
    )


def test_invalid_type_raises():
    with pytest.raises(MlflowException, match="UnityCatalog"):
        _resolve_experiment_to_trace_location(
            experiment=_experiment(),
            trace_location="not-a-location",
        )


def test_uc_schema_location_is_rejected():
    from mlflow.entities.trace_location import UCSchemaLocation

    with pytest.raises(MlflowException, match="UnityCatalog"):
        _resolve_experiment_to_trace_location(
            experiment=_experiment(),
            trace_location=UCSchemaLocation("catalog", "schema"),
        )


def test_no_trace_location_returns_none():
    result = _resolve_experiment_to_trace_location(
        experiment=_experiment(),
        trace_location=None,
    )
    assert result is None


def test_non_databricks_backend_raises():
    with (
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="file:///tmp"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=False),
    ):
        with pytest.raises(MlflowException, match="only supported with a Databricks tracking URI"):
            _resolve_experiment_to_trace_location(
                experiment=_experiment(),
                trace_location=UnityCatalog("catalog", "schema", "prefix"),
            )


def test_set_experiment_with_table_prefix_env_var_points_to_trace_location_param(monkeypatch):
    from mlflow.tracing.provider import _get_tracer

    monkeypatch.setenv("MLFLOW_TRACING_DESTINATION", "catalog.schema.prefix")

    mlflow.tracing.reset()
    mlflow.set_experiment("test-experiment")

    # The error surfaces lazily at trace creation time (provider init),
    # not eagerly at set_experiment time.
    with pytest.raises(
        MlflowException,
        match=r"Unity Catalog table-prefix destinations "
        r"\(<catalog_name>\.<schema_name>\.<table_prefix>\) are not supported in "
        r"MLFLOW_TRACING_DESTINATION.*Use `mlflow\.set_experiment",
    ):
        _get_tracer("test")

    mlflow.tracing.reset()


def test_set_experiment_defaults_empty_prefix_to_experiment_id():
    resolved = UnityCatalog("catalog", "schema", table_prefix="123")

    with (
        mock.patch("mlflow.tracking.fluent.TrackingServiceClient") as mock_client_cls,
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            return_value=resolved,
        ) as mock_resolve,
        mock.patch("mlflow.tracking.fluent._sync_trace_destination_and_provider"),
    ):
        client = mock_client_cls.return_value
        client.get_experiment_by_name.return_value = _experiment()  # experiment_id="123"

        original = UnityCatalog("catalog", "schema")  # no prefix
        mlflow.set_experiment("test-experiment", trace_location=original)

        # Verify _resolve was called with a location that has the experiment ID as prefix
        _, kwargs = mock_resolve.call_args
        passed_location = kwargs["trace_location"]
        assert passed_location.table_prefix == "123"
        assert passed_location.catalog_name == "catalog"
        assert passed_location.schema_name == "schema"

        # Original object should not be mutated
        assert original.table_prefix is None


def test_creates_and_links_when_no_existing_location(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACING_SQL_WAREHOUSE_ID", "warehouse-1")
    requested = UnityCatalog("catalog", "schema", table_prefix="prefix")
    resolved = UnityCatalog("catalog", "schema", table_prefix="prefix")

    with (
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="databricks"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True),
        mock.patch("mlflow.tracing.client.TracingClient") as tc_cls,
    ):
        tc = tc_cls.return_value
        tc._create_or_get_trace_location.return_value = resolved

        result = _resolve_experiment_to_trace_location(
            experiment=_experiment(),
            trace_location=requested,
        )

        assert result is resolved
        tc._create_or_get_trace_location.assert_called_once_with(requested, "warehouse-1")
        tc._link_trace_location.assert_called_once_with(
            experiment_id="123",
            location=resolved,
        )


def test_noop_when_existing_location_matches():
    requested = UnityCatalog("catalog", "schema", table_prefix="prefix")
    experiment = _experiment(
        tags={
            MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH: "catalog.schema.prefix",
            MLFLOW_EXPERIMENT_DATABRICKS_TRACE_SPAN_STORAGE_TABLE: (
                "catalog.schema.prefix_otel_spans"
            ),
            MLFLOW_EXPERIMENT_DATABRICKS_TRACE_LOG_STORAGE_TABLE: (
                "catalog.schema.prefix_otel_logs"
            ),
            MLFLOW_EXPERIMENT_DATABRICKS_TRACE_ANNOTATIONS_TABLE: (
                "catalog.schema.prefix_annotations"
            ),
        }
    )

    with (
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="databricks"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True),
    ):
        result = _resolve_experiment_to_trace_location(
            experiment=experiment,
            trace_location=requested,
        )

        assert result == requested
        assert result._otel_spans_table_name == "catalog.schema.prefix_otel_spans"
        assert result._otel_logs_table_name == "catalog.schema.prefix_otel_logs"
        assert result._annotations_table_name == "catalog.schema.prefix_annotations"


def test_errors_when_existing_location_differs():
    requested = UnityCatalog("catalog", "schema", table_prefix="new_prefix")
    experiment = _experiment(
        tags={MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH: "catalog.schema.old_prefix"}
    )

    with (
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="databricks"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True),
    ):
        with pytest.raises(MlflowException, match="already linked to a different"):
            _resolve_experiment_to_trace_location(
                experiment=experiment,
                trace_location=requested,
            )


def test_existing_uc_schema_destination_rejects_table_prefix():
    requested = UnityCatalog("catalog", "schema", table_prefix="pfx")
    experiment = _experiment(
        tags={MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH: "catalog.schema"}
    )

    with (
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="databricks"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True),
    ):
        with pytest.raises(MlflowException, match="already linked to a different"):
            _resolve_experiment_to_trace_location(
                experiment=experiment,
                trace_location=requested,
            )


def test_link_failure_on_new_experiment_includes_retry_guidance():
    with (
        mock.patch("mlflow.tracking.fluent.TrackingServiceClient") as mock_client_cls,
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            side_effect=MlflowException("backend error"),
        ) as mock_resolve,
    ):
        client = mock_client_cls.return_value
        # Simulate: experiment_name lookup returns None (not found) -> create -> get
        client.get_experiment_by_name.return_value = None
        client.create_experiment.return_value = "456"
        new_exp = _experiment()
        client.get_experiment.return_value = new_exp

        with pytest.raises(
            MlflowException, match="fix the issue and call set_experiment again"
        ) as exc_info:
            mlflow.set_experiment(
                "new-exp",
                trace_location=UnityCatalog("cat", "sch", "pfx"),
            )

        assert "backend error" in exc_info.value.message
        mock_resolve.assert_called_once()


def test_link_failure_on_existing_experiment_reraises_original():
    with (
        mock.patch("mlflow.tracking.fluent.TrackingServiceClient") as mock_client_cls,
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            side_effect=MlflowException("backend error"),
        ) as mock_resolve,
    ):
        client = mock_client_cls.return_value
        # Simulate: experiment already exists
        client.get_experiment_by_name.return_value = _experiment()

        with pytest.raises(MlflowException, match="backend error"):
            mlflow.set_experiment(
                "test-experiment",
                trace_location=UnityCatalog("cat", "sch", "pfx"),
            )

        mock_resolve.assert_called_once()


def test_set_experiment_wires_trace_location_to_returned_experiment():
    resolved = UnityCatalog("catalog", "schema", table_prefix="pfx")

    with (
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            return_value=resolved,
        ) as mock_register,
        mock.patch(
            "mlflow.tracking.fluent._sync_trace_destination_and_provider",
        ) as mock_sync,
    ):
        experiment = mlflow.set_experiment("test-trace-loc-integration")

    mock_register.assert_called_once()
    _, kwargs = mock_register.call_args
    assert kwargs["experiment"].name == "test-trace-loc-integration"
    mock_sync.assert_called_once_with(resolved)
    assert experiment.trace_location is resolved


def test_set_experiment_with_trace_location_installs_uc_processor():
    from mlflow.tracing.export.uc_table import DatabricksUCTableSpanExporter
    from mlflow.tracing.processor.uc_table import DatabricksUCTableSpanProcessor
    from mlflow.tracing.provider import _MLFLOW_TRACE_USER_DESTINATION, _get_tracer

    resolved = UnityCatalog("catalog", "schema", table_prefix="pfx")
    mlflow.tracing.reset()
    _MLFLOW_TRACE_USER_DESTINATION.reset()

    with (
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            return_value=resolved,
        ) as mock_register,
    ):
        experiment = mlflow.set_experiment("test-uc-processor")

    mock_register.assert_called_once()
    assert experiment.trace_location is resolved

    tracer = _get_tracer("test")
    processors = tracer.span_processor._span_processors
    assert len(processors) == 1
    assert isinstance(processors[0], DatabricksUCTableSpanProcessor)
    assert isinstance(processors[0].span_exporter, DatabricksUCTableSpanExporter)

    _MLFLOW_TRACE_USER_DESTINATION.reset()
    mlflow.tracing.reset()


def test_set_experiment_without_trace_location_does_not_install_uc_processor():
    from mlflow.tracing.processor.uc_table import DatabricksUCTableSpanProcessor
    from mlflow.tracing.provider import _MLFLOW_TRACE_USER_DESTINATION, _get_tracer

    mlflow.tracing.reset()
    _MLFLOW_TRACE_USER_DESTINATION.reset()

    mlflow.set_experiment("test-no-uc-processor")

    tracer = _get_tracer("test")
    processors = tracer.span_processor._span_processors
    assert all(not isinstance(p, DatabricksUCTableSpanProcessor) for p in processors)

    _MLFLOW_TRACE_USER_DESTINATION.reset()
    mlflow.tracing.reset()


@pytest.fixture
def _clean_tracing_state():
    from mlflow.tracing.provider import _MLFLOW_TRACE_USER_DESTINATION, provider

    _MLFLOW_TRACE_USER_DESTINATION.reset()
    provider.reset()
    yield _MLFLOW_TRACE_USER_DESTINATION, provider
    _MLFLOW_TRACE_USER_DESTINATION.reset()
    provider.reset()


def test_sync_fresh_session_with_uc_location_sets_destination_only(_clean_tracing_state):
    destination_registry, _ = _clean_tracing_state
    location = UnityCatalog("catalog", "schema", table_prefix="pfx")

    _sync_trace_destination_and_provider(location)

    assert destination_registry.get() is location


def test_sync_experiment_switch_with_uc_location_resets_and_sets_new(_clean_tracing_state):
    destination_registry, prov = _clean_tracing_state
    destination_registry.set(UnityCatalog("catalog", "schema", table_prefix="old"))
    prov.once._done = True

    new_location = UnityCatalog("catalog", "schema", table_prefix="new")
    _sync_trace_destination_and_provider(new_location)

    assert destination_registry.get() is new_location
    assert not prov.once._done


def test_sync_experiment_switch_without_location_clears_and_resets(_clean_tracing_state):
    destination_registry, prov = _clean_tracing_state
    destination_registry.set(UnityCatalog("catalog", "schema", table_prefix="old"))
    prov.once._done = True

    _sync_trace_destination_and_provider(None)

    assert destination_registry.get() is None
    assert not prov.once._done


def test_sync_fresh_session_without_location_is_noop(_clean_tracing_state):
    destination_registry, prov = _clean_tracing_state

    _sync_trace_destination_and_provider(None)

    assert destination_registry.get() is None
    assert not prov.once._done


def test_show_uc_upsell_message_existing_experiment():
    with mock.patch("mlflow.tracking._uc_upsell.eprint") as mock_eprint:
        show_existing_experiment_upsell()
        mock_eprint.assert_called_once_with(
            "\033[1;38;5;208mIf you are using MLflow Tracing, you can migrate your traces "
            "to Unity Catalog for unlimited storage, fine-grained access controls, "
            "and queryability from notebooks, SQL, and dashboards. "
            "\033[94mLearn more: https://docs.databricks.com/aws/en/mlflow3/genai/tracing/migrate-traces-to-uc\033[0m"
        )


def test_show_uc_upsell_message_new_experiment():
    with mock.patch("mlflow.tracking._uc_upsell.eprint") as mock_eprint:
        show_new_experiment_upsell()
        mock_eprint.assert_called_once_with(
            "\033[1;38;5;208mIf you are using MLflow Tracing, consider storing your "
            "traces in Unity Catalog for unlimited storage (no 100,000 trace limit), "
            "fine-grained access controls, and queryability from notebooks, SQL, "
            "and dashboards. \033[94mLearn more: "
            "https://docs.databricks.com/aws/en/mlflow3/genai/tracing/trace-unity-catalog"
            "\033[0m"
        )


def test_uc_upsell_existing_shown_for_existing_non_uc_experiment_on_databricks():
    exp = _experiment()
    with (
        mock.patch("mlflow.tracking.fluent.TrackingServiceClient") as mock_client_cls,
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            return_value=None,
        ),
        mock.patch("mlflow.tracking.fluent._sync_trace_destination_and_provider"),
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="databricks"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True),
        mock.patch("mlflow.tracking._uc_upsell.eprint") as mock_eprint,
    ):
        mock_client_cls.return_value.get_experiment_by_name.return_value = exp
        mlflow.set_experiment("test-experiment")
        mock_eprint.assert_called_once_with(
            "\033[1;38;5;208mIf you are using MLflow Tracing, you can migrate your traces "
            "to Unity Catalog for unlimited storage, fine-grained access controls, "
            "and queryability from notebooks, SQL, and dashboards. "
            "\033[94mLearn more: https://docs.databricks.com/aws/en/mlflow3/genai/tracing/migrate-traces-to-uc\033[0m"
        )


def test_uc_upsell_new_shown_for_newly_created_experiment_on_databricks():
    exp = _experiment()
    with (
        mock.patch("mlflow.tracking.fluent.TrackingServiceClient") as mock_client_cls,
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            return_value=None,
        ),
        mock.patch("mlflow.tracking.fluent._sync_trace_destination_and_provider"),
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="databricks"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True),
        mock.patch("mlflow.tracking._uc_upsell.eprint") as mock_eprint,
    ):
        client = mock_client_cls.return_value
        client.get_experiment_by_name.return_value = None
        client.create_experiment.return_value = "123"
        client.get_experiment.return_value = exp
        mlflow.set_experiment("test-experiment")
        mock_eprint.assert_called_once()
        message = mock_eprint.call_args[0][0]
        assert "If you are using MLflow Tracing" in message
        assert "consider storing your traces in Unity Catalog" in message


def test_uc_upsell_not_shown_when_experiment_has_uc_tag():
    exp = _experiment(
        tags={MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH: "catalog.schema.prefix"}
    )
    with (
        mock.patch("mlflow.tracking.fluent.TrackingServiceClient") as mock_client_cls,
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            return_value=None,
        ),
        mock.patch("mlflow.tracking.fluent._sync_trace_destination_and_provider"),
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="databricks"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True),
        mock.patch("mlflow.tracking._uc_upsell.eprint") as mock_eprint,
    ):
        mock_client_cls.return_value.get_experiment_by_name.return_value = exp
        mlflow.set_experiment("test-experiment")
        mock_eprint.assert_not_called()


def _resolve_new_link(requested, created, linked):
    """Resolves `requested` for an experiment that isn't linked yet, returning the result and the
    location passed to the link.
    """
    with (
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="databricks"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True),
        mock.patch("mlflow.tracing.client.TracingClient") as tc_cls,
    ):
        tc = tc_cls.return_value
        tc._create_or_get_trace_location.return_value = created
        tc._link_trace_location.return_value = linked
        result = _resolve_experiment_to_trace_location(
            experiment=_experiment(), trace_location=requested
        )
    tc._create_or_get_trace_location.assert_called_once()
    assert tc._create_or_get_trace_location.call_args.args[0] is requested
    return result, tc._link_trace_location.call_args.kwargs["location"]


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_link_gets_requested_attachment_choices_and_linked_volume():
    requested = UnityCatalog(
        "catalog",
        "schema",
        "prefix",
        attachment_volume="catalog.schema.media",
        enable_attachments=True,
    )
    created = UnityCatalog("catalog", "schema", "prefix")
    created._otel_spans_table_name = "catalog.schema.prefix_otel_spans"
    linked = UnityCatalog("catalog", "schema", "prefix", attachment_volume="catalog.schema.media")

    result, link_location = _resolve_new_link(requested, created, linked)

    assert link_location.attachment_volume == "catalog.schema.media"
    assert link_location.enable_attachments is True
    assert link_location._otel_spans_table_name == "catalog.schema.prefix_otel_spans"
    assert result is created
    assert result.attachment_volume == "catalog.schema.media"


def test_link_gets_opt_out():
    requested = UnityCatalog("catalog", "schema", "prefix", enable_attachments=False)
    _, link_location = _resolve_new_link(
        requested, UnityCatalog("catalog", "schema", "prefix"), None
    )
    assert link_location.enable_attachments is False
    assert link_location.attachment_volume is None


def test_keeps_created_location_when_link_returns_no_location():
    # Backends without attachment volumes return an empty link response.
    created = UnityCatalog("catalog", "schema", "prefix")
    result, _ = _resolve_new_link(UnityCatalog("catalog", "schema", "prefix"), created, None)
    assert result is created
    assert result.attachment_volume is None


@pytest.mark.parametrize(
    ("reason", "requested_volume", "expected"),
    [
        (
            "MISSING_CREATE_VOLUME_PERMISSION",
            None,
            [
                "`catalog.schema.prefix_attachments`",
                "CREATE VOLUME privilege on the schema `catalog.schema`",
            ],
        ),
        (
            "DEFAULT_VOLUME_NAME_TAKEN",
            None,
            ["`catalog.schema.prefix_attachments`", "already exists"],
        ),
        (
            "ATTACHMENT_VOLUME_NOT_ACCESSIBLE",
            "catalog.schema.missing",
            ["`catalog.schema.missing`", "doesn't exist"],
        ),
    ],
)
def test_warns_when_attachment_volume_is_skipped(reason, requested_volume, expected, caplog):
    linked = UnityCatalog("catalog", "schema", "prefix")
    linked._attachment_volume_skip_reason = reason
    requested = UnityCatalog("catalog", "schema", "prefix", attachment_volume=requested_volume)

    with caplog.at_level(logging.WARNING, logger="mlflow.tracking.fluent"):
        result, _ = _resolve_new_link(
            requested, UnityCatalog("catalog", "schema", "prefix"), linked
        )

    (warning,) = _warnings(caplog)
    for text in expected:
        assert text in warning
    assert "stored inline" in warning
    assert "mlflow.tracing.enable_attachments()" in warning
    assert result.attachment_volume is None


def test_warns_with_created_location_skip_reason_when_link_returns_no_location(caplog):
    created = UnityCatalog("catalog", "schema", "prefix")
    created._attachment_volume_skip_reason = "MISSING_CREATE_VOLUME_PERMISSION"

    with caplog.at_level(logging.WARNING, logger="mlflow.tracking.fluent"):
        _resolve_new_link(UnityCatalog("catalog", "schema", "prefix"), created, None)

    (warning,) = _warnings(caplog)
    assert "CREATE VOLUME" in warning


@pytest.mark.parametrize(
    "linked",
    [
        # Attachment volumes aren't available in the workspace.
        None,
        # Setting up the volume failed unexpectedly.
        UnityCatalog("catalog", "schema", "prefix"),
    ],
    ids=["empty_link_response", "link_response_without_volume"],
)
@pytest.mark.parametrize(
    ("requested_kwargs", "expected_volume", "expected_call"),
    [
        (
            {"attachment_volume": "catalog.schema.media"},
            "`catalog.schema.media` as the attachment volume of experiment 'test-experiment'",
            "`mlflow.tracing.enable_attachments(attachment_volume='catalog.schema.media')`",
        ),
        (
            {"enable_attachments": True},
            "an attachment volume for experiment 'test-experiment'",
            "`mlflow.tracing.enable_attachments()`",
        ),
    ],
)
def test_warns_when_requested_volume_is_not_set_up_without_a_reason(
    requested_kwargs, expected_volume, expected_call, linked, caplog
):
    requested = UnityCatalog("catalog", "schema", "prefix", **requested_kwargs)

    with caplog.at_level(logging.WARNING, logger="mlflow.tracking.fluent"):
        result, _ = _resolve_new_link(
            requested, UnityCatalog("catalog", "schema", "prefix"), linked
        )

    (warning,) = _warnings(caplog)
    assert f"Databricks didn't set up {expected_volume}." in warning
    assert "stored inline" in warning
    assert "may not be available in your workspace yet" in warning
    assert expected_call in warning
    assert result.attachment_volume is None


@pytest.mark.parametrize(
    "requested_kwargs",
    [
        {},
        {"enable_attachments": False},
        {"attachment_volume": "catalog.schema.media", "enable_attachments": False},
    ],
)
def test_no_warning_when_link_returns_no_location_and_no_volume_was_requested(
    requested_kwargs, caplog
):
    requested = UnityCatalog("catalog", "schema", "prefix", **requested_kwargs)

    with caplog.at_level(logging.WARNING, logger="mlflow.tracking.fluent"):
        _resolve_new_link(requested, UnityCatalog("catalog", "schema", "prefix"), None)

    assert _warnings(caplog) == []


@pytest.mark.parametrize(
    ("requested_kwargs", "linked_volume"),
    [
        ({}, "catalog.schema.prefix_attachments"),
        ({"enable_attachments": False}, None),
        ({"enable_attachments": True}, "catalog.schema.prefix_attachments"),
        ({"attachment_volume": "catalog.schema.media"}, "catalog.schema.media"),
    ],
)
def test_no_warning_without_skip_reason(requested_kwargs, linked_volume, caplog):
    linked = UnityCatalog("catalog", "schema", "prefix", attachment_volume=linked_volume)
    requested = UnityCatalog("catalog", "schema", "prefix", **requested_kwargs)

    with caplog.at_level(logging.WARNING, logger="mlflow.tracking.fluent"):
        _resolve_new_link(requested, UnityCatalog("catalog", "schema", "prefix"), linked)

    assert _warnings(caplog) == []


def _linked_experiment(volume):
    tags = {MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH: "catalog.schema.prefix"}
    if volume:
        tags[MLFLOW_EXPERIMENT_DATABRICKS_TRACE_ATTACHMENT_VOLUME] = volume
    return _experiment(tags=tags)


def _resolve_linked(experiment, requested):
    with (
        mock.patch("mlflow.tracking.fluent._resolve_tracking_uri", return_value="databricks"),
        mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True),
        mock.patch("mlflow.tracing.client.TracingClient") as tc_cls,
    ):
        result = _resolve_experiment_to_trace_location(
            experiment=experiment, trace_location=requested
        )
    # An experiment that is already linked is never linked again.
    tc_cls.return_value._link_trace_location.assert_not_called()
    return result


@pytest.mark.parametrize(
    ("volume", "requested_kwargs", "expected"),
    [
        (
            "catalog.schema.prefix_attachments",
            {"enable_attachments": False},
            "`enable_attachments=False` is ignored",
        ),
        (
            "catalog.schema.prefix_attachments",
            {"attachment_volume": "catalog.schema.other"},
            "`attachment_volume='catalog.schema.other'` is ignored",
        ),
        (
            None,
            {"attachment_volume": "catalog.schema.other"},
            "`mlflow.tracing.enable_attachments(attachment_volume='catalog.schema.other')`. This "
            "fails if trace attachments aren't available in your workspace yet.",
        ),
        (
            None,
            {"enable_attachments": True},
            "`mlflow.tracing.enable_attachments()`. This fails if trace attachments aren't "
            "available in your workspace yet.",
        ),
    ],
)
def test_warns_when_attachment_choice_doesnt_apply_to_linked_experiment(
    volume, requested_kwargs, expected, caplog
):
    requested = UnityCatalog("catalog", "schema", "prefix", **requested_kwargs)

    with caplog.at_level(logging.WARNING, logger="mlflow.tracking.fluent"):
        result = _resolve_linked(_linked_experiment(volume), requested)

    (warning,) = _warnings(caplog)
    assert expected in warning
    assert result.attachment_volume == volume


@pytest.mark.parametrize(
    ("volume", "requested_kwargs"),
    [
        ("catalog.schema.prefix_attachments", {}),
        ("catalog.schema.prefix_attachments", {"enable_attachments": True}),
        (
            "catalog.schema.prefix_attachments",
            {"attachment_volume": "catalog.schema.prefix_attachments"},
        ),
        (None, {}),
        (None, {"enable_attachments": False}),
    ],
)
def test_no_warning_when_linked_experiment_matches_attachment_choice(
    volume, requested_kwargs, caplog
):
    requested = UnityCatalog("catalog", "schema", "prefix", **requested_kwargs)

    with caplog.at_level(logging.WARNING, logger="mlflow.tracking.fluent"):
        result = _resolve_linked(_linked_experiment(volume), requested)

    assert _warnings(caplog) == []
    assert result.attachment_volume == volume


def test_set_experiment_default_prefix_keeps_attachment_choices():
    with (
        mock.patch("mlflow.tracking.fluent.TrackingServiceClient") as mock_client_cls,
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            return_value=UnityCatalog("catalog", "schema", table_prefix="123"),
        ) as mock_resolve,
        mock.patch("mlflow.tracking.fluent._sync_trace_destination_and_provider"),
    ):
        mock_client_cls.return_value.get_experiment_by_name.return_value = _experiment()

        mlflow.set_experiment(
            "test-experiment",
            trace_location=UnityCatalog(
                "catalog",
                "schema",
                attachment_volume="catalog.schema.media",
                enable_attachments=True,
            ),
        )

    passed_location = mock_resolve.call_args.kwargs["trace_location"]
    assert passed_location.table_prefix == "123"
    assert passed_location.attachment_volume == "catalog.schema.media"
    assert passed_location.enable_attachments is True
