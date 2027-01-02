from unittest import mock

import pytest

import mlflow
from mlflow.entities.trace_location import UCSchemaLocation, UnityCatalog
from mlflow.exceptions import MlflowException
from mlflow.tracing.enablement import (
    enable_attachments,
    set_experiment_trace_location,
    unset_experiment_trace_location,
)

from tests.tracing.helper import skip_when_testing_trace_sdk


@pytest.fixture
def mock_databricks_tracking_uri():
    with mock.patch("mlflow.tracking.get_tracking_uri", return_value="databricks"):
        yield


@skip_when_testing_trace_sdk
def test_set_experiment_trace_location(mock_databricks_tracking_uri):
    experiment_id = mlflow.create_experiment("test_experiment")
    location = UCSchemaLocation(catalog_name="test_catalog", schema_name="test_schema")
    sql_warehouse_id = "test-warehouse-id"

    with mock.patch("mlflow.tracing.client.TracingClient") as mock_client_class:
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client

        expected_location = UCSchemaLocation(
            catalog_name="test_catalog",
            schema_name="test_schema",
        )
        expected_location._otel_logs_table_name = "logs_table"
        expected_location._otel_spans_table_name = "spans_table"
        mock_client._set_experiment_trace_location.return_value = expected_location

        result = set_experiment_trace_location(
            location=location,
            experiment_id=experiment_id,
            sql_warehouse_id=sql_warehouse_id,
        )

        mock_client._set_experiment_trace_location.assert_called_once_with(
            location=location,
            experiment_id=experiment_id,
            sql_warehouse_id=sql_warehouse_id,
        )
        assert result == expected_location


def test_set_experiment_trace_location_with_default_experiment(mock_databricks_tracking_uri):
    location = UCSchemaLocation(catalog_name="test_catalog", schema_name="test_schema")
    default_experiment_id = mlflow.set_experiment("test_experiment").experiment_id

    with (
        mock.patch("mlflow.tracing.client.TracingClient") as mock_client_class,
        mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value=default_experiment_id),
    ):
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client

        expected_location = UCSchemaLocation(catalog_name="test_catalog", schema_name="test_schema")
        mock_client._set_experiment_trace_location.return_value = expected_location

        result = set_experiment_trace_location(location=location)
        mock_client._set_experiment_trace_location.assert_called_once_with(
            location=location,
            experiment_id=default_experiment_id,
            sql_warehouse_id=None,
        )

        assert result == expected_location


def test_set_experiment_trace_location_no_experiment(mock_databricks_tracking_uri):
    location = UCSchemaLocation(catalog_name="test_catalog", schema_name="test_schema")
    with mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value=None):
        with pytest.raises(MlflowException, match="Experiment ID is required"):
            set_experiment_trace_location(location=location)


@skip_when_testing_trace_sdk
def test_set_experiment_trace_location_non_existent_experiment(mock_databricks_tracking_uri):
    location = UCSchemaLocation(catalog_name="test_catalog", schema_name="test_schema")

    experiment_id = "12345"
    with pytest.raises(MlflowException, match="Could not find experiment with ID"):
        set_experiment_trace_location(location=location, experiment_id=experiment_id)


def test_unset_experiment_trace_location(mock_databricks_tracking_uri):
    experiment_id = "123"
    location = UCSchemaLocation(catalog_name="test_catalog", schema_name="test_schema")

    with mock.patch("mlflow.tracing.client.TracingClient") as mock_client_class:
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client
        unset_experiment_trace_location(
            location=location,
            experiment_id=experiment_id,
        )
        mock_client._unset_experiment_trace_location.assert_called_once_with(
            experiment_id,
            location,
        )


def test_unset_experiment_trace_location_errors(mock_databricks_tracking_uri):
    with pytest.raises(MlflowException, match="must be an instance of"):
        unset_experiment_trace_location(location="test_catalog.test_schema")

    with mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value=None):
        with pytest.raises(MlflowException, match="Experiment ID is required"):
            unset_experiment_trace_location(
                location=UCSchemaLocation("test_catalog", "test_schema")
            )


def test_unset_experiment_trace_location_with_default_experiment(mock_databricks_tracking_uri):
    default_experiment_id = "456"

    with (
        mock.patch("mlflow.tracing.client.TracingClient") as mock_client_class,
        mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value=default_experiment_id),
    ):
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client

        location = UCSchemaLocation(catalog_name="test_catalog", schema_name="test_schema")
        unset_experiment_trace_location(location)

        mock_client._unset_experiment_trace_location.assert_called_once_with(
            default_experiment_id,
            location,
        )


def test_non_databricks_tracking_uri_errors():
    with pytest.raises(
        MlflowException,
        match="The `set_experiment_trace_location` API is only supported on Databricks.",
    ):
        set_experiment_trace_location(location=UCSchemaLocation("test_catalog", "test_schema"))

    with pytest.raises(
        MlflowException,
        match="The `unset_experiment_trace_location` API is only supported on Databricks.",
    ):
        unset_experiment_trace_location(location=UCSchemaLocation("test_catalog", "test_schema"))


@pytest.fixture
def mock_tracing_client():
    with mock.patch("mlflow.tracing.client.TracingClient") as mock_client_class:
        client = mock_client_class.return_value
        client._enable_attachments.return_value = UnityCatalog(
            "catalog", "schema", "prefix", attachment_volume="catalog.schema.prefix_attachments"
        )
        yield client


@pytest.fixture
def user_destination():
    from mlflow.tracing.provider import _MLFLOW_TRACE_USER_DESTINATION

    yield _MLFLOW_TRACE_USER_DESTINATION
    _MLFLOW_TRACE_USER_DESTINATION.reset()


def test_enable_attachments(mock_databricks_tracking_uri, mock_tracing_client):
    with mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value=None):
        volume = enable_attachments("123", attachment_volume="catalog.schema.media")

    assert volume == "catalog.schema.prefix_attachments"
    mock_tracing_client._enable_attachments.assert_called_once_with("123", "catalog.schema.media")


def test_enable_attachments_defaults_to_active_experiment(
    mock_databricks_tracking_uri, mock_tracing_client
):
    with mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value="456"):
        enable_attachments()

    mock_tracing_client._enable_attachments.assert_called_once_with("456", None)


def test_enable_attachments_requires_experiment(mock_databricks_tracking_uri, mock_tracing_client):
    with mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value=None):
        with pytest.raises(MlflowException, match="Experiment ID is required"):
            enable_attachments()
    mock_tracing_client._enable_attachments.assert_not_called()


def test_enable_attachments_only_on_databricks(mock_tracing_client):
    with mock.patch("mlflow.tracking.get_tracking_uri", return_value="file:///tmp/mlruns"):
        with pytest.raises(MlflowException, match="only supported on Databricks"):
            enable_attachments("123")
    mock_tracing_client._enable_attachments.assert_not_called()


def test_enable_attachments_requires_volume_in_response(
    mock_databricks_tracking_uri, mock_tracing_client
):
    mock_tracing_client._enable_attachments.return_value = UnityCatalog(
        "catalog", "schema", "prefix"
    )
    with mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value="123"):
        with pytest.raises(MlflowException, match="returned no attachment volume"):
            enable_attachments()


def test_enable_attachments_updates_active_destination(
    mock_databricks_tracking_uri, mock_tracing_client, user_destination
):
    destination = UnityCatalog("catalog", "schema", "prefix")
    user_destination.set(destination)

    with mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value="123"):
        enable_attachments()

    assert destination.attachment_volume == "catalog.schema.prefix_attachments"


@pytest.mark.parametrize(
    ("experiment_id", "destination"),
    [
        # Another experiment than the active one.
        ("999", UnityCatalog("catalog", "schema", "prefix")),
        # The active experiment, but traces go to another location.
        (None, UnityCatalog("catalog", "schema", "other")),
    ],
)
def test_enable_attachments_leaves_other_destinations(
    mock_databricks_tracking_uri, mock_tracing_client, user_destination, experiment_id, destination
):
    user_destination.set(destination)

    with mock.patch("mlflow.tracking.fluent._get_experiment_id", return_value="123"):
        enable_attachments(experiment_id)

    assert destination.attachment_volume is None
