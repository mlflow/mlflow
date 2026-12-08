from unittest import mock

import pytest

import mlflow
from mlflow.entities.trace_location import UnityCatalog
from mlflow.exceptions import MlflowException
from mlflow.tracking._tracking_service.client import TrackingServiceClient
from mlflow.tracking.fluent import _get_experiment_id
from mlflow.utils.mlflow_tags import (
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH,
    MLFLOW_EXPERIMENT_KIND,
    ExperimentKind,
)


@pytest.fixture
def databricks_uri():
    with mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True):
        yield


@pytest.fixture
def mock_link():
    with (
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            side_effect=lambda experiment, trace_location: trace_location,
        ) as mock_resolve,
        mock.patch("mlflow.tracking.fluent._sync_trace_destination_and_provider"),
    ):
        yield mock_resolve


def test_set_agent_creates_genai_experiment():
    with mock.patch("mlflow.tracking.fluent.get_default_trace_location") as mock_default:
        experiment = mlflow.set_agent("agent")

    mock_default.assert_not_called()
    assert experiment.name == "agent"
    assert experiment.tags == {MLFLOW_EXPERIMENT_KIND: ExperimentKind.GENAI_DEVELOPMENT}
    assert mlflow.get_experiment(experiment.experiment_id).tags == experiment.tags
    assert _get_experiment_id() == experiment.experiment_id


def test_set_agent_overwrites_experiment_kind():
    experiment_id = mlflow.create_experiment(
        "agent", tags={MLFLOW_EXPERIMENT_KIND: ExperimentKind.CUSTOM_MODEL_DEVELOPMENT}
    )

    experiment = mlflow.set_agent(experiment_id=experiment_id)

    assert experiment.experiment_id == experiment_id
    assert experiment.tags[MLFLOW_EXPERIMENT_KIND] == ExperimentKind.GENAI_DEVELOPMENT
    assert (
        mlflow.get_experiment(experiment_id).tags[MLFLOW_EXPERIMENT_KIND]
        == ExperimentKind.GENAI_DEVELOPMENT
    )


def test_set_agent_does_not_retag_genai_experiment():
    mlflow.set_agent("agent")

    with mock.patch.object(TrackingServiceClient, "set_experiment_tag") as mock_set_tag:
        experiment = mlflow.set_agent("agent")

    mock_set_tag.assert_not_called()
    assert experiment.tags[MLFLOW_EXPERIMENT_KIND] == ExperimentKind.GENAI_DEVELOPMENT


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"name": "agent", "experiment_id": "1"},
    ],
)
def test_set_agent_requires_exactly_one_of_name_and_experiment_id(kwargs):
    with pytest.raises(MlflowException, match="exactly one of: `name` or `experiment_id`"):
        mlflow.set_agent(**kwargs)


@pytest.mark.usefixtures("databricks_uri")
def test_set_agent_links_default_trace_location(mock_link):
    with mock.patch(
        "mlflow.tracking.fluent.get_default_trace_location",
        return_value=UnityCatalog("main", "default"),
    ) as mock_default:
        experiment = mlflow.set_agent("agent")

    mock_default.assert_called_once_with()
    expected = UnityCatalog("main", "default", table_prefix=experiment.experiment_id)
    assert mock_link.call_args.kwargs["trace_location"] == expected
    assert experiment.trace_location == expected
    assert experiment.tags[MLFLOW_EXPERIMENT_KIND] == ExperimentKind.GENAI_DEVELOPMENT


@pytest.mark.usefixtures("databricks_uri")
def test_set_agent_without_default_trace_location_warns(mock_link):
    with (
        mock.patch(
            "mlflow.tracking.fluent.get_default_trace_location", return_value=None
        ) as mock_default,
        mock.patch("mlflow.tracking.fluent._logger.warning") as mock_warning,
    ):
        experiment = mlflow.set_agent("agent")

    mock_default.assert_called_once_with()
    mock_warning.assert_called_once()
    assert "No default Unity Catalog trace location" in mock_warning.call_args.args[0]
    assert mock_link.call_args.kwargs["trace_location"] is None
    assert experiment.tags[MLFLOW_EXPERIMENT_KIND] == ExperimentKind.GENAI_DEVELOPMENT


@pytest.mark.usefixtures("databricks_uri")
def test_set_agent_keeps_existing_trace_location(mock_link):
    experiment_id = mlflow.create_experiment(
        "agent", tags={MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH: "main.default.pfx"}
    )

    with mock.patch("mlflow.tracking.fluent.get_default_trace_location") as mock_default:
        experiment = mlflow.set_agent("agent")

    mock_default.assert_not_called()
    assert experiment.experiment_id == experiment_id
    assert mock_link.call_args.kwargs["trace_location"] is None


@pytest.mark.usefixtures("databricks_uri")
def test_set_agent_prefers_explicit_trace_location(mock_link):
    location = UnityCatalog("catalog", "schema", table_prefix="pfx")

    with mock.patch("mlflow.tracking.fluent.get_default_trace_location") as mock_default:
        experiment = mlflow.set_agent("agent", trace_location=location)

    mock_default.assert_not_called()
    assert mock_link.call_args.kwargs["trace_location"] == location
    assert experiment.trace_location == location
