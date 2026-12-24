from unittest import mock

import pytest

import mlflow
from mlflow.entities.trace_location import UnityCatalog
from mlflow.exceptions import MlflowException
from mlflow.tracking._tracking_service.client import TrackingServiceClient
from mlflow.tracking.fluent import _get_experiment_id
from mlflow.utils.mlflow_tags import (
    MLFLOW_AGENT_ID,
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH,
    MLFLOW_EXPERIMENT_KIND,
    ExperimentKind,
)


@pytest.fixture
def databricks_uri():
    with mock.patch("mlflow.tracking.fluent.is_databricks_uri", return_value=True) as mock_uri:
        yield
        mock_uri.assert_called()


@pytest.fixture
def mock_link():
    with (
        mock.patch(
            "mlflow.tracking.fluent._resolve_experiment_to_trace_location",
            side_effect=lambda experiment, trace_location: trace_location,
        ) as mock_resolve,
        mock.patch("mlflow.tracking.fluent._sync_trace_destination_and_provider") as mock_sync,
    ):
        yield mock_resolve
        mock_resolve.assert_called_once()
        mock_sync.assert_called_once_with(mock_resolve.call_args.kwargs["trace_location"])


def test_set_agent_creates_genai_experiment():
    with mock.patch("mlflow.tracking.fluent.get_default_trace_location") as mock_default:
        assert mlflow.set_agent(name="agent") is None

    mock_default.assert_not_called()
    experiment = mlflow.get_experiment_by_name("agent")
    assert experiment.tags == {MLFLOW_EXPERIMENT_KIND: ExperimentKind.GENAI_DEVELOPMENT}
    assert _get_experiment_id() == experiment.experiment_id


def test_set_agent_overwrites_experiment_kind():
    experiment_id = mlflow.create_experiment(
        "agent", tags={MLFLOW_EXPERIMENT_KIND: ExperimentKind.CUSTOM_MODEL_DEVELOPMENT}
    )

    mlflow.set_agent(experiment_id=experiment_id)

    assert _get_experiment_id() == experiment_id
    assert (
        mlflow.get_experiment(experiment_id).tags[MLFLOW_EXPERIMENT_KIND]
        == ExperimentKind.GENAI_DEVELOPMENT
    )


def test_set_agent_does_not_retag_genai_experiment():
    mlflow.set_agent(name="agent")

    with mock.patch.object(TrackingServiceClient, "set_experiment_tag") as mock_set_tag:
        mlflow.set_agent(name="agent")

    mock_set_tag.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"name": "agent", "experiment_id": "1"},
        {"name": "agent", "agent_id": "1"},
        {"experiment_id": "1", "agent_id": "1"},
    ],
)
def test_set_agent_requires_exactly_one_identifier(kwargs):
    with pytest.raises(
        MlflowException, match="exactly one of: `name`, `experiment_id` or `agent_id`"
    ):
        mlflow.set_agent(**kwargs)


def test_set_agent_with_agent_id():
    mlflow.create_experiment("other", tags={MLFLOW_AGENT_ID: "other-agent"})
    experiment_id = mlflow.create_experiment("agent", tags={MLFLOW_AGENT_ID: "agent-1"})

    mlflow.set_agent(agent_id="agent-1")

    assert _get_experiment_id() == experiment_id
    assert (
        mlflow.get_experiment(experiment_id).tags[MLFLOW_EXPERIMENT_KIND]
        == ExperimentKind.GENAI_DEVELOPMENT
    )


def test_set_agent_with_unknown_agent_id():
    # An experiment ID is not an agent ID.
    experiment_id = mlflow.create_experiment("agent")

    with pytest.raises(MlflowException, match=f"Agent with ID '{experiment_id}' does not exist"):
        mlflow.set_agent(agent_id=experiment_id)


def test_set_agent_ignores_deleted_experiment_with_agent_id():
    experiment_id = mlflow.create_experiment("agent", tags={MLFLOW_AGENT_ID: "agent-1"})
    mlflow.delete_experiment(experiment_id)

    with pytest.raises(MlflowException, match="Agent with ID 'agent-1' does not exist"):
        mlflow.set_agent(agent_id="agent-1")


def test_set_agent_with_agent_id_on_several_experiments():
    mlflow.create_experiment("a", tags={MLFLOW_AGENT_ID: "agent-1"})
    mlflow.create_experiment("b", tags={MLFLOW_AGENT_ID: "agent-1"})

    with pytest.raises(MlflowException, match="More than one experiment"):
        mlflow.set_agent(agent_id="agent-1")


def test_set_agent_rejects_agent_id_with_quote():
    with pytest.raises(MlflowException, match="Invalid agent ID"):
        mlflow.set_agent(agent_id="a' OR name = 'b")


@pytest.mark.usefixtures("databricks_uri")
def test_set_agent_links_default_trace_location(mock_link):
    with mock.patch(
        "mlflow.tracking.fluent.get_default_trace_location",
        return_value=UnityCatalog("main", "default"),
    ) as mock_default:
        mlflow.set_agent(name="agent")

    mock_default.assert_called_once_with()
    experiment = mlflow.get_experiment_by_name("agent")
    assert mock_link.call_args.kwargs["trace_location"] == UnityCatalog(
        "main", "default", table_prefix=experiment.experiment_id
    )
    assert experiment.tags[MLFLOW_EXPERIMENT_KIND] == ExperimentKind.GENAI_DEVELOPMENT


@pytest.mark.usefixtures("databricks_uri")
def test_set_agent_without_default_trace_location_warns(mock_link):
    with (
        mock.patch(
            "mlflow.tracking.fluent.get_default_trace_location", return_value=None
        ) as mock_default,
        mock.patch("mlflow.tracking.fluent._logger.warning") as mock_warning,
    ):
        mlflow.set_agent(name="agent")

    mock_default.assert_called_once_with()
    mock_warning.assert_called_once()
    assert "No default Unity Catalog trace location" in mock_warning.call_args.args[0]
    assert mock_link.call_args.kwargs["trace_location"] is None
    experiment = mlflow.get_experiment_by_name("agent")
    assert experiment.tags[MLFLOW_EXPERIMENT_KIND] == ExperimentKind.GENAI_DEVELOPMENT


@pytest.mark.usefixtures("databricks_uri")
def test_set_agent_keeps_existing_trace_location(mock_link):
    experiment_id = mlflow.create_experiment(
        "agent", tags={MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH: "main.default.pfx"}
    )

    with mock.patch("mlflow.tracking.fluent.get_default_trace_location") as mock_default:
        mlflow.set_agent(name="agent")

    mock_default.assert_not_called()
    assert _get_experiment_id() == experiment_id
    assert mock_link.call_args.kwargs["trace_location"] is None


def test_set_agent_prefers_explicit_trace_location(mock_link):
    location = UnityCatalog("catalog", "schema", table_prefix="pfx")

    with mock.patch("mlflow.tracking.fluent.get_default_trace_location") as mock_default:
        mlflow.set_agent(name="agent", trace_location=location)

    mock_default.assert_not_called()
    assert mock_link.call_args.kwargs["trace_location"] == location
