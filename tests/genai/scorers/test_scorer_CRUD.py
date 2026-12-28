import importlib
import json
import linecache
from typing import Any
from unittest.mock import Mock, patch

import pytest

import mlflow
import mlflow.genai
from mlflow.entities import (
    Feedback,
    GatewayEndpointModelConfig,
    GatewayModelLinkageType,
    LifecycleStage,
)
from mlflow.entities.gateway_endpoint import GatewayEndpoint
from mlflow.entities.scorer import ScorerVersion
from mlflow.exceptions import MlflowException
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import Guidelines, Scorer, scorer
from mlflow.genai.scorers.base import (
    SCORER_BACKEND_DATABRICKS,
    SCORER_CANONICAL_RESOURCE_TYPE_DATABRICKS,
    ScorerSamplingConfig,
    ScorerStatus,
    make_scorer_ensemble,
)
from mlflow.genai.scorers.registry import (
    DatabricksStore,
    MlflowTrackingStore,
    _DatabricksScheduledScorerConfig,
    delete_scorer,
    get_scorer,
    list_scorer_versions,
    list_scorers,
)
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    INVALID_PARAMETER_VALUE,
    NOT_FOUND,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
)
from mlflow.store.tracking.dbmodels.models import SqlOnlineScoringConfig
from mlflow.tracking._tracking_service.utils import _get_store


def test_scorer_registry_functions_accessible_from_mlflow_genai():
    assert mlflow.genai.get_scorer is get_scorer
    assert mlflow.genai.list_scorers is list_scorers
    assert mlflow.genai.delete_scorer is delete_scorer


def test_mlflow_backend_scorer_operations():
    with (
        patch("mlflow.genai.scorers.base.is_databricks_uri", return_value=True),
    ):
        experiment_id = mlflow.create_experiment("test_scorer_mlflow_backend_experiment")
        mlflow.set_experiment(experiment_id=experiment_id)

        @scorer
        def test_mlflow_scorer_v1(outputs) -> bool:
            return len(outputs) > 0

        assert test_mlflow_scorer_v1.status == ScorerStatus.UNREGISTERED
        # Test register operation
        registered_scorer_v1 = test_mlflow_scorer_v1.register(
            experiment_id=experiment_id, name="test_mlflow_scorer"
        )

        assert registered_scorer_v1.status == ScorerStatus.STOPPED
        assert registered_scorer_v1.scorer_version == 1

        # Register a second version of the scorer
        @scorer
        def test_mlflow_scorer_v2(outputs) -> bool:
            return len(outputs) > 10  # Different logic for v2

        # Register the scorer in the active experiment.
        registered_scorer_v2 = test_mlflow_scorer_v2.register(name="test_mlflow_scorer")
        assert registered_scorer_v2.name == "test_mlflow_scorer"
        assert registered_scorer_v2.scorer_version == 2

        # Test list operation
        scorers = list_scorers(experiment_id=experiment_id)
        assert len(scorers) == 1
        assert scorers[0]._original_func.__name__ == "test_mlflow_scorer_v2"
        assert scorers[0].scorer_version == 2

        # Test list versions
        scorer_versions = list_scorer_versions(
            name="test_mlflow_scorer", experiment_id=experiment_id
        )
        assert len(scorer_versions) == 2

        # Test get_scorer with specific version
        retrieved_scorer_v1 = get_scorer(
            name="test_mlflow_scorer", experiment_id=experiment_id, version=1
        )
        assert retrieved_scorer_v1._original_func.__name__ == "test_mlflow_scorer_v1"
        assert retrieved_scorer_v1.scorer_version == 1

        retrieved_scorer_v2 = get_scorer(
            name="test_mlflow_scorer", experiment_id=experiment_id, version=2
        )
        assert retrieved_scorer_v2._original_func.__name__ == "test_mlflow_scorer_v2"

        retrieved_scorer_latest = get_scorer(name="test_mlflow_scorer", experiment_id=experiment_id)
        assert retrieved_scorer_latest._original_func.__name__ == "test_mlflow_scorer_v2"

        # Test delete_scorer with specific version
        delete_scorer(name="test_mlflow_scorer", experiment_id=experiment_id, version=2)
        scorers_after_delete = list_scorers(experiment_id=experiment_id)
        assert len(scorers_after_delete) == 1
        assert scorers_after_delete[0]._original_func.__name__ == "test_mlflow_scorer_v1"

        delete_scorer(name="test_mlflow_scorer", experiment_id=experiment_id, version=1)
        scorers_after_delete = list_scorers(experiment_id=experiment_id)
        assert len(scorers_after_delete) == 0

        # test delete all versions
        test_mlflow_scorer_v1.register(experiment_id=experiment_id, name="test_mlflow_scorer")
        test_mlflow_scorer_v2.register(experiment_id=experiment_id, name="test_mlflow_scorer")
        delete_scorer(name="test_mlflow_scorer", experiment_id=experiment_id, version="all")
        assert len(list_scorers(experiment_id=experiment_id)) == 0

        # Clean up
        mlflow.delete_experiment(experiment_id)


def test_databricks_backend_list_and_get_use_scheduled_scorer_configs():
    scorer = Guidelines(
        name="test_databricks_scorer",
        guidelines=["Be concise"],
        model="databricks:/judge",
    )
    scorer_key = DatabricksStore._scorer_resource_key(scorer.name)
    expected_resource_name = f"experiments/exp_123/scorers/{scorer_key}/versions/4"

    with (
        patch("mlflow.genai.scorers.registry._get_scorer_store") as mock_get_store,
        patch("mlflow.genai.scorers.registry._get_store") as mock_tracking_store,
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.return_value = _scheduled_scorers_response([
            _scorer_config(scorer, version=4, sample_rate=0.5, filter_string="test_filter")
        ])
        mock_get_store.return_value = DatabricksStore()
        mock_tracking_store.return_value.get_experiment.return_value = Mock(
            experiment_id="exp_123",
            lifecycle_stage=LifecycleStage.ACTIVE,
        )

        scorers = list_scorers(experiment_id="exp_123")
        mock_tracking_store.return_value.get_experiment.assert_called_once_with("exp_123")
        mock_tracking_store.return_value.get_experiment.reset_mock()

        retrieved_scorer = get_scorer(name="test_databricks_scorer", experiment_id="exp_123")
        # Like the versioned path, loading a single scorer doesn't check the experiment state.
        mock_tracking_store.return_value.get_experiment.assert_not_called()

    assert len(scorers) == 1
    for loaded in (scorers[0], retrieved_scorer):
        assert loaded.name == "test_databricks_scorer"
        assert loaded._sampling_config == ScorerSamplingConfig(
            sample_rate=0.5, filter_string="test_filter"
        )
        assert loaded._experiment_id == "exp_123"
        assert loaded.scorer_version == 4
        assert loaded.canonical_resource_name == expected_resource_name
        assert loaded.canonical_resource_name_type == SCORER_CANONICAL_RESOURCE_TYPE_DATABRICKS
    assert [call.kwargs["method"] for call in mock_http.call_args_list] == ["GET", "GET"]
    assert {call.kwargs["endpoint"] for call in mock_http.call_args_list} == {
        "/api/2.0/managed-evals/scheduled-scorers/exp_123"
    }


@pytest.mark.parametrize("operation", ["list_scorers", "get_scorer"])
def test_databricks_backend_current_scorer_without_version_has_no_resource_metadata(operation):
    scorer = Guidelines(name="test_databricks_scorer", guidelines=["v1"], model="databricks:/judge")
    config = _scorer_config(scorer)
    config.pop("scorer_version")
    config.pop("sample_rate")
    store = DatabricksStore(tracking_uri="databricks")

    with (
        patch("mlflow.genai.scorers.registry._get_store") as mock_tracking_store,
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.return_value = _scheduled_scorers_response([config])
        mock_tracking_store.return_value.get_experiment.return_value = Mock(
            experiment_id="exp_123",
            lifecycle_stage=LifecycleStage.ACTIVE,
        )
        if operation == "list_scorers":
            [loaded] = store.list_scorers("exp_123")
        else:
            loaded = store.get_scorer("exp_123", scorer.name)

    assert loaded.scorer_version is None
    assert loaded.canonical_resource_name is None
    assert loaded.canonical_resource_name_type is None
    assert loaded.sample_rate is None
    assert loaded.status == ScorerStatus.STOPPED


def test_mlflow_tracking_store_hydrate_clears_canonical_resource_metadata():
    stale_databricks_scorer = Guidelines(
        name="tracking_scorer",
        guidelines=["Be concise"],
        model="databricks:/judge",
    )._set_registration_metadata(
        backend=SCORER_BACKEND_DATABRICKS,
        experiment_id="databricks_exp",
        sampling_config=None,
        scorer_version=4,
        canonical_resource_name="experiments/databricks_exp/scorers/dHJhY2tpbmdfc2NvcmVy/versions/4",
        canonical_resource_name_type="databricks_scorer_version",
    )
    scorer_version = ScorerVersion(
        experiment_id="tracking_exp",
        scorer_name=stale_databricks_scorer.name,
        scorer_version=5,
        serialized_scorer=json.dumps(stale_databricks_scorer.model_dump()),
        creation_time=0,
        scorer_id="scorer-id",
    )

    store = object.__new__(MlflowTrackingStore)
    store._hydrate_scorer(stale_databricks_scorer, scorer_version)

    assert stale_databricks_scorer.scorer_version == 5
    assert stale_databricks_scorer.canonical_resource_name is None
    assert stale_databricks_scorer.canonical_resource_name_type is None


def _mock_response(payload):
    response = Mock(status_code=200, text=json.dumps(payload))
    response.json.return_value = payload
    return response


def _scheduled_scorers_response(configs):
    return _mock_response({"scheduled_scorers": {"scorers": configs}})


def _not_found_response():
    response = _mock_response({"error_code": "NOT_FOUND", "message": "Not found"})
    response.status_code = 404
    return response


def _rest_error_response(error_code, message, status_code):
    response = _mock_response({"error_code": error_code, "message": message})
    response.status_code = status_code
    return response


def _already_exists_response():
    response = _mock_response({"error_code": "ALREADY_EXISTS", "message": "Already exists"})
    response.status_code = 409
    return response


def _scorer_config(scorer, *, version=1, sample_rate=0.0, filter_string=None):
    config = {
        "name": scorer.name,
        "serialized_scorer": json.dumps(scorer.model_dump()),
        "builtin": {"name": scorer.name},
        "sample_rate": sample_rate,
        "scorer_version": version,
    }
    if filter_string is not None:
        config["filter_string"] = filter_string
    return config


def _scorer_version_config(scorer, *, experiment_id="exp_123", version=1):
    scorer_key = DatabricksStore._scorer_resource_key(scorer.name)
    return {
        "name": f"experiments/{experiment_id}/scorers/{scorer_key}/versions/{version}",
        "display_name": scorer.name,
        "scorer_version": version,
        "serialized_scorer": json.dumps(scorer.model_dump()),
        "create_time": "2026-07-20T00:00:00Z",
        "builtin": {"name": scorer.name},
    }


def test_databricks_backend_registers_with_patch_and_post_fallback():
    scorer_v1 = Guidelines(
        name="test_databricks_scorer",
        guidelines=["Be concise"],
        model="databricks:/judge",
    )
    scorer_v2 = Guidelines(
        name="test_databricks_scorer",
        guidelines=["Be precise"],
        model="databricks:/judge",
    )
    v1_config = _scorer_config(scorer_v1, version=1)
    scheduled_v1_config = _scorer_config(
        scorer_v1,
        version=1,
        sample_rate=0.4,
        filter_string="trace.status = 'OK'",
    )
    v2_config = _scorer_config(
        scorer_v2,
        version=2,
        sample_rate=0.4,
        filter_string="trace.status = 'OK'",
    )

    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.side_effect = [
            _scheduled_scorers_response([]),
            _not_found_response(),
            _scheduled_scorers_response([v1_config]),
            _scheduled_scorers_response([scheduled_v1_config]),
            _scheduled_scorers_response([v2_config]),
        ]
        store = DatabricksStore(tracking_uri="databricks")

        assert store.register_scorer("exp_123", scorer_v1) == 1
        assert store.register_scorer("exp_123", scorer_v2) == 2

    assert scorer_v1.canonical_resource_name == (
        DatabricksStore._scorer_version_resource_name("exp_123", scorer_v1.name, 1)
    )
    assert scorer_v2.canonical_resource_name == (
        DatabricksStore._scorer_version_resource_name("exp_123", scorer_v2.name, 2)
    )
    assert scorer_v1.canonical_resource_name_type == "databricks_scorer_version"
    assert scorer_v2.canonical_resource_name_type == "databricks_scorer_version"
    assert scorer_v2._sampling_config == ScorerSamplingConfig(
        sample_rate=0.4,
        filter_string="trace.status = 'OK'",
    )

    patch_body = mock_http.call_args_list[1].kwargs["json"]
    assert mock_http.call_args_list[1].kwargs["method"] == "PATCH"
    assert patch_body["scheduled_scorers"]["scorers"][0]["name"] == scorer_v1.name
    assert patch_body["scheduled_scorers"]["scorers"][0]["builtin"] == {"name": scorer_v1.name}

    post_call = mock_http.call_args_list[2]
    assert post_call.kwargs["method"] == "POST"
    assert post_call.kwargs["json"] == {"scheduled_scorers": patch_body["scheduled_scorers"]}

    registered_v2_config = mock_http.call_args_list[4].kwargs["json"]["scheduled_scorers"][
        "scorers"
    ][0]
    assert registered_v2_config["serialized_scorer"] == v2_config["serialized_scorer"]
    assert registered_v2_config["sample_rate"] == 0.4
    assert registered_v2_config["filter_string"] == "trace.status = 'OK'"


def test_databricks_backend_register_reconciles_post_create_race():
    scorer_v1 = Guidelines(
        name="test_databricks_scorer",
        guidelines=["Be concise"],
        model="databricks:/judge",
    )
    scorer_v2 = Guidelines(
        name="test_databricks_scorer",
        guidelines=["Be precise"],
        model="databricks:/judge",
    )
    concurrent_scorer = Guidelines(
        name="concurrent_scorer",
        guidelines=["Be safe"],
        model="databricks:/judge",
    )
    current_v1_config = _scorer_config(
        scorer_v1,
        version=1,
        sample_rate=0.4,
        filter_string="trace.status = 'OK'",
    )
    concurrent_config = _scorer_config(concurrent_scorer, version=1)
    v2_config = _scorer_config(
        scorer_v2,
        version=2,
        sample_rate=0.4,
        filter_string="trace.status = 'OK'",
    )

    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.side_effect = [
            _scheduled_scorers_response([]),
            _not_found_response(),
            _already_exists_response(),
            _scheduled_scorers_response([concurrent_config, current_v1_config]),
            _scheduled_scorers_response([concurrent_config, v2_config]),
        ]

        assert DatabricksStore(tracking_uri="databricks").register_scorer("exp_123", scorer_v2) == 2

    assert [call.kwargs["method"] for call in mock_http.call_args_list] == [
        "GET",
        "PATCH",
        "POST",
        "GET",
        "PATCH",
    ]
    reconciled_configs = mock_http.call_args_list[4].kwargs["json"]["scheduled_scorers"]["scorers"]
    assert [config["name"] for config in reconciled_configs] == [
        concurrent_scorer.name,
        scorer_v2.name,
    ]
    assert reconciled_configs[1]["serialized_scorer"] == json.dumps(scorer_v2.model_dump())
    assert reconciled_configs[1]["sample_rate"] == 0.4
    assert reconciled_configs[1]["filter_string"] == "trace.status = 'OK'"
    assert reconciled_configs[1]["scorer_version"] == 1


def test_scheduled_scorer_config_uses_managed_scorer_type_oneof():
    builtin_scorer = Guidelines(
        name="test_databricks_scorer",
        guidelines=["Be concise"],
        model="databricks:/judge",
    )

    @scorer
    def custom_scorer(outputs) -> bool:
        return bool(outputs)

    builtin_config = _DatabricksScheduledScorerConfig.from_scorer(
        name="registered_alias",
        scorer=builtin_scorer,
        sample_rate=0.0,
        filter_string=None,
    )
    with patch("mlflow.genai.scorers.base.is_databricks_uri", return_value=True):
        custom_config = _DatabricksScheduledScorerConfig.from_scorer(
            name=custom_scorer.name,
            scorer=custom_scorer,
            sample_rate=0.0,
            filter_string=None,
        )

    assert builtin_config.builtin == {"name": "registered_alias"}
    assert custom_config.custom == {}


def test_databricks_backend_register_validates_scorer_round_trip_before_request():
    registered_scorer = Guidelines(
        name="test_databricks_scorer",
        guidelines=["Be concise"],
        model="databricks:/judge",
    )
    serialized_scorer = registered_scorer.model_dump()

    with (
        patch.object(
            Scorer,
            "model_validate",
            side_effect=MlflowException("Scorer cannot be reconstructed."),
        ) as mock_validate,
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
        pytest.raises(MlflowException, match="cannot be reconstructed"),
    ):
        DatabricksStore(tracking_uri="databricks").register_scorer("exp_123", registered_scorer)

    mock_validate.assert_called_once_with(serialized_scorer)
    mock_http.assert_not_called()


def test_databricks_backend_version_resource_names_use_unpadded_base64url():
    store = DatabricksStore(tracking_uri="databricks")

    assert DatabricksStore._scorer_resource_key("quality/foo") == "cXVhbGl0eS9mb28"
    assert DatabricksStore._scorer_resource_key("café/品質") == "Y2Fmw6kv5ZOB6LOq"
    assert store._scorer_versions_endpoint("123", "quality/foo") == (
        "/api/2.0/managed-evals/experiments/123/scorers/cXVhbGl0eS9mb28/versions"
    )
    assert store._scorer_version_endpoint("exp/123", "quality/foo", 7) == (
        "/api/2.0/managed-evals/experiments/exp%2F123/scorers/cXVhbGl0eS9mb28/versions/7"
    )


@pytest.mark.parametrize("version", [0, -1, 1.5, "1", True])
def test_databricks_backend_exact_version_operations_require_positive_integer(version):
    with patch("mlflow.genai.scorers.registry.http_request") as mock_http:
        store = DatabricksStore(tracking_uri="databricks")

        with pytest.raises(MlflowException, match="must be a positive integer"):
            store.get_scorer("exp_123", "test_scorer", version=version)
        with pytest.raises(MlflowException, match="must be a positive integer"):
            store.delete_scorer("exp_123", "test_scorer", version=version)

    mock_http.assert_not_called()


@pytest.mark.parametrize("version", [None, "all"])
def test_databricks_backend_delete_all_uses_scheduled_scorer_delete(version):
    with (
        patch(
            "mlflow.genai.scorers.registry.DatabricksStore.delete_scheduled_scorer"
        ) as mock_delete,
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        DatabricksStore(tracking_uri="databricks").delete_scorer(
            "exp_123", "test_scorer", version=version
        )

    mock_delete.assert_called_once_with("exp_123", "test_scorer")
    mock_http.assert_not_called()


@pytest.mark.parametrize("next_page_token", [0, False, "", 123, "same-token"])
def test_databricks_backend_pagination_rejects_invalid_next_page_token(next_page_token):
    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.return_value = _mock_response({"next_page_token": next_page_token})
        store = DatabricksStore(tracking_uri="databricks")

        with pytest.raises(MlflowException, match="invalid `next_page_token`") as error:
            store._get_paginated_results(
                "/api/2.0/test",
                lambda response: [],
            )

    assert error.value.error_code == ErrorCode.Name(INTERNAL_ERROR)


def test_databricks_backend_missing_current_scorer_uses_oss_error_code():
    store = DatabricksStore(tracking_uri="databricks")

    with (
        patch.object(store, "_list_current_scorer_configs", return_value=[]),
        pytest.raises(MlflowException, match="not found") as missing,
    ):
        store._find_current_scorer_config("exp_123", "test_scorer")
    assert missing.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)

    with (
        patch.object(store, "_list_current_scorer_configs", return_value=[]),
        pytest.raises(MlflowException, match="not found") as update_missing,
    ):
        store.update_registered_scorer(name="test_scorer", experiment_id="exp_123")
    assert update_missing.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


@pytest.mark.parametrize(
    ("experiment_id", "expected_experiment_id"),
    [("explicit_exp", "explicit_exp"), (None, "active_exp")],
)
def test_databricks_backend_schedule_update_uses_explicit_or_active_experiment(
    experiment_id, expected_experiment_id
):
    scorer = Guidelines(name="test_scorer", guidelines=["Be helpful"], model="databricks:/judge")
    scorer._experiment_id = "remembered_exp"
    current_config = _DatabricksScheduledScorerConfig.model_validate(_scorer_config(scorer))
    updated_config = current_config.model_copy(update={"sample_rate": 0.5})
    store = DatabricksStore(tracking_uri="databricks")

    with (
        patch(
            "mlflow.genai.scorers.registry._get_experiment_id", return_value="active_exp"
        ) as mock_active_experiment,
        patch.object(
            store, "_list_current_scorer_configs", return_value=[current_config]
        ) as mock_list,
        patch.object(
            store, "_patch_current_scorer_configs", return_value=[updated_config]
        ) as mock_patch,
    ):
        store.update_registered_scorer(
            name=scorer.name,
            scorer=scorer,
            sample_rate=0.5,
            experiment_id=experiment_id,
        )

    mock_list.assert_called_once_with(expected_experiment_id)
    mock_patch.assert_called_once_with(expected_experiment_id, [updated_config])
    if experiment_id is None:
        mock_active_experiment.assert_called_once_with()
    else:
        mock_active_experiment.assert_not_called()


def test_databricks_backend_agents_missing_scorer_uses_oss_error():
    store = DatabricksStore(tracking_uri="databricks")
    with patch.object(
        DatabricksStore,
        "delete_scheduled_scorer",
        side_effect=ValueError("No registered scorer found with name 'missing'"),
    ):
        with pytest.raises(MlflowException, match="Scorer with name 'missing' not found") as error:
            store.delete_scorer("exp_123", "missing", version="all")

    assert error.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


def test_databricks_backend_get_latest_missing_scorer_uses_oss_error():
    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.return_value = _scheduled_scorers_response([])
        store = DatabricksStore(tracking_uri="databricks")
        with pytest.raises(MlflowException, match="Scorer with name 'missing' not found") as error:
            store.get_scorer("exp_123", "missing")

    assert error.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


@pytest.mark.parametrize(
    ("operation", "kwargs", "version"),
    [
        ("get_scorer", {"version": 2}, 2),
        ("list_scorer_versions", {}, None),
        ("delete_scorer", {"version": 2}, 2),
    ],
)
def test_databricks_backend_rest_missing_scorer_uses_oss_error(operation, kwargs, version):
    message = (
        "Scheduled scorer missing does not exist."
        if version is None
        else "Scheduled scorer version 2 for scorer missing does not exist."
    )

    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.return_value = _rest_error_response("NOT_FOUND", message, 404)
        store = DatabricksStore(tracking_uri="databricks")
        with pytest.raises(MlflowException, match="Scorer with name 'missing'.*not found") as error:
            getattr(store, operation)("exp_123", "missing", **kwargs)

    assert error.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
    if version is not None:
        assert f"version {version}" in str(error.value)


def test_databricks_backend_versioning_disabled_error_is_preserved():
    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.return_value = _rest_error_response(
            "NOT_FOUND", "Scheduled scorer versioning is not enabled.", 404
        )
        store = DatabricksStore(tracking_uri="databricks")
        with pytest.raises(MlflowException, match="versioning is not enabled") as error:
            store.list_scorer_versions("exp_123", "missing")

    assert error.value.error_code == ErrorCode.Name(NOT_FOUND)


def test_databricks_backend_list_scorers_rejects_deleted_experiment():
    tracking_store = Mock()
    tracking_store.get_experiment.return_value = Mock(
        experiment_id="exp_123",
        lifecycle_stage=LifecycleStage.DELETED,
    )
    with (
        patch("mlflow.genai.scorers.registry._get_store", return_value=tracking_store),
        patch.object(DatabricksStore, "_list_current_scorer_configs", return_value=[]) as mock_list,
        pytest.raises(MlflowException, match="must be in the 'active' state") as error,
    ):
        DatabricksStore(tracking_uri="databricks").list_scorers("exp_123")

    assert error.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    mock_list.assert_called_once_with("exp_123")


def test_databricks_backend_version_operations_use_managed_resource_endpoints():
    scorer_name = "folder/test_databricks_scorer"
    scorer_v1 = Guidelines(name=scorer_name, guidelines=["v1"], model="databricks:/judge")
    scorer_v2 = Guidelines(name=scorer_name, guidelines=["v2"], model="databricks:/judge")
    current_config = _scorer_config(
        scorer_v2,
        version=2,
        sample_rate=0.5,
        filter_string="trace.status = 'OK'",
    )
    v1_version_config = _scorer_version_config(scorer_v1, version=1)
    v2_version_config = _scorer_version_config(scorer_v2, version=2)
    v1_version_config.pop("display_name")
    v2_version_config.pop("display_name")

    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.side_effect = [
            _mock_response(v1_version_config),
            _scheduled_scorers_response([current_config]),
            _mock_response({"scorer_versions": [v1_version_config, v2_version_config]}),
            _scheduled_scorers_response([current_config]),
            _mock_response({}),
        ]
        store = DatabricksStore(tracking_uri="databricks://profile")

        exact = store.get_scorer("exp_123", scorer_name, version=1)
        versions = store.list_scorer_versions("exp_123", scorer_name)
        store.delete_scorer("exp_123", scorer_name, version=1)

    assert exact.name == scorer_name
    assert exact.scorer_version == 1
    assert exact.canonical_resource_name == v1_version_config["name"]
    assert exact.canonical_resource_name_type == "databricks_scorer_version"
    assert exact._sampling_config == ScorerSamplingConfig(
        sample_rate=0.5,
        filter_string="trace.status = 'OK'",
    )
    assert [version for _, version in versions] == [1, 2]
    assert [scorer.name for scorer, _ in versions] == [scorer_name, scorer_name]
    assert [scorer.scorer_version for scorer, _ in versions] == [1, 2]
    assert [scorer.canonical_resource_name for scorer, _ in versions] == [
        v1_version_config["name"],
        v2_version_config["name"],
    ]
    assert [scorer.canonical_resource_name_type for scorer, _ in versions] == [
        "databricks_scorer_version",
        "databricks_scorer_version",
    ]

    scorer_key = "Zm9sZGVyL3Rlc3RfZGF0YWJyaWNrc19zY29yZXI"
    assert mock_http.call_args_list[0].kwargs["endpoint"] == (
        f"/api/2.0/managed-evals/experiments/exp_123/scorers/{scorer_key}/versions/1"
    )
    assert mock_http.call_args_list[2].kwargs["endpoint"] == (
        f"/api/2.0/managed-evals/experiments/exp_123/scorers/{scorer_key}/versions"
    )
    assert mock_http.call_args_list[4].kwargs["method"] == "DELETE"
    assert mock_http.call_args_list[4].kwargs["endpoint"] == (
        f"/api/2.0/managed-evals/experiments/exp_123/scorers/{scorer_key}/versions/1"
    )


def test_databricks_backend_list_scorer_versions_paginates():
    scorer_name = "folder/test_databricks_scorer"
    scorer_v1 = Guidelines(name=scorer_name, guidelines=["v1"], model="databricks:/judge")
    scorer_v2 = Guidelines(name=scorer_name, guidelines=["v2"], model="databricks:/judge")
    v1_version_config = _scorer_version_config(scorer_v1, version=1)
    v2_version_config = _scorer_version_config(scorer_v2, version=2)

    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.side_effect = [
            _mock_response({
                "scorer_versions": [v1_version_config],
                "next_page_token": "page-2",
            }),
            _mock_response({"scorer_versions": [v2_version_config]}),
            _scheduled_scorers_response([_scorer_config(scorer_v2, version=2)]),
        ]

        versions = DatabricksStore(tracking_uri="databricks").list_scorer_versions(
            "exp_123", scorer_name
        )

    assert [version for _, version in versions] == [1, 2]
    assert mock_http.call_args_list[0].kwargs["params"] is None
    assert mock_http.call_args_list[1].kwargs["params"] == {"page_token": "page-2"}


def test_databricks_backend_current_scorer_configs_paginate():
    scorer_v1 = Guidelines(name="scorer_v1", guidelines=["v1"], model="databricks:/judge")
    scorer_v2 = Guidelines(name="scorer_v2", guidelines=["v2"], model="databricks:/judge")

    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.side_effect = [
            _mock_response({
                "scheduled_scorers": {"scorers": [_scorer_config(scorer_v1)]},
                "next_page_token": "page-2",
            }),
            _scheduled_scorers_response([_scorer_config(scorer_v2)]),
        ]

        configs = DatabricksStore(tracking_uri="databricks")._list_current_scorer_configs("exp_123")

    assert [config.name for config in configs] == ["scorer_v1", "scorer_v2"]
    assert mock_http.call_args_list[0].kwargs["params"] is None
    assert mock_http.call_args_list[1].kwargs["params"] == {"page_token": "page-2"}


def test_databricks_backend_current_config_preserves_omitted_version():
    scorer = Guidelines(name="test_databricks_scorer", guidelines=["v1"], model="databricks:/judge")
    config = _scorer_config(scorer)
    config.pop("scorer_version")

    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.return_value = _scheduled_scorers_response([config])
        parsed_config = DatabricksStore(tracking_uri="databricks")._list_current_scorer_configs(
            "exp_123"
        )[0]

    assert parsed_config.scorer_version is None


def test_databricks_backend_register_does_not_send_omitted_current_version():
    scorer_v1 = Guidelines(
        name="test_databricks_scorer", guidelines=["v1"], model="databricks:/judge"
    )
    scorer_v2 = Guidelines(
        name="test_databricks_scorer", guidelines=["v2"], model="databricks:/judge"
    )
    current_config = _scorer_config(scorer_v1)
    current_config.pop("scorer_version")
    updated_config = _scorer_config(scorer_v2)
    updated_config.pop("scorer_version")

    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
    ):
        mock_http.side_effect = [
            _scheduled_scorers_response([current_config]),
            _scheduled_scorers_response([updated_config]),
        ]

        registered_version = DatabricksStore(tracking_uri="databricks").register_scorer(
            "exp_123", scorer_v2
        )

    assert registered_version is None
    submitted_config = mock_http.call_args_list[1].kwargs["json"]["scheduled_scorers"]["scorers"][0]
    assert "scorer_version" not in submitted_config


def test_databricks_backend_historical_scorer_scheduling_preserves_current_definition():
    scorer_name = "folder/test_databricks_scorer"
    scorer_v1 = Guidelines(name=scorer_name, guidelines=["v1"], model="databricks:/judge")
    scorer_v2 = Guidelines(name=scorer_name, guidelines=["v2"], model="databricks:/judge")
    historical_config = _scorer_version_config(scorer_v1, version=1)
    current_config = _scorer_config(
        scorer_v2,
        version=2,
        sample_rate=0.2,
        filter_string="trace.status = 'OK'",
    )
    started_config = {
        **current_config,
        "sample_rate": 0.6,
        "filter_string": "trace.status = 'IN_PROGRESS'",
    }
    updated_config = {**started_config, "filter_string": "trace.status = 'ERROR'"}
    stopped_config = {**updated_config, "sample_rate": 0.0}

    with (
        patch("mlflow.genai.scorers.registry.get_databricks_host_creds", return_value="creds"),
        patch("mlflow.genai.scorers.registry.http_request") as mock_http,
        patch("mlflow.genai.scorers.registry._get_experiment_id", return_value="exp_123"),
    ):
        mock_http.side_effect = [
            _mock_response(historical_config),
            _scheduled_scorers_response([current_config]),
            _scheduled_scorers_response([current_config]),
            _scheduled_scorers_response([started_config]),
            _scheduled_scorers_response([started_config]),
            _scheduled_scorers_response([updated_config]),
            _scheduled_scorers_response([updated_config]),
            _scheduled_scorers_response([stopped_config]),
        ]
        store = DatabricksStore(tracking_uri="databricks://profile")

        with patch("mlflow.genai.scorers.registry._get_scorer_store", return_value=store):
            historical = store.get_scorer("exp_123", scorer_name, version=1)
            started = historical.start(
                sampling_config=ScorerSamplingConfig(
                    sample_rate=0.6,
                    filter_string="trace.status = 'IN_PROGRESS'",
                )
            )
            updated = historical.update(
                sampling_config=ScorerSamplingConfig(filter_string="trace.status = 'ERROR'")
            )
            stopped = historical.stop()

    patch_calls = [call for call in mock_http.call_args_list if call.kwargs["method"] == "PATCH"]
    assert [call.kwargs["json"]["scheduled_scorers"]["scorers"][0] for call in patch_calls] == [
        started_config,
        updated_config,
        stopped_config,
    ]
    assert [started.guidelines, updated.guidelines, stopped.guidelines] == [["v2"]] * 3
    assert [
        scorer.canonical_resource_name for scorer in [historical, started, updated, stopped]
    ] == [
        historical_config["name"],
        DatabricksStore._scorer_version_resource_name("exp_123", scorer_name, 2),
        DatabricksStore._scorer_version_resource_name("exp_123", scorer_name, 2),
        DatabricksStore._scorer_version_resource_name("exp_123", scorer_name, 2),
    ]
    assert [
        scorer.canonical_resource_name_type for scorer in [historical, started, updated, stopped]
    ] == ["databricks_scorer_version"] * 4


def _mock_gateway_endpoint():
    """Returns a mock GatewayEndpoint for testing."""
    return GatewayEndpoint(
        endpoint_id="test-endpoint-id",
        name="test-endpoint",
        created_at=0,
        last_updated_at=0,
    )


def test_mlflow_backend_online_scoring_config_operations():
    experiment_id = mlflow.create_experiment("test_online_scoring_config_experiment")
    mlflow.set_experiment(experiment_id=experiment_id)

    test_scorer = Guidelines(
        name="test_online_config_scorer",
        guidelines=["Be helpful"],
        model="gateway:/test-endpoint",
    )

    with patch(
        "mlflow.store.tracking.sqlalchemy_store.SqlAlchemyStore.get_gateway_endpoint",
        return_value=_mock_gateway_endpoint(),
    ):
        registered_scorer = test_scorer.register(experiment_id=experiment_id)
        assert registered_scorer.sample_rate is None
        assert registered_scorer.filter_string is None
        assert registered_scorer.status == ScorerStatus.STOPPED

        started_scorer = registered_scorer.start(
            experiment_id=experiment_id,
            sampling_config=ScorerSamplingConfig(sample_rate=0.75, filter_string="status = 'OK'"),
        )
        assert started_scorer.sample_rate == 0.75
        assert started_scorer.filter_string == "status = 'OK'"
        assert started_scorer.status == ScorerStatus.STARTED

        retrieved_scorer = get_scorer(name="test_online_config_scorer", experiment_id=experiment_id)
        assert retrieved_scorer.sample_rate == 0.75
        assert retrieved_scorer.filter_string == "status = 'OK'"
        assert retrieved_scorer.status == ScorerStatus.STARTED

        scorers = list_scorers(experiment_id=experiment_id)
        assert len(scorers) == 1
        assert scorers[0].sample_rate == 0.75
        assert scorers[0].filter_string == "status = 'OK'"
        assert scorers[0].status == ScorerStatus.STARTED

        scorer_versions = list_scorer_versions(
            name="test_online_config_scorer", experiment_id=experiment_id
        )
        assert len(scorer_versions) == 1
        scorer_from_versions, version = scorer_versions[0]
        assert scorer_from_versions.sample_rate == 0.75
        assert scorer_from_versions.filter_string == "status = 'OK'"
        assert version == 1


def test_mlflow_backend_online_scoring_config_chained_update():
    with patch(
        "mlflow.store.tracking.sqlalchemy_store.SqlAlchemyStore.get_gateway_endpoint",
        return_value=_mock_gateway_endpoint(),
    ):
        experiment_id = mlflow.create_experiment("test_scorer_chained_update_experiment")
        mlflow.set_experiment(experiment_id=experiment_id)

        test_scorer = Guidelines(
            name="test_chained_scorer",
            guidelines=["Be helpful"],
            model="gateway:/test-endpoint",
        )

        registered_scorer = test_scorer.register(experiment_id=experiment_id)
        started_scorer = registered_scorer.start(
            experiment_id=experiment_id,
            sampling_config=ScorerSamplingConfig(sample_rate=0.5),
        )
        assert started_scorer.sample_rate == 0.5
        assert started_scorer.filter_string is None

        updated_scorer = get_scorer(name="test_chained_scorer", experiment_id=experiment_id).update(
            experiment_id=experiment_id,
            sampling_config=ScorerSamplingConfig(sample_rate=0.8, filter_string="status = 'OK'"),
        )
        assert updated_scorer.sample_rate == 0.8
        assert updated_scorer.filter_string == "status = 'OK'"
        assert updated_scorer.status == ScorerStatus.STARTED

        retrieved_scorer = get_scorer(name="test_chained_scorer", experiment_id=experiment_id)
        assert retrieved_scorer.sample_rate == 0.8
        assert retrieved_scorer.filter_string == "status = 'OK'"

        stopped_scorer = get_scorer(name="test_chained_scorer", experiment_id=experiment_id).stop(
            experiment_id=experiment_id
        )
        assert stopped_scorer.sample_rate == 0.0
        assert stopped_scorer.status == ScorerStatus.STOPPED

        retrieved_after_stop = get_scorer(name="test_chained_scorer", experiment_id=experiment_id)
        assert retrieved_after_stop.sample_rate == 0.0
        assert retrieved_after_stop.status == ScorerStatus.STOPPED

        restarted_scorer = get_scorer(
            name="test_chained_scorer", experiment_id=experiment_id
        ).start(
            experiment_id=experiment_id,
            sampling_config=ScorerSamplingConfig(sample_rate=0.3),
        )
        assert restarted_scorer.sample_rate == 0.3
        assert restarted_scorer.status == ScorerStatus.STARTED

        retrieved_after_restart = get_scorer(
            name="test_chained_scorer", experiment_id=experiment_id
        )
        assert retrieved_after_restart.sample_rate == 0.3
        assert retrieved_after_restart.status == ScorerStatus.STARTED


@pytest.fixture
def filtered_scorer():
    """A scorer started on the MLflow backend with a sample rate of 0.5 and a filter."""
    with patch(
        "mlflow.store.tracking.sqlalchemy_store.SqlAlchemyStore.get_gateway_endpoint",
        return_value=_mock_gateway_endpoint(),
    ) as mock_get_endpoint:
        mlflow.set_experiment("test_partial_update_experiment")
        started = (
            Guidelines(
                name="partial_update_scorer",
                guidelines=["Be helpful"],
                model="gateway:/test-endpoint",
            )
            .register()
            .start(
                sampling_config=ScorerSamplingConfig(
                    sample_rate=0.5, filter_string="tags.env = 'prod'"
                )
            )
        )
        mock_get_endpoint.assert_any_call(name="test-endpoint")
        yield started


@pytest.mark.parametrize(
    ("sampling_config", "expected"),
    [
        (ScorerSamplingConfig(sample_rate=0.3), (0.3, "tags.env = 'prod'")),
        (ScorerSamplingConfig(sample_rate=0.0), (0.0, "tags.env = 'prod'")),
        (ScorerSamplingConfig(filter_string="status = 'OK'"), (0.5, "status = 'OK'")),
        (ScorerSamplingConfig(filter_string=""), (0.5, "")),
        (ScorerSamplingConfig(), (0.5, "tags.env = 'prod'")),
    ],
)
def test_mlflow_backend_update_keeps_omitted_fields(filtered_scorer, sampling_config, expected):
    updated = filtered_scorer.update(sampling_config=sampling_config)
    assert (updated.sample_rate, updated.filter_string) == expected

    [stored] = list_scorers()
    assert (stored.sample_rate, stored.filter_string) == expected


def test_mlflow_backend_stop_keeps_filter(filtered_scorer):
    stopped = filtered_scorer.stop()
    assert (stopped.sample_rate, stopped.filter_string) == (0.0, "tags.env = 'prod'")

    resumed = stopped.update(sampling_config=ScorerSamplingConfig(sample_rate=0.7))
    assert (resumed.sample_rate, resumed.filter_string) == (0.7, "tags.env = 'prod'")

    [online_scorer] = _get_store().get_active_online_scorers()
    assert online_scorer.online_config.sample_rate == 0.7
    assert online_scorer.online_config.filter_string == "tags.env = 'prod'"


def test_mlflow_backend_stop_works_when_stored_filter_no_longer_parses(filtered_scorer):
    # MLflow 3.18 accepted this filter, so an upgraded database can contain it
    legacy_filter = "span.attributes.model != 'gpt-4o'"
    with _get_store().ManagedSessionMaker(read_only=False) as session:
        session.query(SqlOnlineScoringConfig).update({"filter_string": legacy_filter})

    stopped = filtered_scorer.stop()
    assert (stopped.sample_rate, stopped.filter_string) == (0.0, legacy_filter)
    assert stopped.status == ScorerStatus.STOPPED
    assert _get_store().get_active_online_scorers() == []


def test_mlflow_backend_update_reads_stored_config_not_stale_scorer(filtered_scorer):
    filtered_scorer.update(
        sampling_config=ScorerSamplingConfig(sample_rate=0.8, filter_string="status = 'OK'")
    )

    # `filtered_scorer` still carries the config from before the update above
    updated = filtered_scorer.update(sampling_config=ScorerSamplingConfig(sample_rate=0.2))
    assert (updated.sample_rate, updated.filter_string) == (0.2, "status = 'OK'")


@pytest.mark.parametrize("same_experiment", [True, False])
def test_mlflow_backend_update_finds_config_when_loaded_scorer_id_does_not_apply(
    filtered_scorer, same_experiment
):
    if same_experiment:
        experiment_id = filtered_scorer._experiment_id
        # Registering again after deleting every version assigns a new scorer ID
        delete_scorer(name=filtered_scorer.name, experiment_id=experiment_id, version="all")
    else:
        experiment_id = mlflow.create_experiment("test_partial_update_other_experiment")
    filtered_scorer.register(experiment_id=experiment_id).start(
        sampling_config=ScorerSamplingConfig(sample_rate=0.8, filter_string="status = 'OK'")
    )

    updated = filtered_scorer.update(
        experiment_id=experiment_id, sampling_config=ScorerSamplingConfig(sample_rate=0.2)
    )
    assert (updated.sample_rate, updated.filter_string) == (0.2, "status = 'OK'")


def test_mlflow_backend_filter_only_update_leaves_never_started_scorer_stopped():
    mlflow.set_experiment("test_never_started_experiment")
    with patch(
        "mlflow.store.tracking.sqlalchemy_store.SqlAlchemyStore.get_gateway_endpoint",
        return_value=_mock_gateway_endpoint(),
    ) as mock_get_endpoint:
        registered = Guidelines(
            name="never_started", guidelines=["Be helpful"], model="gateway:/test-endpoint"
        ).register()
        updated = registered.update(
            sampling_config=ScorerSamplingConfig(filter_string="status = 'OK'")
        )
        mock_get_endpoint.assert_any_call(name="test-endpoint")

    assert (updated.sample_rate, updated.filter_string) == (0.0, "status = 'OK'")
    assert updated.status == ScorerStatus.STOPPED


def _setup_gateway_endpoint(store):
    secret = store.create_gateway_secret(
        secret_name="test-binding-secret",
        secret_value={"api_key": "test-key"},
        provider="openai",
    )

    model_def = store.create_gateway_model_definition(
        name="test-binding-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )

    return store.create_gateway_endpoint(
        name="test-binding-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )


def test_mlflow_backend_stop_disables_judge_whose_endpoint_was_deleted(monkeypatch):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "test-passphrase-for-binding-tests")
    mlflow.set_experiment("test_deleted_endpoint_experiment")
    store = _get_store()
    endpoint = _setup_gateway_endpoint(store)
    started = (
        make_judge(
            name="deleted_endpoint_judge",
            instructions="Is {{ outputs }} polite?",
            model=f"gateway:/{endpoint.name}",
        )
        .register()
        .start(sampling_config=ScorerSamplingConfig(sample_rate=0.5, filter_string="status = 'OK'"))
    )
    scorer_id = store.get_scorer(started._experiment_id, started.name).scorer_id
    store.delete_gateway_endpoint(endpoint.endpoint_id)

    # Loading the updated judge to return it fails, but only after the new config is stored
    with pytest.raises(MlflowException, match="model"):
        started.stop()

    [config] = store.get_online_scoring_configs([scorer_id])
    assert (config.sample_rate, config.filter_string) == (0.0, "status = 'OK'")


def test_register_scorer_creates_endpoint_binding(monkeypatch):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "test-passphrase-for-binding-tests")

    experiment_id = mlflow.create_experiment("test_binding_creation_experiment")
    mlflow.set_experiment(experiment_id=experiment_id)

    store = _get_store()

    endpoint = _setup_gateway_endpoint(store)

    test_scorer = Guidelines(
        name="test_binding_scorer",
        guidelines=["Be helpful"],
        model=f"gateway:/{endpoint.name}",
    )

    # Binding should be created at registration time
    registered_scorer = test_scorer.register(experiment_id=experiment_id)
    assert registered_scorer.status == ScorerStatus.STOPPED

    bindings = store.list_endpoint_bindings(endpoint_id=endpoint.endpoint_id)
    assert len(bindings) == 1
    assert bindings[0].resource_type == "scorer"
    assert bindings[0].endpoint_id == endpoint.endpoint_id
    assert bindings[0].display_name == "test_binding_scorer"  # Scorer name

    # Binding should persist even after stopping the scorer
    # (stopping only changes sample_rate, not the endpoint reference)
    started_scorer = registered_scorer.start(
        experiment_id=experiment_id,
        sampling_config=ScorerSamplingConfig(sample_rate=0.5),
    )
    assert started_scorer.status == ScorerStatus.STARTED

    stopped_scorer = started_scorer.stop(experiment_id=experiment_id)
    assert stopped_scorer.status == ScorerStatus.STOPPED

    # Binding should still exist after stopping
    bindings_after_stop = store.list_endpoint_bindings(endpoint_id=endpoint.endpoint_id)
    assert len(bindings_after_stop) == 1

    mlflow.delete_experiment(experiment_id)


def test_delete_scorer_removes_endpoint_binding(monkeypatch):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "test-passphrase-for-binding-tests")

    experiment_id = mlflow.create_experiment("test_binding_deletion_experiment")
    mlflow.set_experiment(experiment_id=experiment_id)

    store = _get_store()

    endpoint = _setup_gateway_endpoint(store)

    test_scorer = Guidelines(
        name="test_delete_binding_scorer",
        guidelines=["Be helpful"],
        model=f"gateway:/{endpoint.name}",
    )

    test_scorer.register(experiment_id=experiment_id)

    bindings = store.list_endpoint_bindings(endpoint_id=endpoint.endpoint_id)
    assert len(bindings) == 1

    delete_scorer(name="test_delete_binding_scorer", experiment_id=experiment_id, version="all")

    bindings_after_delete = store.list_endpoint_bindings(endpoint_id=endpoint.endpoint_id)
    assert len(bindings_after_delete) == 0

    mlflow.delete_experiment(experiment_id)


def _docstring_only_scorer():
    @scorer
    def docstring_only(outputs):
        """Checks nothing."""

    return docstring_only


def _exec_scorer():
    # Like a function defined with `exec` or in a REPL, its code names no file `inspect` can read.
    def from_exec(outputs):
        return 1

    from_exec.__code__ = from_exec.__code__.replace(co_filename="<exec>")
    return scorer(from_exec)


@pytest.mark.parametrize(
    ("make_scorer", "name"),
    [
        (_docstring_only_scorer, "docstring_only"),
        (lambda: scorer(lambda outputs: True, name="from_lambda"), "from_lambda"),
        (_exec_scorer, "from_exec"),
        (
            lambda: make_scorer_ensemble(
                name="ensemble", scorers=[_docstring_only_scorer()], ensemble_fn="maximum"
            ),
            "docstring_only",
        ),
    ],
    ids=["docstring_only", "lambda", "exec", "ensemble"],
)
def test_register_and_start_reject_custom_scorer_without_source(monkeypatch, make_scorer, name):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    experiment_id = mlflow.create_experiment(f"test_without_source_{name}")
    scorer_obj = make_scorer()

    with pytest.raises(MlflowException, match=f"Scorer '{name}' has no source code") as e:
        scorer_obj.register(experiment_id=experiment_id)
    assert "a lambda (use `def` instead)" in str(e.value)
    with pytest.raises(MlflowException, match=f"Scorer '{name}' has no source code"):
        scorer_obj.start(
            experiment_id=experiment_id, sampling_config=ScorerSamplingConfig(sample_rate=1.0)
        )
    assert list_scorers(experiment_id=experiment_id) == []


def test_register_rejects_custom_scorer_whose_file_changed_after_import(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    module_file = tmp_path / "changed_scorer_module.py"
    module_file.write_text(
        "from mlflow.genai import scorer\n\n\n@scorer\ndef changed(outputs):\n    return True\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("changed_scorer_module")
    # The same lines, but the body no longer parses.
    module_file.write_text(module_file.read_text().replace("return True", "return (True"))
    linecache.clearcache()
    experiment_id = mlflow.create_experiment("test_without_source_changed_file")

    with pytest.raises(MlflowException, match="Scorer 'changed' has no source code"):
        module.changed.register(experiment_id=experiment_id)


def test_register_reports_disabled_custom_scorers_before_missing_source(monkeypatch):
    monkeypatch.delenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", raising=False)
    experiment_id = mlflow.create_experiment("test_without_source_flag_off")

    with pytest.raises(MlflowException, match="Custom scorer registration"):
        _exec_scorer().register(experiment_id=experiment_id)


_MIN_WORDS = 3


def _count_words(text):
    return len(text.split())


def _scorer_using_outside_names():
    max_words = 50

    @scorer
    def word_range(outputs) -> bool:
        counts = [_count_words(json.dumps(output)) for output in outputs]
        return all(_MIN_WORDS <= count <= max_words for count in counts)

    return word_range


@pytest.mark.parametrize(
    ("make_scorer", "name"),
    [
        (_scorer_using_outside_names, "scorer"),
        (
            lambda: make_scorer_ensemble(
                name="ensemble", scorers=[_scorer_using_outside_names()], ensemble_fn="maximum"
            ),
            "ensemble",
        ),
    ],
    ids=["scorer", "ensemble"],
)
def test_register_warns_about_names_defined_outside_the_scorer_function(
    monkeypatch, make_scorer, name
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    experiment_id = mlflow.create_experiment(f"test_undefined_names_{name}")

    with patch("mlflow.genai.scorers.base._logger.warning") as mock_warning:
        registered = make_scorer().register(experiment_id=experiment_id)

    mock_warning.assert_called_once()
    message = mock_warning.call_args[0][0] % mock_warning.call_args[0][1:]
    assert message.startswith(
        "Scorer 'word_range' uses names defined outside its function: "
        "_MIN_WORDS, _count_words, json, max_words."
    )
    assert [s.name for s in list_scorers(experiment_id=experiment_id)] == [registered.name]


def test_register_does_not_warn_about_names_a_scorer_function_defines(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    experiment_id = mlflow.create_experiment("test_self_contained_scorer")

    # Type hints may name things defined outside, because the stored function doesn't evaluate them
    @scorer
    def long_words(inputs: dict[str, Any], outputs: str) -> Feedback:
        import re  # clint: disable=lazy-import

        min_length = 6

        def words(text: str) -> list[Any]:
            return re.findall(r"\w+", text)

        found = sorted({w.lower() for w in words(outputs) if len(w) >= min_length}, key=len)
        return Feedback(
            value=bool(found),
            rationale=", ".join(found),
            source=mlflow.entities.AssessmentSource(source_type="CODE"),
        )

    with patch("mlflow.genai.scorers.base._logger.warning") as mock_warning:
        long_words.register(experiment_id=experiment_id)

    mock_warning.assert_not_called()
    rebuilt = Scorer.model_validate(long_words.model_dump())
    assert rebuilt(inputs={}, outputs="Hello wonderful world").rationale == "wonderful"


def test_register_skips_the_name_check_when_the_body_cannot_be_rebuilt(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    experiment_id = mlflow.create_experiment("test_name_check_unrebuildable")

    # The stored signature, `(outputs, marker=<object object at 0x...>)`, can't be parsed back
    @scorer
    def not_marker(outputs, marker=object()) -> bool:
        return outputs is not marker

    with patch("mlflow.genai.scorers.base._logger.warning") as mock_warning:
        registered = not_marker.register(experiment_id=experiment_id)

    mock_warning.assert_not_called()
    assert registered.name == "not_marker"


def test_register_keeps_changes_made_to_a_scorer_after_registering_it(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    experiment_id = mlflow.create_experiment("test_register_after_change")

    @scorer
    def length(outputs) -> int:
        return len(str(outputs))

    length.register(name="first", experiment_id=experiment_id)
    length.description = "Counts characters"
    length.register(name="second", experiment_id=experiment_id)

    stored = json.loads(_get_store().get_scorer(experiment_id, "second")._serialized_scorer)
    assert stored["description"] == "Counts characters"


def test_scorer_source_returns_registered_body(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    experiment_id = mlflow.create_experiment("test_scorer_source")

    @scorer
    def has_outputs(outputs) -> bool:
        return outputs is not None

    assert has_outputs.source is None

    registered = has_outputs.register(experiment_id=experiment_id)
    assert registered.source == "return outputs is not None"

    @scorer(name="has_outputs")
    def has_outputs_v2(outputs) -> bool:
        return bool(outputs)

    has_outputs_v2.register(experiment_id=experiment_id)

    latest = get_scorer(name="has_outputs", experiment_id=experiment_id)
    assert latest.source == "return bool(outputs)"
    first = get_scorer(name="has_outputs", experiment_id=experiment_id, version=1)
    assert first.source == "return outputs is not None"
    listed = list_scorers(experiment_id=experiment_id)
    assert [s.source for s in listed] == ["return bool(outputs)"]


def test_scorer_source_is_none_for_non_code_scorers():
    from mlflow.genai.judges import make_judge
    from mlflow.genai.scorers import Safety

    judge = make_judge(name="tone", instructions="Is {{ outputs }} polite?", model="openai:/gpt-4")
    for s in [Guidelines(guidelines="Be polite"), judge, Safety()]:
        assert s.source is None
        # Simulate a scorer returned by the registry; non-code scorers have no stored code
        s._set_registration_metadata(backend="tracking", experiment_id="0", sampling_config=None)
        s.model_dump()  # populates the stored dump, as a registry load does
        assert s.source is None


def test_scorer_source_is_read_only():
    @scorer
    def f(outputs) -> bool:
        return True

    with pytest.raises(AttributeError, match="has no setter"):
        f.source = "return False"
