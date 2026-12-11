import json
import os
import warnings
from unittest import mock

import pytest
import requests

from mlflow.deployments import get_deploy_client
from mlflow.exceptions import MlflowException


@pytest.fixture(autouse=True)
def mock_databricks_credentials(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "https://test.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "secret")


def test_get_deploy_client():
    get_deploy_client("databricks")
    get_deploy_client("databricks://scope:prefix")


def test_create_endpoint():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"name": "test"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.create_endpoint(
            name="test",
            config={
                "served_entities": [
                    {
                        "name": "test",
                        "external_model": {
                            "name": "gpt-4",
                            "provider": "openai",
                            "openai_config": {
                                "openai_api_key": "secret",
                            },
                        },
                    }
                ],
                "task": "llm/v1/chat",
            },
        )
        mock_request.assert_called_once()
        assert resp == {"name": "test"}


def test_create_endpoint_config_only():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"name": "test"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.create_endpoint(
            config={
                "name": "test_new",
                "config": {
                    "served_entities": [
                        {
                            "name": "test_entity",
                            "external_model": {
                                "name": "gpt-4",
                                "provider": "openai",
                                "task": "llm/v1/chat",
                                "openai_config": {
                                    "openai_api_key": "secret",
                                },
                            },
                        }
                    ],
                    "route_optimized": True,
                },
            },
        )
        mock_request.assert_called_once()
        assert resp == {"name": "test"}


def test_create_endpoint_name_match():
    """Test when name is provided both in config and as named arg with matching values.
    Should emit a deprecation warning about using name parameter.
    """
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"name": "test"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        with pytest.warns(
            UserWarning,
            match="Passing 'name' as a parameter is deprecated. "
            "Please specify 'name' only within the config dictionary.",
        ):
            resp = client.create_endpoint(
                name="test",
                config={
                    "name": "test",
                    "config": {
                        "served_entities": [
                            {
                                "name": "test",
                                "external_model": {
                                    "name": "gpt-4",
                                    "provider": "openai",
                                    "openai_config": {
                                        "openai_api_key": "secret",
                                    },
                                },
                            }
                        ],
                        "task": "llm/v1/chat",
                    },
                },
            )
        mock_request.assert_called_once()
        assert resp == {"name": "test"}


def test_create_endpoint_name_mismatch():
    """Test when name is provided both in config and as named arg with different values.
    Should raise an MlflowException.
    """
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"name": "test"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200

    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        with pytest.raises(
            MlflowException,
            match="Name mismatch. Found 'test1' as parameter and 'test2' "
            "in config. Please specify 'name' only within the config "
            "dictionary as this parameter is deprecated.",
        ):
            client.create_endpoint(
                name="test1",
                config={
                    "name": "test2",
                    "config": {
                        "served_entities": [
                            {
                                "name": "test",
                                "external_model": {
                                    "name": "gpt-4",
                                    "provider": "openai",
                                    "openai_config": {
                                        "openai_api_key": "secret",
                                    },
                                },
                            }
                        ],
                        "task": "llm/v1/chat",
                    },
                },
            )
        mock_request.assert_not_called()


def test_create_endpoint_route_optimized_match():
    """Test when route_optimized is provided both in config and as named arg with matching values.
    Should emit a deprecation warning.
    """
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"name": "test"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200

    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        with pytest.warns(
            UserWarning,
            match="Passing 'route_optimized' as a parameter is deprecated. "
            "Please specify 'route_optimized' only within the config dictionary.",
        ):
            resp = client.create_endpoint(
                name="test",
                route_optimized=True,
                config={
                    "name": "test",
                    "route_optimized": True,
                    "config": {
                        "served_entities": [
                            {
                                "name": "test",
                                "external_model": {
                                    "name": "gpt-4",
                                    "provider": "openai",
                                    "openai_config": {
                                        "openai_api_key": "secret",
                                    },
                                },
                            }
                        ],
                        "task": "llm/v1/chat",
                    },
                },
            )
        mock_request.assert_called_once()
        assert resp == {"name": "test"}


def test_create_endpoint_route_optimized_mismatch():
    """Test when route_optimized is provided both in config and as named arg with different values.
    Should raise an MlflowException.
    """
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"name": "test"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200

    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        with pytest.raises(
            MlflowException,
            match="Conflicting 'route_optimized' values found. "
            "Please specify 'route_optimized' only within the config dictionary "
            "as this parameter is deprecated.",
        ):
            client.create_endpoint(
                name="test",
                route_optimized=True,
                config={
                    "name": "test",
                    "route_optimized": False,
                    "config": {
                        "served_entities": [
                            {
                                "name": "test",
                                "external_model": {
                                    "name": "gpt-4",
                                    "provider": "openai",
                                    "openai_config": {
                                        "openai_api_key": "secret",
                                    },
                                },
                            }
                        ],
                        "task": "llm/v1/chat",
                    },
                },
            )
        mock_request.assert_not_called()


def test_create_endpoint_named_name():
    """Test using the legacy format with separate parameters instead of full API payload.
    Should emit a deprecation warning about the old format.
    """
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"name": "test"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200

    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        with pytest.warns(
            UserWarning,
            match="Passing 'name', 'config', and 'route_optimized' as separate parameters is "
            "deprecated. Please pass the full API request payload as a single dictionary "
            "in the 'config' parameter.",
        ):
            resp = client.create_endpoint(
                name="test",
                config={
                    "served_entities": [
                        {
                            "name": "test",
                            "external_model": {
                                "name": "gpt-4",
                                "provider": "openai",
                                "openai_config": {
                                    "openai_api_key": "secret",
                                },
                            },
                        }
                    ],
                    "task": "llm/v1/chat",
                },
            )
        mock_request.assert_called_once()
        assert resp == {"name": "test"}


def test_create_endpoint_named_route_optimized():
    """Test using the legacy format with route_optimized parameter.
    Should emit a deprecation warning about the old format.
    """
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"name": "test"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200

    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        with pytest.warns(
            UserWarning,
            match="Passing 'name', 'config', and 'route_optimized' as separate parameters is "
            "deprecated. Please pass the full API request payload as a single dictionary "
            "in the 'config' parameter.",
        ):
            resp = client.create_endpoint(
                name="test",
                route_optimized=True,
                config={
                    "served_entities": [
                        {
                            "name": "test",
                            "external_model": {
                                "name": "gpt-4",
                                "provider": "openai",
                                "openai_config": {
                                    "openai_api_key": "secret",
                                },
                            },
                        }
                    ],
                    "task": "llm/v1/chat",
                },
            )
        mock_request.assert_called_once()
        assert resp == {"name": "test"}


def test_get_endpoint():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"name": "test"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.get_endpoint(endpoint="test")
        mock_request.assert_called_once()
        assert resp == {"name": "test"}


def test_list_endpoints():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"endpoints": [{"name": "test"}]}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.list_endpoints()
        mock_request.assert_called_once()
        assert resp == [{"name": "test"}]


def test_update_endpoint():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        with pytest.warns(
            UserWarning,
            match="The `update_endpoint` method is deprecated. Use the specific update methods—"
            "`update_endpoint_config`, `update_endpoint_tags`, `update_endpoint_rate_limits`, "
            "`update_endpoint_ai_gateway`—instead.",
        ):
            resp = client.update_endpoint(
                endpoint="test",
                config={
                    "served_entities": [
                        {
                            "name": "test",
                            "external_model": {
                                "name": "gpt-4",
                                "provider": "openai",
                                "openai_config": {
                                    "openai_api_key": "secret",
                                },
                            },
                        }
                    ],
                    "task": "llm/v1/chat",
                },
            )
        mock_request.assert_called_once()
        assert resp == {}


def test_update_endpoint_config():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.update_endpoint_config(
            endpoint="test",
            config={
                "served_entities": [
                    {
                        "name": "gpt-4-mini",
                        "external_model": {
                            "name": "gpt-4-mini",
                            "provider": "openai",
                            "task": "llm/v1/chat",
                            "openai_config": {
                                "openai_api_key": "{{secrets/scope/key}}",
                            },
                        },
                    }
                ],
            },
        )
        mock_request.assert_called_once()
        assert resp == {}


def test_update_endpoint_tags():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.update_endpoint_tags(
            endpoint="test",
            config={"add_tags": [{"key": "project", "value": "test"}]},
        )
        mock_request.assert_called_once()
        assert resp == {}


def test_update_endpoint_rate_limits():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.update_endpoint_rate_limits(
            endpoint="test",
            config={"rate_limits": [{"calls": 10, "key": "endpoint", "renewal_period": "minute"}]},
        )
        mock_request.assert_called_once()
        assert resp == {}


def test_update_endpoint_ai_gateway():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.update_endpoint_ai_gateway(
            endpoint="test",
            config={
                "usage_tracking_config": {"enabled": True},
                "inference_table_config": {
                    "enabled": True,
                    "catalog_name": "my_catalog",
                    "schema_name": "my_schema",
                },
            },
        )
        mock_request.assert_called_once()
        assert resp == {}


def test_delete_endpoint():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.delete_endpoint(endpoint="test")
        mock_request.assert_called_once()
        assert resp == {}


def test_predict():
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"foo": "bar"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    with mock.patch("requests.Session.request", return_value=mock_resp) as mock_request:
        resp = client.predict(endpoint="test", inputs={})
        mock_request.assert_called_once()
        assert resp == {"foo": "bar"}


def test_predict_with_total_timeout_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT", "900")
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"foo": "bar"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200

    with mock.patch(
        "mlflow.deployments.databricks.http_request", return_value=mock_resp
    ) as mock_http:
        resp = client.predict(endpoint="test", inputs={})
        mock_http.assert_called_once()
        call_kwargs = mock_http.call_args[1]
        assert call_kwargs["retry_timeout_seconds"] == 900
        assert resp == {"foo": "bar"}


def test_predict_stream_with_total_timeout_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT", "900")
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.iter_lines.return_value = [
        "data: " + '{"id": "1", "choices": [{"delta": {"content": "Hello"}}]}',
        "data: [DONE]",
    ]
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    mock_resp.encoding = "utf-8"

    with mock.patch(
        "mlflow.deployments.databricks.http_request", return_value=mock_resp
    ) as mock_http:
        chunks = list(client.predict_stream(endpoint="test", inputs={}))
        mock_http.assert_called_once()
        call_kwargs = mock_http.call_args[1]
        assert call_kwargs["retry_timeout_seconds"] == 900
        assert len(chunks) == 1


def test_predict_warns_on_misconfigured_timeouts(monkeypatch):
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT", "300")
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT", "120")
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"foo": "bar"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200

    with mock.patch(
        "mlflow.deployments.databricks.http_request", return_value=mock_resp
    ) as mock_http:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            resp = client.predict(endpoint="test", inputs={})

        mock_http.assert_called_once()
        assert resp == {"foo": "bar"}
        assert len(w) == 1
        warning_msg = str(w[0].message)
        assert "MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT" in warning_msg
        assert "(120s)" in warning_msg
        assert "(300s)" in warning_msg


def test_predict_stream_warns_on_misconfigured_timeouts(monkeypatch):
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT", "300")
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT", "120")
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.iter_lines.return_value = [
        "data: " + '{"id": "1", "choices": [{"delta": {"content": "Hello"}}]}',
        "data: [DONE]",
    ]
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200
    mock_resp.encoding = "utf-8"

    with mock.patch(
        "mlflow.deployments.databricks.http_request", return_value=mock_resp
    ) as mock_http:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            chunks = list(client.predict_stream(endpoint="test", inputs={}))

        mock_http.assert_called_once()
        assert len(chunks) == 1
        assert len(w) == 1
        warning_msg = str(w[0].message)
        assert "MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT" in warning_msg
        assert "(120s)" in warning_msg
        assert "(300s)" in warning_msg


def test_predict_no_warning_when_timeouts_properly_configured(monkeypatch):
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT", "120")
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT", "600")
    client = get_deploy_client("databricks")
    mock_resp = mock.Mock()
    mock_resp.json.return_value = {"foo": "bar"}
    mock_resp.url = os.environ["DATABRICKS_HOST"]
    mock_resp.status_code = 200

    with (
        mock.patch(
            "mlflow.deployments.databricks.http_request", return_value=mock_resp
        ) as mock_http,
        mock.patch("mlflow.utils.rest_utils._logger.warning") as mock_warning,
    ):
        resp = client.predict(endpoint="test", inputs={})
        mock_http.assert_called_once()
        assert resp == {"foo": "bar"}
        mock_warning.assert_not_called()


def _response(status_code, body, url="https://test.cloud.databricks.com"):
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = url
    resp._content = json.dumps(body).encode()
    return resp


def _route_optimized_error():
    return _response(
        400,
        {"error_code": "BAD_REQUEST", "message": "This is a route-optimized endpoint."},
    )


@pytest.fixture
def mock_workspace_client():
    with mock.patch("mlflow.deployments.databricks.get_workspace_client") as mock_get_client:
        yield mock_get_client.return_value


@pytest.fixture
def mock_token_source():
    with mock.patch(
        "mlflow.deployments.databricks._get_data_plane_token_source"
    ) as mock_get_token_source:
        token_source = mock_get_token_source.return_value
        token_source.token.return_value.access_token = "data-plane-token"
        yield token_source


@pytest.fixture
def route_optimized_endpoint(mock_workspace_client, mock_token_source):
    query_info = mock_workspace_client.serving_endpoints.get.return_value.data_plane_info.query_info
    query_info.endpoint_url = (
        "https://abc123.serving.cloud.databricks.com/456/serving-endpoints/test/invocations"
    )
    query_info.authorization_details = "auth-details"
    return mock_token_source


def test_predict_route_optimized_endpoint(mock_workspace_client, route_optimized_endpoint):
    client = get_deploy_client("databricks")
    with mock.patch(
        "mlflow.deployments.databricks.http_request",
        side_effect=[
            _route_optimized_error(),
            _response(200, {"foo": "bar"}),
            _response(200, {"foo": "baz"}),
        ],
    ) as mock_http:
        assert client.predict(endpoint="test", inputs={"inputs": [1]}) == {"foo": "bar"}
        # Later queries skip the workspace URL
        assert client.predict(endpoint="test", inputs={"inputs": [2]}) == {"foo": "baz"}

    mock_workspace_client.serving_endpoints.get.assert_called_once_with("test")
    route_optimized_endpoint.token.assert_called_with(
        "https://abc123.serving.cloud.databricks.com/456/serving-endpoints/test/invocations",
        "auth-details",
    )
    workspace_call, *data_plane_calls = mock_http.call_args_list
    assert workspace_call.kwargs["host_creds"].host == "https://test.cloud.databricks.com"
    assert workspace_call.kwargs["endpoint"] == "/serving-endpoints/test/invocations"
    assert [call.kwargs["json"] for call in data_plane_calls] == [{"inputs": [1]}, {"inputs": [2]}]
    for call in data_plane_calls:
        assert call.kwargs["host_creds"].host == "https://abc123.serving.cloud.databricks.com"
        assert call.kwargs["host_creds"].token == "data-plane-token"
        assert call.kwargs["endpoint"] == "/456/serving-endpoints/test/invocations"
        assert call.kwargs["method"] == "POST"


def test_predict_stream_route_optimized_endpoint(route_optimized_endpoint):
    client = get_deploy_client("databricks")
    stream_resp = mock.Mock()
    stream_resp.status_code = 200
    stream_resp.iter_lines.return_value = iter(['data: {"foo": "bar"}', "data: [DONE]"])
    with mock.patch(
        "mlflow.deployments.databricks.http_request",
        side_effect=[_route_optimized_error(), stream_resp],
    ) as mock_http:
        chunks = list(client.predict_stream(endpoint="test", inputs={}))

    assert chunks == [{"foo": "bar"}]
    data_plane_call = mock_http.call_args_list[1]
    assert (
        data_plane_call.kwargs["host_creds"].host == "https://abc123.serving.cloud.databricks.com"
    )
    assert data_plane_call.kwargs["json"] == {"stream": True}
    assert data_plane_call.kwargs["stream"] is True


def test_predict_bad_request_on_regular_endpoint(mock_workspace_client):
    mock_workspace_client.serving_endpoints.get.return_value.data_plane_info = None
    client = get_deploy_client("databricks")
    with mock.patch(
        "mlflow.deployments.databricks.http_request",
        side_effect=lambda **kwargs: _response(400, {"message": "Invalid input"}),
    ) as mock_http:
        for _ in range(2):
            with pytest.raises(requests.HTTPError, match="Invalid input"):
                client.predict(endpoint="test", inputs={})

    assert mock_http.call_count == 2
    # The endpoint is looked up only once
    mock_workspace_client.serving_endpoints.get.assert_called_once_with("test")


def test_predict_bad_request_when_endpoint_lookup_fails(mock_workspace_client):
    mock_workspace_client.serving_endpoints.get.side_effect = Exception("Permission denied")
    client = get_deploy_client("databricks")
    with mock.patch(
        "mlflow.deployments.databricks.http_request",
        return_value=_response(400, {"message": "Invalid input"}),
    ) as mock_http:
        with pytest.raises(requests.HTTPError, match="Invalid input"):
            client.predict(endpoint="test", inputs={})

    mock_http.assert_called_once()


def test_predict_route_optimized_endpoint_without_oauth(route_optimized_endpoint):
    route_optimized_endpoint.token.side_effect = ValueError(
        "OAuth tokens are not available for pat authentication"
    )
    client = get_deploy_client("databricks")
    with mock.patch(
        "mlflow.deployments.databricks.http_request", return_value=_route_optimized_error()
    ) as mock_http:
        with pytest.raises(MlflowException, match="only accept OAuth tokens"):
            client.predict(endpoint="test", inputs={})

    mock_http.assert_called_once()


def test_predict_looks_up_route_optimized_endpoint_again_after_not_found(
    mock_workspace_client, route_optimized_endpoint
):
    client = get_deploy_client("databricks")
    with mock.patch(
        "mlflow.deployments.databricks.http_request",
        side_effect=[
            _route_optimized_error(),
            _response(404, {"message": "Endpoint not found"}),
            _route_optimized_error(),
            _response(200, {"foo": "bar"}),
        ],
    ) as mock_http:
        with pytest.raises(requests.HTTPError, match="Endpoint not found"):
            client.predict(endpoint="test", inputs={})
        assert client.predict(endpoint="test", inputs={}) == {"foo": "bar"}

    assert mock_http.call_count == 4
    assert mock_workspace_client.serving_endpoints.get.call_count == 2


def test_predict_with_route_optimized(mock_workspace_client, route_optimized_endpoint):
    client = get_deploy_client("databricks")
    with mock.patch(
        "mlflow.deployments.databricks.http_request",
        side_effect=[_response(200, {"foo": "bar"}), _response(200, {"foo": "baz"})],
    ) as mock_http:
        assert client.predict(endpoint="test", inputs={}, route_optimized=True) == {"foo": "bar"}
        assert client.predict(endpoint="test", inputs={}, route_optimized=True) == {"foo": "baz"}

    # The workspace URL is never queried and the endpoint is looked up only once
    mock_workspace_client.serving_endpoints.get.assert_called_once_with("test")
    assert mock_http.call_count == 2
    for call in mock_http.call_args_list:
        assert call.kwargs["host_creds"].host == "https://abc123.serving.cloud.databricks.com"
        assert call.kwargs["endpoint"] == "/456/serving-endpoints/test/invocations"


def test_predict_stream_with_route_optimized(route_optimized_endpoint):
    client = get_deploy_client("databricks")
    stream_resp = mock.Mock()
    stream_resp.status_code = 200
    stream_resp.iter_lines.return_value = iter(['data: {"foo": "bar"}', "data: [DONE]"])
    with mock.patch(
        "mlflow.deployments.databricks.http_request", return_value=stream_resp
    ) as mock_http:
        chunks = list(client.predict_stream(endpoint="test", inputs={}, route_optimized=True))

    assert chunks == [{"foo": "bar"}]
    mock_http.assert_called_once()
    assert (
        mock_http.call_args.kwargs["host_creds"].host
        == "https://abc123.serving.cloud.databricks.com"
    )


def test_predict_with_route_optimized_on_regular_endpoint(mock_workspace_client, mock_token_source):
    mock_workspace_client.serving_endpoints.get.return_value.data_plane_info = None
    client = get_deploy_client("databricks")
    with mock.patch("mlflow.deployments.databricks.http_request") as mock_http:
        with pytest.raises(MlflowException, match="'test' is not route-optimized"):
            client.predict(endpoint="test", inputs={}, route_optimized=True)

    mock_http.assert_not_called()


def test_predict_with_route_optimized_when_endpoint_lookup_fails(
    mock_workspace_client, mock_token_source
):
    mock_workspace_client.serving_endpoints.get.side_effect = Exception("Permission denied")
    client = get_deploy_client("databricks")
    with mock.patch("mlflow.deployments.databricks.http_request") as mock_http:
        with pytest.raises(
            MlflowException, match="Failed to look up serving endpoint 'test': Permission denied"
        ):
            client.predict(endpoint="test", inputs={}, route_optimized=True)

    mock_http.assert_not_called()
