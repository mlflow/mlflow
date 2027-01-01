import base64
from unittest import mock

import pytest

from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import (
    MLFLOW_GATEWAY_CALLER_HEADER,
    MLFLOW_GATEWAY_GUARDRAIL_DEPTH_HEADER,
    GatewayCaller,
)
from mlflow.genai.utils.gateway_utils import (
    GatewayLiteLLMConfig,
    _resolve_gateway_uri,
    gateway_caller,
    get_gateway_caller_headers,
    get_gateway_config,
    get_gateway_litellm_config,
    server_gateway_uri,
)
from mlflow.utils.credentials import MlflowCreds

GATEWAY_URI = "http://localhost:5000"


@pytest.fixture
def gateway_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_URI", GATEWAY_URI)
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)


@pytest.mark.parametrize(
    ("gateway_uri", "tracking_uri", "endpoint_name", "expected_api_base"),
    [
        # MLFLOW_GATEWAY_URI set
        (
            "http://localhost:5000",
            "http://other:8000",
            "chat",
            "http://localhost:5000/gateway/mlflow/v1/",
        ),
        # MLFLOW_GATEWAY_URI not set, falls back to tracking URI
        (
            None,
            "http://localhost:5000",
            "my-endpoint",
            "http://localhost:5000/gateway/mlflow/v1/",
        ),
        # HTTPS URI
        (
            "https://mlflow.example.com",
            None,
            "chat",
            "https://mlflow.example.com/gateway/mlflow/v1/",
        ),
    ],
)
def test_get_gateway_litellm_config(
    gateway_uri, tracking_uri, endpoint_name, expected_api_base, monkeypatch
):
    if gateway_uri:
        monkeypatch.setenv("MLFLOW_GATEWAY_URI", gateway_uri)
    else:
        monkeypatch.delenv("MLFLOW_GATEWAY_URI", raising=False)

    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)

    with mock.patch(
        "mlflow.genai.utils.gateway_utils.get_tracking_uri",
        return_value=tracking_uri or "http://default:5000",
    ):
        config = get_gateway_litellm_config(endpoint_name)

    assert isinstance(config, GatewayLiteLLMConfig)
    assert config.api_base == expected_api_base
    assert config.api_key == "mlflow-gateway-auth"
    assert config.model == f"openai/{endpoint_name}"
    assert config.extra_headers is None


def test_get_gateway_litellm_config_with_tracking_credentials(gateway_env, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "alice")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "secret123")

    config = get_gateway_litellm_config("chat")

    expected_encoded = base64.b64encode(b"alice:secret123").decode("ascii")
    assert config.extra_headers == {"Authorization": f"Basic {expected_encoded}"}
    assert config.api_key == "mlflow-gateway-auth"


def test_get_gateway_litellm_config_without_tracking_credentials(gateway_env):
    config = get_gateway_litellm_config("chat")

    assert config.extra_headers is None
    assert config.api_key == "mlflow-gateway-auth"


def test_get_gateway_litellm_config_username_only_no_headers(gateway_env, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "alice")

    config = get_gateway_litellm_config("chat")

    assert config.extra_headers is None


def test_get_gateway_litellm_config_with_credentials_file(gateway_env):
    with mock.patch(
        "mlflow.genai.utils.gateway_utils.read_mlflow_creds",
        return_value=MlflowCreds(username="bob", password="file-password"),
    ):
        config = get_gateway_litellm_config("chat")

    expected_encoded = base64.b64encode(b"bob:file-password").decode("ascii")
    assert config.extra_headers == {"Authorization": f"Basic {expected_encoded}"}


@pytest.mark.parametrize(
    "tracking_uri",
    [
        "sqlite:///mlflow.db",
        "/path/to/mlflow",
        "databricks",
        "databricks://dogfood",
    ],
)
def test_get_gateway_litellm_config_invalid_uri(tracking_uri, monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_URI", raising=False)

    with mock.patch("mlflow.genai.utils.gateway_utils.get_tracking_uri", return_value=tracking_uri):
        with pytest.raises(MlflowException, match="Gateway provider requires an HTTP") as e:
            get_gateway_litellm_config("chat")
    assert f"but got: '{tracking_uri}'" in e.value.message
    assert "On Databricks, use a 'databricks:/<endpoint-name>' model" in e.value.message


def test_server_gateway_uri_is_used_when_tracking_uri_is_not_http(monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_URI", raising=False)

    with mock.patch(
        "mlflow.genai.utils.gateway_utils.get_tracking_uri", return_value="sqlite:///mlflow.db"
    ):
        with server_gateway_uri("http://127.0.0.1:5000"):
            assert _resolve_gateway_uri() == "http://127.0.0.1:5000"
        with pytest.raises(MlflowException, match="Gateway provider requires an HTTP"):
            _resolve_gateway_uri()


def test_mlflow_gateway_uri_takes_precedence_over_server_gateway_uri(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_URI", GATEWAY_URI)

    with server_gateway_uri("http://127.0.0.1:5000"):
        assert _resolve_gateway_uri() == GATEWAY_URI


def test_gateway_config_carries_the_caller_set_by_gateway_caller(gateway_env):
    with gateway_caller(GatewayCaller.SIMULATOR):
        assert get_gateway_config("chat").extra_headers == {
            MLFLOW_GATEWAY_CALLER_HEADER: "simulator"
        }
        assert get_gateway_litellm_config("chat").extra_headers == {
            MLFLOW_GATEWAY_CALLER_HEADER: "simulator"
        }

    assert get_gateway_config("chat").extra_headers is None


def test_gateway_config_keeps_auth_alongside_the_caller(gateway_env, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "alice")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "secret123")

    with gateway_caller(GatewayCaller.ISSUE_DETECTION):
        config = get_gateway_config("chat")

    expected_encoded = base64.b64encode(b"alice:secret123").decode("ascii")
    assert config.extra_headers == {
        "Authorization": f"Basic {expected_encoded}",
        MLFLOW_GATEWAY_CALLER_HEADER: "issue_detection",
    }


def test_gateway_caller_restores_the_enclosing_caller():
    with gateway_caller(GatewayCaller.PROMPT_OPTIMIZATION):
        with gateway_caller(GatewayCaller.ISSUE_DETECTION):
            assert get_gateway_caller_headers() == {MLFLOW_GATEWAY_CALLER_HEADER: "issue_detection"}
        with gateway_caller(None):
            assert get_gateway_caller_headers() == {
                MLFLOW_GATEWAY_CALLER_HEADER: "prompt_optimization"
            }
        assert get_gateway_caller_headers() == {MLFLOW_GATEWAY_CALLER_HEADER: "prompt_optimization"}
    assert get_gateway_caller_headers() == {}


def test_get_gateway_caller_headers_falls_back_to_default():
    assert get_gateway_caller_headers(default=GatewayCaller.JUDGE) == {
        MLFLOW_GATEWAY_CALLER_HEADER: "judge"
    }
    with gateway_caller(GatewayCaller.SIMULATOR):
        assert get_gateway_caller_headers(default=GatewayCaller.JUDGE) == {
            MLFLOW_GATEWAY_CALLER_HEADER: "simulator"
        }


@pytest.mark.parametrize(
    ("auth_headers", "expected"),
    [
        # The empty Cookie keeps a shared HTTP session from adding another caller's cookies.
        ({"authorization": "Bearer caller"}, {"authorization": "Bearer caller", "cookie": ""}),
        ({"cookie": "session=caller"}, {"cookie": "session=caller"}),
        ({}, {"cookie": ""}),
    ],
)
def test_server_gateway_uri_sends_auth_headers(monkeypatch, auth_headers, expected):
    for name in ("MLFLOW_GATEWAY_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        monkeypatch.delenv(name, raising=False)

    with server_gateway_uri("http://127.0.0.1:5000", auth_headers):
        assert get_gateway_config("chat").extra_headers == expected
    with server_gateway_uri("http://127.0.0.1:5000"):
        assert get_gateway_config("chat").extra_headers is None


def test_server_gateway_auth_headers_are_not_sent_to_gateway_uri_override(gateway_env):
    with server_gateway_uri("http://127.0.0.1:5000", {"authorization": "Bearer caller"}):
        config = get_gateway_config("chat")

    assert config.api_base.startswith(GATEWAY_URI)
    assert config.extra_headers is None


def test_server_credentials_take_precedence_over_caller_auth_headers(monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_URI", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "alice")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "secret123")

    with server_gateway_uri("http://127.0.0.1:5000", {"x-mlflow-authorization": "Basic caller"}):
        config = get_gateway_config("chat")

    encoded = base64.b64encode(b"alice:secret123").decode("ascii")
    assert config.extra_headers == {"Authorization": f"Basic {encoded}"}


def test_get_gateway_caller_headers_sends_guardrail_depth_set_by_server_gateway_uri():
    with server_gateway_uri("http://127.0.0.1:5000", guardrail_depth=2):
        assert get_gateway_caller_headers(default=GatewayCaller.JUDGE) == {
            MLFLOW_GATEWAY_CALLER_HEADER: "judge",
            MLFLOW_GATEWAY_GUARDRAIL_DEPTH_HEADER: "2",
        }
    with server_gateway_uri("http://127.0.0.1:5000"):
        assert get_gateway_caller_headers() == {}
    assert get_gateway_caller_headers() == {}
