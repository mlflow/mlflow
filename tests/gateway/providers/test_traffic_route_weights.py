from unittest import mock

import numpy as np
import pytest

from mlflow.exceptions import MlflowException
from mlflow.gateway.config import EndpointConfig
from mlflow.gateway.providers.base import TrafficRouteProvider


def _config():
    return EndpointConfig(
        name="traffic-route",
        endpoint_type="llm/v1/chat",
        model={"provider": "openai", "name": "local-model", "config": {"openai_api_key": "key"}},
    )


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([0.005, 0.995], [0.005, 0.995]),
        ([0.001, 0.003], [0.25, 0.75]),
        ([1, 3], [0.25, 0.75]),
        ([1e308, 1e308], [0.5, 0.5]),
        ([1e-300, 3e-300], [0.25, 0.75]),
        ([1e-50, 1], [1e-50, 1]),
        ([0, 1], [0, 1]),
        ([100], [1]),
    ],
)
def test_traffic_weights_preserve_precision(weights, expected):
    provider = TrafficRouteProvider(
        configs=[_config() for _ in weights],
        traffic_splits=weights,
        routing_strategy="TRAFFIC_SPLIT",
    )
    np.testing.assert_allclose(provider._weights, expected, rtol=1e-14, atol=0)
    assert provider._weights.dtype == np.float64
    assert provider._get_provider() in provider._providers


@pytest.mark.parametrize(
    "weights",
    [[], [0, 0], [-1, 2], [float("inf"), 1], [-float("inf"), 1], [float("nan"), 1]],
)
def test_traffic_weights_rejected_before_creating_providers(weights):
    configs = [_config() for _ in weights]
    with mock.patch("mlflow.gateway.providers.get_provider") as get_provider:
        with pytest.raises(MlflowException, match="finite, non-negative.*positive total") as exc:
            TrafficRouteProvider(configs, weights, "TRAFFIC_SPLIT")
        assert exc.value.error_code == "INVALID_PARAMETER_VALUE"
        get_provider.assert_not_called()
