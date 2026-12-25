"""HTTP requests from MLflow's built-in LLM features to a model provider."""

from typing import Any

import requests

from mlflow.environment_variables import (
    _MLFLOW_PROVIDER_API_BASE_SSRF_PROTECTION,
    MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS,
)
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR
from mlflow.webhooks.ssrf import SSRFProtectedHTTPAdapter, SSRFProtectionError


class ProviderRequestRefusedError(MlflowException):
    """A request refused by the gateway's upstream policy. Retrying it cannot succeed."""


def post_to_provider(url: str, **kwargs: Any) -> requests.Response:
    """
    ``requests.post`` to a model provider.

    In a server job on a stored AI Gateway secret with its own ``api_base`` (see
    ``mlflow.genai.discovery.job._fetch_provider_credentials``), the request follows the gateway's
    upstream policy for that secret: each address it connects to must be public, unless
    ``MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS`` is true, and a redirect is always refused rather
    than followed.
    """
    if not _MLFLOW_PROVIDER_API_BASE_SSRF_PROTECTION.get():
        return requests.post(url=url, **kwargs)

    with requests.Session() as session:
        if not MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS.get():
            adapter = SSRFProtectedHTTPAdapter()
            session.mount("http://", adapter)
            session.mount("https://", adapter)
        try:
            response = session.post(url=url, allow_redirects=False, **kwargs)
        except SSRFProtectionError as e:
            raise ProviderRequestRefusedError(
                "Connection to the model provider blocked: it is not at a public IP address. Set "
                f"{MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS.name}=true to allow private "
                "upstreams.",
                error_code=INTERNAL_ERROR,
            ) from e
    if response.is_redirect:
        raise ProviderRequestRefusedError(
            f"The model provider answered with a redirect (HTTP {response.status_code}), which is "
            "not followed for a secret's api_base. Set the secret's api_base to the URL the "
            "provider serves its API at.",
            error_code=INTERNAL_ERROR,
        )
    return response
