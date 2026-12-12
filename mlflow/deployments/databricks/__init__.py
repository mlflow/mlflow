import json
import logging
import posixpath
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterator
from urllib.parse import urlsplit

import requests

from mlflow.deployments import BaseDeploymentClient
from mlflow.deployments.constants import (
    MLFLOW_DEPLOYMENT_CLIENT_REQUEST_RETRY_CODES,
)
from mlflow.environment_variables import (
    MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT,
    MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT,
    MLFLOW_HTTP_REQUEST_TIMEOUT,
)
from mlflow.exceptions import MlflowException
from mlflow.utils import AttrDict
from mlflow.utils.annotations import deprecated
from mlflow.utils.databricks_utils import get_databricks_host_creds
from mlflow.utils.rest_utils import (
    MlflowHostCreds,
    augmented_raise_for_status,
    get_workspace_client,
    http_request,
    validate_deployment_timeout_config,
)

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _DataPlaneTarget:
    """
    What is needed to query a route-optimized serving endpoint, which is served from its own
    data plane URL and only accepts OAuth tokens issued for that endpoint.
    """

    endpoint_url: str
    authorization_details: str
    token_source: Any


@lru_cache(maxsize=5)
def _get_data_plane_token_source(ws_client):
    try:
        from databricks.sdk.data_plane import DataPlaneTokenSource
    except ImportError as e:
        raise MlflowException(
            "Querying a route-optimized serving endpoint requires `databricks-sdk>=0.45.0`. "
            "Run `pip install --upgrade databricks-sdk` to upgrade."
        ) from e
    return DataPlaneTokenSource(ws_client.config.host, ws_client.config.oauth_token)


class DatabricksEndpoint(AttrDict):
    """
    A dictionary-like object representing a Databricks serving endpoint.

    .. code-block:: python

        endpoint = DatabricksEndpoint({
            "name": "chat",
            "creator": "alice@company.com",
            "creation_timestamp": 0,
            "last_updated_timestamp": 0,
            "state": {...},
            "config": {...},
            "tags": [...],
            "id": "88fd3f75a0d24b0380ddc40484d7a31b",
        })
        assert endpoint.name == "chat"
    """


class DatabricksDeploymentClient(BaseDeploymentClient):
    """
    Client for interacting with Databricks serving endpoints.

    Example:

    First, set up credentials for authentication:

    .. code-block:: bash

        export DATABRICKS_HOST=...
        export DATABRICKS_TOKEN=...

    .. seealso::

        See https://docs.databricks.com/en/dev-tools/auth.html for other authentication methods.

    Then, create a deployment client and use it to interact with Databricks serving endpoints:

    .. code-block:: python

        from mlflow.deployments import get_deploy_client

        client = get_deploy_client("databricks")
        endpoints = client.list_endpoints()
        assert endpoints == [
            {
                "name": "chat",
                "creator": "alice@company.com",
                "creation_timestamp": 0,
                "last_updated_timestamp": 0,
                "state": {...},
                "config": {...},
                "tags": [...],
                "id": "88fd3f75a0d24b0380ddc40484d7a31b",
            },
        ]
    """

    def __init__(self, target_uri):
        super().__init__(target_uri)
        # Keyed by endpoint name. `None` marks an endpoint that is not route-optimized.
        self._data_plane_targets: dict[str, _DataPlaneTarget | None] = {}

    def create_deployment(self, name, model_uri, flavor=None, config=None, endpoint=None):
        """
        .. warning::

            This method is not implemented for `DatabricksDeploymentClient`.
        """
        raise NotImplementedError

    def update_deployment(self, name, model_uri=None, flavor=None, config=None, endpoint=None):
        """
        .. warning::

            This method is not implemented for `DatabricksDeploymentClient`.
        """
        raise NotImplementedError

    def delete_deployment(self, name, config=None, endpoint=None):
        """
        .. warning::

            This method is not implemented for `DatabricksDeploymentClient`.
        """
        raise NotImplementedError

    def list_deployments(self, endpoint=None):
        """
        .. warning::

            This method is not implemented for `DatabricksDeploymentClient`.
        """
        raise NotImplementedError

    def get_deployment(self, name, endpoint=None):
        """
        .. warning::

            This method is not implemented for `DatabricksDeploymentClient`.
        """
        raise NotImplementedError

    def _request(
        self,
        *,
        method: str,
        prefix: str = "/api/2.0",
        route: str | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: int | None = None,
        retry_timeout_seconds: int | None = None,
        stream: bool = False,
        query_endpoint: str | None = None,
        route_optimized: bool = False,
    ) -> requests.Response:
        """
        Args:
            method: HTTP method (GET, POST, etc.).
            prefix: API prefix path.
            route: Endpoint route.
            json_body: Request payload.
            timeout: Maximum time (in seconds) for a single HTTP request.
            retry_timeout_seconds: Maximum time (in seconds) for all retry attempts combined.
            stream: Whether to receive the response content in a streaming way.
            query_endpoint: Name of the serving endpoint, when the request queries one. The
                request is then sent to the data plane URL of the endpoint if the endpoint is
                route-optimized.
            route_optimized: Whether the caller states that ``query_endpoint`` is route-optimized.
                If so, the endpoint is looked up before the first request. Otherwise it is
                looked up only after the workspace URL rejects a request.
        """
        validate_deployment_timeout_config(timeout, retry_timeout_seconds)

        call_kwargs = {}
        if method.lower() == "get":
            call_kwargs["params"] = json_body
        else:
            call_kwargs["json"] = json_body
        if stream:
            call_kwargs["stream"] = True

        request_kwargs = {
            "method": method,
            "timeout": MLFLOW_HTTP_REQUEST_TIMEOUT.get() if timeout is None else timeout,
            "retry_timeout_seconds": retry_timeout_seconds,
            "raise_on_status": False,
            "retry_codes": MLFLOW_DEPLOYMENT_CLIENT_REQUEST_RETRY_CODES,
            "extra_headers": {"X-Databricks-Endpoints-API-Client": "Databricks Deployment Client"},
            **call_kwargs,
        }

        target = self._data_plane_targets.get(query_endpoint)
        if target is None:
            host_creds = get_databricks_host_creds(self.target_uri)
            lookup_kwargs = {
                "timeout": request_kwargs["timeout"],
                "retry_timeout_seconds": retry_timeout_seconds,
            }
            if route_optimized:
                target = self._resolve_data_plane_target(
                    query_endpoint, host_creds, required=True, **lookup_kwargs
                )
        if target is None:
            response = http_request(
                host_creds=host_creds,
                endpoint=posixpath.join(prefix, "serving-endpoints", route or ""),
                **request_kwargs,
            )
            # The workspace URL rejects a query to a route-optimized endpoint with a 400.
            if (
                query_endpoint is not None
                and response.status_code == 400
                and query_endpoint not in self._data_plane_targets
            ):
                target = self._resolve_data_plane_target(
                    query_endpoint, host_creds, required=False, **lookup_kwargs
                )
        if target is not None:
            response = self._request_data_plane(query_endpoint, target, request_kwargs)

        augmented_raise_for_status(response)
        return response

    def _resolve_data_plane_target(
        self,
        endpoint: str,
        host_creds: MlflowHostCreds,
        *,
        required: bool,
        timeout: int | None,
        retry_timeout_seconds: int | None,
    ) -> _DataPlaneTarget | None:
        """
        Looks up how to query ``endpoint`` at its data plane URL. If the endpoint can't be queried
        that way, raises when ``required`` is true and returns ``None`` otherwise.
        """
        # The token for the data plane URL is exchanged from an OAuth token of the SDK.
        if not host_creds.use_databricks_sdk:
            if required:
                raise MlflowException(
                    f"Cannot query serving endpoint '{endpoint}' as a route-optimized endpoint "
                    "because the client is not authenticated through the Databricks SDK."
                )
            return None
        ws_client = get_workspace_client(
            host_creds.use_secret_scope_token,
            host_creds.host,
            host_creds.token,
            host_creds.databricks_auth_profile,
            retry_timeout_seconds=retry_timeout_seconds,
            timeout=timeout,
        )
        token_source = _get_data_plane_token_source(ws_client) if required else None
        try:
            details = ws_client.serving_endpoints.get(endpoint)
        except Exception as e:
            if required:
                raise MlflowException(
                    f"Failed to look up serving endpoint '{endpoint}': {e}"
                ) from e
            _logger.debug(f"Failed to look up serving endpoint '{endpoint}': {e!r}")
            return None

        query_info = getattr(getattr(details, "data_plane_info", None), "query_info", None)
        if query_info is None or not query_info.endpoint_url:
            self._data_plane_targets[endpoint] = None
            if required:
                raise MlflowException(f"Serving endpoint '{endpoint}' is not route-optimized.")
            return None

        target = _DataPlaneTarget(
            endpoint_url=query_info.endpoint_url,
            authorization_details=query_info.authorization_details,
            token_source=token_source or _get_data_plane_token_source(ws_client),
        )
        self._data_plane_targets[endpoint] = target
        return target

    def _request_data_plane(
        self, endpoint: str, target: _DataPlaneTarget, request_kwargs: dict[str, Any]
    ) -> requests.Response:
        try:
            token = target.token_source.token(target.endpoint_url, target.authorization_details)
        except Exception as e:
            raise MlflowException(
                f"Failed to get an OAuth token to query the route-optimized serving endpoint "
                f"'{endpoint}': {e}. Route-optimized endpoints only accept OAuth tokens, so "
                "the client must authenticate with OAuth and not with a personal access token."
            ) from e

        url = urlsplit(target.endpoint_url)
        host_creds = MlflowHostCreds(f"{url.scheme}://{url.netloc}", token=token.access_token)
        try:
            response = http_request(host_creds=host_creds, endpoint=url.path, **request_kwargs)
        except Exception:
            self._data_plane_targets.pop(endpoint, None)
            raise
        # The endpoint may have been deleted or recreated with a different URL. Forget it so
        # that the next query looks it up again.
        if response.status_code in (401, 403, 404):
            self._data_plane_targets.pop(endpoint, None)
        return response

    def _call_endpoint(
        self,
        *,
        method: str,
        prefix: str = "/api/2.0",
        route: str | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: int | None = None,
        retry_timeout_seconds: int | None = None,
        query_endpoint: str | None = None,
        route_optimized: bool = False,
    ):
        response = self._request(
            method=method,
            prefix=prefix,
            route=route,
            json_body=json_body,
            timeout=timeout,
            retry_timeout_seconds=retry_timeout_seconds,
            query_endpoint=query_endpoint,
            route_optimized=route_optimized,
        )
        return DatabricksEndpoint(response.json())

    def _call_endpoint_stream(
        self,
        *,
        method: str,
        prefix: str = "/api/2.0",
        route: str | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: int | None = None,
        retry_timeout_seconds: int | None = None,
        query_endpoint: str | None = None,
        route_optimized: bool = False,
    ) -> Iterator[str]:
        response = self._request(
            method=method,
            prefix=prefix,
            route=route,
            json_body=json_body,
            timeout=timeout,
            retry_timeout_seconds=retry_timeout_seconds,
            stream=True,
            query_endpoint=query_endpoint,
            route_optimized=route_optimized,
        )

        # Streaming response content are composed of multiple lines.
        # Each line format depends on specific endpoint
        # Explicitly set the encoding to `utf-8` so the `decode_unicode` in the next line
        # will decode correctly
        response.encoding = "utf-8"
        return (
            line.strip()
            for line in response.iter_lines(decode_unicode=True)
            if line.strip()  # filter out keep-alive new lines
        )

    def predict(self, deployment_name=None, inputs=None, endpoint=None, *, route_optimized=False):
        """
        Query a serving endpoint with the provided model inputs.
        See https://docs.databricks.com/api/workspace/servingendpoints/query for request/response
        schema.

        .. note::

            A `route-optimized <https://docs.databricks.com/aws/en/machine-learning/model-serving/route-optimization>`_
            endpoint is queried through its own URL, which the client looks up once and then
            reuses. This requires OAuth authentication and ``databricks-sdk>=0.45.0``.

        Args:
            deployment_name: Unused.
            inputs: A dictionary containing the model inputs to query.
            endpoint: The name of the serving endpoint to query.
            route_optimized: Set to ``True`` if the endpoint is route-optimized. The client then
                looks up the URL of the endpoint before the first query, and raises an error if
                the endpoint is not route-optimized. If ``False``, the client queries the
                workspace URL first and switches to the URL of the endpoint only if the workspace
                URL rejects the query, which costs one extra request on the first query.

        Returns:
            A :py:class:`DatabricksEndpoint` object containing the query response.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            response = client.predict(
                endpoint="chat",
                inputs={
                    "messages": [
                        {"role": "user", "content": "Hello!"},
                    ],
                },
            )
            assert response == {
                "id": "chatcmpl-8OLm5kfqBAJD8CpsMANESWKpLSLXY",
                "object": "chat.completion",
                "created": 1700814265,
                "model": "gpt-4-0613",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hello! How can I assist you today?",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 9,
                    "total_tokens": 18,
                },
            }
        """
        return self._call_endpoint(
            method="POST",
            prefix="/",
            route=posixpath.join(endpoint, "invocations"),
            json_body=inputs,
            timeout=MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT.get(),
            retry_timeout_seconds=MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT.get(),
            query_endpoint=endpoint,
            route_optimized=route_optimized,
        )

    def predict_stream(
        self, deployment_name=None, inputs=None, endpoint=None, *, route_optimized=False
    ) -> Iterator[dict[str, Any]]:
        """
        Submit a query to a configured provider endpoint, and get streaming response

        Args:
            deployment_name: Unused.
            inputs: The inputs to the query, as a dictionary.
            endpoint: The name of the endpoint to query.
            route_optimized: Set to ``True`` if the endpoint is route-optimized. See
                :py:meth:`predict` for details.

        Returns:
            An iterator of dictionary containing the response from the endpoint.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            chunk_iter = client.predict_stream(
                endpoint="databricks-llama-2-70b-chat",
                inputs={
                    "messages": [{"role": "user", "content": "Hello!"}],
                    "temperature": 0.0,
                    "n": 1,
                    "max_tokens": 500,
                },
            )
            for chunk in chunk_iter:
                print(chunk)
                # Example:
                # {
                #     "id": "82a834f5-089d-4fc0-ad6c-db5c7d6a6129",
                #     "object": "chat.completion.chunk",
                #     "created": 1712133837,
                #     "model": "llama-2-70b-chat-030424",
                #     "choices": [
                #         {
                #             "index": 0, "delta": {"role": "assistant", "content": "Hello"},
                #             "finish_reason": None,
                #         }
                #     ],
                #     "usage": {"prompt_tokens": 11, "completion_tokens": 1, "total_tokens": 12},
                # }
        """
        inputs = inputs or {}

        # Add stream=True param in request body to get streaming response
        # See https://docs.databricks.com/api/workspace/servingendpoints/query#stream
        chunk_line_iter = self._call_endpoint_stream(
            method="POST",
            prefix="/",
            route=posixpath.join(endpoint, "invocations"),
            json_body={**inputs, "stream": True},
            timeout=MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT.get(),
            retry_timeout_seconds=MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT.get(),
            query_endpoint=endpoint,
            route_optimized=route_optimized,
        )

        for line in chunk_line_iter:
            splits = line.split(":", 1)
            if len(splits) < 2:
                raise MlflowException(
                    f"Unknown response format: '{line}', "
                    "expected 'data: <value>' for streaming response."
                )
            key, value = splits
            if key != "data":
                raise MlflowException(
                    f"Unknown response format with key '{key}'. "
                    f"Expected 'data: <value>' for streaming response, got '{line}'."
                )

            value = value.strip()
            if value == "[DONE]":
                # Databricks endpoint streaming response ends with
                # a line of "data: [DONE]"
                return

            yield json.loads(value)

    def create_endpoint(self, name=None, config=None, route_optimized=False):
        """
        Create a new serving endpoint with the provided name and configuration.

        See https://docs.databricks.com/api/workspace/servingendpoints/create for request/response
        schema.

        Args:
            name: The name of the serving endpoint to create.

                .. warning::
                    Deprecated. Include `name` in `config` instead.

            config: A dictionary containing either the full API request payload
                or the configuration of the serving endpoint to create.
            route_optimized: A boolean which defines whether databricks serving endpoint
                is optimized for routing traffic. Only used in the deprecated approach.

                .. warning::
                    Deprecated. Include `route_optimized` in `config` instead.

        Returns:
            A :py:class:`DatabricksEndpoint` object containing the request response.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            endpoint = client.create_endpoint(
                config={
                    "name": "test",
                    "config": {
                        "served_entities": [
                            {
                                "external_model": {
                                    "name": "gpt-4",
                                    "provider": "openai",
                                    "task": "llm/v1/chat",
                                    "openai_config": {
                                        "openai_api_key": "{{secrets/scope/key}}",
                                    },
                                },
                            }
                        ],
                        "route_optimized": True,
                    },
                },
            )
            assert endpoint == {
                "name": "test",
                "creator": "alice@company.com",
                "creation_timestamp": 0,
                "last_updated_timestamp": 0,
                "state": {...},
                "config": {...},
                "tags": [...],
                "id": "88fd3f75a0d24b0380ddc40484d7a31b",
                "permission_level": "CAN_MANAGE",
                "route_optimized": False,
                "task": "llm/v1/chat",
                "endpoint_type": "EXTERNAL_MODEL",
                "creator_display_name": "Alice",
                "creator_kind": "User",
            }

        """
        warnings_list = []

        if config and "config" in config:
            # Using new style: full API request payload
            payload = config.copy()

            # Validate name conflicts
            if "name" in payload:
                if name is not None:
                    if payload["name"] == name:
                        warnings_list.append(
                            "Passing 'name' as a parameter is deprecated. "
                            "Please specify 'name' only within the config dictionary."
                        )
                    else:
                        raise MlflowException(
                            f"Name mismatch. Found '{name}' as parameter and '{payload['name']}' "
                            "in config. Please specify 'name' only within the config dictionary "
                            "as this parameter is deprecated."
                        )
            else:
                if name is None:
                    raise MlflowException(
                        "The 'name' field is required. Please specify it within the config "
                        "dictionary."
                    )
                payload["name"] = name
                warnings_list.append(
                    "Passing 'name' as a parameter is deprecated. "
                    "Please specify 'name' within the config dictionary."
                )

            # Validate route_optimized conflicts
            if "route_optimized" in payload:
                if route_optimized is not None:
                    if payload["route_optimized"] != route_optimized:
                        raise MlflowException(
                            "Conflicting 'route_optimized' values found. "
                            "Please specify 'route_optimized' only within the config dictionary "
                            "as this parameter is deprecated."
                        )
                    warnings_list.append(
                        "Passing 'route_optimized' as a parameter is deprecated. "
                        "Please specify 'route_optimized' only within the config dictionary."
                    )
            else:
                if route_optimized:
                    payload["route_optimized"] = route_optimized
                    warnings_list.append(
                        "Passing 'route_optimized' as a parameter is deprecated. "
                        "Please specify 'route_optimized' within the config dictionary."
                    )
        else:
            # Handle legacy format (backwards compatibility)
            warnings_list.append(
                "Passing 'name', 'config', and 'route_optimized' as separate parameters is "
                "deprecated. Please pass the full API request payload as a single dictionary "
                "in the 'config' parameter."
            )
            config = config.copy() if config else {}  # avoid mutating config
            extras = {}
            for key in ("tags", "rate_limits"):
                if tags := config.pop(key, None):
                    extras[key] = tags
            payload = {"name": name, "config": config, "route_optimized": route_optimized, **extras}

        if warnings_list:
            warnings.warn("\n".join(warnings_list), UserWarning)

        return self._call_endpoint(method="POST", json_body=payload)

    @deprecated(
        alternative=(
            "update_endpoint_config, update_endpoint_tags, update_endpoint_rate_limits, "
            "or update_endpoint_ai_gateway"
        )
    )
    def update_endpoint(self, endpoint, config=None):
        """
        Update a specified serving endpoint with the provided configuration.
        See https://docs.databricks.com/api/workspace/servingendpoints/updateconfig for
        request/response schema.

        Args:
            endpoint: The name of the serving endpoint to update.
            config: A dictionary containing the configuration of the serving endpoint to update.

        Returns:
            A :py:class:`DatabricksEndpoint` object containing the request response.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            endpoint = client.update_endpoint(
                endpoint="chat",
                config={
                    "served_entities": [
                        {
                            "name": "test",
                            "external_model": {
                                "name": "gpt-4",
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
            assert endpoint == {
                "name": "chat",
                "creator": "alice@company.com",
                "creation_timestamp": 0,
                "last_updated_timestamp": 0,
                "state": {...},
                "config": {...},
                "tags": [...],
                "id": "88fd3f75a0d24b0380ddc40484d7a31b",
            }

            rate_limits = client.update_endpoint(
                endpoint="chat",
                config={
                    "rate_limits": [
                        {
                            "key": "user",
                            "renewal_period": "minute",
                            "calls": 10,
                        }
                    ],
                },
            )
            assert rate_limits == {
                "rate_limits": [
                    {
                        "key": "user",
                        "renewal_period": "minute",
                        "calls": 10,
                    }
                ],
            }
        """
        warnings.warn(
            "The `update_endpoint` method is deprecated. Use the specific update methods—"
            "`update_endpoint_config`, `update_endpoint_tags`, `update_endpoint_rate_limits`, "
            "`update_endpoint_ai_gateway`—instead.",
            UserWarning,
        )

        if list(config) == ["rate_limits"]:
            return self._call_endpoint(
                method="PUT", route=posixpath.join(endpoint, "rate-limits"), json_body=config
            )
        else:
            return self._call_endpoint(
                method="PUT", route=posixpath.join(endpoint, "config"), json_body=config
            )

    def update_endpoint_config(self, endpoint, config):
        """
        Update the configuration of a specified serving endpoint. See
        https://docs.databricks.com/api/workspace/servingendpoints/updateconfig for request/response
        request/response schema.

        Args:
            endpoint: The name of the serving endpoint to update.
            config: A dictionary containing the configuration of the serving endpoint to update.

        Returns:
            A :py:class:`DatabricksEndpoint` object containing the request response.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            updated_endpoint = client.update_endpoint_config(
                endpoint="test",
                config={
                    "served_entities": [
                        {
                            "name": "gpt-4o-mini",
                            "external_model": {
                                "name": "gpt-4o-mini",
                                "provider": "openai",
                                "task": "llm/v1/chat",
                                "openai_config": {
                                    "openai_api_key": "{{secrets/scope/key}}",
                                },
                            },
                        }
                    ]
                },
            )
            assert updated_endpoint == {
                "name": "test",
                "creator": "alice@company.com",
                "creation_timestamp": 1729527763000,
                "last_updated_timestamp": 1729530896000,
                "state": {"ready": "READY", "config_update": "NOT_UPDATING"},
                "config": {...},
                "id": "44b258fb39804564b37603d8d14b853e",
                "permission_level": "CAN_MANAGE",
                "route_optimized": False,
                "task": "llm/v1/chat",
                "endpoint_type": "EXTERNAL_MODEL",
                "creator_display_name": "Alice",
                "creator_kind": "User",
            }
        """

        return self._call_endpoint(
            method="PUT", route=posixpath.join(endpoint, "config"), json_body=config
        )

    def update_endpoint_tags(self, endpoint, config):
        """
        Update the tags of a specified serving endpoint. See
        https://docs.databricks.com/api/workspace/servingendpoints/patch for request/response
        schema.

        Args:
            endpoint: The name of the serving endpoint to update.
            config: A dictionary containing tags to add and/or remove.

        Returns:
            A :py:class:`DatabricksEndpoint` object containing the request response.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            updated_tags = client.update_endpoint_tags(
                endpoint="test", config={"add_tags": [{"key": "project", "value": "test"}]}
            )
            assert updated_tags == {"tags": [{"key": "project", "value": "test"}]}
        """
        return self._call_endpoint(
            method="PATCH", route=posixpath.join(endpoint, "tags"), json_body=config
        )

    def update_endpoint_rate_limits(self, endpoint, config):
        """
        Update the rate limits of a specified serving endpoint.
        See https://docs.databricks.com/api/workspace/servingendpoints/put for request/response
        schema.

        Args:
            endpoint: The name of the serving endpoint to update.
            config: A dictionary containing the updated rate limit configuration.

        Returns:
            A :py:class:`DatabricksEndpoint` object containing the updated rate limits.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            name = "databricks-dbrx-instruct"
            rate_limits = {
                "rate_limits": [{"calls": 10, "key": "endpoint", "renewal_period": "minute"}]
            }
            updated_rate_limits = client.update_endpoint_rate_limits(
                endpoint=name, config=rate_limits
            )
            assert updated_rate_limits == {
                "rate_limits": [{"calls": 10, "key": "endpoint", "renewal_period": "minute"}]
            }
        """
        return self._call_endpoint(
            method="PUT", route=posixpath.join(endpoint, "rate-limits"), json_body=config
        )

    def update_endpoint_ai_gateway(self, endpoint, config):
        """
        Update the AI Gateway configuration of a specified serving endpoint.

        Args:
            endpoint (str): The name of the serving endpoint to update.
            config (dict): A dictionary containing the AI Gateway configuration to update.

        Returns:
            dict: A dictionary containing the updated AI Gateway configuration.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            name = "test"

            gateway_config = {
                "usage_tracking_config": {"enabled": True},
                "inference_table_config": {
                    "enabled": True,
                    "catalog_name": "my_catalog",
                    "schema_name": "my_schema",
                },
            }

            updated_gateway = client.update_endpoint_ai_gateway(
                endpoint=name, config=gateway_config
            )
            assert updated_gateway == {
                "usage_tracking_config": {"enabled": True},
                "inference_table_config": {
                    "catalog_name": "my_catalog",
                    "schema_name": "my_schema",
                    "table_name_prefix": "test",
                    "enabled": True,
                },
            }
        """
        return self._call_endpoint(
            method="PUT", route=posixpath.join(endpoint, "ai-gateway"), json_body=config
        )

    def delete_endpoint(self, endpoint):
        """
        Delete a specified serving endpoint.
        See https://docs.databricks.com/api/workspace/servingendpoints/delete for request/response
        schema.

        Args:
            endpoint: The name of the serving endpoint to delete.

        Returns:
            A DatabricksEndpoint object containing the request response.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            client.delete_endpoint(endpoint="chat")
        """
        return self._call_endpoint(method="DELETE", route=endpoint)

    def list_endpoints(self):
        """
        Retrieve all serving endpoints.

        See https://docs.databricks.com/api/workspace/servingendpoints/list for request/response
        schema.

        Returns:
            A list of :py:class:`DatabricksEndpoint` objects containing the request response.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            endpoints = client.list_endpoints()
            assert endpoints == [
                {
                    "name": "chat",
                    "creator": "alice@company.com",
                    "creation_timestamp": 0,
                    "last_updated_timestamp": 0,
                    "state": {...},
                    "config": {...},
                    "tags": [...],
                    "id": "88fd3f75a0d24b0380ddc40484d7a31b",
                },
            ]

        """
        return self._call_endpoint(method="GET").endpoints

    def get_endpoint(self, endpoint):
        """
        Get a specified serving endpoint.
        See https://docs.databricks.com/api/workspace/servingendpoints/get for request/response
        schema.

        Args:
            endpoint: The name of the serving endpoint to get.

        Returns:
            A DatabricksEndpoint object containing the request response.

        Example:

        .. code-block:: python

            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
            endpoint = client.get_endpoint(endpoint="chat")
            assert endpoint == {
                "name": "chat",
                "creator": "alice@company.com",
                "creation_timestamp": 0,
                "last_updated_timestamp": 0,
                "state": {...},
                "config": {...},
                "tags": [...],
                "id": "88fd3f75a0d24b0380ddc40484d7a31b",
            }
        """
        return self._call_endpoint(method="GET", route=endpoint)


def run_local(name, model_uri, flavor=None, config=None):
    pass


def target_help():
    pass
