"""
Server-side only configuration resolver for Gateway endpoints.

This module provides functions to retrieve decrypted endpoint configurations
for resources. These functions are privileged operations that should only be
called server-side and never exposed to clients via MlflowClient.
"""

import json
import logging
from typing import Any

from mlflow.entities.gateway_endpoint import GatewayModelLinkageType
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.store.tracking.dbmodels.models import (
    SqlGatewayEndpoint,
    SqlGatewayEndpointBinding,
    SqlGatewayModelDefinition,
    SqlGatewaySecret,
)
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig, GatewayModelConfig
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.crypto import KEKManager, _decrypt_secret
from mlflow.utils.workspace_context import get_request_workspace

_logger = logging.getLogger(__name__)


def get_resource_endpoint_configs(
    resource_type: str,
    resource_id: str,
    store: SqlAlchemyStore | None = None,
) -> list[GatewayEndpointConfig]:
    """
    Get complete endpoint configurations for a resource (server-side only).

    A resource can be bound to multiple endpoints. This returns everything
    needed to make LLM API calls: endpoint details, models, and resolved
    LiteLLM parameters. This is a privileged operation that should only be
    called server-side and never exposed to clients.

    If no store is provided, this function automatically retrieves the tracking
    store from the current MLflow configuration. It only works with SqlAlchemyStore
    backends.

    Args:
        resource_type: Type of resource (e.g., "scorer").
        resource_id: Unique identifier for the resource instance.
        store: Optional SqlAlchemyStore instance. If not provided, the current
            tracking store is used.

    Returns:
        List of GatewayEndpointConfig entities, each containing endpoint_id,
        endpoint_name, and list of GatewayModelConfig with resolved litellm_params
        ready to pass to litellm.completion().

    Raises:
        MlflowException: If the tracking store is not a SqlAlchemyStore,
            or if an endpoint, model definition, or secret is not found.
    """
    if store is None:
        store = _get_store()
    if not isinstance(store, SqlAlchemyStore):
        raise MlflowException(
            "Gateway endpoint configuration is only supported with SqlAlchemyStore backends. "
            f"Current store type: {type(store).__name__}"
        )

    with store.ManagedSessionMaker() as session:
        sql_bindings = (
            store
            ._get_query(session, SqlGatewayEndpointBinding)
            .filter(
                SqlGatewayEndpointBinding.resource_type == resource_type,
                SqlGatewayEndpointBinding.resource_id == resource_id,
            )
            .all()
        )

        kek_manager = KEKManager()
        endpoint_configs = []

        for sql_binding in sql_bindings:
            sql_endpoint = store._get_entity_or_raise(
                session,
                SqlGatewayEndpoint,
                {"endpoint_id": sql_binding.endpoint_id},
                "GatewayEndpoint",
            )

            model_configs = []

            for sql_mapping in sql_endpoint.model_mappings:
                sql_model_def = store._get_entity_or_raise(
                    session,
                    SqlGatewayModelDefinition,
                    {"model_definition_id": sql_mapping.model_definition_id},
                    "GatewayModelDefinition",
                )

                if sql_model_def.secret_id is None:
                    continue

                sql_secret = store._get_entity_or_raise(
                    session,
                    SqlGatewaySecret,
                    {"secret_id": sql_model_def.secret_id},
                    "GatewaySecret",
                )

                # Decrypt secret (returns dict since we always store as JSON)
                secret_value = _decrypt_secret(
                    encrypted_value=sql_secret.encrypted_value,
                    wrapped_dek=sql_secret.wrapped_dek,
                    kek_manager=kek_manager,
                    secret_id=sql_secret.secret_id,
                    secret_name=sql_secret.secret_name,
                )

                # Parse auth_config
                auth_config = json.loads(sql_secret.auth_config) if sql_secret.auth_config else None

                model_configs.append(
                    GatewayModelConfig(
                        model_definition_id=sql_model_def.model_definition_id,
                        provider=sql_model_def.provider,
                        model_name=sql_model_def.model_name,
                        secret_value=secret_value,
                        auth_config=auth_config,
                        weight=sql_mapping.weight,
                        linkage_type=sql_mapping.to_mlflow_entity().linkage_type,
                        fallback_order=sql_mapping.fallback_order,
                    )
                )

            endpoint_entity = sql_endpoint.to_mlflow_entity()

            endpoint_configs.append(
                GatewayEndpointConfig(
                    endpoint_id=sql_endpoint.endpoint_id,
                    endpoint_name=sql_endpoint.name,
                    models=model_configs,
                    routing_strategy=endpoint_entity.routing_strategy,
                    fallback_config=endpoint_entity.fallback_config,
                )
            )

        return endpoint_configs


def _tracing_settings(
    *, name: str, usage_tracking: bool, exclude_content: bool, experiment_id: int | None
) -> dict[str, Any]:
    """The tracing-related fields of an endpoint's GatewayEndpointConfig."""
    experiment_id = str(experiment_id) if experiment_id is not None else None
    return {
        "endpoint_name": name,
        "experiment_id": experiment_id,
        "usage_tracking": bool(usage_tracking and experiment_id is not None),
        "exclude_content": bool(exclude_content),
    }


def _has_current_tracing_settings(store: SqlAlchemyStore, cached: dict[str, Any]) -> bool:
    """Whether a cached endpoint config still has the endpoint's current tracing settings.

    The cache is per process and only cleared by mutations made in that process, so on a server
    with several workers a config cached before another worker changed the endpoint would
    otherwise keep being served until it expires. The tracing settings decide whether request
    and response content is recorded (``exclude_content``), so they are checked on every
    request with one primary-key lookup, against the primary for the same reason as the full
    read. Other endpoint changes take effect when the cache expires, as before.
    """
    with store.ManagedSessionMaker(read_only=False) as session:
        row = (
            store
            ._get_query(session, SqlGatewayEndpoint)
            .filter(SqlGatewayEndpoint.endpoint_id == cached.get("endpoint_id"))
            .with_entities(
                SqlGatewayEndpoint.name,
                SqlGatewayEndpoint.usage_tracking,
                SqlGatewayEndpoint.exclude_content,
                SqlGatewayEndpoint.experiment_id,
            )
            .one_or_none()
        )
    if row is None:
        return False
    current = _tracing_settings(
        name=row.name,
        usage_tracking=row.usage_tracking,
        exclude_content=row.exclude_content,
        experiment_id=row.experiment_id,
    )
    return all(cached.get(key) == value for key, value in current.items())


def get_endpoint_config(
    endpoint_name: str,
    store: SqlAlchemyStore | None = None,
) -> GatewayEndpointConfig:
    """
    Get complete endpoint configuration for a specific endpoint (server-side only).

    This returns everything needed to make LLM API calls for a specific endpoint:
    endpoint details, models, and decrypted secrets. This is a privileged operation
    that should only be called server-side and never exposed to clients.

    If no store is provided, this function automatically retrieves the tracking
    store from the current MLflow configuration. It only works with SqlAlchemyStore
    backends.

    Args:
        endpoint_name: Unique identifier for the endpoint.
        store: Optional SqlAlchemyStore instance. If not provided, the current
            tracking store is used.

    Returns:
        GatewayEndpointConfig entity containing endpoint_id, endpoint_name, and
        list of GatewayModelConfig with decrypted secret_value and auth_config.

    Raises:
        MlflowException: If the tracking store is not a SqlAlchemyStore,
            or if the endpoint, model definition, or secret is not found.
    """
    if store is None:
        store = _get_store()
    if not isinstance(store, SqlAlchemyStore):
        raise MlflowException(
            "Gateway endpoint configuration is only supported with SqlAlchemyStore backends. "
            f"Current store type: {type(store).__name__}"
        )

    workspace = get_request_workspace() or ""
    cache_key = f"endpoint_config:{workspace}:{endpoint_name}"
    if (cached := store.secret_cache.get(cache_key)) and _has_current_tracing_settings(
        store, cached
    ):
        return GatewayEndpointConfig.from_dict(cached)

    # From the primary rather than a read replica, which could still return the endpoint as it
    # was before an update that was just committed.
    with store.ManagedSessionMaker(read_only=False) as session:
        sql_endpoint = store._get_entity_or_raise(
            session,
            SqlGatewayEndpoint,
            {"name": endpoint_name},
            "GatewayEndpoint",
        )

        kek_manager = KEKManager()
        model_configs = []
        has_keyless_primary = False

        for sql_mapping in sql_endpoint.model_mappings:
            sql_model_def = store._get_entity_or_raise(
                session,
                SqlGatewayModelDefinition,
                {"model_definition_id": sql_mapping.model_definition_id},
                "GatewayModelDefinition",
            )
            linkage_type = GatewayModelLinkageType(sql_mapping.linkage_type)

            # Deleting a secret sets secret_id to NULL on the model definitions that used it.
            if sql_model_def.secret_id is None:
                # Skipping a model shifts traffic to the remaining ones (a 50/50 traffic split
                # becomes 100/0), so leave a trace for operators.
                _logger.warning(
                    "Skipping %s model definition '%s' of gateway endpoint '%s': it has no "
                    "API key (secret) attached.",
                    linkage_type.value,
                    sql_model_def.model_definition_id,
                    endpoint_name,
                )
                has_keyless_primary |= linkage_type == GatewayModelLinkageType.PRIMARY
                continue

            sql_secret = store._get_entity_or_raise(
                session,
                SqlGatewaySecret,
                {"secret_id": sql_model_def.secret_id},
                "GatewaySecret",
            )

            decrypted_value = _decrypt_secret(
                encrypted_value=sql_secret.encrypted_value,
                wrapped_dek=sql_secret.wrapped_dek,
                kek_manager=kek_manager,
                secret_id=sql_secret.secret_id,
                secret_name=sql_secret.secret_name,
            )

            model_configs.append(
                GatewayModelConfig(
                    model_definition_id=sql_model_def.model_definition_id,
                    provider=sql_model_def.provider,
                    model_name=sql_model_def.model_name,
                    secret_value=decrypted_value,
                    auth_config=json.loads(sql_secret.auth_config)
                    if sql_secret.auth_config
                    else None,
                    weight=sql_mapping.weight,
                    linkage_type=linkage_type,
                    fallback_order=sql_mapping.fallback_order,
                )
            )

        # Report the missing key here; otherwise _create_provider fails with the generic
        # "has no PRIMARY models configured", although the PRIMARY models are still attached.
        # Model definition names are left out because the caller may not have access to them.
        if has_keyless_primary and not any(
            model.linkage_type == GatewayModelLinkageType.PRIMARY for model in model_configs
        ):
            raise MlflowException(
                f"Endpoint '{endpoint_name}' cannot serve requests: none of its PRIMARY model "
                "definitions has an API key (secret) attached, likely because the API key was "
                "deleted. Attach an API key to a PRIMARY model definition to use this endpoint.",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )

        endpoint_entity = sql_endpoint.to_mlflow_entity()

        result = GatewayEndpointConfig(
            endpoint_id=sql_endpoint.endpoint_id,
            models=model_configs,
            routing_strategy=endpoint_entity.routing_strategy,
            fallback_config=endpoint_entity.fallback_config,
            **_tracing_settings(
                name=sql_endpoint.name,
                usage_tracking=sql_endpoint.usage_tracking,
                exclude_content=sql_endpoint.exclude_content,
                experiment_id=sql_endpoint.experiment_id,
            ),
        )

    store.secret_cache.set(cache_key, result.to_dict())
    return result
