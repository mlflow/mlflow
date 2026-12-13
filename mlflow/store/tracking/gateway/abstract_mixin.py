from typing import Any

from mlflow.entities import (
    FallbackConfig,
    GatewayEndpoint,
    GatewayEndpointBinding,
    GatewayEndpointModelConfig,
    GatewayEndpointModelMapping,
    GatewayEndpointTag,
    GatewayModelDefinition,
    GatewaySecretInfo,
    RoutingStrategy,
)
from mlflow.entities.gateway_budget_policy import (
    BudgetAction,
    BudgetDuration,
    BudgetTargetScope,
    BudgetUnit,
    GatewayBudgetPolicy,
)
from mlflow.entities.gateway_guardrail import (
    GatewayGuardrail,
    GatewayGuardrailConfig,
    GuardrailAction,
    GuardrailStage,
)
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.tracking import SEARCH_MAX_RESULTS_DEFAULT
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig


class GatewayStoreMixin:
    """Mixin class providing Gateway API interface for tracking stores.

    This mixin adds Gateway functionality to tracking stores, enabling
    management of secrets, model definitions, endpoints, and bindings
    for the MLflow AI Gateway.
    """

    def create_gateway_secret(
        self,
        secret_name: str,
        secret_value: dict[str, str],
        provider: str | None = None,
        auth_config: dict[str, Any] | None = None,
        created_by: str | None = None,
    ) -> GatewaySecretInfo:
        """
        Create a new encrypted secret.

        Args:
            secret_name: Unique user-friendly name for the secret.
            secret_value: The secret value(s) to encrypt as a dict of key-value pairs.
                For simple API keys: {"api_key": "sk-xxx"}
                For compound credentials: {"aws_access_key_id": "...",
                  "aws_secret_access_key": "..."}
            provider: LLM provider (e.g., "openai", "anthropic", "cohere", "bedrock").
            auth_config: Optional provider-specific auth configuration. For providers
                with multiple auth modes, include "auth_mode" key (e.g.,
                {"auth_mode": "access_keys", "aws_region_name": "us-east-1"}).
            created_by: Username of the creator.

        Returns:
            Secret entity with metadata (encrypted value not included).
        """
        raise NotImplementedError(self.__class__.__name__)

    def get_secret_info(
        self, secret_id: str | None = None, secret_name: str | None = None
    ) -> GatewaySecretInfo:
        """
        Retrieve secret metadata by ID or name (does not decrypt the value).

        Args:
            secret_id: ID of the secret to retrieve.
            secret_name: Name of the secret to retrieve.

        Returns:
            Secret entity with metadata (encrypted value not included).
        """
        raise NotImplementedError(self.__class__.__name__)

    def update_gateway_secret(
        self,
        secret_id: str,
        secret_value: dict[str, str] | None = None,
        auth_config: dict[str, Any] | None = None,
        updated_by: str | None = None,
    ) -> GatewaySecretInfo:
        """
        Update an existing secret's configuration.

        Args:
            secret_id: ID of the secret to update.
            secret_value: Optional new secret value(s) to encrypt (key rotation).
                As a dict of key-value pairs, or None to leave unchanged.
                For simple API keys: {"api_key": "sk-xxx"}
                For compound credentials: {"aws_access_key_id": "...",
                  "aws_secret_access_key": "..."}
            auth_config: Optional updated provider-specific auth configuration.
                         If provided, replaces existing auth_config. If None,
                         auth_config is unchanged.
            updated_by: Username of the updater.

        Returns:
            Updated Secret entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def delete_gateway_secret(self, secret_id: str) -> None:
        """
        Permanently delete a secret.

        Model definitions that reference this secret will become orphaned (their
        secret_id will be set to NULL).

        Args:
            secret_id: ID of the secret to delete.
        """
        raise NotImplementedError(self.__class__.__name__)

    def list_secret_infos(self, provider: str | None = None) -> list[GatewaySecretInfo]:
        """
        List all secret metadata with optional filtering.

        Args:
            provider: Optional filter by LLM provider (e.g., "openai", "anthropic").

        Returns:
            List of Secret entities with metadata (encrypted values not included).
        """
        raise NotImplementedError(self.__class__.__name__)

    def create_gateway_model_definition(
        self,
        name: str,
        secret_id: str,
        provider: str,
        model_name: str,
        created_by: str | None = None,
    ) -> GatewayModelDefinition:
        """
        Create a reusable model definition.

        Model definitions can be shared across multiple endpoints, enabling centralized
        management of model configurations and API credentials.

        Args:
            name: User-friendly name for identification and reuse.
            secret_id: ID of the secret containing authentication credentials.
            provider: LLM provider (e.g., "openai", "anthropic", "cohere", "bedrock").
            model_name: Provider-specific model identifier (e.g., "gpt-4o", "claude-3-5-sonnet").
            created_by: Username of the creator.

        Returns:
            ModelDefinition entity with metadata.
        """
        raise NotImplementedError(self.__class__.__name__)

    def get_gateway_model_definition(
        self, model_definition_id: str | None = None, name: str | None = None
    ) -> GatewayModelDefinition:
        """
        Retrieve a model definition by ID or name.

        Args:
            model_definition_id: ID of the model definition to retrieve.
            name: Name of the model definition to retrieve.

        Returns:
            ModelDefinition entity with metadata.
        """
        raise NotImplementedError(self.__class__.__name__)

    def list_gateway_model_definitions(
        self,
        provider: str | None = None,
        secret_id: str | None = None,
    ) -> list[GatewayModelDefinition]:
        """
        List all model definitions with optional filtering.

        Args:
            provider: Optional filter by LLM provider.
            secret_id: Optional filter by secret ID.

        Returns:
            List of ModelDefinition entities with metadata.
        """
        raise NotImplementedError(self.__class__.__name__)

    def update_gateway_model_definition(
        self,
        model_definition_id: str,
        name: str | None = None,
        secret_id: str | None = None,
        model_name: str | None = None,
        updated_by: str | None = None,
        provider: str | None = None,
    ) -> GatewayModelDefinition:
        """
        Update a model definition.

        Args:
            model_definition_id: ID of the model definition to update.
            name: Optional new name.
            secret_id: Optional new secret ID.
            model_name: Optional new model name.
            updated_by: Username of the updater.
            provider: Optional new provider.

        Returns:
            Updated ModelDefinition entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def delete_gateway_model_definition(self, model_definition_id: str) -> None:
        """
        Delete a model definition.

        Fails with an error if the model definition is currently attached to any
        endpoints (RESTRICT behavior).

        Args:
            model_definition_id: ID of the model definition to delete.
        """
        raise NotImplementedError(self.__class__.__name__)

    def create_gateway_endpoint(
        self,
        name: str,
        model_configs: list[GatewayEndpointModelConfig],
        created_by: str | None = None,
        routing_strategy: RoutingStrategy | None = None,
        fallback_config: FallbackConfig | None = None,
        experiment_id: str | None = None,
        usage_tracking: bool = True,
        exclude_content: bool = False,
    ) -> GatewayEndpoint:
        """
        Create a new endpoint with references to existing model definitions.

        Args:
            name: User-friendly name for the endpoint.
            model_configs: List of model configurations specifying model_definition_id,
                          linkage_type, weight, and fallback_order for each model.
                          At least one model configuration is required.
            created_by: Username of the creator.
            routing_strategy: Routing strategy for the endpoint.
            fallback_config: Fallback configuration (includes strategy and max_attempts).
            experiment_id: ID of the MLflow experiment where traces are logged.
                          Only used when usage_tracking is True. If not provided
                          and usage_tracking is True, an experiment will be auto-created.
            usage_tracking: Whether to enable usage tracking for this endpoint.
                           When True, traces will be logged for endpoint invocations.
            exclude_content: Whether to exclude request/response content from traces.
                            When True, prompts, messages, and model responses are redacted
                            from traces while usage metadata (token counts, latency,
                            status) is kept. Requires usage_tracking to be True.

        Returns:
            Endpoint entity with model_mappings populated.
        """
        raise NotImplementedError(self.__class__.__name__)

    def get_gateway_endpoint(
        self, endpoint_id: str | None = None, name: str | None = None
    ) -> GatewayEndpoint:
        """
        Retrieve an endpoint by ID or name with its model mappings populated.

        Args:
            endpoint_id: ID of the endpoint to retrieve.
            name: Name of the endpoint to retrieve.

        Returns:
            Endpoint entity with model_mappings list populated.
        """
        raise NotImplementedError(self.__class__.__name__)

    def update_gateway_endpoint(
        self,
        endpoint_id: str,
        name: str | None = None,
        updated_by: str | None = None,
        routing_strategy: RoutingStrategy | None = None,
        fallback_config: FallbackConfig | None = None,
        model_configs: list[GatewayEndpointModelConfig] | None = None,
        experiment_id: str | None = None,
        usage_tracking: bool | None = None,
        exclude_content: bool | None = None,
    ) -> GatewayEndpoint:
        """
        Update an endpoint's configuration.

        Args:
            endpoint_id: ID of the endpoint to update.
            name: Optional new name for the endpoint.
            updated_by: Username of the updater.
            routing_strategy: Optional new routing strategy for the endpoint.
            fallback_config: Optional fallback configuration (includes strategy and max_attempts).
            model_configs: Optional new list of model configurations (replaces all linkages).
            experiment_id: Optional new experiment ID for tracing.
            usage_tracking: Optional flag to enable/disable usage tracking.
                           When set to True, enables usage tracking and auto-creates
                           experiment if not provided. When set to False, disables
                           usage tracking (experiment_id is cleared).
            exclude_content: Optional flag to exclude request/response content from
                            traces while keeping usage metadata. Can only be True when
                            the endpoint ends up with usage tracking enabled; disabling
                            usage tracking clears it.

        Returns:
            Updated Endpoint entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def delete_gateway_endpoint(self, endpoint_id: str) -> None:
        """
        Delete an endpoint (CASCADE deletes bindings and model mappings).

        Args:
            endpoint_id: ID of the endpoint to delete.
        """
        raise NotImplementedError(self.__class__.__name__)

    def list_gateway_endpoints(
        self,
        provider: str | None = None,
        secret_id: str | None = None,
    ) -> list[GatewayEndpoint]:
        """
        List all endpoints with their model mappings populated.

        Args:
            provider: Optional filter by LLM provider (e.g., "openai", "anthropic").
                      Returns only endpoints that have at least one model from this provider.
            secret_id: Optional filter by secret ID. Returns only endpoints using this secret.
                       Useful for showing which endpoints would be affected by secret deletion.

        Returns:
            List of Endpoint entities with model_mappings.
        """
        raise NotImplementedError(self.__class__.__name__)

    def attach_model_to_endpoint(
        self,
        endpoint_id: str,
        model_config: GatewayEndpointModelConfig,
        created_by: str | None = None,
    ) -> GatewayEndpointModelMapping:
        """
        Attach an existing model definition to an endpoint.

        Args:
            endpoint_id: ID of the endpoint to attach the model to.
            model_config: Configuration for the model to attach.
            created_by: Username of the creator.

        Returns:
            EndpointModelMapping entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def detach_model_from_endpoint(
        self,
        endpoint_id: str,
        model_definition_id: str,
    ) -> None:
        """
        Detach a model definition from an endpoint.

        This removes the mapping but does not delete the model definition itself.

        Args:
            endpoint_id: ID of the endpoint.
            model_definition_id: ID of the model definition to detach.
        """
        raise NotImplementedError(self.__class__.__name__)

    def create_endpoint_binding(
        self,
        endpoint_id: str,
        resource_type: str,
        resource_id: str,
        created_by: str | None = None,
    ) -> GatewayEndpointBinding:
        """
        Bind an endpoint to an MLflow resource.

        Args:
            endpoint_id: ID of the endpoint to bind.
            resource_type: Type of resource (e.g., "scorer").
            resource_id: Unique identifier for the resource instance.
            created_by: Username of the creator.

        Returns:
            EndpointBinding entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def delete_endpoint_binding(
        self, endpoint_id: str, resource_type: str, resource_id: str
    ) -> None:
        """
        Delete an endpoint binding.

        Args:
            endpoint_id: ID of the endpoint.
            resource_type: Type of resource bound to the endpoint.
            resource_id: ID of the resource.
        """
        raise NotImplementedError(self.__class__.__name__)

    def list_endpoint_bindings(
        self,
        endpoint_id: str | None = None,
        resource_type: str | None = None,
        resource_id: str | None = None,
    ) -> list[GatewayEndpointBinding]:
        """
        List endpoint bindings with optional filtering.

        Args:
            endpoint_id: Optional filter by endpoint ID.
            resource_type: Optional filter by resource type.
            resource_id: Optional filter by resource ID.

        Returns:
            List of EndpointBinding entities (with optional endpoint_name and model_mappings).
        """
        raise NotImplementedError(self.__class__.__name__)

    def set_gateway_endpoint_tag(self, endpoint_id: str, tag: GatewayEndpointTag) -> None:
        """
        Set a tag on an endpoint.

        If a tag with the same key already exists, its value will be updated.

        Args:
            endpoint_id: ID of the endpoint to tag.
            tag: GatewayEndpointTag with key and value to set.
        """
        raise NotImplementedError(self.__class__.__name__)

    def delete_gateway_endpoint_tag(self, endpoint_id: str, key: str) -> None:
        """
        Delete a tag from an endpoint.

        Args:
            endpoint_id: ID of the endpoint.
            key: Tag key to delete.
        """
        raise NotImplementedError(self.__class__.__name__)

    # Budget Policy APIs

    def create_budget_policy(
        self,
        budget_unit: BudgetUnit,
        budget_amount: float,
        duration: BudgetDuration,
        target_scope: BudgetTargetScope,
        budget_action: BudgetAction,
        created_by: str | None = None,
        target_value: str | None = None,
    ) -> GatewayBudgetPolicy:
        """
        Create a new budget policy.

        Args:
            budget_unit: Budget measurement unit (e.g. USD).
            budget_amount: Budget limit amount.
            duration: Fixed time window (unit + length pair).
            target_scope: Scope of the budget (GLOBAL, WORKSPACE, ENDPOINT, or USER).
            budget_action: Action when budget is exceeded.
            created_by: Username of the creator.
            target_value: Target the policy applies to, interpreted per
                ``target_scope``: a gateway endpoint ID for ENDPOINT scope, a
                username for USER scope. Required for those scopes.

        Returns:
            GatewayBudgetPolicy entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def get_budget_policy(
        self,
        budget_policy_id: str,
    ) -> GatewayBudgetPolicy:
        """
        Retrieve a budget policy by ID.

        Args:
            budget_policy_id: ID of the budget policy.

        Returns:
            GatewayBudgetPolicy entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def update_budget_policy(
        self,
        budget_policy_id: str,
        budget_unit: BudgetUnit | None = None,
        budget_amount: float | None = None,
        duration: BudgetDuration | None = None,
        target_scope: BudgetTargetScope | None = None,
        budget_action: BudgetAction | None = None,
        updated_by: str | None = None,
        target_value: str | None = None,
    ) -> GatewayBudgetPolicy:
        """
        Update a budget policy.

        Args:
            budget_policy_id: ID of the budget policy to update.
            budget_unit: Optional new budget unit.
            budget_amount: Optional new budget amount.
            duration: Optional new fixed time window (unit + length pair).
            target_scope: Optional new target type.
            budget_action: Optional new budget action.
            updated_by: Username of the updater.
            target_value: Optional new target the policy applies to (endpoint ID for
                ENDPOINT scope, username for USER scope). Required when switching to
                a targeted scope; cleared automatically for GLOBAL/WORKSPACE.

        Returns:
            Updated GatewayBudgetPolicy entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def delete_budget_policy(self, budget_policy_id: str) -> None:
        """
        Delete a budget policy.

        Args:
            budget_policy_id: ID of the budget policy to delete.
        """
        raise NotImplementedError(self.__class__.__name__)

    def list_budget_policies(
        self,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        page_token: str | None = None,
    ) -> PagedList[GatewayBudgetPolicy]:
        """
        List budget policies.

        Returns:
            PagedList of GatewayBudgetPolicy entities.
        """
        raise NotImplementedError(self.__class__.__name__)

    def sum_gateway_trace_cost(
        self,
        start_time_ms: int,
        end_time_ms: int,
        workspace: str | None = None,
        endpoint_id: str | None = None,
        username: str | None = None,
    ) -> float:
        """
        Sum total_cost from span metrics for gateway traces within a time range.

        Args:
            start_time_ms: Window start in epoch milliseconds (inclusive).
            end_time_ms: Window end in epoch milliseconds (exclusive).
            workspace: If provided, filter to traces in experiments belonging
                to this workspace.
            endpoint_id: If provided, filter to traces routed to this gateway
                endpoint.
            username: If provided, filter to traces whose recorded auth username
                matches this username (used for USER-scoped budgets).

        Returns:
            Total cost in USD.
        """
        raise NotImplementedError(self.__class__.__name__)

    # Guardrail APIs

    def create_gateway_guardrail(
        self,
        name: str,
        scorer_id: str,
        scorer_version: int,
        stage: GuardrailStage,
        action: GuardrailAction,
        action_endpoint_id: str | None = None,
        created_by: str | None = None,
    ) -> GatewayGuardrail:
        """
        Create a new guardrail backed by a scorer.

        Args:
            name: Human-readable name for the guardrail.
            scorer_id: ID of the MLflow scorer to use as judge.
            scorer_version: Version of the scorer.
            stage: Whether the guardrail runs BEFORE or AFTER LLM invocation.
            action: Whether the guardrail validates (blocks) or sanitizes (modifies).
            action_endpoint_id: Optional gateway endpoint ID for the LLM used
                by the action (e.g. sanitization rewrite endpoint).
            created_by: Username of the creator.

        Returns:
            GatewayGuardrail entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def get_gateway_guardrail(self, guardrail_id: str) -> GatewayGuardrail:
        """
        Retrieve a guardrail by ID.

        Args:
            guardrail_id: ID of the guardrail.

        Returns:
            GatewayGuardrail entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def delete_gateway_guardrail(self, guardrail_id: str) -> None:
        """
        Delete a guardrail. CASCADE deletes any guardrail_configs referencing it.

        Args:
            guardrail_id: ID of the guardrail to delete.
        """
        raise NotImplementedError(self.__class__.__name__)

    def list_gateway_guardrails(
        self,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        page_token: str | None = None,
    ) -> PagedList[GatewayGuardrail]:
        """
        List guardrails with pagination.

        Args:
            max_results: Maximum number of results to return.
            page_token: Page token for pagination.

        Returns:
            PagedList of GatewayGuardrail entities.
        """
        raise NotImplementedError(self.__class__.__name__)

    def add_guardrail_to_endpoint(
        self,
        endpoint_id: str,
        guardrail_id: str,
        execution_order: int | None = None,
        created_by: str | None = None,
    ) -> GatewayGuardrailConfig:
        """
        Enable a guardrail on a gateway endpoint.

        Args:
            endpoint_id: ID of the endpoint.
            guardrail_id: ID of the guardrail to add.
            execution_order: Execution priority. Lower values run first. NULL if unspecified.
            created_by: Username of the creator.

        Returns:
            GatewayGuardrailConfig entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def update_endpoint_guardrail_config(
        self,
        endpoint_id: str,
        guardrail_id: str,
        execution_order: int | None = None,
    ) -> GatewayGuardrailConfig:
        raise NotImplementedError(self.__class__.__name__)

    def remove_guardrail_from_endpoint(
        self,
        endpoint_id: str,
        guardrail_id: str,
    ) -> None:
        """
        Remove a guardrail from a gateway endpoint.

        Args:
            endpoint_id: ID of the endpoint.
            guardrail_id: ID of the guardrail to remove.
        """
        raise NotImplementedError(self.__class__.__name__)

    def list_endpoint_guardrail_configs(
        self,
        endpoint_id: str,
    ) -> list[GatewayGuardrailConfig]:
        """
        List guardrail configs for an endpoint, ordered by execution order.

        Args:
            endpoint_id: ID of the endpoint.

        Returns:
            List of GatewayGuardrailConfig entities ordered by ``execution_order``.
        """
        raise NotImplementedError(self.__class__.__name__)

    def get_resource_endpoint_configs(
        self,
        resource_type: str,
        resource_id: str,
    ) -> list[GatewayEndpointConfig]:
        """
        Get complete endpoint configurations for a resource (server-side only).

        Args:
            resource_type: Type of resource (e.g., "scorer").
            resource_id: Unique identifier for the resource instance.

        Returns:
            List of GatewayEndpointConfig entities with decrypted secret_value and auth_config.
        """
        raise NotImplementedError(self.__class__.__name__)

    def get_endpoint_config(
        self,
        endpoint_name: str,
    ) -> GatewayEndpointConfig:
        """
        Get complete endpoint configuration for a specific endpoint (server-side only).

        Args:
            endpoint_name: Unique name of the endpoint.

        Returns:
            GatewayEndpointConfig entity with decrypted secret_value and auth_config.
        """
        raise NotImplementedError(self.__class__.__name__)
