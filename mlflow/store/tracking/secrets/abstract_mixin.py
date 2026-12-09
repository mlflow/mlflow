from __future__ import annotations

from typing import Any

from mlflow.entities.secret_info import SecretInfo


class SecretsStoreMixin:
    """Mixin class providing the secrets API for tracking stores.

    Secrets hold encrypted model provider credentials and are surfaced as "LLM connections"
    in the MLflow UI. They are shared by every feature that calls a model provider (the AI
    Gateway, the MLflow Assistant, issue detection, etc.), so they are available whether or
    not the AI Gateway is enabled.

    All methods raise NotImplementedError rather than using @abstractmethod, following the
    GatewayStoreMixin pattern, so stores without secret support (e.g., FileStore) work without
    stubbing every method.
    """

    def create_secret(
        self,
        secret_name: str,
        secret_value: dict[str, str],
        provider: str | None = None,
        auth_config: dict[str, Any] | None = None,
        created_by: str | None = None,
    ) -> SecretInfo:
        """
        Create a new encrypted secret.

        Args:
            secret_name: Unique user-friendly name for the secret.
            secret_value: The secret value(s) to encrypt as a dict of key-value pairs.
                For simple API keys: {"api_key": "sk-xxx"}
                For compound credentials: {"aws_access_key_id": "...",
                  "aws_secret_access_key": "..."}
            provider: Model provider (e.g., "openai", "anthropic", "cohere", "bedrock").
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
    ) -> SecretInfo:
        """
        Retrieve secret metadata by ID or name (does not decrypt the value).

        Args:
            secret_id: ID of the secret to retrieve.
            secret_name: Name of the secret to retrieve.

        Returns:
            Secret entity with metadata (encrypted value not included).
        """
        raise NotImplementedError(self.__class__.__name__)

    def update_secret(
        self,
        secret_id: str,
        secret_value: dict[str, str] | None = None,
        auth_config: dict[str, Any] | None = None,
        updated_by: str | None = None,
    ) -> SecretInfo:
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
                If provided, replaces existing auth_config. If None, auth_config is
                unchanged. If an empty dict, clears auth_config.
            updated_by: Username of the updater.

        Returns:
            Updated Secret entity.
        """
        raise NotImplementedError(self.__class__.__name__)

    def delete_secret(self, secret_id: str) -> None:
        """
        Permanently delete a secret.

        AI Gateway model definitions that reference this secret become orphaned (their
        secret_id is set to NULL).

        Args:
            secret_id: ID of the secret to delete.
        """
        raise NotImplementedError(self.__class__.__name__)

    def list_secret_infos(self, provider: str | None = None) -> list[SecretInfo]:
        """
        List all secret metadata with optional filtering.

        Args:
            provider: Optional filter by model provider (e.g., "openai", "anthropic").

        Returns:
            List of Secret entities with metadata (encrypted values not included).
        """
        raise NotImplementedError(self.__class__.__name__)

    # Names from when secrets were scoped to the AI Gateway. Kept so existing callers keep
    # working; they dispatch to the methods above so store implementations only override those.

    def create_gateway_secret(
        self,
        secret_name: str,
        secret_value: dict[str, str],
        provider: str | None = None,
        auth_config: dict[str, Any] | None = None,
        created_by: str | None = None,
    ) -> SecretInfo:
        """Alias of :py:meth:`create_secret`."""
        return self.create_secret(
            secret_name=secret_name,
            secret_value=secret_value,
            provider=provider,
            auth_config=auth_config,
            created_by=created_by,
        )

    def update_gateway_secret(
        self,
        secret_id: str,
        secret_value: dict[str, str] | None = None,
        auth_config: dict[str, Any] | None = None,
        updated_by: str | None = None,
    ) -> SecretInfo:
        """Alias of :py:meth:`update_secret`."""
        return self.update_secret(
            secret_id=secret_id,
            secret_value=secret_value,
            auth_config=auth_config,
            updated_by=updated_by,
        )

    def delete_gateway_secret(self, secret_id: str) -> None:
        """Alias of :py:meth:`delete_secret`."""
        return self.delete_secret(secret_id)
