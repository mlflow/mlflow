from __future__ import annotations

import json
import os
import uuid
from typing import Any

from sqlalchemy.exc import IntegrityError

from mlflow.entities.secret_info import SecretInfo
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS
from mlflow.store.tracking._secret_cache import (
    _DEFAULT_CACHE_MAX_SIZE,
    _DEFAULT_CACHE_TTL,
    SECRETS_CACHE_MAX_SIZE_ENV_VAR,
    SECRETS_CACHE_TTL_ENV_VAR,
    SecretCache,
)
from mlflow.store.tracking.dbmodels.models import SqlSecret
from mlflow.telemetry.events import (
    GatewayCreateSecretEvent,
    GatewayDeleteSecretEvent,
    GatewayListSecretsEvent,
    GatewayUpdateSecretEvent,
)
from mlflow.telemetry.track import record_usage_event
from mlflow.utils.crypto import (
    KEKManager,
    _decrypt_secret,
    _encrypt_secret,
    _mask_secret_value,
)
from mlflow.utils.time import get_current_time_millis

# Entity name used in RESOURCE_DOES_NOT_EXIST messages. Unchanged from when secrets were scoped
# to the AI Gateway so clients matching on the message keep working.
_SECRET_ENTITY_NAME = "GatewaySecret"


class SqlAlchemySecretsStoreMixin:
    """Mixin class providing SQLAlchemy implementations of the secrets API.

    Secrets are encrypted with envelope encryption (a per-secret DEK wrapped by the server KEK)
    and stored in the ``secrets`` table. See ``mlflow/utils/crypto.py``.

    Requires the base class to provide:
    - ManagedSessionMaker: Context manager for database sessions
    - _get_entity_or_raise: Helper method for fetching entities or raising if not found
    - _get_query: Workspace-scoped query helper
    - _with_workspace_field: Stamps the active workspace on new rows
    """

    _secret_cache: SecretCache | None = None

    @property
    def secret_cache(self) -> SecretCache:
        """Lazy-initialized cache of decrypted secret material (e.g., gateway endpoint configs)."""
        if self._secret_cache is None:
            ttl = int(os.environ.get(SECRETS_CACHE_TTL_ENV_VAR, _DEFAULT_CACHE_TTL))
            max_size = int(os.environ.get(SECRETS_CACHE_MAX_SIZE_ENV_VAR, _DEFAULT_CACHE_MAX_SIZE))
            self._secret_cache = SecretCache(ttl_seconds=ttl, max_size=max_size)
        return self._secret_cache

    def _invalidate_secret_cache(self) -> None:
        """Clear the secret cache on mutations."""
        if self._secret_cache is not None:
            self._secret_cache.clear()

    @record_usage_event(GatewayCreateSecretEvent)
    def create_secret(
        self,
        secret_name: str,
        secret_value: dict[str, str],
        provider: str | None = None,
        auth_config: dict[str, Any] | None = None,
        created_by: str | None = None,
    ) -> SecretInfo:
        """
        Create a new encrypted secret using envelope encryption.

        Args:
            secret_name: Unique user-friendly name for the secret.
            secret_value: The secret value(s) to encrypt as key-value pairs.
                For simple API keys: {"api_key": "sk-xxx"}
                For compound credentials: {"aws_access_key_id": "...",
                  "aws_secret_access_key": "..."}
            provider: Optional model provider (e.g., "openai", "anthropic").
            auth_config: Optional provider-specific auth configuration dict.
                Should include "auth_mode" for providers with multiple auth options.
            created_by: Username of the creator.

        Returns:
            Secret entity with metadata (encrypted value not included).
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            secret_id = f"s-{uuid.uuid4().hex}"
            current_time = get_current_time_millis()

            value_to_encrypt = json.dumps(secret_value)
            masked_value = _mask_secret_value(secret_value)

            kek_manager = KEKManager()

            encrypted = _encrypt_secret(
                secret_value=value_to_encrypt,
                kek_manager=kek_manager,
                secret_id=secret_id,
                secret_name=secret_name,
            )

            sql_secret = self._with_workspace_field(
                SqlSecret(
                    secret_id=secret_id,
                    secret_name=secret_name,
                    encrypted_value=encrypted.encrypted_value,
                    wrapped_dek=encrypted.wrapped_dek,
                    masked_value=json.dumps(masked_value),
                    kek_version=encrypted.kek_version,
                    provider=provider,
                    auth_config=json.dumps(auth_config) if auth_config else None,
                    created_at=current_time,
                    last_updated_at=current_time,
                    created_by=created_by,
                    last_updated_by=created_by,
                )
            )

            try:
                session.add(sql_secret)
                session.flush()
            except IntegrityError as e:
                raise MlflowException(
                    f"Secret with name '{secret_name}' already exists",
                    error_code=RESOURCE_ALREADY_EXISTS,
                ) from e

            return sql_secret.to_mlflow_entity()

    def get_secret_info(
        self, secret_id: str | None = None, secret_name: str | None = None
    ) -> SecretInfo:
        """
        Retrieve secret metadata by ID or name (does not decrypt the value and only
        returns the masked secret for the purposes of key identification for users).

        Args:
            secret_id: ID of the secret to retrieve.
            secret_name: Name of the secret to retrieve.

        Returns:
            Secret entity with metadata (encrypted value not included).
        """
        if (secret_id is None) == (secret_name is None):
            raise MlflowException.invalid_parameter_value(
                "Exactly one of secret_id or secret_name must be provided"
            )

        with self.ManagedSessionMaker() as session:
            filters = {"secret_id": secret_id} if secret_id else {"secret_name": secret_name}
            sql_secret = self._get_entity_or_raise(session, SqlSecret, filters, _SECRET_ENTITY_NAME)
            return sql_secret.to_mlflow_entity()

    @record_usage_event(GatewayUpdateSecretEvent)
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
            secret_value: Optional new secret value(s) for key rotation as key-value pairs,
                or None to leave unchanged.
                For simple API keys: {"api_key": "sk-xxx"}
                For compound credentials: {"aws_access_key_id": "...",
                  "aws_secret_access_key": "..."}
            auth_config: Optional updated auth configuration. If provided, replaces existing
                auth_config. If None, auth_config is unchanged. If empty dict, clears auth_config.
            updated_by: Username of the updater.

        Returns:
            Updated Secret entity.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            sql_secret = self._get_entity_or_raise(
                session, SqlSecret, {"secret_id": secret_id}, _SECRET_ENTITY_NAME
            )

            if secret_value is not None:
                value_to_encrypt = json.dumps(secret_value)
                masked_value = _mask_secret_value(secret_value)

                kek_manager = KEKManager()

                encrypted = _encrypt_secret(
                    secret_value=value_to_encrypt,
                    kek_manager=kek_manager,
                    secret_id=sql_secret.secret_id,
                    secret_name=sql_secret.secret_name,
                )

                sql_secret.encrypted_value = encrypted.encrypted_value
                sql_secret.wrapped_dek = encrypted.wrapped_dek
                sql_secret.kek_version = encrypted.kek_version
                sql_secret.masked_value = json.dumps(masked_value)

            if auth_config is not None:
                # Empty dict {} explicitly clears auth_config, non-empty dict replaces it
                sql_secret.auth_config = json.dumps(auth_config) if auth_config else None

            sql_secret.last_updated_by = updated_by
            sql_secret.last_updated_at = get_current_time_millis()

            session.flush()
            session.refresh(sql_secret)

            self._invalidate_secret_cache()
            return sql_secret.to_mlflow_entity()

    @record_usage_event(GatewayDeleteSecretEvent)
    def delete_secret(self, secret_id: str) -> None:
        """
        Permanently delete a secret.

        AI Gateway model definitions that reference this secret become orphaned (their
        secret_id is set to NULL). They can still be used but need to be updated with a
        new secret before they can be used for LLM calls.

        Args:
            secret_id: ID of the secret to delete.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            sql_secret = self._get_entity_or_raise(
                session, SqlSecret, {"secret_id": secret_id}, _SECRET_ENTITY_NAME
            )

            session.delete(sql_secret)
            self._invalidate_secret_cache()

    @record_usage_event(GatewayListSecretsEvent)
    def list_secret_infos(self, provider: str | None = None) -> list[SecretInfo]:
        """
        List all secret metadata with optional filtering.

        Args:
            provider: Optional filter by model provider (e.g., "openai", "anthropic").

        Returns:
            List of Secret entities with metadata (encrypted values not included).
        """
        with self.ManagedSessionMaker() as session:
            query = self._get_query(session, SqlSecret)

            if provider is not None:
                query = query.filter(SqlSecret.provider == provider)

            return [secret.to_mlflow_entity() for secret in query.all()]

    def _get_decrypted_secret(self, secret_id: str) -> dict[str, Any]:
        """
        Get decrypted secret value by ID.

        This is a privileged operation that decrypts a secret stored in the database.
        It should only be called server-side and never exposed to clients.

        Args:
            secret_id: ID of the secret to decrypt.

        Returns:
            Decrypted secret value as a dict.
        """
        with self.ManagedSessionMaker() as session:
            sql_secret = self._get_entity_or_raise(
                session, SqlSecret, {"secret_id": secret_id}, _SECRET_ENTITY_NAME
            )

            kek_manager = KEKManager()
            return _decrypt_secret(
                encrypted_value=sql_secret.encrypted_value,
                wrapped_dek=sql_secret.wrapped_dek,
                kek_manager=kek_manager,
                secret_id=sql_secret.secret_id,
                secret_name=sql_secret.secret_name,
            )

    create_gateway_secret = create_secret
    update_gateway_secret = update_secret
    delete_gateway_secret = delete_secret
