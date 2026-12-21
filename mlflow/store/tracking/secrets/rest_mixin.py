from __future__ import annotations

from typing import Any

from mlflow.entities.secret_info import SecretInfo
from mlflow.protos.service_pb2 import (
    CreateGatewaySecret,
    DeleteGatewaySecret,
    GetGatewaySecretInfo,
    ListGatewaySecretInfos,
    UpdateGatewaySecret,
)
from mlflow.utils.proto_json_utils import message_to_json


class RestSecretsStoreMixin:
    """Mixin class providing the secrets API for REST-based tracking stores.

    Requests go to each RPC's first proto endpoint (``/api/3.0/mlflow/gateway/secrets/*``),
    which every server version that supports secrets serves. Newer servers also serve the same
    RPCs at ``/api/3.0/mlflow/secrets/*``.

    The mixin expects the implementing class to provide:
    - _call_endpoint(api, json_body): Method to make REST API calls
    """

    _V3_SECRETS_APIS = {
        CreateGatewaySecret,
        GetGatewaySecretInfo,
        UpdateGatewaySecret,
        DeleteGatewaySecret,
        ListGatewaySecretInfos,
    }

    def create_secret(
        self,
        secret_name: str,
        secret_value: dict[str, str],
        provider: str | None = None,
        auth_config: dict[str, Any] | None = None,
        created_by: str | None = None,
    ) -> SecretInfo:
        """
        Create a new secret for secure credential storage.

        Args:
            secret_name: Name to identify the secret.
            secret_value: The secret value(s) to encrypt and store as key-value pairs.
                For simple API keys: {"api_key": "sk-xxx"}
                For compound credentials: {"aws_access_key_id": "...",
                  "aws_secret_access_key": "..."}
            provider: Optional provider name (e.g., "openai", "anthropic").
            auth_config: Optional dict with authentication configuration. For providers
                with multiple auth modes, include "auth_mode" key (e.g.,
                {"auth_mode": "access_keys", "aws_region_name": "us-east-1"}).
            created_by: Optional identifier of the user creating the secret.

        Returns:
            The created SecretInfo object with masked value.
        """
        req_body = message_to_json(
            CreateGatewaySecret(
                secret_name=secret_name,
                secret_value=secret_value,
                provider=provider,
                auth_config=auth_config or {},
                created_by=created_by,
            )
        )
        response_proto = self._call_endpoint(CreateGatewaySecret, req_body)
        return SecretInfo.from_proto(response_proto.secret)

    def get_secret_info(
        self, secret_id: str | None = None, secret_name: str | None = None
    ) -> SecretInfo:
        """
        Retrieve information about a secret (value will be masked).

        Args:
            secret_id: The unique identifier of the secret.
            secret_name: The name of the secret.

        Returns:
            The SecretInfo object with masked value.
        """
        req_body = message_to_json(
            GetGatewaySecretInfo(secret_id=secret_id, secret_name=secret_name)
        )
        response_proto = self._call_endpoint(GetGatewaySecretInfo, req_body)
        return SecretInfo.from_proto(response_proto.secret)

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
            secret_id: The unique identifier of the secret to update.
            secret_value: Optional new secret value(s) for key rotation as key-value pairs,
                or None to leave unchanged.
                For simple API keys: {"api_key": "sk-xxx"}
                For compound credentials: {"aws_access_key_id": "...",
                  "aws_secret_access_key": "..."}
            auth_config: Optional dict with authentication configuration.
                None leaves it unchanged; an empty dict clears it.
            updated_by: Optional identifier of the user updating the secret.

        Returns:
            The updated SecretInfo object with masked value.
        """
        # Protobuf maps lack presence, so use the server's existing clear representation.
        req_body = message_to_json(
            UpdateGatewaySecret(
                secret_id=secret_id,
                secret_value=secret_value or {},
                auth_config={"api_base": ""} if auth_config == {} else auth_config or {},
                updated_by=updated_by,
            )
        )
        response_proto = self._call_endpoint(UpdateGatewaySecret, req_body)
        return SecretInfo.from_proto(response_proto.secret)

    def delete_secret(self, secret_id: str) -> None:
        """
        Delete a secret.

        Args:
            secret_id: The unique identifier of the secret to delete.
        """
        req_body = message_to_json(DeleteGatewaySecret(secret_id=secret_id))
        self._call_endpoint(DeleteGatewaySecret, req_body)

    def list_secret_infos(self, provider: str | None = None) -> list[SecretInfo]:
        """
        List all secret metadata, optionally filtered by provider.

        Args:
            provider: Optional provider name to filter secrets.

        Returns:
            List of SecretInfo objects with masked values.
        """
        req_body = message_to_json(ListGatewaySecretInfos(provider=provider))
        response_proto = self._call_endpoint(ListGatewaySecretInfos, req_body)
        return [SecretInfo.from_proto(s) for s in response_proto.secrets]

    create_gateway_secret = create_secret
    update_gateway_secret = update_secret
    delete_gateway_secret = delete_secret
