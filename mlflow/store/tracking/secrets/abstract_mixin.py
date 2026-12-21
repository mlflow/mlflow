from __future__ import annotations

from functools import wraps
from typing import Any

from mlflow.entities.secret_info import SecretInfo

_SECRET_METHOD_NOT_FOUND = object()
_SECRET_METHOD_COUNTERPARTS = {
    "create_secret": "create_gateway_secret",
    "create_gateway_secret": "create_secret",
    "update_secret": "update_gateway_secret",
    "update_gateway_secret": "update_secret",
    "delete_secret": "delete_gateway_secret",
    "delete_gateway_secret": "delete_secret",
}


def _secret_method_alias(defining_class, name, counterpart, template, has_defined_counterpart):
    @wraps(template)
    def alias(self, *args, **kwargs):
        # Start where Python found this alias so super() continues through the runtime MRO.
        owner = type(self)
        mro = owner.__mro__
        displaced = vars(defining_class).get(name) is not alias
        for base in mro[mro.index(defining_class) :]:
            for candidate in (name, counterpart):
                method = vars(base).get(candidate)
                origin = getattr(method, "_secret_method_alias", None)
                if method is None or origin is method:
                    continue
                # A captured original must not re-enter wrappers of this class's aliases.
                if (
                    base is defining_class
                    and displaced
                    and (candidate == name or not has_defined_counterpart)
                ):
                    continue
                getter = getattr(type(method), "__get__", None)
                bound = method if getter is None else getter(method, self, owner)
                return bound(*args, **kwargs)
        raise AttributeError(name)

    alias._secret_method_alias = alias
    return alias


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
                unchanged. An empty dict clears it.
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

    # Fixed aliases keep super() calls on either name on the next implementation in the MRO.
    create_gateway_secret = create_secret
    update_gateway_secret = update_secret
    delete_gateway_secret = delete_secret

    def __getattribute__(self, name):
        # Resolve hooks during lookup so captured methods and super() can continue directly.
        counterpart = _SECRET_METHOD_COUNTERPARTS.get(name)
        if counterpart is not None:
            try:
                namespace = super().__getattribute__("__dict__")
            except AttributeError:
                return super().__getattribute__(name)
            if name not in namespace:
                instance_method = namespace.get(counterpart, _SECRET_METHOD_NOT_FOUND)
                if instance_method is not _SECRET_METHOD_NOT_FOUND:
                    for candidate in (name, counterpart):
                        for base in type(self).__mro__:
                            method = vars(base).get(candidate, _SECRET_METHOD_NOT_FOUND)
                            if method is not _SECRET_METHOD_NOT_FOUND:
                                descriptor_type = type(method)
                                if hasattr(descriptor_type, "__get__") and (
                                    hasattr(descriptor_type, "__set__")
                                    or hasattr(descriptor_type, "__delete__")
                                ):
                                    return super().__getattribute__(name)
                                break
                    return instance_method
        return super().__getattribute__(name)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        defined_names = set(vars(cls))
        for operation in ("create", "update", "delete"):
            generic_name = f"{operation}_secret"
            legacy_name = f"{operation}_gateway_secret"
            for name, counterpart in ((generic_name, legacy_name), (legacy_name, generic_name)):
                if name not in defined_names:
                    inherited_base = next(
                        (base for base in cls.__mro__[1:] if name in vars(base)),
                        None,
                    )
                    inherited_method = (
                        vars(inherited_base)[name] if inherited_base is not None else None
                    )
                    descriptor_type = type(inherited_method)
                    if hasattr(descriptor_type, "__get__") and (
                        hasattr(descriptor_type, "__set__")
                        or hasattr(descriptor_type, "__delete__")
                    ):
                        continue
                    if inherited_base is not None:
                        inherited_counterpart = vars(inherited_base).get(
                            counterpart, _SECRET_METHOD_NOT_FOUND
                        )
                        # Distinct declarations keep their independent inheritance paths.
                        if (
                            inherited_counterpart is not _SECRET_METHOD_NOT_FOUND
                            and inherited_method is not inherited_counterpart
                            and getattr(inherited_method, "_secret_method_alias", None)
                            is not inherited_method
                            and getattr(inherited_counterpart, "_secret_method_alias", None)
                            is not inherited_counterpart
                        ):
                            continue
                    setattr(
                        cls,
                        name,
                        _secret_method_alias(
                            cls,
                            name,
                            counterpart,
                            vars(SecretsStoreMixin)[generic_name],
                            has_defined_counterpart=counterpart in defined_names,
                        ),
                    )
