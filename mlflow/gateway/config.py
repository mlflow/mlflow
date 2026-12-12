import json
import logging
import os
import pathlib
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import pydantic
import yaml
from pydantic import ConfigDict, ValidationError, field_validator, model_validator
from pydantic.json import pydantic_encoder

from mlflow.environment_variables import (
    MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_ENV,
    MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE,
)
from mlflow.exceptions import MlflowException
from mlflow.gateway.base_models import ConfigModel, LimitModel, ResponseModel
from mlflow.gateway.constants import (
    MLFLOW_AI_GATEWAY_MOSAICML_CHAT_SUPPORTED_MODEL_PREFIXES,
    MLFLOW_GATEWAY_ROUTE_BASE,
    MLFLOW_QUERY_SUFFIX,
    TYPESAFE_API_BASE_URL,
)
from mlflow.gateway.utils import (
    check_configuration_deprecated_fields,
    check_configuration_route_name_collisions,
    is_valid_ai21labs_model,
    is_valid_endpoint_name,
    is_valid_mosiacml_chat_model,
    normalize_databricks_base_url,
)
from mlflow.utils.validation import GATEWAY_REGION_KEYS, _validate_region_name

_logger = logging.getLogger(__name__)

from pydantic import SerializeAsAny

if TYPE_CHECKING:
    from mlflow.deployments.server.config import Endpoint


class Provider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    COHERE = "cohere"
    AI21LABS = "ai21labs"
    MLFLOW_MODEL_SERVING = "mlflow-model-serving"
    MOSAICML = "mosaicml"
    HUGGINGFACE_TEXT_GENERATION_INFERENCE = "huggingface-text-generation-inference"
    PALM = "palm"
    GEMINI = "gemini"
    BEDROCK = "bedrock"
    AMAZON_BEDROCK = "amazon-bedrock"  # an alias for bedrock
    # Note: The following providers are only supported on Databricks
    DATABRICKS_MODEL_SERVING = "databricks-model-serving"
    DATABRICKS = "databricks"
    MISTRAL = "mistral"
    TOGETHERAI = "togetherai"
    LITELLM = "litellm"
    AZURE = "azure"
    GROQ = "groq"
    DEEPSEEK = "deepseek"
    XAI = "xai"
    OPENROUTER = "openrouter"
    OLLAMA = "ollama"
    VERTEX_AI = "vertex_ai"
    PORTKEY = "portkey"
    SAP_AI_CORE = "sap-ai-core"
    TYPESAFE = "typesafe"

    @classmethod
    def values(cls):
        return {p.value for p in cls}


class TogetherAIConfig(ConfigModel):
    togetherai_api_key: str

    @field_validator("togetherai_api_key", mode="before")
    def validate_togetherai_api_key(cls, value):
        return _resolve_api_key_from_input(value)


class TypeSafeConfig(ConfigModel):
    typesafe_api_key: str
    typesafe_api_base: str = TYPESAFE_API_BASE_URL

    @field_validator("typesafe_api_key", mode="before")
    def validate_typesafe_api_key(cls, value):
        return _resolve_api_key_from_input(value)


class EndpointType(str, Enum):
    LLM_V1_COMPLETIONS = "llm/v1/completions"
    LLM_V1_CHAT = "llm/v1/chat"
    LLM_V1_EMBEDDINGS = "llm/v1/embeddings"


class GatewayRequestType(str, Enum):
    """
    Gateway request types for the Gateway endpoints.
    """

    UNIFIED_CHAT = "unified/chat"
    UNIFIED_EMBEDDINGS = "unified/embeddings"
    PASSTHROUGH_MODEL_OPENAI_CHAT = "passthrough/model/openai-chat"
    PASSTHROUGH_MODEL_OPENAI_EMBEDDINGS = "passthrough/model/openai-embeddings"
    PASSTHROUGH_MODEL_OPENAI_RESPONSES = "passthrough/model/openai-responses"
    PASSTHROUGH_MODEL_ANTHROPIC_MESSAGES = "passthrough/model/anthropic-messages"
    PASSTHROUGH_MODEL_GEMINI_GENERATE_CONTENT = "passthrough/model/gemini-generateContent"
    PASSTHROUGH_MODEL_TYPESAFE_SYSTEM_ONE = "passthrough/model/typesafe-systemone"
    RAW_PROXY = "proxy/raw"


class CohereConfig(ConfigModel):
    cohere_api_key: str

    @field_validator("cohere_api_key", mode="before")
    def validate_cohere_api_key(cls, value):
        return _resolve_api_key_from_input(value)


class AI21LabsConfig(ConfigModel):
    ai21labs_api_key: str

    @field_validator("ai21labs_api_key", mode="before")
    def validate_ai21labs_api_key(cls, value):
        return _resolve_api_key_from_input(value)


class MosaicMLConfig(ConfigModel):
    mosaicml_api_key: str
    mosaicml_api_base: str | None = None

    @field_validator("mosaicml_api_key", mode="before")
    def validate_mosaicml_api_key(cls, value):
        return _resolve_api_key_from_input(value)


class OpenAIAPIType(str, Enum):
    OPENAI = "openai"
    AZURE = "azure"
    AZUREAD = "azuread"

    @classmethod
    def _missing_(cls, value):
        """
        Implements case-insensitive matching of API type strings
        """
        for api_type in cls:
            if api_type.value == value.lower():
                return api_type

        raise MlflowException.invalid_parameter_value(f"Invalid OpenAI API type '{value}'")


class OpenAIConfig(ConfigModel):
    openai_api_key: str
    openai_api_type: OpenAIAPIType = OpenAIAPIType.OPENAI
    openai_api_base: str | None = None
    openai_api_version: str | None = None
    openai_deployment_name: str | None = None
    openai_organization: str | None = None

    @field_validator("openai_api_key", mode="before")
    def validate_openai_api_key(cls, value):
        return _resolve_api_key_from_input(value)

    @classmethod
    def _validate_field_compatibility(cls, info: dict[str, Any]):
        if not isinstance(info, dict):
            return info
        api_type = (info.get("openai_api_type") or OpenAIAPIType.OPENAI).lower()
        if api_type == OpenAIAPIType.OPENAI:
            if info.get("openai_deployment_name") is not None:
                raise MlflowException.invalid_parameter_value(
                    f"OpenAI route configuration can only specify a value for "
                    f"'openai_deployment_name' if 'openai_api_type' is '{OpenAIAPIType.AZURE}' "
                    f"or '{OpenAIAPIType.AZUREAD}'. Found type: '{api_type}'"
                )
            if info.get("openai_api_base") is None:
                info["openai_api_base"] = "https://api.openai.com/v1"
        elif api_type in (OpenAIAPIType.AZURE, OpenAIAPIType.AZUREAD):
            if info.get("openai_organization") is not None:
                raise MlflowException.invalid_parameter_value(
                    f"OpenAI route configuration can only specify a value for "
                    f"'openai_organization' if 'openai_api_type' is '{OpenAIAPIType.OPENAI}'"
                )
            base_url = info.get("openai_api_base")
            deployment_name = info.get("openai_deployment_name")
            api_version = info.get("openai_api_version")
            if (base_url, deployment_name, api_version).count(None) > 0:
                raise MlflowException.invalid_parameter_value(
                    f"OpenAI route configuration must specify 'openai_api_base', "
                    f"'openai_deployment_name', and 'openai_api_version' if 'openai_api_type' is "
                    f"'{OpenAIAPIType.AZURE}' or '{OpenAIAPIType.AZUREAD}'."
                )
        else:
            raise MlflowException.invalid_parameter_value(f"Invalid OpenAI API type '{api_type}'")

        return info

    @model_validator(mode="before")
    def validate_field_compatibility(cls, info: dict[str, Any]):
        return cls._validate_field_compatibility(info)


class AnthropicConfig(ConfigModel):
    anthropic_api_key: str
    anthropic_version: str = "2023-06-01"
    anthropic_api_base: str = "https://api.anthropic.com/v1"

    @field_validator("anthropic_api_key", mode="before")
    def validate_anthropic_api_key(cls, value):
        return _resolve_api_key_from_input(value)


class PaLMConfig(ConfigModel):
    palm_api_key: str

    @field_validator("palm_api_key", mode="before")
    def validate_palm_api_key(cls, value):
        return _resolve_api_key_from_input(value)


class GeminiConfig(ConfigModel):
    gemini_api_key: str
    gemini_api_base: str = "https://generativelanguage.googleapis.com/v1beta/models"

    @field_validator("gemini_api_key", mode="before")
    def validate_gemini_api_key(cls, value):
        return _resolve_api_key_from_input(value)

    @field_validator("gemini_api_base")
    def validate_gemini_api_base(cls, value):
        path = urlparse(value).path.rstrip("/")
        if path.endswith("/models") and not path.endswith((
            "/v1/models",
            "/v1beta/models",
            "/v1alpha/models",
        )):
            raise ValueError(
                "gemini_api_base ending in /models must include a supported API version "
                "(/v1, /v1beta, or /v1alpha) immediately before /models."
            )
        return value


class MlflowModelServingConfig(ConfigModel):
    model_server_url: str

    # Workaround to suppress warning that Pydantic raises when a field name starts with "model_".
    # https://github.com/mlflow/mlflow/issues/10335
    model_config = pydantic.ConfigDict(protected_namespaces=())


class HuggingFaceTextGenerationInferenceConfig(ConfigModel):
    hf_server_url: str


class AWSBaseConfig(pydantic.BaseModel):
    # Validation errors would otherwise echo the credentials next to the invalid field.
    model_config = ConfigDict(hide_input_in_errors=True)

    aws_region: str | None = None

    @field_validator("aws_region")
    def validate_aws_region(cls, value):
        return _validate_region_name(value, "aws_region")


class AWSRole(AWSBaseConfig):
    aws_role_arn: str
    session_length_seconds: int = 15 * 60


class AWSIdAndKey(AWSBaseConfig):
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_session_token: str | None = None


class AWSBearerToken(AWSBaseConfig):
    aws_bearer_token: str


class AmazonBedrockGuardrailConfig(pydantic.BaseModel):
    guardrail_identifier: str
    guardrail_version: str
    trace: Literal["enabled", "disabled", "enabled_full"] | None = None


class AmazonBedrockConfig(ConfigModel):
    # order here is important, at least for pydantic<2
    aws_config: AWSBearerToken | AWSRole | AWSIdAndKey | AWSBaseConfig
    # Optional Bedrock runtime base URL override, e.g. a VPC endpoint (PrivateLink)
    # hostname. Reuses the gateway's standard ``api_base`` configuration: it is passed to
    # boto3's ``client(endpoint_url=...)`` for SigV4 auth modes and used as the request base
    # URL for API key (bearer token) auth. A PrivateLink hostname resolves to a private
    # address, which ``_validate_gateway_api_base`` rejects on write unless the server sets
    # ``MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS=true``.
    api_base: str | None = None
    # Optional Amazon Bedrock guardrail applied to Converse (chat) requests. When set,
    # it is forwarded as the Converse API's ``guardrailConfig``.
    guardrail_config: AmazonBedrockGuardrailConfig | None = None


class MistralConfig(ConfigModel):
    mistral_api_key: str

    @field_validator("mistral_api_key", mode="before")
    def validate_mistral_api_key(cls, value):
        return _resolve_api_key_from_input(value)


class _AuthConfigKey:
    """Keys used in auth configuration."""

    AUTH_MODE = "auth_mode"
    API_KEY = "api_key"
    API_BASE = "api_base"


class _OpenAICompatibleConfig(ConfigModel):
    """Config for providers that use the OpenAI-compatible API format.

    Args:
        api_key: API key for authentication (resolved via ``_resolve_api_key_from_input``).
        api_base: Optional base URL override. When ``None``, the provider's
            ``DEFAULT_API_BASE`` class attribute is used instead.
    """

    api_key: str
    api_base: str | None = None

    @field_validator("api_key", mode="before")
    def validate_api_key(cls, value):
        return _resolve_api_key_from_input(value)


class PortkeyConfig(_OpenAICompatibleConfig):
    """Config for the Portkey AI gateway provider.

    In addition to the Portkey API key, Portkey must be told which upstream provider
    to route a request to. This is expressed either as a provider slug
    (``portkey_provider``), a saved Portkey config (``portkey_config``), or a Model
    Catalog reference embedded in the model name (e.g. ``@openai-prod/gpt-4o``).

    Args:
        portkey_provider: Value for the ``x-portkey-provider`` header. Either a Model
            Catalog integration slug prefixed with ``@`` (e.g. ``@openai-prod``), or a
            bare provider slug (e.g. ``openai``), which requires ``provider_api_key``.
        portkey_config: Value for the ``x-portkey-config`` header. A saved Portkey
            config ID (e.g. ``pc-xxxx``) or a raw JSON config string.
        provider_api_key: Upstream provider API key, forwarded to Portkey via the
            ``Authorization`` header. Only needed when ``portkey_provider`` is a bare
            provider slug whose credentials are not stored in Portkey.
    """

    portkey_provider: str | None = None
    portkey_config: str | None = None
    provider_api_key: str | None = None

    @field_validator("provider_api_key", mode="before")
    def validate_provider_api_key(cls, value):
        if value is None:
            return None
        return _resolve_api_key_from_input(value)


class VertexAIConfig(ConfigModel):
    vertex_project: str
    vertex_location: str | None = None
    vertex_credentials: str | None = None
    # Client-supplied `anthropic-beta` values to forward to Claude models. None forwards the
    # header unchanged, an empty list drops it, and a non-empty list keeps only those values.
    vertex_anthropic_betas: list[str] | None = None

    @field_validator("vertex_location")
    def validate_vertex_location(cls, value):
        return _validate_region_name(value, "vertex_location")

    @field_validator("vertex_anthropic_betas", mode="before")
    def validate_vertex_anthropic_betas(cls, value):
        # The server API delivers auth_config values as strings, so accept the list as a
        # comma-separated string too; "" drops the header.
        if isinstance(value, str):
            return [beta for beta in map(str.strip, value.split(",")) if beta]
        return value


class LiteLLMConfig(ConfigModel):
    litellm_provider: str | None = None
    litellm_auth_config: dict[str, Any] | None = None

    @model_validator(mode="before")
    def validate_litellm_auth_config(cls, values):
        if not isinstance(values, dict):
            return values

        auth_config = values.get("litellm_auth_config")
        if auth_config is None or not isinstance(auth_config, dict):
            return values

        auth_config = dict(auth_config)

        # LiteLLM builds request hosts from these, e.g. ``runtime.sagemaker.{aws_region_name}``.
        # The values aren't echoed, since this map also holds the secret's values.
        for key in sorted(GATEWAY_REGION_KEYS & set(auth_config)):
            _validate_region_name(auth_config[key], key, show_value=False)

        # Remove MLflow-specific auth_mode as it's not supported by LiteLLM
        auth_config.pop(_AuthConfigKey.AUTH_MODE, None)

        # Resolve API key from environment variable or file
        api_key = auth_config.get(_AuthConfigKey.API_KEY)
        if isinstance(api_key, str):
            auth_config[_AuthConfigKey.API_KEY] = _resolve_api_key_from_input(api_key)

        # Normalize Databricks base URL to include /serving-endpoints
        provider = values.get("litellm_provider")
        if provider == Provider.DATABRICKS and (
            api_base := auth_config.get(_AuthConfigKey.API_BASE)
        ):
            auth_config[_AuthConfigKey.API_BASE] = normalize_databricks_base_url(api_base)

        values["litellm_auth_config"] = auth_config
        return values


class ModelInfo(ResponseModel):
    name: str | None = None
    provider: Provider


def _resolve_api_key_from_input(api_key_input):
    """
    Resolves the provided API key.

    Input formats accepted:

    - environment variable name that stores the api key (prefixed with ``$``)
      (only when ``MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_ENV`` is ``true``)
    - Path to a file as a string which will have the key loaded from it
      (only when ``MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE`` is ``true``)
    - the api key itself
    """
    if not isinstance(api_key_input, str):
        raise MlflowException.invalid_parameter_value(
            "The api key provided is not a string. Please provide either an environment "
            "variable key, a path to a file containing the api key, or the api key itself"
        )

    # try reading as an environment variable (only for legacy YAML-config gateway)
    if api_key_input.startswith("$") and MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_ENV.get():
        env_var_name = api_key_input[1:]
        if env_var := os.environ.get(env_var_name):
            return env_var
        else:
            raise MlflowException.invalid_parameter_value(
                f"Environment variable {env_var_name!r} is not set"
            )

    # try reading from a local path (only for legacy YAML-config gateway)
    if MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE.get():
        file = pathlib.Path(api_key_input)
        try:
            if file.is_file():
                return file.read_text()
        except OSError:
            # `is_file` throws an OSError if `api_key_input` exceeds the maximum filename length
            # (e.g., 255 characters on Unix).
            pass

    # if the key itself is passed, return
    return api_key_input


class Model(ConfigModel):
    name: str | None = None
    provider: str | Provider
    config: SerializeAsAny[ConfigModel] | None = None

    @field_validator("provider", mode="before")
    def validate_provider(cls, value):
        from mlflow.gateway.provider_registry import provider_registry

        if isinstance(value, Provider):
            return value
        formatted_value = value.replace("-", "_").upper()
        if formatted_value in Provider.__members__:
            return Provider[formatted_value]
        if value in provider_registry.keys():
            return value
        raise MlflowException.invalid_parameter_value(f"The provider '{value}' is not supported.")

    @classmethod
    def _validate_config(cls, val, context):
        from mlflow.gateway.provider_registry import provider_registry

        # For Pydantic v2: 'context' is a ValidationInfo object with a 'data' attribute.
        # For Pydantic v1: 'context' is dict-like 'values'.
        if provider := context.data.get("provider"):
            config_type = provider_registry.get(provider).CONFIG_TYPE
            return config_type(**val) if isinstance(val, dict) else val
        raise MlflowException.invalid_parameter_value(
            "A provider must be provided for each gateway route."
        )

    @field_validator("config", mode="before")
    def validate_config(cls, info, values):
        return cls._validate_config(info, values)


class AliasedConfigModel(ConfigModel):
    """
    Enables use of field aliases in a configuration model for backwards compatibility
    """

    model_config = ConfigDict(populate_by_name=True)


class Limit(LimitModel):
    calls: int
    key: str | None = None
    renewal_period: str


class LimitsConfig(ConfigModel):
    limits: list[Limit] | None = []


class EndpointConfig(AliasedConfigModel):
    name: str
    endpoint_type: EndpointType
    model: Model
    limit: Limit | None = None

    @field_validator("name")
    def validate_endpoint_name(cls, route_name):
        if not is_valid_endpoint_name(route_name):
            raise MlflowException.invalid_parameter_value(
                "The route name provided contains disallowed characters for a url endpoint. "
                f"'{route_name}' is invalid. Names cannot contain spaces or any non "
                "alphanumeric characters other than hyphen and underscore."
            )
        return route_name

    @field_validator("model", mode="before")
    def validate_model(cls, model):
        if model:
            model_instance = Model(**model)
            if model_instance.provider in Provider.values() and model_instance.config is None:
                raise MlflowException.invalid_parameter_value(
                    "A config must be supplied when setting a provider. The provider entry for "
                    f"{model_instance.provider} is incorrect."
                )
        return model

    @model_validator(mode="after")
    def validate_route_type_and_model_name(self):
        if (
            self.model
            and self.model.provider == "mosaicml"
            and self.endpoint_type == EndpointType.LLM_V1_CHAT
            and not is_valid_mosiacml_chat_model(self.model.name)
        ):
            raise MlflowException.invalid_parameter_value(
                f"An invalid model has been specified for the chat route. '{self.model.name}'. "
                f"Ensure the model selected starts with one of: "
                f"{MLFLOW_AI_GATEWAY_MOSAICML_CHAT_SUPPORTED_MODEL_PREFIXES}"
            )
        if (
            self.model
            and self.model.provider == "ai21labs"
            and not is_valid_ai21labs_model(self.model.name)
        ):
            raise MlflowException.invalid_parameter_value(
                f"An Unsupported AI21Labs model has been specified: '{self.model.name}'. "
                f"Please see documentation for supported models."
            )
        # Guardrails are forwarded only on the Converse (chat) path, so accepting the config on
        # a non-chat endpoint would leave it silently unguarded.
        if (
            isinstance(self.model.config, AmazonBedrockConfig)
            and self.model.config.guardrail_config
            and self.endpoint_type != EndpointType.LLM_V1_CHAT
        ):
            raise MlflowException.invalid_parameter_value(
                "'guardrail_config' is only supported for Amazon Bedrock endpoints with "
                f"endpoint_type '{EndpointType.LLM_V1_CHAT.value}', but endpoint "
                f"'{self.name}' has endpoint_type '{self.endpoint_type.value}'. Remove "
                "'guardrail_config' or change the endpoint_type."
            )
        return self

    @field_validator("endpoint_type", mode="before")
    def validate_route_type(cls, value):
        if value in EndpointType._value2member_map_:
            return value
        raise MlflowException.invalid_parameter_value(f"The route_type '{value}' is not supported.")

    @field_validator("limit", mode="before")
    def validate_limit(cls, value):
        from limits import parse

        if value:
            limit = Limit(**value)
            try:
                parse(f"{limit.calls}/{limit.renewal_period}")
            except ValueError:
                raise MlflowException.invalid_parameter_value(
                    "Failed to parse the rate limit configuration."
                    "Please make sure limit.calls is a positive number and"
                    "limit.renewal_period is a right granularity"
                )

        return value

    def _to_legacy_route(self) -> "_LegacyRoute":
        return _LegacyRoute(
            name=self.name,
            route_type=self.endpoint_type,
            model=EndpointModelInfo(
                name=self.model.name,
                provider=self.model.provider,
            ),
            route_url=f"{MLFLOW_GATEWAY_ROUTE_BASE}{self.name}{MLFLOW_QUERY_SUFFIX}",
            limit=self.limit,
        )

    def to_endpoint(self) -> "Endpoint":
        from mlflow.deployments.server.config import Endpoint

        return Endpoint(
            name=self.name,
            endpoint_type=self.endpoint_type,
            model=EndpointModelInfo(
                name=self.model.name,
                provider=self.model.provider,
            ),
            endpoint_url=f"{MLFLOW_GATEWAY_ROUTE_BASE}{self.name}{MLFLOW_QUERY_SUFFIX}",
            limit=self.limit,
        )


class RouteDestinationConfig(ConfigModel):
    name: str
    traffic_percentage: int


class TrafficRouteConfig(ConfigModel):
    name: str
    task_type: EndpointType
    destinations: list[RouteDestinationConfig]
    routing_strategy: Literal["TRAFFIC_SPLIT"] = "TRAFFIC_SPLIT"


class EndpointModelInfo(ResponseModel):
    name: str | None = None
    # Use `str` instead of `Provider` enum to allow gateway backends such as Databricks to
    # support new providers without breaking the gateway client.
    provider: str


_ROUTE_EXTRA_SCHEMA = {
    "example": {
        "name": "openai-completions",
        "route_type": "llm/v1/completions",
        "model": {
            "name": "gpt-4o-mini",
            "provider": "openai",
        },
        "route_url": "/gateway/routes/completions/invocations",
    }
}


class _LegacyRoute(ConfigModel):
    name: str
    route_type: str
    model: EndpointModelInfo
    route_url: str
    limit: Limit | None = None

    model_config = ConfigDict(json_schema_extra=_ROUTE_EXTRA_SCHEMA)

    def to_endpoint(self):
        from mlflow.deployments.server.config import Endpoint

        return Endpoint(
            name=self.name,
            endpoint_type=self.route_type,
            model=self.model,
            endpoint_url=self.route_url,
            limit=self.limit,
        )


class GatewayConfig(AliasedConfigModel):
    endpoints: list[EndpointConfig]
    routes: list[TrafficRouteConfig] | None = None


def _load_gateway_config(path: str | Path) -> GatewayConfig:
    """
    Reads the gateway configuration yaml file from the storage location and returns an instance
    of the configuration RouteConfig class
    """
    if isinstance(path, str):
        path = Path(path)
    try:
        configuration = yaml.safe_load(path.read_text())
    except Exception as e:
        raise MlflowException.invalid_parameter_value(
            f"The file at {path} is not a valid yaml file"
        ) from e
    check_configuration_deprecated_fields(configuration)
    check_configuration_route_name_collisions(configuration)
    try:
        return GatewayConfig(**configuration)
    except ValidationError as e:
        raise MlflowException.invalid_parameter_value(
            f"The gateway configuration is invalid: {e}"
        ) from e


def _save_route_config(config: GatewayConfig, path: str | Path) -> None:
    if isinstance(path, str):
        path = Path(path)
    path.write_text(
        yaml.safe_dump(json.loads(json.dumps(config.model_dump(), default=pydantic_encoder)))
    )


def _validate_config(config_path: str) -> GatewayConfig:
    if not os.path.exists(config_path):
        raise MlflowException.invalid_parameter_value(f"{config_path} does not exist")

    try:
        return _load_gateway_config(config_path)
    except Exception as e:
        raise MlflowException.invalid_parameter_value(f"Invalid gateway configuration: {e}") from e
