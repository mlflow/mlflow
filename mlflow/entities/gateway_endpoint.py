from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from mlflow.entities._mlflow_object import _MlflowObject
from mlflow.protos.service_pb2 import FallbackConfig as ProtoFallbackConfig
from mlflow.protos.service_pb2 import FallbackStrategy as ProtoFallbackStrategy
from mlflow.protos.service_pb2 import (
    GatewayEndpoint as ProtoGatewayEndpoint,
)
from mlflow.protos.service_pb2 import (
    GatewayEndpointBinding as ProtoGatewayEndpointBinding,
)
from mlflow.protos.service_pb2 import (
    GatewayEndpointModelConfig as ProtoGatewayEndpointModelConfig,
)
from mlflow.protos.service_pb2 import (
    GatewayEndpointModelMapping as ProtoGatewayEndpointModelMapping,
)
from mlflow.protos.service_pb2 import (
    GatewayModelDefinition as ProtoGatewayModelDefinition,
)
from mlflow.protos.service_pb2 import GatewayModelLinkageType as ProtoGatewayModelLinkageType
from mlflow.protos.service_pb2 import RoutingAttribute as ProtoRoutingAttribute
from mlflow.protos.service_pb2 import RoutingCondition as ProtoRoutingCondition
from mlflow.protos.service_pb2 import RoutingConfig as ProtoRoutingConfig
from mlflow.protos.service_pb2 import RoutingOperator as ProtoRoutingOperator
from mlflow.protos.service_pb2 import RoutingRule as ProtoRoutingRule
from mlflow.protos.service_pb2 import RoutingStrategy as ProtoRoutingStrategy
from mlflow.utils.workspace_utils import resolve_entity_workspace_name


class GatewayResourceType(str, Enum):
    """Valid MLflow resource types that can use gateway endpoints."""

    SCORER = "scorer"


class RoutingStrategy(str, Enum):
    """Routing strategy for gateway endpoints."""

    REQUEST_BASED_TRAFFIC_SPLIT = "REQUEST_BASED_TRAFFIC_SPLIT"
    RULE_BASED = "RULE_BASED"

    @classmethod
    def from_proto(cls, proto: ProtoRoutingStrategy) -> "RoutingStrategy":
        try:
            return cls(ProtoRoutingStrategy.Name(proto))
        except ValueError:
            # unspecified in proto is treated as None
            return None

    def to_proto(self) -> ProtoRoutingStrategy:
        return ProtoRoutingStrategy.Value(self.value)


class FallbackStrategy(str, Enum):
    """Fallback strategy for routing."""

    SEQUENTIAL = "SEQUENTIAL"

    @classmethod
    def from_proto(cls, proto: ProtoFallbackStrategy) -> "FallbackStrategy":
        try:
            return cls(ProtoFallbackStrategy.Name(proto))
        except ValueError:
            # unspecified in proto is treated as None
            return None

    def to_proto(self) -> ProtoFallbackStrategy:
        return ProtoFallbackStrategy.Value(self.value)


class GatewayModelLinkageType(str, Enum):
    """Type of linkage between endpoint and model definition."""

    PRIMARY = "PRIMARY"
    FALLBACK = "FALLBACK"

    @classmethod
    def from_proto(cls, proto: ProtoGatewayModelLinkageType) -> "GatewayModelLinkageType":
        try:
            return cls(ProtoGatewayModelLinkageType.Name(proto))
        except ValueError:
            # unspecified in proto is treated as None
            return None

    def to_proto(self) -> ProtoGatewayModelLinkageType:
        return ProtoGatewayModelLinkageType.Value(self.value)


class RoutingAttribute(str, Enum):
    """Request attribute evaluated by a rule-based routing condition."""

    ESTIMATED_INPUT_TOKENS = "ESTIMATED_INPUT_TOKENS"
    MESSAGE_COUNT = "MESSAGE_COUNT"
    MAX_OUTPUT_TOKENS = "MAX_OUTPUT_TOKENS"
    HAS_TOOLS = "HAS_TOOLS"
    HAS_IMAGES = "HAS_IMAGES"
    RESPONSE_FORMAT = "RESPONSE_FORMAT"
    STREAM = "STREAM"
    LAST_USER_MESSAGE = "LAST_USER_MESSAGE"

    @classmethod
    def from_proto(cls, proto: ProtoRoutingAttribute) -> "RoutingAttribute | None":
        try:
            return cls(ProtoRoutingAttribute.Name(proto))
        except ValueError:
            return None

    def to_proto(self) -> ProtoRoutingAttribute:
        return ProtoRoutingAttribute.Value(self.value)


class RoutingOperator(str, Enum):
    """Comparison operator of a rule-based routing condition."""

    EQ = "EQ"
    NE = "NE"
    GT = "GT"
    GTE = "GTE"
    LT = "LT"
    LTE = "LTE"
    IN = "IN"
    NOT_IN = "NOT_IN"
    CONTAINS_ANY = "CONTAINS_ANY"

    @classmethod
    def from_proto(cls, proto: ProtoRoutingOperator) -> "RoutingOperator | None":
        try:
            return cls(ProtoRoutingOperator.Name(proto))
        except ValueError:
            return None

    def to_proto(self) -> ProtoRoutingOperator:
        return ProtoRoutingOperator.Value(self.value)


@dataclass
class RoutingCondition(_MlflowObject):
    """
    A comparison between a request attribute and a value.

    Exactly one value field is used, depending on the attribute type and operator:
    ``number_value`` for numeric attributes, ``bool_value`` for boolean attributes,
    ``string_value`` for ``EQ``/``NE`` on string attributes, and ``string_values``
    for ``IN``, ``NOT_IN`` and ``CONTAINS_ANY``.

    Args:
        attribute: The request attribute to evaluate.
        operator: The comparison operator.
        number_value: Value for numeric comparisons.
        bool_value: Value for boolean comparisons.
        string_value: Value for string equality comparisons.
        string_values: Values for ``IN``, ``NOT_IN`` and ``CONTAINS_ANY``.
    """

    attribute: RoutingAttribute | None
    operator: RoutingOperator | None
    number_value: float | None = None
    bool_value: bool | None = None
    string_value: str | None = None
    string_values: list[str] | None = None

    def __post_init__(self):
        # Unset values are kept as None so validation can report them as a bad request.
        if self.attribute is not None:
            self.attribute = RoutingAttribute(self.attribute)
        if self.operator is not None:
            self.operator = RoutingOperator(self.operator)

    def to_proto(self) -> ProtoRoutingCondition:
        proto = ProtoRoutingCondition()
        if self.attribute is not None:
            proto.attribute = self.attribute.to_proto()
        if self.operator is not None:
            proto.operator = self.operator.to_proto()
        if self.number_value is not None:
            proto.number_value = self.number_value
        if self.bool_value is not None:
            proto.bool_value = self.bool_value
        if self.string_value is not None:
            proto.string_value = self.string_value
        if self.string_values is not None:
            proto.string_values.extend(self.string_values)
        return proto

    @classmethod
    def from_proto(cls, proto: ProtoRoutingCondition) -> "RoutingCondition":
        return cls(
            attribute=RoutingAttribute.from_proto(proto.attribute),
            operator=RoutingOperator.from_proto(proto.operator),
            number_value=proto.number_value if proto.HasField("number_value") else None,
            bool_value=proto.bool_value if proto.HasField("bool_value") else None,
            string_value=proto.string_value if proto.HasField("string_value") else None,
            string_values=list(proto.string_values) or None,
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "attribute": self.attribute.value if self.attribute else None,
            "operator": self.operator.value if self.operator else None,
        }
        for key in ("number_value", "bool_value", "string_value", "string_values"):
            if (value := getattr(self, key)) is not None:
                data[key] = value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoutingCondition":
        return cls(**data)


@dataclass
class RoutingRule(_MlflowObject):
    """
    A rule that routes requests matching all of its conditions to a routing group.

    Args:
        conditions: Conditions that must all hold for the rule to match.
        route_to: Name of the routing group that matching requests are sent to.
        name: Optional rule name, recorded on traces when the rule matches.
    """

    conditions: list[RoutingCondition]
    route_to: str
    name: str | None = None

    def to_proto(self) -> ProtoRoutingRule:
        proto = ProtoRoutingRule()
        if self.name is not None:
            proto.name = self.name
        proto.conditions.extend([c.to_proto() for c in self.conditions])
        proto.route_to = self.route_to
        return proto

    @classmethod
    def from_proto(cls, proto: ProtoRoutingRule) -> "RoutingRule":
        return cls(
            conditions=[RoutingCondition.from_proto(c) for c in proto.conditions],
            route_to=proto.route_to,
            name=proto.name if proto.HasField("name") else None,
        )

    def to_dict(self) -> dict[str, Any]:
        data = {"conditions": [c.to_dict() for c in self.conditions], "route_to": self.route_to}
        if self.name is not None:
            data["name"] = self.name
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoutingRule":
        return cls(
            conditions=[RoutingCondition.from_dict(c) for c in data["conditions"]],
            route_to=data["route_to"],
            name=data.get("name"),
        )


@dataclass
class RoutingConfig(_MlflowObject):
    """
    Configuration for the ``RULE_BASED`` routing strategy.

    Rules are evaluated in order and the first matching rule picks the routing group.
    Requests that match no rule are sent to ``default_group``.

    Args:
        default_group: Routing group used when no rule matches.
        rules: Ordered list of routing rules.
    """

    default_group: str
    rules: list[RoutingRule] = field(default_factory=list)

    def to_proto(self) -> ProtoRoutingConfig:
        proto = ProtoRoutingConfig()
        proto.rules.extend([r.to_proto() for r in self.rules])
        proto.default_group = self.default_group
        return proto

    @classmethod
    def from_proto(cls, proto: ProtoRoutingConfig) -> "RoutingConfig":
        return cls(
            default_group=proto.default_group,
            rules=[RoutingRule.from_proto(r) for r in proto.rules],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_group": self.default_group,
            "rules": [r.to_dict() for r in self.rules],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoutingConfig":
        return cls(
            default_group=data["default_group"],
            rules=[RoutingRule.from_dict(r) for r in data.get("rules", [])],
        )


@dataclass
class FallbackConfig(_MlflowObject):
    """
    Configuration for fallback routing strategy.

    Defines how requests should be routed across multiple models when using
    fallback routing. Fallback models are defined via GatewayEndpointModelMapping
    with linkage_type=FALLBACK and ordered by fallback_order.

    Args:
        strategy: The fallback strategy to use (e.g., FallbackStrategy.SEQUENTIAL).
        max_attempts: Maximum number of fallback models to try (None = try all).
    """

    strategy: FallbackStrategy | None = None
    max_attempts: int | None = None

    def to_proto(self) -> ProtoFallbackConfig:
        proto = ProtoFallbackConfig()
        if self.strategy is not None:
            proto.strategy = self.strategy.to_proto()
        if self.max_attempts is not None:
            proto.max_attempts = self.max_attempts
        return proto

    @classmethod
    def from_proto(cls, proto: ProtoFallbackConfig) -> "FallbackConfig":
        strategy = (
            FallbackStrategy.from_proto(proto.strategy) if proto.HasField("strategy") else None
        )
        return cls(
            strategy=strategy,
            max_attempts=proto.max_attempts if proto.HasField("max_attempts") else None,
        )


@dataclass
class GatewayEndpointModelConfig(_MlflowObject):
    """
    Configuration for a model attached to an endpoint.

    This structured object combines all configuration needed to attach a model
    to an endpoint, including the model definition ID, linkage type, weight,
    and fallback order.

    Args:
        model_definition_id: ID of the model definition to attach.
        linkage_type: Type of linkage (PRIMARY or FALLBACK).
        weight: Finite, non-negative routing weight (default 1.0). Traffic-split endpoints
            require at least one primary model with a positive weight.
        fallback_order: Order for fallback attempts (only for FALLBACK linkages, None for PRIMARY).
        routing_group: Routing group of a PRIMARY model on a ``RULE_BASED`` endpoint.
    """

    model_definition_id: str
    linkage_type: GatewayModelLinkageType
    weight: float = 1.0
    fallback_order: int | None = None
    routing_group: str | None = None

    def to_proto(self) -> ProtoGatewayEndpointModelConfig:
        proto = ProtoGatewayEndpointModelConfig()
        proto.model_definition_id = self.model_definition_id
        proto.linkage_type = self.linkage_type.to_proto()
        proto.weight = self.weight
        if self.fallback_order is not None:
            proto.fallback_order = self.fallback_order
        if self.routing_group is not None:
            proto.routing_group = self.routing_group
        return proto

    @classmethod
    def from_proto(cls, proto: ProtoGatewayEndpointModelConfig) -> "GatewayEndpointModelConfig":
        return cls(
            model_definition_id=proto.model_definition_id,
            linkage_type=GatewayModelLinkageType.from_proto(proto.linkage_type),
            weight=proto.weight if proto.HasField("weight") else 1.0,
            fallback_order=proto.fallback_order if proto.HasField("fallback_order") else None,
            routing_group=proto.routing_group if proto.HasField("routing_group") else None,
        )


@dataclass
class GatewayModelDefinition(_MlflowObject):
    """
    Represents a reusable LLM model configuration.

    Model definitions can be shared across multiple endpoints, enabling
    centralized management of model configurations and API credentials.

    Args:
        model_definition_id: Unique identifier for this model definition.
        name: User-friendly name for identification and reuse.
        secret_id: ID of the secret containing authentication credentials (None if orphaned).
        secret_name: Name of the secret for display/reference purposes (None if orphaned).
        provider: LLM provider (e.g., "openai", "anthropic", "cohere", "bedrock").
        model_name: Provider-specific model identifier (e.g., "gpt-4o", "claude-3-5-sonnet").
        created_at: Timestamp (milliseconds) when the model definition was created.
        last_updated_at: Timestamp (milliseconds) when the model definition was last updated.
        created_by: User ID who created the model definition.
        last_updated_by: User ID who last updated the model definition.
        workspace: Workspace that owns the model definition.
    """

    model_definition_id: str
    name: str
    secret_id: str | None
    secret_name: str | None
    provider: str
    model_name: str
    created_at: int
    last_updated_at: int
    created_by: str | None = None
    last_updated_by: str | None = None
    workspace: str | None = None

    def __post_init__(self):
        self.workspace = resolve_entity_workspace_name(self.workspace)

    def to_proto(self):
        proto = ProtoGatewayModelDefinition()
        proto.model_definition_id = self.model_definition_id
        proto.name = self.name
        if self.secret_id is not None:
            proto.secret_id = self.secret_id
        if self.secret_name is not None:
            proto.secret_name = self.secret_name
        proto.provider = self.provider
        proto.model_name = self.model_name
        proto.created_at = self.created_at
        proto.last_updated_at = self.last_updated_at
        if self.created_by is not None:
            proto.created_by = self.created_by
        if self.last_updated_by is not None:
            proto.last_updated_by = self.last_updated_by
        return proto

    @classmethod
    def from_proto(cls, proto):
        return cls(
            model_definition_id=proto.model_definition_id,
            name=proto.name,
            secret_id=proto.secret_id or None,
            secret_name=proto.secret_name or None,
            provider=proto.provider,
            model_name=proto.model_name,
            created_at=proto.created_at,
            last_updated_at=proto.last_updated_at,
            created_by=proto.created_by or None,
            last_updated_by=proto.last_updated_by or None,
        )


@dataclass
class GatewayEndpointModelMapping(_MlflowObject):
    """
    Represents a mapping between an endpoint and a model definition.

    This is a junction entity that links endpoints to model definitions,
    enabling many-to-many relationships and traffic routing configuration.

    Args:
        mapping_id: Unique identifier for this mapping.
        endpoint_id: ID of the endpoint.
        model_definition_id: ID of the model definition.
        model_definition: The full model definition (populated via JOIN).
        weight: Routing weight for traffic distribution (default 1).
        linkage_type: Type of linkage (PRIMARY or FALLBACK).
        fallback_order: Zero-indexed order for fallback attempts (only for FALLBACK linkages)
        created_at: Timestamp (milliseconds) when the mapping was created.
        created_by: User ID who created the mapping.
        routing_group: Routing group of a PRIMARY model on a ``RULE_BASED`` endpoint.
    """

    mapping_id: str
    endpoint_id: str
    model_definition_id: str
    model_definition: GatewayModelDefinition | None
    weight: float
    linkage_type: GatewayModelLinkageType
    fallback_order: int | None
    created_at: int
    created_by: str | None = None
    routing_group: str | None = None

    def to_proto(self):
        proto = ProtoGatewayEndpointModelMapping()
        proto.mapping_id = self.mapping_id
        proto.endpoint_id = self.endpoint_id
        proto.model_definition_id = self.model_definition_id
        if self.model_definition is not None:
            proto.model_definition.CopyFrom(self.model_definition.to_proto())
        proto.weight = self.weight
        proto.linkage_type = self.linkage_type.to_proto()
        if self.fallback_order is not None:
            proto.fallback_order = self.fallback_order
        proto.created_at = self.created_at
        if self.created_by is not None:
            proto.created_by = self.created_by
        if self.routing_group is not None:
            proto.routing_group = self.routing_group
        return proto

    @classmethod
    def from_proto(cls, proto):
        model_def = None
        if proto.HasField("model_definition"):
            model_def = GatewayModelDefinition.from_proto(proto.model_definition)
        return cls(
            mapping_id=proto.mapping_id,
            endpoint_id=proto.endpoint_id,
            model_definition_id=proto.model_definition_id,
            model_definition=model_def,
            weight=proto.weight,
            linkage_type=GatewayModelLinkageType.from_proto(proto.linkage_type),
            fallback_order=proto.fallback_order if proto.HasField("fallback_order") else None,
            created_at=proto.created_at,
            created_by=proto.created_by or None,
            routing_group=proto.routing_group if proto.HasField("routing_group") else None,
        )


@dataclass
class GatewayEndpointTag(_MlflowObject):
    """
    Represents a tag (key-value pair) associated with a gateway endpoint.

    Tags are used for categorization, filtering, and metadata storage for endpoints.

    Args:
        key: Tag key (max 250 characters).
        value: Tag value (max 5000 characters, can be None).
    """

    key: str
    value: str | None

    def to_proto(self):
        from mlflow.protos.service_pb2 import GatewayEndpointTag as ProtoGatewayEndpointTag

        proto = ProtoGatewayEndpointTag()
        proto.key = self.key
        if self.value is not None:
            proto.value = self.value
        return proto

    @classmethod
    def from_proto(cls, proto):
        return cls(
            key=proto.key,
            value=proto.value or None,
        )


@dataclass
class GatewayEndpoint(_MlflowObject):
    """
    Represents an LLM gateway endpoint with its associated model configurations.

    Args:
        endpoint_id: Unique identifier for this endpoint.
        name: User-friendly name for the endpoint (optional).
        created_at: Timestamp (milliseconds) when the endpoint was created.
        last_updated_at: Timestamp (milliseconds) when the endpoint was last updated.
        model_mappings: List of model mappings bound to this endpoint.
        tags: List of tags associated with this endpoint.
        created_by: User ID who created the endpoint.
        last_updated_by: User ID who last updated the endpoint.
        routing_strategy: Routing strategy for the endpoint (e.g., "FALLBACK").
        fallback_config: Fallback configuration entity (if routing_strategy is FALLBACK).
        routing_config: Rule-based routing configuration (if routing_strategy is RULE_BASED).
        experiment_id: ID of the MLflow experiment where traces for this endpoint are logged.
        usage_tracking: Whether usage tracking is enabled for this endpoint.
        exclude_content: Whether request/response content is excluded from traces.
            When True, prompts, messages, and model responses are redacted from
            traces while usage metadata (token counts, latency, status) is kept.
            Calls that guardrails make to other gateway endpoints (``gateway:/`` judge
            models, sanitization action endpoints) follow those endpoints' own setting.
        workspace: Workspace that owns the endpoint.
    """

    endpoint_id: str
    name: str | None
    created_at: int
    last_updated_at: int
    model_mappings: list[GatewayEndpointModelMapping] = field(default_factory=list)
    tags: list["GatewayEndpointTag"] = field(default_factory=list)
    created_by: str | None = None
    last_updated_by: str | None = None
    routing_strategy: RoutingStrategy | None = None
    fallback_config: FallbackConfig | None = None
    experiment_id: str | None = None
    usage_tracking: bool = True
    exclude_content: bool = False
    workspace: str | None = None
    routing_config: RoutingConfig | None = None

    def __post_init__(self):
        self.workspace = resolve_entity_workspace_name(self.workspace)

    def to_proto(self):
        proto = ProtoGatewayEndpoint()
        proto.endpoint_id = self.endpoint_id
        proto.name = self.name or ""
        proto.created_at = self.created_at
        proto.last_updated_at = self.last_updated_at
        proto.model_mappings.extend([m.to_proto() for m in self.model_mappings])
        proto.tags.extend([t.to_proto() for t in self.tags])
        proto.created_by = self.created_by or ""
        proto.last_updated_by = self.last_updated_by or ""

        if self.routing_strategy:
            proto.routing_strategy = ProtoRoutingStrategy.Value(self.routing_strategy.value)

        if self.fallback_config:
            proto.fallback_config.CopyFrom(self.fallback_config.to_proto())

        if self.routing_config:
            proto.routing_config.CopyFrom(self.routing_config.to_proto())

        if self.experiment_id is not None:
            proto.experiment_id = self.experiment_id

        proto.usage_tracking = self.usage_tracking
        proto.exclude_content = self.exclude_content

        return proto

    @classmethod
    def from_proto(cls, proto):
        routing_strategy = None
        if proto.HasField("routing_strategy"):
            strategy_name = ProtoRoutingStrategy.Name(proto.routing_strategy)
            routing_strategy = RoutingStrategy(strategy_name)

        fallback_config = None
        if proto.HasField("fallback_config"):
            fallback_config = FallbackConfig.from_proto(proto.fallback_config)

        routing_config = None
        if proto.HasField("routing_config"):
            routing_config = RoutingConfig.from_proto(proto.routing_config)

        experiment_id = None
        if proto.HasField("experiment_id"):
            experiment_id = proto.experiment_id or None

        usage_tracking = proto.usage_tracking if proto.HasField("usage_tracking") else True

        return cls(
            endpoint_id=proto.endpoint_id,
            name=proto.name or None,
            created_at=proto.created_at,
            last_updated_at=proto.last_updated_at,
            model_mappings=[
                GatewayEndpointModelMapping.from_proto(m) for m in proto.model_mappings
            ],
            tags=[GatewayEndpointTag.from_proto(t) for t in proto.tags],
            created_by=proto.created_by or None,
            last_updated_by=proto.last_updated_by or None,
            routing_strategy=routing_strategy,
            fallback_config=fallback_config,
            experiment_id=experiment_id,
            usage_tracking=usage_tracking,
            exclude_content=proto.exclude_content,
            routing_config=routing_config,
        )


@dataclass
class GatewayEndpointBinding(_MlflowObject):
    """
    Represents a binding between an endpoint and an MLflow resource.

    Bindings track which MLflow resources (e.g., scorer jobs) are configured to use
    which endpoints. The composite key (endpoint_id, resource_type, resource_id) uniquely
    identifies each binding.

    Args:
        endpoint_id: ID of the endpoint this binding references.
        resource_type: Type of MLflow resource (e.g., "scorer").
        resource_id: ID of the specific resource instance.
        created_at: Timestamp (milliseconds) when the binding was created.
        last_updated_at: Timestamp (milliseconds) when the binding was last updated.
        created_by: User ID who created the binding.
        last_updated_by: User ID who last updated the binding.
        display_name: Human-readable display name for the resource (e.g., scorer name).
    """

    endpoint_id: str
    resource_type: GatewayResourceType
    resource_id: str
    created_at: int
    last_updated_at: int
    created_by: str | None = None
    last_updated_by: str | None = None
    display_name: str | None = None

    def to_proto(self):
        proto = ProtoGatewayEndpointBinding()
        proto.endpoint_id = self.endpoint_id
        proto.resource_type = self.resource_type.value
        proto.resource_id = self.resource_id
        proto.created_at = self.created_at
        proto.last_updated_at = self.last_updated_at
        if self.created_by is not None:
            proto.created_by = self.created_by
        if self.last_updated_by is not None:
            proto.last_updated_by = self.last_updated_by
        if self.display_name is not None:
            proto.display_name = self.display_name
        return proto

    @classmethod
    def from_proto(cls, proto):
        return cls(
            endpoint_id=proto.endpoint_id,
            resource_type=GatewayResourceType(proto.resource_type),
            resource_id=proto.resource_id,
            created_at=proto.created_at,
            last_updated_at=proto.last_updated_at,
            created_by=proto.created_by or None,
            last_updated_by=proto.last_updated_by or None,
            display_name=proto.display_name or None,
        )
