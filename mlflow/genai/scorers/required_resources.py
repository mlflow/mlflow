"""Declaration API for the MLflow-managed resources a custom scorer needs at runtime.

Custom ``@scorer`` functions can reference MLflow-managed resources (AI Gateway
endpoints, prompts) in ways the framework cannot reliably infer from their
source. ``required_resources`` lets the author declare those resources
explicitly, once, in the ``@scorer(...)`` decorator. The job execution
framework reads the serialized declarations at job submission time — without
executing scorer code — to mint a least-privilege token scoped to the declared
resources (unioned with inferred dependencies).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from mlflow.exceptions import MlflowException
from mlflow.prompt.constants import PROMPT_NAME_RULE
from mlflow.utils.annotations import experimental

# These type strings must match the RESOURCE_TYPE_* constants in mlflow.server.auth.permissions
# (RESOURCE_TYPE_GATEWAY_ENDPOINT, RESOURCE_TYPE_PROMPT). We can't import them directly:
# mlflow.server.auth pulls in the server stack, which imports mlflow.genai. Alignment is
# enforced by tests/genai/scorers/test_required_resources.py::test_resource_types_match_rbac.
REQUIRED_RESOURCE_TYPES: frozenset[str] = frozenset({"gateway_endpoint", "prompt"})

RequiredResourceType = Literal["gateway_endpoint", "prompt"]

# Gateway endpoint names follow the character class of the Gateway's own
# `is_valid_endpoint_name` (mlflow/gateway/utils.py). That function can't be imported here:
# mlflow.gateway.utils pulls in fastapi and the gateway server stack, while this module must
# stay importable from the tracking store and skinny clients. Alignment is enforced by
# tests/genai/scorers/test_required_resources.py::test_gateway_name_rule_matches_gateway.
_GATEWAY_NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")
# Deliberately not the loaders' prompt-URI parsers (`MlflowClient.parse_prompt_uri` accepts
# aliases; the handler-side `_parse_prompt_uri` tolerates failures): a declaration must pin
# an explicit numeric version so the permission scope it feeds is unambiguous.
_PROMPT_VERSION_PATTERN = re.compile(r"[0-9]+")
_PROMPT_URI_PATTERN = re.compile(r"prompts://?(?P<name>[^/]+)/(?P<version>[^/]+)")


def _normalize_identifier(resource_type: str, identifier: Any, *, where: str) -> str:
    """Validate and canonicalize a declaration identifier.

    Returns the canonical spelling; identifiers are never coerced.
    """
    if not isinstance(identifier, str):
        raise MlflowException.invalid_parameter_value(
            f"{where}: `identifier` must be a string, got {type(identifier).__name__}."
        )
    if resource_type == "gateway_endpoint":
        if identifier in (".", "..") or not _GATEWAY_NAME_PATTERN.fullmatch(identifier):
            raise MlflowException.invalid_parameter_value(
                f"{where}: gateway endpoint identifiers must be a bare endpoint name "
                f"matching [A-Za-z0-9_.-]+ (and not '.' or '..'), got {identifier!r}. "
                "Gateway model URIs and URLs are not accepted; declare the endpoint name."
            )
        return identifier
    # prompt
    match = _PROMPT_URI_PATTERN.fullmatch(identifier)
    if match is None:
        raise MlflowException.invalid_parameter_value(
            f"{where}: prompt identifiers must be 'prompts:/<name>/<version>' with an "
            f"explicitly pinned numeric version, got {identifier!r}."
        )
    name = match.group("name")
    version = match.group("version")
    if name in (".", "..") or not PROMPT_NAME_RULE.fullmatch(name):
        raise MlflowException.invalid_parameter_value(
            f"{where}: the prompt name in {identifier!r} must match [A-Za-z0-9_.-]+ "
            f"(and not be '.' or '..')."
        )
    try:
        version_number = int(version) if _PROMPT_VERSION_PATTERN.fullmatch(version) else 0
    except ValueError as exc:
        raise MlflowException.invalid_parameter_value(
            f"{where}: the prompt version in {identifier!r} is too long to parse."
        ) from exc
    if version_number == 0:
        raise MlflowException.invalid_parameter_value(
            f"{where}: the prompt version in {identifier!r} must be one or more ASCII "
            "digits denoting a nonzero version; aliases such as 'latest' are not accepted."
        )
    # Canonical form: single slash, leading zeros stripped. The double-slash RFC 0002
    # example spelling is accepted as input; the loader's single-slash form is canonical.
    return f"prompts:/{name}/{version_number}"


@experimental(version="3.18.1")
@dataclass(frozen=True)
class RequiredResource:
    """Reference to an MLflow-managed resource a custom scorer needs at runtime.

    Declared once via the ``required_resources`` parameter of
    :func:`mlflow.genai.scorers.scorer` and immutable afterward; to change a
    scorer's declarations, re-author the scorer with ``@scorer(...)`` and
    register it under the same name to create a new version.

    Supported resource types and their identifier forms:

    - ``"gateway_endpoint"``: a bare AI Gateway endpoint name, e.g.
      ``"my-llm-endpoint"``.
    - ``"prompt"``: a prompt URI with an explicitly pinned version, e.g.
      ``"prompts:/tool-grounded/1"``.

    Note: this is intentionally separate from
    :class:`mlflow.models.resources.Resource`. That type declares Databricks
    model-serving infrastructure dependencies for a registered model served on
    Databricks — it requires a ``target_uri``, uses a Databricks-specific
    ``ResourceType`` enum, and has its own serialization format.
    ``RequiredResource`` is a deliberately narrower type whose ``type`` values
    align with MLflow RBAC resource types, used by the job execution
    framework's scoped-token model. See the RFC discussion:
    https://github.com/mlflow/rfcs/pull/2#discussion_r3021753290
    """

    type: RequiredResourceType
    identifier: str

    def __post_init__(self):
        if not isinstance(self.type, str) or self.type not in REQUIRED_RESOURCE_TYPES:
            raise MlflowException.invalid_parameter_value(
                f"RequiredResource `type` must be one of {sorted(REQUIRED_RESOURCE_TYPES)}, "
                f"got {self.type!r}."
            )
        object.__setattr__(
            self,
            "identifier",
            _normalize_identifier(self.type, self.identifier, where="RequiredResource"),
        )

    def to_dict(self) -> dict[str, str]:
        return {"type": self.type, "identifier": self.identifier}


def _canonical(resources: Sequence[RequiredResource]) -> tuple[RequiredResource, ...]:
    # Unique pairs in lexicographic (type, identifier) order, so equivalent declaration
    # sets serialize identically and hash identically regardless of input order.
    return tuple(sorted(set(resources), key=lambda r: (r.type, r.identifier)))


def validate_required_resources(
    value: Any,
) -> tuple[RequiredResource, ...] | None:
    """Validate the ``required_resources`` argument of ``@scorer(...)``.

    Accepts ``None`` or a ``Sequence`` (e.g. list or tuple) of
    ``RequiredResource`` instances. Returns an immutable canonical snapshot —
    sorted, deduplicated — or ``None`` for an empty declaration.
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, Sequence):
        raise MlflowException.invalid_parameter_value(
            "`required_resources` must be a sequence of RequiredResource instances "
            f"(e.g. a list or tuple), got {type(value).__name__}."
        )
    for i, item in enumerate(value):
        if not isinstance(item, RequiredResource):
            raise MlflowException.invalid_parameter_value(
                f"`required_resources[{i}]` must be a RequiredResource instance, "
                f"got {type(item).__name__}."
            )
    return _canonical(value) if value else None


def serialize_required_resources(
    resources: Sequence[RequiredResource] | None,
) -> list[dict[str, str]] | None:
    """Wire form of a declaration set: canonical entries, or ``None`` to omit the field."""
    if not resources:
        return None
    return [r.to_dict() for r in _canonical(resources)]


def parse_required_resources(payload: Any, *, where: str) -> tuple[RequiredResource, ...] | None:
    """Validate the wire value of ``required_resources`` on one serialized scorer node.

    Accepts an absent value (``None``) or a list of ``{"type", "identifier"}``
    entries. Returns the canonical declaration tuple, or ``None`` for no
    declarations. An explicit JSON ``null`` must be rejected by the caller
    before this runs (it is indistinguishable from absence here); malformed
    entries are rejected fail-closed.
    """
    if payload is None:
        return None
    if not isinstance(payload, list):
        raise MlflowException.invalid_parameter_value(
            f"{where}: `required_resources` must be an array of entries, "
            f"got {type(payload).__name__}."
        )
    resources = []
    for i, entry in enumerate(payload):
        entry_where = f"{where}: required_resources[{i}]"
        if not isinstance(entry, dict):
            raise MlflowException.invalid_parameter_value(
                f"{entry_where} must be an object with 'type' and 'identifier' keys, "
                f"got {type(entry).__name__}."
            )
        if set(entry) != {"type", "identifier"}:
            raise MlflowException.invalid_parameter_value(
                f"{entry_where} must have exactly the keys 'type' and 'identifier', "
                f"got {sorted(entry)}."
            )
        resources.append(RequiredResource(type=entry["type"], identifier=entry["identifier"]))
    return _canonical(resources) if resources else None


SCORER_KIND_MARKER_KEYS = (
    "builtin_scorer_class",
    "instructions_judge_pydantic_data",
    "memory_augmented_judge_data",
    "third_party_scorer_data",
    "ensemble_scorer_data",
)


def has_decorator_scorer_markers(
    *,
    call_source: Any,
    call_signature: Any,
    original_func_name: Any,
    other_kind_markers: Sequence[Any],
) -> bool:
    """Whether a scorer node carries valid decorator-scorer markers and no other kind marker.

    Shared by the dict-based tree walker here and ``SerializedScorer.__post_init__`` in
    ``mlflow.genai.scorers.base``.
    """
    if any(marker is not None for marker in other_kind_markers):
        return False
    return all(
        isinstance(value, str) and value.strip()
        for value in (call_source, call_signature, original_func_name)
    )


def _node_is_decorator_scorer(node: dict[str, Any]) -> bool:
    return has_decorator_scorer_markers(
        call_source=node.get("call_source"),
        call_signature=node.get("call_signature"),
        original_func_name=node.get("original_func_name"),
        other_kind_markers=[node.get(key) for key in SCORER_KIND_MARKER_KEYS],
    )


def _parse_node_declarations(
    node: dict[str, Any], *, where: str, is_judge_slot: bool = False
) -> tuple[RequiredResource, ...]:
    """Read and validate one node's ``required_resources`` field, enforcing the kind rules."""
    if "required_resources" in node and node["required_resources"] is None:
        raise MlflowException.invalid_parameter_value(
            f"{where}: `required_resources` must not be null; omit the field or use an "
            "empty array for no declarations."
        )
    payload = node.get("required_resources")
    if payload is None:
        return ()
    resources = parse_required_resources(payload, where=where)
    if resources and (is_judge_slot or not _node_is_decorator_scorer(node)):
        # Judge slots cannot carry declarations in v1 either; fail closed rather than
        # silently ignoring a declaration a submitter believes is in effect.
        raise MlflowException.invalid_parameter_value(
            f"{where}: `required_resources` is only supported on @scorer-decorated "
            "scorers, not built-in, judge, third-party, or ensemble scorers."
        )
    return resources or ()


def extract_required_resources(serialized: dict[str, Any]) -> tuple[RequiredResource, ...]:
    """Read declared resources from one parsed scorer tree without executing scorer code.

    Walks only schema-owned children: ensemble sub-scorers (recursively,
    including nested ensembles) and the memory-augmented judge's ``base_judge``
    slot (which cannot carry declarations). Declarations stay on the decorator
    child that owns them; nothing is hoisted onto an ensemble. The input is
    not mutated, no scorer code is reconstructed, and malformed known child
    containers are rejected rather than skipped. Returns the union of all
    declared resources in canonical order.
    """
    if not isinstance(serialized, dict):
        raise MlflowException.invalid_parameter_value(
            f"serialized scorer must be a dict, got {type(serialized).__name__}."
        )
    collected: set[RequiredResource] = set()
    for node, where, is_judge_slot in _iter_declaration_nodes(serialized, "scorer"):
        collected.update(_parse_node_declarations(node, where=where, is_judge_slot=is_judge_slot))
    return _canonical(collected) if collected else ()


def canonicalize_required_resources(serialized: dict[str, Any]) -> bool:
    """Validate and canonicalize declaration fields in a parsed scorer tree, in place.

    The REST handler validates declarations with ``extract_required_resources``. The SQL
    tracking store calls this helper so stored rows carry the canonical declaration set
    regardless of the spelling the client submitted. Returns
    whether the tree changed. Malformed declarations — including an explicit ``null`` — are
    rejected fail-closed; an empty declaration set has the field removed so it is not
    persisted at all.
    """
    if not isinstance(serialized, dict):
        raise MlflowException.invalid_parameter_value(
            f"serialized scorer must be a dict, got {type(serialized).__name__}."
        )
    changed = False
    for node, where, is_judge_slot in _iter_declaration_nodes(serialized, "scorer"):
        if "required_resources" not in node:
            continue
        resources = _parse_node_declarations(node, where=where, is_judge_slot=is_judge_slot)
        canonical = serialize_required_resources(resources)
        if canonical != node["required_resources"]:
            changed = True
        if canonical is None:
            del node["required_resources"]
        else:
            node["required_resources"] = canonical
    return changed


def _reject_conflicting_kind_markers(node: dict[str, Any], where: str):
    """Fail closed if a node carries markers for more than one scorer kind.

    Mirrors the exactly-one-kind rule ``SerializedScorer.__post_init__`` enforces at
    load time, so registration can't persist a scorer that could never be loaded back.
    """
    present = [
        key for key in ("call_source", *SCORER_KIND_MARKER_KEYS) if node.get(key) is not None
    ]
    if len(present) > 1:
        raise MlflowException.invalid_parameter_value(
            f"{where}: cannot have multiple types of scorer fields present "
            f"simultaneously ({', '.join(present)})."
        )


def _iter_declaration_nodes(node: dict[str, Any], where: str, *, is_judge_slot: bool = False):
    """Yield ``(node, where, is_judge_slot)`` for every schema-owned node of a scorer tree.

    Validates the shape of known child containers (ensemble sub-scorers, the memory-augmented
    judge's ``base_judge``) rather than skipping them, but never walks arbitrary dicts under
    third-party kwargs, judge configuration, or unknown metadata.
    """
    if not isinstance(node, dict):
        raise MlflowException.invalid_parameter_value(
            f"{where} must be an object, got {type(node).__name__}."
        )
    _reject_conflicting_kind_markers(node, where)
    yield node, where, is_judge_slot

    if node.get("ensemble_scorer_data") is not None:
        if is_judge_slot:
            raise MlflowException.invalid_parameter_value(
                f"{where} must be a judge, not an ensemble."
            )
        ensemble_data = node["ensemble_scorer_data"]
        if not isinstance(ensemble_data, dict):
            raise MlflowException.invalid_parameter_value(
                f"{where}: ensemble_scorer_data must be an object, "
                f"got {type(ensemble_data).__name__}."
            )
        sub_scorers = ensemble_data.get("scorers")
        if not isinstance(sub_scorers, list) or not sub_scorers:
            raise MlflowException.invalid_parameter_value(
                f"{where}: ensemble_scorer_data.scorers must be a nonempty array of "
                f"serialized scorers, got {sub_scorers!r}."
            )
        for i, child in enumerate(sub_scorers):
            yield from _iter_declaration_nodes(
                child, where=f"{where}.ensemble_scorer_data.scorers[{i}]"
            )

    if node.get("memory_augmented_judge_data") is not None:
        judge_data = node["memory_augmented_judge_data"]
        if not isinstance(judge_data, dict):
            raise MlflowException.invalid_parameter_value(
                f"{where}: memory_augmented_judge_data must be an object, "
                f"got {type(judge_data).__name__}."
            )
        base_judge = judge_data.get("base_judge")
        if not isinstance(base_judge, dict):
            raise MlflowException.invalid_parameter_value(
                f"{where}: memory_augmented_judge_data.base_judge must be an object, "
                f"got {type(base_judge).__name__}."
            )
        yield from _iter_declaration_nodes(base_judge, f"{where}.base_judge", is_judge_slot=True)
