"""
Artifact locations for skill content stored in MLflow artifact storage.

A ``source_type="mlflow"`` skill version records where its content lives in one of two ways,
and the difference decides who may delete the bytes:

- **Owned upload.** A standalone registration uploads content to a path the server generates,
  ``skills/[@<organization>/]<name>/<token>``, and records it with no ``subpath``. That path
  identifies the owner. A plugin can also reference it, so reclamation waits for the last
  stored reference.
- **Referenced package tree.** A member imported from an MLflow-stored agent plugin records the
  plugin version's tree, ``agent-plugins/[@<organization>/]<name>/<token>``, plus a ``subpath``.
  The Skill version only points into that tree. The tree belongs to the plugin version, may be
  shared by several members, and is reclaimed after the last stored reference only if the
  registry recorded the upload.

Standalone Skill uploads use their recorded identity and token. Package paths additionally
require an ownership record because an import can reference an externally owned tree.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from urllib.parse import urlsplit

from mlflow.entities.skill_source import SkillSourceType
from mlflow.exceptions import MlflowException
from mlflow.genai.skill_content.paths import normalize_subpath
from mlflow.utils.uri import _decode
from mlflow.utils.validation import (
    _validate_agent_plugin_name,
    _validate_organization_name,
    _validate_skill_artifact_path,
    _validate_skill_name,
)
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME, WORKSPACES_DIR_NAME

MLFLOW_ARTIFACTS_URI_PREFIX = "mlflow-artifacts:/"
SKILL_UPLOAD_ROOT = "skills"
AGENT_PLUGIN_UPLOAD_ROOT = "agent-plugins"
_TOKEN_PATTERN = re.compile(r"[0-9a-f]{32}")


def artifact_proxy_root(artifact_path: str) -> str | None:
    """Return the case-insensitive first path component beneath an optional workspace prefix."""
    try:
        decoded = _decode(artifact_path)
    except ValueError:
        # The artifact handler rejects paths that cannot be fully decoded.
        return None
    segments = [segment for segment in decoded.split("/") if segment not in ("", ".")]
    if len(segments) >= 2 and segments[0].lower() == WORKSPACES_DIR_NAME:
        segments = segments[2:]
    return segments[0].lower() if segments else None


def is_registry_upload_namespace(artifact_path: str) -> bool:
    """Whether a proxy path targets a Skill or Agent Plugin upload tree."""
    return artifact_proxy_root(artifact_path) in (SKILL_UPLOAD_ROOT, AGENT_PLUGIN_UPLOAD_ROOT)


def is_skill_upload_namespace(artifact_path: str) -> bool:
    """Whether a proxy path can resolve into the server-owned Skill upload tree."""
    return artifact_proxy_root(artifact_path) == SKILL_UPLOAD_ROOT


def _identity_prefix(root: str, name: str, organization: str) -> str:
    if organization:
        return f"{root}/@{organization}/{name}"
    return f"{root}/{name}"


@dataclass(frozen=True)
class SkillArtifactIdentity:
    """The skill whose uploaded content an artifact path belongs to."""

    organization: str
    name: str


def parse_skill_upload_path(artifact_path: str) -> SkillArtifactIdentity | None:
    """
    The skill identity an artifact path under the upload root belongs to, or ``None``.

    Accepts a token path, anything beneath it, and the ancestor paths a listing can address
    (``skills``, ``skills/@<organization>``, ``skills/[@<organization>/]<name>``), so a
    permission check on any artifact request for skill content can resolve the skill to
    check. ``skills`` alone and ``skills/@<organization>`` alone name no single skill and
    return ``None``, as does anything outside the upload root or with a malformed identity.

    The path is resolved the way the artifact handlers will serve it: percent-escapes are
    decoded repeatedly, as ``validate_path_is_safe`` does, so an encoded segment cannot hide
    from the check, and any ``..``, ``.`` or empty segment fails closed instead of resolving
    past it to the identity the path started with.
    """
    if not isinstance(artifact_path, str):
        return None
    try:
        artifact_path = _decode(artifact_path)
    except ValueError:
        return None
    segments = artifact_path.strip("/").split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        return None
    if segments[0] != SKILL_UPLOAD_ROOT:
        return None
    rest = segments[1:]
    organization = ""
    if rest and rest[0].startswith("@"):
        organization = rest[0][1:]
        rest = rest[1:]
        if not organization:
            return None
    if not rest or not rest[0]:
        return None
    name = rest[0]
    try:
        _validate_skill_name(name)
        _validate_organization_name(organization)
    except MlflowException:
        return None
    return SkillArtifactIdentity(organization=organization, name=name)


def new_skill_upload_path(name: str, organization: str = "") -> str:
    """
    A fresh artifact path for one upload of skill ``name``.

    The trailing token is random and generated per call, so no two uploads share a path: not
    concurrent registrations of the same skill, not a version number reused after a hard
    delete, and not the residue of an upload that failed before its row was committed.
    """
    _validate_skill_name(name)
    _validate_organization_name(organization)
    return f"{_identity_prefix(SKILL_UPLOAD_ROOT, name, organization)}/{uuid.uuid4().hex}"


def to_artifact_uri(artifact_path: str) -> str:
    return f"{MLFLOW_ARTIFACTS_URI_PREFIX}{artifact_path}"


def new_agent_plugin_upload_path(name: str, organization: str = "") -> str:
    """Allocate a separate package tree for each import attempt, including retries."""
    _validate_agent_plugin_name(name)
    _validate_organization_name(organization)
    return f"{_identity_prefix(AGENT_PLUGIN_UPLOAD_ROOT, name, organization)}/{uuid.uuid4().hex}"


def registry_upload_root(
    source_type: str | None,
    source: str | None,
    subpath: str | None = None,
    *,
    workspace: str = DEFAULT_WORKSPACE_NAME,
) -> str | None:
    """Identify the upload containing the directory selected by a stored source and subpath."""
    if (
        source_type != SkillSourceType.MLFLOW.value
        or not source
        or not source.startswith(MLFLOW_ARTIFACTS_URI_PREFIX)
    ):
        return None
    try:
        prefix = normalize_subpath(subpath)
    except MlflowException:
        # Older rows may have an invalid subpath. Still retain a tree named by the source itself.
        prefix = None
    try:
        uri = urlsplit(source)
        if uri.netloc:
            return None
        path = _decode(re.sub(r"//+", "/", uri.path)).strip("/")
        parts = path.split("/") if path else []
        if prefix:
            parts.extend(_decode(prefix).split("/"))
        # Named workspaces expose their upload tree through either spelling. The default
        # workspace serves unprefixed uploads at the legacy root.
        if (
            workspace != DEFAULT_WORKSPACE_NAME
            and len(parts) >= 2
            and parts[0].lower() == WORKSPACES_DIR_NAME
            and parts[1] == workspace
        ):
            parts = parts[2:]
    except ValueError:
        return None
    if len(parts) < 3 or (root := parts.pop(0)) not in (
        AGENT_PLUGIN_UPLOAD_ROOT,
        SKILL_UPLOAD_ROOT,
    ):
        return None
    if parts[0].startswith("@"):
        organization = parts.pop(0)[1:]
        if not organization:
            return None
    else:
        organization = ""
    if len(parts) < 2 or not _TOKEN_PATTERN.fullmatch(parts[1]):
        return None
    name, token = parts[:2]
    try:
        if root == SKILL_UPLOAD_ROOT:
            _validate_skill_name(name)
        else:
            _validate_agent_plugin_name(name)
        _validate_organization_name(organization)
    except MlflowException:
        return None
    return f"{_identity_prefix(root, name, organization)}/{token}"


def artifact_path_from_uri(source: str) -> str | None:
    """The path inside MLflow artifact storage named by ``source``, or ``None`` if it is not one."""
    if not isinstance(source, str) or not source.startswith(MLFLOW_ARTIFACTS_URI_PREFIX):
        return None
    return source.removeprefix(MLFLOW_ARTIFACTS_URI_PREFIX).strip("/") or None


def owned_skill_upload_path(
    *,
    name: str,
    organization: str,
    source_type: str | None,
    source: str | None,
    subpath: str | None,
) -> str | None:
    """
    The artifact path a skill version owns, or ``None`` when it owns nothing.

    Only the exact form written by the upload flow qualifies: an ``mlflow`` source with no
    ``subpath`` whose path is this identity's upload prefix followed by one token segment.
    Everything else (external pointers, references into an existing tree, another identity's
    prefix, a shorter or longer path) is not owned, so it is never scheduled for cleanup.
    """
    if source_type != SkillSourceType.MLFLOW.value or subpath is not None:
        return None
    if (path := artifact_path_from_uri(source)) is None:
        return None
    prefix = _identity_prefix(SKILL_UPLOAD_ROOT, name, organization)
    head, _, token = path.rpartition("/")
    if head != prefix or _TOKEN_PATTERN.fullmatch(token) is None:
        return None
    return path


def validate_agent_plugin_upload_source(source: str | None) -> str:
    """Keep references to a registry-owned package on its upload root for retention checks."""
    if (path := artifact_path_from_uri(source)) is None:
        raise MlflowException.invalid_parameter_value(
            f"A referenced MLflow source must be an '{MLFLOW_ARTIFACTS_URI_PREFIX}' URI, "
            f"got {source!r}."
        )
    _validate_skill_artifact_path(path)
    segments = path.split("/")
    if segments[0] != AGENT_PLUGIN_UPLOAD_ROOT:
        raise MlflowException.invalid_parameter_value(
            f"A referenced MLflow source must point into '{AGENT_PLUGIN_UPLOAD_ROOT}/', "
            f"got {source!r}."
        )
    match segments[1:]:
        case [organization, name, token] if organization.startswith("@"):
            organization = organization.removeprefix("@")
            _validate_organization_name(organization)
            if not organization:
                raise MlflowException.invalid_parameter_value(
                    f"Referenced MLflow source {source!r} has an empty organization segment."
                )
        case [name, token] if not name.startswith("@"):
            pass
        case _:
            raise MlflowException.invalid_parameter_value(
                f"Referenced MLflow source {source!r} must have the form "
                f"'{MLFLOW_ARTIFACTS_URI_PREFIX}{AGENT_PLUGIN_UPLOAD_ROOT}/"
                "[@<organization>/]<name>/<token>'. Select inner directories with 'subpath'."
            )
    _validate_agent_plugin_name(name)
    if _TOKEN_PATTERN.fullmatch(token) is None:
        raise MlflowException.invalid_parameter_value(
            f"Referenced MLflow source {source!r} does not end in a valid upload token."
        )
    return to_artifact_uri(path)


def validate_referenced_mlflow_source(source: str | None, subpath: str | None) -> tuple[str, str]:
    """
    Validate a Skill reference into an MLflow-stored agent plugin package tree.

    The returned source and subpath are canonical values for persistence. Shared package
    ownership is tracked separately from standalone Skill uploads.
    """
    canonical_source = validate_agent_plugin_upload_source(source)
    if (normalized_subpath := normalize_subpath(subpath)) is None:
        raise MlflowException.invalid_parameter_value(
            "A referenced MLflow source requires a 'subpath' locating the Skill inside the "
            "package tree."
        )
    return canonical_source, normalized_subpath
