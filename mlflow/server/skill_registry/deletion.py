from __future__ import annotations

import logging

from mlflow.server.skill_registry.artifacts import (
    delete_artifact_tree_best_effort,
    is_serving_artifacts,
)

_logger = logging.getLogger(__name__)


def delete_skill(name: str, organization: str = "") -> None:
    """
    Hard-delete a skill and reclaim the artifact content its versions owned.

    The store captures the owned artifact paths and commits the row
    deletion in one transaction. Only after that commit are the captured paths deleted, each
    one best-effort: a cleanup failure is logged and never restores rows or fails the delete.
    A registry-owned package is reclaimed only after its last stored reference disappears.
    """
    from mlflow.server.handlers import _get_tracking_store

    owned_paths = _get_tracking_store().delete_skill_and_collect_artifacts(name, organization)
    _cleanup_paths("Skill", name, owned_paths)


def delete_agent_plugin(name: str, organization: str = "", *, cascade: bool = False) -> None:
    """Hard-delete a plugin and clean up released artifacts after the transaction commits."""
    from mlflow.server.handlers import _get_tracking_store

    paths = _get_tracking_store().delete_agent_plugin_and_collect_artifacts(
        name, organization, cascade=cascade
    )
    _cleanup_paths("Agent plugin", name, paths)


def _cleanup_paths(kind: str, name: str, owned_paths: list[str]) -> None:
    if not owned_paths:
        return
    if not is_serving_artifacts():
        _logger.warning(
            "%s '%s' owned %d artifact path(s) but this server does not serve artifacts, so "
            "they were left in place: %s",
            kind,
            name,
            len(owned_paths),
            ", ".join(owned_paths),
        )
        return
    for path in owned_paths:
        delete_artifact_tree_best_effort(path)
