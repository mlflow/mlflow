"""Search-text projection builders for the skill registry.

Each skill and agent-plugin version stores a ``search_text`` column that
concatenates several discovery fields into one value.  A single
``LIKE``/``ILIKE`` on this column matches across all discovery fields without
requiring ``OR`` (which MLflow ``filter_string`` does not support).

These helpers *build* the projection string.  They do **not** persist it —
callers in the concrete search stories handle persistence.
"""

from __future__ import annotations

import re
from typing import Any

_WHITESPACE_RUN = re.compile(r"\s+")


def _normalize(text: str | None) -> str:
    if text is None:
        return ""
    # str() guards against non-string values from untrusted manifest JSON.
    s = str(text)
    return _WHITESPACE_RUN.sub(" ", s).strip() if s else ""


def build_skill_search_text(
    name: str,
    description: str | None = None,
) -> str:
    """Build the ``search_text`` projection for a skill from discovery metadata."""
    parts = [_normalize(name), _normalize(description)]
    return " ".join(part for part in parts if part)


def build_agent_plugin_version_search_text(
    name: str,
    organization: str = "",
    parent_description: str | None = None,
    plugin_json: dict[str, Any] | None = None,
) -> str:
    """Build the ``search_text`` projection for an agent-plugin version.

    Covers name, mutable parent description, organization, and the version's
    manifest description, keywords, and author name.
    """
    manifest = plugin_json if isinstance(plugin_json, dict) else {}
    keywords = manifest.get("keywords")
    author = manifest.get("author")
    parts = [
        _normalize(name),
        _normalize(parent_description),
        _normalize(organization),
        _normalize(manifest.get("description")),
    ]
    if isinstance(keywords, list):
        parts.extend(_normalize(kw) for kw in keywords)
    if isinstance(author, dict):
        parts.append(_normalize(author.get("name")))
    return " ".join(part for part in parts if part)
