# Tests for the search-text projection builders used by the skill registry.

from __future__ import annotations

import pytest

from mlflow.store.tracking.skill_registry_search_text import (
    build_agent_plugin_version_search_text,
    build_skill_search_text,
)

# ---------------------------------------------------------------------------
# build_skill_search_text
# ---------------------------------------------------------------------------


def test_skill_search_text_name_only():
    assert build_skill_search_text("code-review") == "code-review"


def test_skill_search_text_name_and_description():
    result = build_skill_search_text("code-review", description="Reviews pull requests")
    assert result == "code-review Reviews pull requests"


def test_skill_search_text_none_description():
    result = build_skill_search_text("code-review", description=None)
    assert result == "code-review"


def test_skill_search_text_empty_description():
    result = build_skill_search_text("code-review", description="")
    assert result == "code-review"


def test_skill_search_text_normalizes_whitespace():
    result = build_skill_search_text("name", description="  extra   spaces  ")
    assert result == "name extra spaces"


# ---------------------------------------------------------------------------
# build_agent_plugin_version_search_text
# ---------------------------------------------------------------------------


def test_agent_plugin_search_text_all_fields():
    result = build_agent_plugin_version_search_text(
        name="my-plugin",
        organization="acme",
        parent_description="A helpful plugin",
        plugin_json={
            "description": "Does things",
            "keywords": ["automation", "deploy"],
            "author": {"name": "Jane Smith"},
        },
    )
    assert result == "my-plugin A helpful plugin acme Does things automation deploy Jane Smith"


def test_agent_plugin_search_text_minimal():
    assert build_agent_plugin_version_search_text(name="my-plugin") == "my-plugin"


def test_agent_plugin_search_text_normalizes_whitespace():
    result = build_agent_plugin_version_search_text(
        name="  my-plugin  ",
        plugin_json={"description": "  lots   of    spaces  "},
    )
    assert result == "my-plugin lots of spaces"


def test_agent_plugin_search_text_excludes_mcp_configuration():
    result = build_agent_plugin_version_search_text(
        name="my-plugin",
        organization="acme",
        plugin_json={
            "description": "Discoverable description",
            "mcpServers": {
                "private-server": {"command": "secret-command", "env": {"TOKEN": "secret"}}
            },
        },
    )
    assert result == "my-plugin acme Discoverable description"


@pytest.mark.parametrize(
    ("plugin_json", "expected"),
    [
        ({"description": "desc"}, "my-plugin desc"),
        ({"keywords": ["k1", "k2"]}, "my-plugin k1 k2"),
        ({"author": {"name": "Bob"}}, "my-plugin Bob"),
        (None, "my-plugin"),
        # A string is not a keyword list; iterating it would add each character.
        ({"keywords": "deploy"}, "my-plugin"),
        ({"keywords": ["deploy", 7]}, "my-plugin deploy 7"),
        ({"author": "Jane"}, "my-plugin"),
        (["not", "a", "dict"], "my-plugin"),
    ],
)
def test_agent_plugin_search_text_handles_partial_or_malformed_manifest(plugin_json, expected):
    assert build_agent_plugin_version_search_text("my-plugin", plugin_json=plugin_json) == expected
