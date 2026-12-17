# Tests for the query-bound pagination token and max_results validation
# used by the skill registry search helpers.

from __future__ import annotations

import base64
import json

import pytest

from mlflow.exceptions import MlflowException
from mlflow.store.tracking.skill_registry_pagination import (
    SkillRegistryPaginationToken,
    validate_max_results,
)

# ---------------------------------------------------------------------------
# Token encode / decode roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filter_string", "order_by", "offset", "query_scope"),
    [
        (None, None, 0, "skills"),
        ("name LIKE '%review%'", ["name ASC"], 100, "skills"),
        ("status = 'active'", ["creation_timestamp DESC"], 200, "skill_versions:acme/code-review"),
        (None, None, 0, "agent_plugins"),
        ("member_name = 'review'", None, 50, "agent_plugin_versions:acme/my-plugin"),
        (None, None, 2**63 - 1, "skills"),
    ],
)
def test_encode_decode_roundtrip(filter_string, order_by, offset, query_scope):
    token = SkillRegistryPaginationToken(
        filter_string=filter_string,
        order_by=order_by,
        offset=offset,
        query_scope=query_scope,
    )
    encoded = token.encode()
    decoded = SkillRegistryPaginationToken.decode(encoded)
    assert decoded == token


# ---------------------------------------------------------------------------
# Query binding validation
# ---------------------------------------------------------------------------


def test_validate_accepts_matching_query():
    token = SkillRegistryPaginationToken(
        filter_string="status = 'active'",
        order_by=["name ASC"],
        offset=0,
        query_scope="skills",
    )
    token.validate(
        filter_string="status = 'active'",
        order_by=["name ASC"],
        query_scope="skills",
    )


@pytest.mark.parametrize(
    ("token_filter", "token_order_by", "request_filter", "request_order_by"),
    [
        (None, None, "", []),
        ("", [], None, None),
        (None, [], "", None),
    ],
)
def test_validate_treats_empty_values_as_absent(
    token_filter, token_order_by, request_filter, request_order_by
):
    token = SkillRegistryPaginationToken(
        filter_string=token_filter,
        order_by=token_order_by,
        offset=10,
        query_scope="skills",
    )
    token.validate(
        filter_string=request_filter,
        order_by=request_order_by,
        query_scope="skills",
    )


def test_validate_rejects_different_filter_string():
    token = SkillRegistryPaginationToken(
        filter_string="status = 'active'",
        order_by=None,
        offset=0,
        query_scope="skills",
    )
    with pytest.raises(MlflowException, match=r"(?i)different filter_string"):
        token.validate(
            filter_string="status = 'draft'",
            order_by=None,
            query_scope="skills",
        )


def test_validate_rejects_different_order_by():
    token = SkillRegistryPaginationToken(
        filter_string=None,
        order_by=["name ASC"],
        offset=0,
        query_scope="skills",
    )
    with pytest.raises(MlflowException, match=r"(?i)different order_by"):
        token.validate(
            filter_string=None,
            order_by=["name DESC"],
            query_scope="skills",
        )


def test_validate_rejects_different_query_scope():
    token = SkillRegistryPaginationToken(
        filter_string=None,
        order_by=None,
        offset=0,
        query_scope="skills",
    )
    with pytest.raises(MlflowException, match=r"(?i)different query scope"):
        token.validate(
            filter_string=None,
            order_by=None,
            query_scope="agent_plugins",
        )


# ---------------------------------------------------------------------------
# Malformed tokens
# ---------------------------------------------------------------------------


def test_decode_rejects_invalid_base64():
    with pytest.raises(MlflowException, match=r"(?i)could not decode"):
        SkillRegistryPaginationToken.decode("not-valid-base64!!!")


def test_decode_rejects_invalid_json():
    bad = base64.b64encode(b"not json").decode()
    with pytest.raises(MlflowException, match=r"(?i)could not decode"):
        SkillRegistryPaginationToken.decode(bad)


def test_decode_rejects_missing_fields():
    incomplete = base64.b64encode(json.dumps({"offset": 0}).encode()).decode()
    with pytest.raises(MlflowException, match=r"(?i)missing or malformed"):
        SkillRegistryPaginationToken.decode(incomplete)


@pytest.mark.parametrize("offset", [-1, "abc", 1.5, True, False, None, 2**63])
def test_decode_rejects_invalid_offset(offset):
    payload = {
        "filter_string": None,
        "order_by": None,
        "offset": offset,
        "query_scope": "skills",
    }
    token = base64.b64encode(json.dumps(payload).encode()).decode()
    with pytest.raises(MlflowException, match=r"(?i)between 0 and 2\*\*63 - 1"):
        SkillRegistryPaginationToken.decode(token)


# ---------------------------------------------------------------------------
# validate_max_results
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [1, 50, 100, 1000])
def test_validate_max_results_accepts_valid(value):
    validate_max_results(value)


@pytest.mark.parametrize("value", [0, -1, -100])
def test_validate_max_results_rejects_non_positive(value):
    with pytest.raises(MlflowException, match=r"(?i)at least 1"):
        validate_max_results(value)


@pytest.mark.parametrize("value", [None, "10", 1.5, True])
def test_validate_max_results_rejects_non_integer(value):
    with pytest.raises(MlflowException, match=r"(?i)must be an integer") as exc:
        validate_max_results(value)
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_validate_max_results_rejects_over_threshold():
    with pytest.raises(MlflowException, match=r"(?i)at most 1000"):
        validate_max_results(1001)


def test_validate_max_results_with_custom_threshold():
    validate_max_results(50, threshold=50)
    with pytest.raises(MlflowException, match=r"(?i)at most 50"):
        validate_max_results(51, threshold=50)
