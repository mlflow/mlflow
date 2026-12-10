import json
import sys
from unittest.mock import patch

import pytest

from mlflow.exceptions import MlflowException
from mlflow.genai.scorers import RequiredResource, scorer
from mlflow.genai.scorers.base import Scorer, SerializedScorer, _serialized_scorer_to_dict
from mlflow.genai.scorers.required_resources import (
    REQUIRED_RESOURCE_TYPES,
    extract_required_resources,
)


def _decorator_payload(**extra):
    return {
        "name": "s",
        "call_source": "return True",
        "call_signature": "(outputs)",
        "original_func_name": "s",
        **extra,
    }


# --- construction and canonicalization ---


def test_resource_construction_gateway():
    r = RequiredResource(type="gateway_endpoint", identifier="my-ep")
    assert r.type == "gateway_endpoint"
    assert r.identifier == "my-ep"


@pytest.mark.parametrize(
    ("identifier", "canonical"),
    [
        ("prompts:/tool-grounded/1", "prompts:/tool-grounded/1"),
        ("prompts://tool-grounded/1", "prompts:/tool-grounded/1"),
        ("prompts:/tool-grounded/007", "prompts:/tool-grounded/7"),
        ("prompts://Tool_Ground.1-2/10", "prompts:/Tool_Ground.1-2/10"),
    ],
)
def test_prompt_identifier_canonicalization(identifier, canonical):
    assert RequiredResource(type="prompt", identifier=identifier).identifier == canonical


@pytest.mark.parametrize(
    "identifier",
    [
        "prompts:/tool-grounded",  # name-only
        "prompts:/tool-grounded/latest",  # alias
        "prompts:/tool-grounded/-1",  # signed
        "prompts:/tool-grounded/1/2",  # extra path segment
        "prompts:/tool-grounded/0",  # all-zero version
        "prompts:/tool-grounded/00",
        "prompts:/./1",  # dot segment
        "prompts:/../1",
        "prompts:/tool grounded/1",  # whitespace
        "prompts:/tool-grounded/1?x=1",  # query
        "prompts:/tool-grounded/1#frag",  # fragment
        "prompts:/tool%2Dgrounded/1",  # escaping
        "prompts:/tool-grounded/1.5",  # non-integer version
        "prompts:/tool-grounded/١",  # non-ASCII digit
        "prompt:/tool-grounded/1",
        "prompts:/tool-grounded/v1",
    ],
)
def test_invalid_prompt_identifiers_rejected(identifier):
    with pytest.raises(MlflowException, match="prompt"):
        RequiredResource(type="prompt", identifier=identifier)


@pytest.mark.parametrize(
    "identifier",
    [
        "gateway:/my-ep",  # gateway model URI
        "gateway://my-ep",
        "https://example.com/my-ep",
        "my-ep/my-model",  # path
        "my ep",  # whitespace
        ".",  # dot segment
        "..",
        "my-ep/",
        "",
    ],
)
def test_invalid_gateway_identifiers_rejected(identifier):
    with pytest.raises(MlflowException, match="gateway endpoint identifiers"):
        RequiredResource(type="gateway_endpoint", identifier=identifier)


@pytest.mark.parametrize(
    "bad_type", [123, None, b"gateway_endpoint", ["gateway_endpoint"], "unknown"]
)
def test_resource_type_must_be_known_string(bad_type):
    with pytest.raises(MlflowException, match="`type` must be one of"):
        RequiredResource(type=bad_type, identifier="ep")


@pytest.mark.parametrize("bad_identifier", [123, None, b"ep", ["ep"], {"ep": 1}])
def test_resource_identifier_must_be_string(bad_identifier):
    # `bytes` in particular is truthy and would otherwise survive until JSON serialization
    with pytest.raises(MlflowException, match="`identifier` must be a string"):
        RequiredResource(type="gateway_endpoint", identifier=bad_identifier)


def test_resource_frozen_and_hashable():
    r = RequiredResource(type="gateway_endpoint", identifier="ep")
    with pytest.raises(Exception, match="cannot assign to field"):
        r.identifier = "other"
    assert (
        len({
            RequiredResource(type="gateway_endpoint", identifier="a"),
            RequiredResource(type="gateway_endpoint", identifier="a"),
            RequiredResource(type="prompt", identifier="prompts:/a/1"),
        })
        == 2
    )


def test_resource_types_match_rbac():
    from mlflow.server.auth.permissions import (
        RESOURCE_TYPE_GATEWAY_ENDPOINT,
        RESOURCE_TYPE_PROMPT,
    )

    assert REQUIRED_RESOURCE_TYPES == {"gateway_endpoint", "prompt"}
    assert "gateway_endpoint" == RESOURCE_TYPE_GATEWAY_ENDPOINT
    assert "prompt" == RESOURCE_TYPE_PROMPT


def test_gateway_name_rule_matches_gateway():
    # The local pattern can't import `is_valid_endpoint_name` (fastapi dependency); this
    # keeps the copy honest. Dot segments ('.', '..') are excluded separately, on top of
    # the character class, by `_normalize_identifier`.
    from mlflow.gateway.utils import is_valid_endpoint_name
    from mlflow.genai.scorers.required_resources import _GATEWAY_NAME_PATTERN

    for name in ["my-ep", "My_Ep.1-2", "a", ".", "..", "my ep", "gateway:/ep", "a/b", "", "ep\n"]:
        assert bool(_GATEWAY_NAME_PATTERN.fullmatch(name)) == is_valid_endpoint_name(name), name


# --- authoring surface ---


def test_decorator_accepts_list_and_tuple_and_dedups_sorted():
    resources = [
        RequiredResource(type="prompt", identifier="prompts:/b/1"),
        RequiredResource(type="gateway_endpoint", identifier="a-ep"),
        RequiredResource(type="gateway_endpoint", identifier="a-ep"),
    ]

    @scorer(required_resources=resources)
    def s_list(outputs):
        return True

    @scorer(required_resources=tuple(resources))
    def s_tuple(outputs):
        return True

    expected = (
        RequiredResource(type="gateway_endpoint", identifier="a-ep"),
        RequiredResource(type="prompt", identifier="prompts:/b/1"),
    )
    assert s_list.required_resources == expected
    assert s_tuple.required_resources == expected


def test_decorator_snapshots_caller_list():
    resources = [RequiredResource(type="gateway_endpoint", identifier="ep")]

    @scorer(required_resources=resources)
    def s(outputs):
        return True

    resources.append(RequiredResource(type="gateway_endpoint", identifier="other"))
    assert s.required_resources == (RequiredResource(type="gateway_endpoint", identifier="ep"),)


def test_decorator_without_resources_is_none():
    @scorer
    def s(outputs):
        return True

    assert s.required_resources is None


def test_session_scorer_can_declare():
    @scorer(required_resources=(RequiredResource(type="gateway_endpoint", identifier="ep"),))
    def s(session):
        return True

    assert s.required_resources == (RequiredResource(type="gateway_endpoint", identifier="ep"),)


def test_empty_declaration_is_none():
    @scorer(required_resources=())
    def s(outputs):
        return True

    assert s.required_resources is None


@pytest.mark.parametrize(
    "bad",
    [
        "gateway_endpoint",  # str
        b"gateway_endpoint",
        {"type": "gateway_endpoint"},
        {RequiredResource(type="gateway_endpoint", identifier="ep")},  # set
        (r for r in ()),  # generator
        RequiredResource(type="gateway_endpoint", identifier="ep"),  # single value
        42,
    ],
)
def test_invalid_containers_rejected(bad):
    with pytest.raises(MlflowException, match="`required_resources` must be a sequence"):
        scorer(required_resources=bad)


@pytest.mark.parametrize(
    "bad_element", [{"type": "gateway_endpoint", "identifier": "ep"}, "ep", 42, None]
)
def test_invalid_elements_rejected(bad_element):
    with pytest.raises(MlflowException, match="must be a RequiredResource instance"):
        scorer(required_resources=(bad_element,))


def test_partial_validates_eagerly():
    # Validation happens when the decorator is configured, before the function is supplied
    with pytest.raises(MlflowException, match="must be a sequence"):
        scorer(required_resources="not-a-sequence")


# --- immutability (Option A: declare once, re-author to change) ---


def test_required_resources_immutable_after_construction():
    @scorer(required_resources=(RequiredResource(type="gateway_endpoint", identifier="ep"),))
    def s(outputs):
        return True

    with pytest.raises(MlflowException, match="immutable after construction"):
        s.required_resources = (RequiredResource(type="gateway_endpoint", identifier="new"),)


def test_serialize_mutate_serialize_stays_consistent():
    @scorer(required_resources=(RequiredResource(type="gateway_endpoint", identifier="ep"),))
    def s(outputs):
        return True

    first = s.model_dump()
    with pytest.raises(MlflowException, match="immutable after construction"):
        s.required_resources = (RequiredResource(type="gateway_endpoint", identifier="new"),)
    assert s.model_dump() == first


# --- serialization ---


def test_serialization_exact_form():
    @scorer(
        required_resources=(
            RequiredResource(type="prompt", identifier="prompts://tool-grounded/007"),
            RequiredResource(type="gateway_endpoint", identifier="endpoint-1"),
            RequiredResource(type="gateway_endpoint", identifier="endpoint-1"),
        ),
    )
    def s(outputs):
        return True

    assert s.model_dump()["required_resources"] == [
        {"type": "gateway_endpoint", "identifier": "endpoint-1"},
        {"type": "prompt", "identifier": "prompts:/tool-grounded/7"},
    ]


def test_no_declaration_scorer_omits_field():
    @scorer
    def s(outputs):
        return True

    assert "required_resources" not in s.model_dump()


def test_builtin_scorer_dump_omits_field():
    from mlflow.genai.scorers import ResponseLength

    assert "required_resources" not in ResponseLength(max_length=10).model_dump()


def test_empty_wire_array_round_trips_without_key():
    serialized = SerializedScorer.from_dict(_decorator_payload(required_resources=[]))
    assert serialized.required_resources == []
    assert "required_resources" not in _serialized_scorer_to_dict(serialized)


def test_wire_null_rejected():
    with pytest.raises(MlflowException, match="must not be null"):
        SerializedScorer.from_dict(_decorator_payload(required_resources=None))


@pytest.mark.parametrize(
    "bad",
    [
        "not-a-list",
        42,
        {"type": "gateway_endpoint", "identifier": "ep"},
        ["not-a-dict"],
        [{"type": "gateway_endpoint"}],  # missing key
        [{"type": "gateway_endpoint", "identifier": "ep", "extra": 1}],  # extra key
        [{"type": "gateway_endpoint", "identifier": 42}],
        [{"type": "unknown", "identifier": "ep"}],
        [{"type": "gateway_endpoint", "identifier": "gateway:/ep"}],
    ],
)
def test_malformed_wire_entries_rejected(bad):
    with pytest.raises(
        MlflowException, match="required_resources|identifier|`type` must be one of"
    ):
        SerializedScorer.from_dict(_decorator_payload(required_resources=bad))


@pytest.mark.parametrize(
    "payload",
    [
        {
            "name": "x",
            "builtin_scorer_class": "Safety",
            "builtin_scorer_pydantic_data": {},
            "required_resources": [{"type": "prompt", "identifier": "prompts:/a/1"}],
        },
        {
            "name": "x",
            "instructions_judge_pydantic_data": {"instructions": "i", "model": "m"},
            "required_resources": [{"type": "prompt", "identifier": "prompts:/a/1"}],
        },
        {
            "name": "x",
            "ensemble_scorer_data": {"ensemble_fn": "mean", "scorers": []},
            "required_resources": [{"type": "prompt", "identifier": "prompts:/a/1"}],
        },
        # Decorator node missing the other two markers is ambiguous, not a decorator scorer
        _decorator_payload(
            call_signature=None,
            required_resources=[{"type": "prompt", "identifier": "prompts:/a/1"}],
        ),
    ],
)
def test_nonempty_declarations_rejected_on_non_decorator_nodes(payload):
    with pytest.raises(MlflowException, match="only supported on @scorer-decorated"):
        SerializedScorer.from_dict(payload)


def test_empty_declarations_allowed_on_non_decorator_nodes():
    serialized = SerializedScorer.from_dict({
        "name": "x",
        "builtin_scorer_class": "Safety",
        "builtin_scorer_pydantic_data": {},
        "required_resources": [],
    })
    assert serialized.required_resources == []


def test_unknown_outer_fields_still_dropped():
    payload = _decorator_payload(
        required_resources=[{"type": "gateway_endpoint", "identifier": "ep"}],
        future_field="value",
    )
    with patch("mlflow.genai.scorers.base._logger"):
        serialized = SerializedScorer.from_dict(payload)
    assert serialized.required_resources == [{"type": "gateway_endpoint", "identifier": "ep"}]


# --- round-trip ---


def _declare():
    @scorer(
        required_resources=(
            RequiredResource(type="gateway_endpoint", identifier="ep-1"),
            RequiredResource(type="prompt", identifier="prompts:/tool/2"),
        ),
    )
    def s(outputs):
        return True

    return s


def test_round_trip_executable_path():
    s = _declare()
    dump = s.model_dump()
    with patch("mlflow.genai.scorers.base.is_databricks_uri", return_value=True):
        loaded = Scorer.model_validate(json.loads(json.dumps(dump)))
    assert loaded.required_resources == s.required_resources
    assert loaded.model_dump() == dump


def test_round_trip_metadata_path():
    s = _declare()
    dump = s.model_dump()
    with patch("mlflow.genai.scorers.base._should_reconstruct_scorer_code", return_value=False):
        handle = Scorer.model_validate(json.loads(json.dumps(dump)))
    assert handle.required_resources == s.required_resources
    assert handle.model_dump() == dump


@pytest.mark.parametrize("reconstruct", [False, True])
def test_deserialization_canonicalizes_declarations_and_digest(reconstruct):
    from mlflow.genai.scorers.scorer_utils import get_scorer_definition_digest

    scorer_instance = _declare()
    dump = scorer_instance.model_dump()
    entries = dump["required_resources"]
    noncanonical = {
        **dump,
        "required_resources": [
            *reversed(entries),
            {"type": "prompt", "identifier": "prompts://tool/002"},
        ],
    }
    with (
        patch("mlflow.genai.scorers.base.is_databricks_uri", return_value=True),
        patch(
            "mlflow.genai.scorers.base._should_reconstruct_scorer_code", return_value=reconstruct
        ),
    ):
        loaded = Scorer.model_validate(noncanonical)
    assert loaded.model_dump() == dump
    assert get_scorer_definition_digest(loaded) == get_scorer_definition_digest(scorer_instance)


def test_dump_does_not_expose_cached_declarations():
    scorer_instance = _declare()
    first = scorer_instance.model_dump()
    expected = json.loads(json.dumps(first))
    first["required_resources"][0]["identifier"] = "changed"
    second = scorer_instance.model_dump()
    assert second == expected
    second["required_resources"].clear()
    assert scorer_instance.model_dump() == expected


def test_create_copy_detaches_cached_declarations(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    scorer_instance = _declare()
    expected = scorer_instance.model_dump()
    copy = scorer_instance._create_copy()

    copy._cached_dump["required_resources"][0]["identifier"] = "changed"

    assert scorer_instance.model_dump() == expected


def test_reader_accepts_empty_array():
    from mlflow.genai.scorers.required_resources import extract_required_resources

    assert extract_required_resources(_decorator_payload(required_resources=[])) == ()


def test_reader_validates_nested_base_judge_slots():
    from mlflow.genai.scorers.required_resources import extract_required_resources

    base = {"instructions_judge_pydantic_data": {}}
    nested = {"memory_augmented_judge_data": {"base_judge": base}}
    outer = {"memory_augmented_judge_data": {"base_judge": nested}}
    assert extract_required_resources(outer) == ()

    base["required_resources"] = [{"type": "gateway_endpoint", "identifier": "ep"}]
    with pytest.raises(MlflowException, match=r"base_judge\.base_judge"):
        extract_required_resources(outer)

    nested["memory_augmented_judge_data"]["base_judge"] = {
        "ensemble_scorer_data": {"scorers": [_decorator_payload()]}
    }
    with pytest.raises(MlflowException, match="must be a judge, not an ensemble"):
        extract_required_resources(outer)


@pytest.mark.parametrize("as_dataclass", [False, True])
@pytest.mark.parametrize(
    ("scorer_shaped", "message"),
    [
        (False, "must not be null"),
        (True, "only supported on @scorer-decorated"),
    ],
)
def test_model_validate_rejects_base_judge_declarations(as_dataclass, scorer_shaped, message):
    from mlflow.genai.judges import make_judge

    if scorer_shaped:
        base_judge = _declare().model_dump()
    else:
        base_judge = make_judge(name="judge", instructions="Assess {{ outputs }}.").model_dump()
        base_judge["required_resources"] = None
    payload = {
        "name": "memory",
        "memory_augmented_judge_data": {"base_judge": base_judge, "semantic_memory": []},
    }
    obj = SerializedScorer.from_dict(payload) if as_dataclass else payload
    with pytest.raises(MlflowException, match=rf"scorer\.base_judge: .*{message}") as exc:
        Scorer.model_validate(obj)
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_overlong_prompt_version():
    original_limit = sys.get_int_max_str_digits()
    limit = sys.int_info.str_digits_check_threshold
    try:
        sys.set_int_max_str_digits(limit)
        with pytest.raises(MlflowException, match="is too long to parse") as exc:
            RequiredResource(type="prompt", identifier="prompts:/tool/" + "1" * (limit + 1))
    finally:
        sys.set_int_max_str_digits(original_limit)
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_round_trip_no_declarations():
    @scorer
    def s(outputs):
        return True

    dump = s.model_dump()
    with patch("mlflow.genai.scorers.base.is_databricks_uri", return_value=True):
        loaded = Scorer.model_validate(json.loads(json.dumps(dump)))
    assert loaded.required_resources is None
    assert "required_resources" not in loaded.model_dump()


# --- metadata-only reader (no scorer code execution) ---


def test_reader_extracts_from_flat_and_ensemble_trees():
    from mlflow.genai.scorers import make_scorer_ensemble, mean

    s = _declare()

    @scorer(required_resources=(RequiredResource(type="gateway_endpoint", identifier="ep-2"),))
    def other(outputs):
        return True

    @scorer
    def plain(outputs):
        return True

    ens = make_scorer_ensemble(name="ens", scorers=[s, other, plain], ensemble_fn=mean)
    nested = make_scorer_ensemble(name="nested", scorers=[ens, plain], ensemble_fn=mean)

    expected = (
        RequiredResource(type="gateway_endpoint", identifier="ep-1"),
        RequiredResource(type="gateway_endpoint", identifier="ep-2"),
        RequiredResource(type="prompt", identifier="prompts:/tool/2"),
    )
    assert extract_required_resources(s.model_dump()) == expected[:1] + expected[2:]
    assert extract_required_resources(ens.model_dump()) == expected
    assert extract_required_resources(nested.model_dump()) == expected
    # Declarations stay on the decorator children, never hoisted onto the ensemble node
    assert "required_resources" not in ens.model_dump()


def test_reader_ignores_same_named_config_keys():
    # A prompt URI merely mentioned in a description is not a declaration
    payload = {
        "description": "mentions prompts:/decoy/9",
        "third_party_scorer_data": {"kwargs": {"required_resources": None}},
    }
    assert extract_required_resources(payload) == ()


def test_reader_does_not_execute_or_reconstruct_scorer_code():
    s = _declare()
    with (
        patch("mlflow.genai.scorers.base.scorer", side_effect=AssertionError("executed")),
        patch(
            "mlflow.genai.scorers.scorer_utils.recreate_function",
            side_effect=AssertionError("executed"),
        ),
        patch("mlflow.genai.scorers.base.SerializedScorer.from_dict") as from_dict,
    ):
        from_dict.side_effect = AssertionError("reconstructed")
        result = extract_required_resources(s.model_dump())
    assert result == s.required_resources


def test_reader_does_not_mutate_input():
    s = _declare()
    dump = s.model_dump()
    snapshot = json.dumps(dump, sort_keys=True)
    extract_required_resources(dump)
    assert json.dumps(dump, sort_keys=True) == snapshot


def test_reader_rejects_malformed_known_children():
    with pytest.raises(MlflowException, match="ensemble_scorer_data"):
        extract_required_resources({"name": "e", "ensemble_scorer_data": {"ensemble_fn": "mean"}})
    with pytest.raises(MlflowException, match="ensemble_scorer_data"):
        extract_required_resources({
            "name": "e",
            "ensemble_scorer_data": {"ensemble_fn": "mean", "scorers": "not-a-list"},
        })
    with pytest.raises(MlflowException, match="memory_augmented_judge_data"):
        extract_required_resources({"name": "m", "memory_augmented_judge_data": {}})


def test_reader_rejects_declarations_on_judge_slot():
    payload = {
        "name": "j",
        "memory_augmented_judge_data": {
            "base_judge": {
                "name": "j",
                "instructions_judge_pydantic_data": {"instructions": "i", "model": "m"},
                "required_resources": [{"type": "prompt", "identifier": "prompts:/a/1"}],
            }
        },
    }
    with pytest.raises(MlflowException, match="only supported on @scorer-decorated"):
        extract_required_resources(payload)


def test_reader_rejects_non_dict_input():
    with pytest.raises(MlflowException, match="must be a dict"):
        extract_required_resources("not-a-dict")


def test_reader_rejects_conflicting_kind_markers():
    # A node with several kind markers would be canonicalized and stored here but
    # rejected by SerializedScorer.__post_init__ at load time; extraction must reject
    # it up front, including on nested children.
    conflicting = _decorator_payload(builtin_scorer_class="Safety")
    with pytest.raises(MlflowException, match="present simultaneously"):
        extract_required_resources(conflicting)
    nested = {
        "name": "e",
        "ensemble_scorer_data": {
            "ensemble_fn": "mean",
            "scorers": [conflicting],
        },
    }
    with pytest.raises(MlflowException, match=r"scorers\[0\].*present simultaneously"):
        extract_required_resources(nested)


# --- persistence-boundary canonicalization ---


def test_canonicalize_rewrites_spellings_in_place():
    from mlflow.genai.scorers.required_resources import canonicalize_required_resources

    payload = _decorator_payload(
        required_resources=[
            {"type": "prompt", "identifier": "prompts://tool/007"},
            {"type": "gateway_endpoint", "identifier": "ep"},
            {"type": "gateway_endpoint", "identifier": "ep"},
        ]
    )
    assert canonicalize_required_resources(payload) is True
    assert payload["required_resources"] == [
        {"type": "gateway_endpoint", "identifier": "ep"},
        {"type": "prompt", "identifier": "prompts:/tool/7"},
    ]
    assert canonicalize_required_resources(payload) is False


def test_canonicalize_removes_empty_set_and_rejects_malformed():
    from mlflow.genai.scorers.required_resources import canonicalize_required_resources

    payload = _decorator_payload(required_resources=[])
    assert canonicalize_required_resources(payload) is True
    assert "required_resources" not in payload

    bad = _decorator_payload(required_resources=None)
    with pytest.raises(MlflowException, match="must not be null"):
        canonicalize_required_resources(bad)


def test_handler_payload_validation_rejects_malformed_declarations(monkeypatch):
    from mlflow.server.handlers import _validate_serialized_scorer_payload

    # Custom scorer code is otherwise blocked at the handler boundary before the
    # declaration checks run
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")

    with pytest.raises(MlflowException, match="must not be null"):
        _validate_serialized_scorer_payload(json.dumps(_decorator_payload(required_resources=None)))

    with pytest.raises(MlflowException, match="only supported on @scorer-decorated"):
        _validate_serialized_scorer_payload(
            json.dumps({
                "name": "x",
                "builtin_scorer_class": "Safety",
                "builtin_scorer_pydantic_data": {},
                "required_resources": [{"type": "prompt", "identifier": "prompts:/a/1"}],
            })
        )

    # Valid declarations pass
    _validate_serialized_scorer_payload(json.dumps(_decorator_payload(required_resources=[])))
    _validate_serialized_scorer_payload(
        json.dumps(
            _decorator_payload(
                required_resources=[{"type": "gateway_endpoint", "identifier": "ep"}]
            )
        )
    )


# --- definition digest ---


def test_digest_stable_across_equivalent_sets_and_sensitive_to_changes():
    from mlflow.genai.scorers.scorer_utils import get_scorer_definition_digest

    def _fn(outputs):
        return True

    a = scorer(
        name="same",
        required_resources=(
            RequiredResource(type="prompt", identifier="prompts://tool/2"),
            RequiredResource(type="gateway_endpoint", identifier="ep"),
            RequiredResource(type="gateway_endpoint", identifier="ep"),
        ),
    )(_fn)
    b = scorer(
        name="same",
        required_resources=[
            RequiredResource(type="gateway_endpoint", identifier="ep"),
            RequiredResource(type="prompt", identifier="prompts:/tool/2"),
        ],
    )(_fn)
    c = scorer(
        name="same",
        required_resources=(RequiredResource(type="gateway_endpoint", identifier="other"),),
    )(_fn)

    assert get_scorer_definition_digest(a) == get_scorer_definition_digest(b)
    assert get_scorer_definition_digest(a) != get_scorer_definition_digest(c)


def test_digest_sensitive_to_nested_child_declaration_change():
    from mlflow.genai.scorers import make_scorer_ensemble, mean
    from mlflow.genai.scorers.scorer_utils import get_scorer_definition_digest

    child = _declare()
    inner = make_scorer_ensemble(name="inner", scorers=[child], ensemble_fn=mean)
    outer = make_scorer_ensemble(name="outer", scorers=[inner], ensemble_fn=mean)
    payload = outer.model_dump()
    inner_node = payload["ensemble_scorer_data"]["scorers"][0]
    nested_child = inner_node["ensemble_scorer_data"]["scorers"][0]
    with patch("mlflow.genai.scorers.base._should_reconstruct_scorer_code", return_value=False):
        original = Scorer.model_validate(payload)
        nested_child["required_resources"] = [{"type": "prompt", "identifier": "prompts:/other/1"}]
        changed = Scorer.model_validate(payload)
    assert get_scorer_definition_digest(original) != get_scorer_definition_digest(changed)
