from dataclasses import dataclass

import pytest

from mlflow.entities import (
    GatewayModelLinkageType,
    RoutingAttribute,
    RoutingCondition,
    RoutingConfig,
    RoutingOperator,
    RoutingRule,
    RoutingStrategy,
)
from mlflow.exceptions import MlflowException
from mlflow.gateway.rule_based_routing import (
    MAX_ROUTING_CONDITION_VALUES,
    MAX_ROUTING_RULES,
    RoutingDecision,
    extract_routing_attributes,
    get_routing_groups,
    select_routing_group,
    validate_routing,
)

A = RoutingAttribute
Op = RoutingOperator


@dataclass
class _Model:
    model_definition_id: str
    linkage_type: GatewayModelLinkageType
    routing_group: str | None = None
    weight: float = 1.0


def _primary(model_id, group):
    return _Model(model_id, GatewayModelLinkageType.PRIMARY, group)


def _fallback(model_id, group=None):
    return _Model(model_id, GatewayModelLinkageType.FALLBACK, group)


def _rule(route_to, *conditions, name=None):
    return RoutingRule(conditions=list(conditions), route_to=route_to, name=name)


def _gt_tokens(value):
    return RoutingCondition(A.ESTIMATED_INPUT_TOKENS, Op.GT, number_value=value)


# --- Attribute extraction -------------------------------------------------------------------


def test_extract_openai_chat():
    payload = {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "answer"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Refactor this"},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            },
        ],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "max_completion_tokens": 512,
        "response_format": {"type": "json_schema", "json_schema": {}},
        "stream": True,
    }
    attrs = extract_routing_attributes(payload)
    assert attrs[A.MESSAGE_COUNT] == 3
    assert attrs[A.HAS_TOOLS] is True
    assert attrs[A.HAS_IMAGES] is True
    assert attrs[A.MAX_OUTPUT_TOKENS] == 512
    assert attrs[A.RESPONSE_FORMAT] == "json_schema"
    assert attrs[A.STREAM] is True
    assert attrs[A.LAST_USER_MESSAGE] == "Refactor this"
    assert attrs[A.ESTIMATED_INPUT_TOKENS] > 0


def test_extract_anthropic_messages_skips_tool_result_only_user_turns():
    payload = {
        "system": [{"type": "text", "text": "sys"}],
        "messages": [
            {"role": "user", "content": "Find the root cause"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t"}]},
        ],
        "max_tokens": 1024,
    }
    attrs = extract_routing_attributes(payload)
    assert attrs[A.LAST_USER_MESSAGE] == "Find the root cause"
    assert attrs[A.MESSAGE_COUNT] == 3
    assert attrs[A.MAX_OUTPUT_TOKENS] == 1024
    assert attrs[A.HAS_TOOLS] is False
    assert A.RESPONSE_FORMAT not in attrs


def test_extract_openai_responses_string_input():
    payload = {
        "input": "hello",
        "instructions": "be brief",
        "max_output_tokens": 100,
        "text": {"format": {"type": "json_object"}},
    }
    attrs = extract_routing_attributes(payload)
    assert attrs[A.MESSAGE_COUNT] == 1
    assert attrs[A.LAST_USER_MESSAGE] == "hello"
    assert attrs[A.MAX_OUTPUT_TOKENS] == 100
    assert attrs[A.RESPONSE_FORMAT] == "json_object"
    assert attrs[A.ESTIMATED_INPUT_TOKENS] == 4  # ceil(len("be brief" + "hello") / 4)


def test_extract_openai_responses_item_input():
    payload = {
        "input": [
            {"role": "developer", "content": "rules"},
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}, {"type": "input_image"}],
            },
        ]
    }
    attrs = extract_routing_attributes(payload)
    assert attrs[A.MESSAGE_COUNT] == 1
    assert attrs[A.HAS_IMAGES] is True
    assert attrs[A.LAST_USER_MESSAGE] == "hi"


def test_extract_gemini_generate_content():
    payload = {
        "systemInstruction": {"parts": [{"text": "sys"}]},
        "contents": [
            {"role": "user", "parts": [{"text": "describe"}, {"inlineData": {"data": "..."}}]},
        ],
        "generationConfig": {"maxOutputTokens": 64, "responseMimeType": "application/json"},
    }
    attrs = extract_routing_attributes(payload, stream=True)
    assert attrs[A.MESSAGE_COUNT] == 1
    assert attrs[A.HAS_IMAGES] is True
    assert attrs[A.MAX_OUTPUT_TOKENS] == 64
    assert attrs[A.RESPONSE_FORMAT] == "json_object"
    assert attrs[A.STREAM] is True
    assert attrs[A.LAST_USER_MESSAGE] == "describe"


def test_extract_embeddings_only_estimates_tokens():
    attrs = extract_routing_attributes({"input": ["abcd", "efgh"]}, embeddings=True)
    assert attrs == {A.ESTIMATED_INPUT_TOKENS: 2}


def test_extract_tools_count_towards_token_estimate():
    base = {"messages": [{"role": "user", "content": "hi"}]}
    with_tools = {**base, "tools": [{"type": "function", "function": {"name": "x" * 400}}]}
    assert (
        extract_routing_attributes(with_tools)[A.ESTIMATED_INPUT_TOKENS]
        > extract_routing_attributes(base)[A.ESTIMATED_INPUT_TOKENS] + 100
    )


@pytest.mark.parametrize("payload", [None, {}, "not a dict"])
def test_extract_unknown_payload(payload):
    attrs = extract_routing_attributes(payload)
    assert A.MESSAGE_COUNT not in attrs
    assert A.LAST_USER_MESSAGE not in attrs


# --- Evaluation ------------------------------------------------------------------------------


def _config():
    return RoutingConfig(
        default_group="budget",
        rules=[
            _rule("frontier", _gt_tokens(1000), name="long"),
            _rule(
                "frontier",
                RoutingCondition(A.HAS_TOOLS, Op.EQ, bool_value=True),
                RoutingCondition(A.MESSAGE_COUNT, Op.GTE, number_value=6),
                name="agentic",
            ),
            _rule(
                "reasoning",
                RoutingCondition(A.LAST_USER_MESSAGE, Op.CONTAINS_ANY, string_values=["Prove"]),
            ),
        ],
    )


@pytest.mark.parametrize(
    ("attributes", "expected"),
    [
        ({A.ESTIMATED_INPUT_TOKENS: 5000}, RoutingDecision("frontier", "long")),
        (
            {A.ESTIMATED_INPUT_TOKENS: 10, A.HAS_TOOLS: True, A.MESSAGE_COUNT: 6},
            RoutingDecision("frontier", "agentic"),
        ),
        # All conditions of a rule must hold
        (
            {A.ESTIMATED_INPUT_TOKENS: 10, A.HAS_TOOLS: True, A.MESSAGE_COUNT: 2},
            RoutingDecision("budget", "default"),
        ),
        # Case-insensitive substring match; unnamed rules are identified by index
        ({A.LAST_USER_MESSAGE: "please prove it"}, RoutingDecision("reasoning", "rule-2")),
        # Missing attributes never match
        ({}, RoutingDecision("budget", "default")),
    ],
)
def test_select_routing_group(attributes, expected):
    assert select_routing_group(_config(), attributes) == expected


def test_select_routing_group_first_match_wins():
    config = RoutingConfig(
        default_group="a",
        rules=[_rule("b", _gt_tokens(10), name="first"), _rule("c", _gt_tokens(5))],
    )
    assert select_routing_group(config, {A.ESTIMATED_INPUT_TOKENS: 50}).rule == "first"


def test_select_routing_group_skips_unavailable_groups():
    decision = select_routing_group(
        _config(), {A.ESTIMATED_INPUT_TOKENS: 5000}, available_groups=["budget"]
    )
    assert decision == RoutingDecision("budget", "default")


@pytest.mark.parametrize(
    ("condition", "attributes", "expected"),
    [
        (RoutingCondition(A.MESSAGE_COUNT, Op.EQ, number_value=2), {A.MESSAGE_COUNT: 2}, True),
        (RoutingCondition(A.MESSAGE_COUNT, Op.NE, number_value=2), {A.MESSAGE_COUNT: 2}, False),
        (RoutingCondition(A.MESSAGE_COUNT, Op.LT, number_value=2), {A.MESSAGE_COUNT: 1}, True),
        (RoutingCondition(A.MESSAGE_COUNT, Op.LTE, number_value=2), {A.MESSAGE_COUNT: 3}, False),
        (RoutingCondition(A.STREAM, Op.NE, bool_value=True), {A.STREAM: False}, True),
        (
            RoutingCondition(A.RESPONSE_FORMAT, Op.EQ, string_value="json_schema"),
            {A.RESPONSE_FORMAT: "json_schema"},
            True,
        ),
        (
            RoutingCondition(A.RESPONSE_FORMAT, Op.IN, string_values=["json_object", "text"]),
            {A.RESPONSE_FORMAT: "json_schema"},
            False,
        ),
        (
            RoutingCondition(A.RESPONSE_FORMAT, Op.NOT_IN, string_values=["text"]),
            {A.RESPONSE_FORMAT: "json_schema"},
            True,
        ),
        # A missing attribute is False even for negative operators
        (RoutingCondition(A.RESPONSE_FORMAT, Op.NOT_IN, string_values=["text"]), {}, False),
    ],
)
def test_condition_operators(condition, attributes, expected):
    config = RoutingConfig(default_group="d", rules=[_rule("hit", condition)])
    assert (select_routing_group(config, attributes).group == "hit") is expected


# --- Validation ------------------------------------------------------------------------------


def _models():
    return [_primary("m1", "budget"), _primary("m2", "frontier"), _fallback("m3")]


def test_validate_routing_accepts_valid_config():
    validate_routing(RoutingStrategy.RULE_BASED, _config_for_models(), _models())


def _config_for_models(**kwargs):
    return RoutingConfig(
        default_group=kwargs.pop("default_group", "budget"),
        rules=kwargs.pop("rules", [_rule("frontier", _gt_tokens(1000), name="long")]),
    )


@pytest.mark.parametrize(
    ("strategy", "config", "models", "match"),
    [
        (RoutingStrategy.RULE_BASED, None, _models(), "'routing_config' is required"),
        (
            RoutingStrategy.REQUEST_BASED_TRAFFIC_SPLIT,
            _config_for_models(),
            [_primary("m1", None)],
            "can only be set when routing_strategy is RULE_BASED",
        ),
        (
            None,
            None,
            [_primary("m1", "budget")],
            "'routing_group' can only be set on models",
        ),
        (
            RoutingStrategy.RULE_BASED,
            _config_for_models(),
            [*_models(), _primary("m4", None)],
            "routing group name must be a non-empty string",
        ),
        (
            RoutingStrategy.RULE_BASED,
            _config_for_models(),
            [_primary("m1", "budget"), _primary("m2", "frontier"), _fallback("m3", "budget")],
            "FALLBACK models cannot have a 'routing_group'",
        ),
        (
            RoutingStrategy.RULE_BASED,
            _config_for_models(default_group="missing"),
            _models(),
            "'default_group' 'missing' has no PRIMARY models",
        ),
        (
            RoutingStrategy.RULE_BASED,
            _config_for_models(rules=[_rule("missing", _gt_tokens(1))]),
            _models(),
            "'route_to' 'missing' has no PRIMARY models",
        ),
        (
            RoutingStrategy.RULE_BASED,
            _config_for_models(rules=[_rule("frontier")]),
            _models(),
            "at least one condition is required",
        ),
        (
            RoutingStrategy.RULE_BASED,
            _config_for_models(
                rules=[_rule("frontier", _gt_tokens(1), name="x")] * 2,
            ),
            _models(),
            "Routing rule names must be unique",
        ),
        (
            RoutingStrategy.RULE_BASED,
            _config_for_models(rules=[_rule("frontier", _gt_tokens(1), name="default")]),
            _models(),
            "the name 'default' is reserved",
        ),
        (
            RoutingStrategy.RULE_BASED,
            _config_for_models(rules=[_rule("frontier", _gt_tokens(1))] * (MAX_ROUTING_RULES + 1)),
            _models(),
            f"At most {MAX_ROUTING_RULES} routing rules",
        ),
    ],
)
def test_validate_routing_rejects(strategy, config, models, match):
    with pytest.raises(MlflowException, match=match):
        validate_routing(strategy, config, models)


@pytest.mark.parametrize(
    ("condition", "match"),
    [
        (RoutingCondition(None, Op.EQ, number_value=1), "'attribute' and 'operator' are required"),
        (
            RoutingCondition(A.HAS_TOOLS, Op.GT, bool_value=True),
            "operator GT is not supported for attribute HAS_TOOLS",
        ),
        (
            RoutingCondition(A.LAST_USER_MESSAGE, Op.EQ, string_value="x"),
            "operator EQ is not supported for attribute LAST_USER_MESSAGE",
        ),
        (
            RoutingCondition(A.MESSAGE_COUNT, Op.GT, string_value="3"),
            "requires exactly one value field, 'number_value'",
        ),
        (
            RoutingCondition(A.MESSAGE_COUNT, Op.GT, number_value=3, bool_value=True),
            "requires exactly one value field",
        ),
        (
            RoutingCondition(A.RESPONSE_FORMAT, Op.IN, string_value="text"),
            "requires exactly one value field, 'string_values'",
        ),
        (
            RoutingCondition(A.MESSAGE_COUNT, Op.GT, number_value=float("nan")),
            "'number_value' must be finite",
        ),
        (
            RoutingCondition(A.LAST_USER_MESSAGE, Op.CONTAINS_ANY, string_values=["ok", ""]),
            "non-empty list of strings",
        ),
        (
            RoutingCondition(
                A.LAST_USER_MESSAGE,
                Op.CONTAINS_ANY,
                string_values=["k"] * (MAX_ROUTING_CONDITION_VALUES + 1),
            ),
            f"at most {MAX_ROUTING_CONDITION_VALUES} 'string_values'",
        ),
    ],
)
def test_validate_routing_rejects_bad_conditions(condition, match):
    config = _config_for_models(rules=[_rule("frontier", condition)])
    with pytest.raises(MlflowException, match=match):
        validate_routing(RoutingStrategy.RULE_BASED, config, _models())


def test_validate_routing_accepts_strategy_as_string():
    validate_routing("RULE_BASED", _config_for_models(), _models())


def test_get_routing_groups_ignores_fallback_and_ungrouped_models():
    groups = get_routing_groups([
        _primary("m1", "a"),
        _primary("m2", "a"),
        _primary("m3", None),
        _fallback("m4"),
    ])
    assert {g: [m.model_definition_id for m in ms] for g, ms in groups.items()} == {
        "a": ["m1", "m2"]
    }
