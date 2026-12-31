import json
import logging
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
from unittest.mock import Mock, patch

import litellm
import pytest
from opentelemetry import trace as trace_api
from pydantic import BaseModel, ValidationError

import mlflow
from mlflow.entities import (
    LiveSpan,
    SpanType,
)
from mlflow.entities.span import SpanType
from mlflow.entities.trace_location import UCSchemaLocation
from mlflow.environment_variables import MLFLOW_MODEL_CATALOG_URI
from mlflow.exceptions import MlflowException
from mlflow.tracing import set_span_chat_tools
from mlflow.tracing.constant import (
    TRACE_ID_V4_PREFIX,
    CostKey,
    SpanAttributeKey,
    TokenUsageKey,
)
from mlflow.tracing.utils import (
    TraceJSONEncoder,
    _calculate_percentile,
    _warn_model_catalog_error,
    aggregate_cost_from_spans,
    aggregate_usage_from_spans,
    calculate_cost_by_model_and_token_usage,
    calculate_span_cost,
    capture_function_input_args,
    construct_full_inputs,
    dump_span_attribute_value,
    encode_span_id,
    encode_trace_id,
    generate_trace_id_v4,
    generate_trace_id_v4_from_otel_trace_id,
    get_active_spans_table_name,
    get_otel_attribute,
    maybe_get_request_id,
    parse_trace_id_v4,
    should_compute_cost_client_side,
)
from mlflow.utils.providers import _cost_from_model_info, _get_remote_cache, _load_bundled_provider
from mlflow.utils.providers import cost_per_token as builtin_cost_per_token
from mlflow.version import IS_TRACING_SDK_ONLY

from tests.tracing.helper import create_mock_otel_span


def test_capture_function_input_args_does_not_raise():
    # Exception during inspecting inputs: trace should be logged without inputs field
    with patch("inspect.signature", side_effect=ValueError("Some error")) as mock_input_args:
        args = capture_function_input_args(lambda: None, (), {})

    assert args is None
    assert mock_input_args.call_count > 0


def test_capture_function_input_args_excludes_falsy_self():
    class Queue:
        def __len__(self):
            return 0

        def push(self, item):
            pass

    queue = Queue()
    assert capture_function_input_args(Queue.push, (queue, "a"), {}) == {"item": "a"}


def test_duplicate_span_names():
    span_names = ["red", "red", "blue", "red", "green", "blue"]

    spans = [
        LiveSpan(create_mock_otel_span("trace_id", span_id=i, name=span_name), trace_id="tr-123")
        for i, span_name in enumerate(span_names)
    ]

    assert [span.name for span in spans] == span_names
    # Check if the span order is preserved
    assert [span.span_id for span in spans] == [encode_span_id(i) for i in [0, 1, 2, 3, 4, 5]]


def test_aggregate_usage_from_spans():
    spans = [
        LiveSpan(create_mock_otel_span("trace_id", span_id=i, name=f"span_{i}"), trace_id="tr-123")
        for i in range(3)
    ]
    spans[0].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 10,
            TokenUsageKey.OUTPUT_TOKENS: 20,
            TokenUsageKey.TOTAL_TOKENS: 30,
        },
    )
    spans[1].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {TokenUsageKey.OUTPUT_TOKENS: 15, TokenUsageKey.TOTAL_TOKENS: 15},
    )
    spans[2].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 5,
            TokenUsageKey.OUTPUT_TOKENS: 10,
            TokenUsageKey.TOTAL_TOKENS: 15,
        },
    )

    usage = aggregate_usage_from_spans(spans)
    assert usage == {
        TokenUsageKey.INPUT_TOKENS: 15,
        TokenUsageKey.OUTPUT_TOKENS: 45,
        TokenUsageKey.TOTAL_TOKENS: 60,
    }


@pytest.mark.parametrize(
    ("span_usage", "expected_total"),
    [
        ({TokenUsageKey.INPUT_TOKENS: 1000}, 1010),
        ({TokenUsageKey.OUTPUT_TOKENS: 7}, 17),
        ({TokenUsageKey.INPUT_TOKENS: 3, TokenUsageKey.OUTPUT_TOKENS: 4}, 17),
        ({TokenUsageKey.INPUT_TOKENS: 5, TokenUsageKey.TOTAL_TOKENS: 0}, 10),
        ({TokenUsageKey.INPUT_TOKENS: 5, TokenUsageKey.TOTAL_TOKENS: None}, 15),
    ],
)
def test_aggregate_usage_from_spans_derives_missing_total_tokens(span_usage, expected_total):
    spans = [
        LiveSpan(create_mock_otel_span("trace_id", span_id=i, name=f"span_{i}"), trace_id="tr-123")
        for i in range(2)
    ]
    spans[0].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 4,
            TokenUsageKey.OUTPUT_TOKENS: 6,
            TokenUsageKey.TOTAL_TOKENS: 10,
        },
    )
    spans[1].set_attribute(SpanAttributeKey.CHAT_USAGE, span_usage)

    usage = aggregate_usage_from_spans(spans)
    assert usage[TokenUsageKey.TOTAL_TOKENS] == expected_total


def test_aggregate_usage_from_spans_skips_descendant_usage():
    spans = [
        LiveSpan(create_mock_otel_span("trace_id", span_id=1, name="root"), trace_id="tr-123"),
        LiveSpan(
            create_mock_otel_span("trace_id", span_id=2, name="child", parent_id=1),
            trace_id="tr-123",
        ),
        LiveSpan(
            create_mock_otel_span("trace_id", span_id=3, name="grandchild", parent_id=2),
            trace_id="tr-123",
        ),
        LiveSpan(
            create_mock_otel_span("trace_id", span_id=4, name="independent"), trace_id="tr-123"
        ),
    ]

    spans[0].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 10,
            TokenUsageKey.OUTPUT_TOKENS: 20,
            TokenUsageKey.TOTAL_TOKENS: 30,
        },
    )

    spans[2].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 5,
            TokenUsageKey.OUTPUT_TOKENS: 10,
            TokenUsageKey.TOTAL_TOKENS: 15,
        },
    )

    spans[3].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 3,
            TokenUsageKey.OUTPUT_TOKENS: 6,
            TokenUsageKey.TOTAL_TOKENS: 9,
        },
    )

    usage = aggregate_usage_from_spans(spans)

    assert usage == {
        TokenUsageKey.INPUT_TOKENS: 13,
        TokenUsageKey.OUTPUT_TOKENS: 26,
        TokenUsageKey.TOTAL_TOKENS: 39,
    }


def _deep_chain(spans, start_id, length, parent_id, name):
    # Append a chain of `length` spans (no usage) under `parent_id`, returning the id of
    # the deepest span. Used to push traversal past the recursion limit.
    for i in range(length):
        span_id = start_id + i
        spans.append(
            LiveSpan(
                create_mock_otel_span(
                    "trace_id", span_id=span_id, name=f"{name}_{i}", parent_id=parent_id
                ),
                trace_id="tr-123",
            )
        )
        parent_id = span_id
    return parent_id


def test_aggregate_usage_from_spans_deep_tree_aggregates_leaves():
    # A deep backbone (no usage) that exceeds the recursion limit, ending in a fan of
    # sibling leaves that each carry usage. None of the leaves is an ancestor of another,
    # so aggregation must SUM all of them — the fix must survive the depth AND still
    # aggregate. Regression test for #24344.
    spans = [LiveSpan(create_mock_otel_span("trace_id", span_id=1, name="root"), trace_id="tr-123")]
    deepest = _deep_chain(spans, start_id=2, length=1100, parent_id=1, name="backbone")

    num_leaves = 5
    for j in range(num_leaves):
        leaf = LiveSpan(
            create_mock_otel_span(
                "trace_id", span_id=10_000 + j, name=f"leaf_{j}", parent_id=deepest
            ),
            trace_id="tr-123",
        )
        leaf.set_attribute(
            SpanAttributeKey.CHAT_USAGE,
            {
                TokenUsageKey.INPUT_TOKENS: 2,
                TokenUsageKey.OUTPUT_TOKENS: 3,
                TokenUsageKey.TOTAL_TOKENS: 5,
            },
        )
        spans.append(leaf)

    # All 5 sibling leaves are summed: 5 * {2, 3, 5}.
    assert aggregate_usage_from_spans(spans) == {
        TokenUsageKey.INPUT_TOKENS: 10,
        TokenUsageKey.OUTPUT_TOKENS: 15,
        TokenUsageKey.TOTAL_TOKENS: 25,
    }


def test_aggregate_usage_from_spans_deep_tree_sums_and_skips_descendants():
    # A deep tree where usage lives on two independent branches (both counted and summed)
    # and also on a descendant of a data-bearing span (skipped). Verifies that both real
    # summation AND the anti-double-counting invariant survive past the recursion limit.
    spans = [LiveSpan(create_mock_otel_span("trace_id", span_id=1, name="root"), trace_id="tr-123")]

    # Branch 1: a deep chain off the root. Its top node carries usage (counted); its
    # deepest node also carries usage (a descendant of the top -> must be skipped).
    _deep_chain(spans, start_id=100, length=1100, parent_id=1, name="b1")
    branch1_top = spans[1]  # first span appended by the chain, child of root
    branch1_top.set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 100,
            TokenUsageKey.OUTPUT_TOKENS: 200,
            TokenUsageKey.TOTAL_TOKENS: 300,
        },
    )
    spans[-1].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 999,
            TokenUsageKey.OUTPUT_TOKENS: 999,
            TokenUsageKey.TOTAL_TOKENS: 999,
        },
    )

    # Branch 2: an independent node off the root (not a descendant of branch 1) -> counted.
    branch2 = LiveSpan(
        create_mock_otel_span("trace_id", span_id=5000, name="b2", parent_id=1),
        trace_id="tr-123",
    )
    branch2.set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 1,
            TokenUsageKey.OUTPUT_TOKENS: 2,
            TokenUsageKey.TOTAL_TOKENS: 3,
        },
    )
    spans.append(branch2)

    # branch1_top (100/200/300) + branch2 (1/2/3); the deep descendant of branch1 is skipped.
    assert aggregate_usage_from_spans(spans) == {
        TokenUsageKey.INPUT_TOKENS: 101,
        TokenUsageKey.OUTPUT_TOKENS: 202,
        TokenUsageKey.TOTAL_TOKENS: 303,
    }


def test_aggregate_usage_from_spans_with_cached_tokens():
    spans = [
        LiveSpan(create_mock_otel_span("trace_id", span_id=i, name=f"span_{i}"), trace_id="tr-123")
        for i in range(3)
    ]
    spans[0].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 100,
            TokenUsageKey.OUTPUT_TOKENS: 50,
            TokenUsageKey.TOTAL_TOKENS: 150,
            TokenUsageKey.CACHE_READ_INPUT_TOKENS: 80,
        },
    )
    spans[1].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 200,
            TokenUsageKey.OUTPUT_TOKENS: 100,
            TokenUsageKey.TOTAL_TOKENS: 300,
            TokenUsageKey.CACHE_READ_INPUT_TOKENS: 120,
            TokenUsageKey.CACHE_CREATION_INPUT_TOKENS: 50,
        },
    )
    # span without cached tokens
    spans[2].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 10,
            TokenUsageKey.OUTPUT_TOKENS: 5,
            TokenUsageKey.TOTAL_TOKENS: 15,
        },
    )

    usage = aggregate_usage_from_spans(spans)
    assert usage == {
        TokenUsageKey.INPUT_TOKENS: 310,
        TokenUsageKey.OUTPUT_TOKENS: 155,
        TokenUsageKey.TOTAL_TOKENS: 465,
        TokenUsageKey.CACHE_READ_INPUT_TOKENS: 200,
        TokenUsageKey.CACHE_CREATION_INPUT_TOKENS: 50,
    }


def test_aggregate_usage_from_spans_without_cached_tokens_omits_keys():
    spans = [
        LiveSpan(create_mock_otel_span("trace_id", span_id=0, name="span_0"), trace_id="tr-123")
    ]
    spans[0].set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            TokenUsageKey.INPUT_TOKENS: 10,
            TokenUsageKey.OUTPUT_TOKENS: 5,
            TokenUsageKey.TOTAL_TOKENS: 15,
        },
    )

    usage = aggregate_usage_from_spans(spans)
    assert usage == {
        TokenUsageKey.INPUT_TOKENS: 10,
        TokenUsageKey.OUTPUT_TOKENS: 5,
        TokenUsageKey.TOTAL_TOKENS: 15,
    }
    # Cached keys should not be present
    assert TokenUsageKey.CACHE_READ_INPUT_TOKENS not in usage
    assert TokenUsageKey.CACHE_CREATION_INPUT_TOKENS not in usage


def test_aggregate_cost_from_spans():
    spans = [
        LiveSpan(create_mock_otel_span("trace_id", span_id=i, name=f"span_{i}"), trace_id="tr-123")
        for i in range(3)
    ]
    spans[0].set_attribute(
        SpanAttributeKey.LLM_COST,
        {
            CostKey.INPUT_COST: 10,
            CostKey.OUTPUT_COST: 20,
            CostKey.TOTAL_COST: 30,
        },
    )
    spans[1].set_attribute(
        SpanAttributeKey.LLM_COST,
        {CostKey.OUTPUT_COST: 15, CostKey.TOTAL_COST: 15},
    )
    spans[2].set_attribute(
        SpanAttributeKey.LLM_COST,
        {
            CostKey.INPUT_COST: 5,
            CostKey.OUTPUT_COST: 10,
            CostKey.TOTAL_COST: 15,
        },
    )

    cost = aggregate_cost_from_spans(spans)
    assert cost == {
        CostKey.INPUT_COST: 15,
        CostKey.OUTPUT_COST: 45,
        CostKey.TOTAL_COST: 60,
    }


def test_aggregate_cost_from_spans_skips_descendant_cost():
    spans = [
        LiveSpan(create_mock_otel_span("trace_id", span_id=1, name="root"), trace_id="tr-123"),
        LiveSpan(
            create_mock_otel_span("trace_id", span_id=2, name="child", parent_id=1),
            trace_id="tr-123",
        ),
        LiveSpan(
            create_mock_otel_span("trace_id", span_id=3, name="grandchild", parent_id=2),
            trace_id="tr-123",
        ),
        LiveSpan(
            create_mock_otel_span("trace_id", span_id=4, name="independent"), trace_id="tr-123"
        ),
    ]

    spans[0].set_attribute(
        SpanAttributeKey.LLM_COST,
        {
            CostKey.INPUT_COST: 10,
            CostKey.OUTPUT_COST: 20,
            CostKey.TOTAL_COST: 30,
        },
    )

    spans[2].set_attribute(
        SpanAttributeKey.LLM_COST,
        {
            CostKey.INPUT_COST: 5,
            CostKey.OUTPUT_COST: 10,
            CostKey.TOTAL_COST: 15,
        },
    )

    spans[3].set_attribute(
        SpanAttributeKey.LLM_COST,
        {
            CostKey.INPUT_COST: 3,
            CostKey.OUTPUT_COST: 6,
            CostKey.TOTAL_COST: 9,
        },
    )

    cost = aggregate_cost_from_spans(spans)

    assert cost == {
        CostKey.INPUT_COST: 13,
        CostKey.OUTPUT_COST: 26,
        CostKey.TOTAL_COST: 39,
    }


def test_maybe_get_request_id():
    assert maybe_get_request_id(is_evaluate=True) is None

    try:
        from mlflow.pyfunc.context import Context, set_prediction_context
    except ImportError:
        pytest.skip("Skipping the rest of tests as mlflow.pyfunc module is not available.")

    with set_prediction_context(Context(request_id="eval", is_evaluate=True)):
        assert maybe_get_request_id(is_evaluate=True) == "eval"

    with set_prediction_context(Context(request_id="non_eval", is_evaluate=False)):
        assert maybe_get_request_id(is_evaluate=True) is None


def test_set_chat_tools_validation():
    tools = [
        {
            "type": "unsupported_function",
            "unsupported_function": {
                "name": "test",
            },
        }
    ]

    @mlflow.trace(span_type=SpanType.CHAT_MODEL)
    def dummy_call(tools):
        span = mlflow.get_current_active_span()
        set_span_chat_tools(span, tools)
        return None

    with pytest.raises(ValidationError, match="validation error for ChatTool"):
        dummy_call(tools)


@pytest.mark.parametrize(
    ("enum_values", "param_type"),
    [
        ([1, 2, 3, 4, 5], "integer"),
        (["option1", "option2", "option3"], "string"),
        ([1.1, 2.5, 3.7], "number"),
        ([True, False], "boolean"),
        (["mixed", 42, True, 3.14], "string"),  # Mixed types with string base type
    ],
)
def test_openai_parse_tools_enum_validation(enum_values, param_type):
    from mlflow.openai.utils.chat_schema import _parse_tools

    # Simulate the exact OpenAI autologging input that was failing
    openai_inputs = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "select_option",
                    "description": "Select an option from the given choices",
                    "parameters": {
                        "type": "object",
                        "properties": {"option": {"type": param_type, "enum": enum_values}},
                        "required": ["option"],
                    },
                },
            }
        ]
    }

    # This should not raise a ValidationError - tests the actual failing code path
    parsed_tools = _parse_tools(openai_inputs)
    assert len(parsed_tools) == 1
    assert parsed_tools[0].function.name == "select_option"
    assert parsed_tools[0].function.parameters.properties["option"].enum == enum_values


def test_construct_full_inputs_simple_function():
    def func(a, b, c=3, d=4, **kwargs):
        pass

    result = construct_full_inputs(func, 1, 2)
    assert result == {"a": 1, "b": 2}

    result = construct_full_inputs(func, 1, 2, c=30)
    assert result == {"a": 1, "b": 2, "c": 30}

    result = construct_full_inputs(func, 1, 2, c=30, d=40, e=50)
    assert result == {"a": 1, "b": 2, "c": 30, "d": 40, "kwargs": {"e": 50}}

    def no_args_func():
        pass

    result = construct_full_inputs(no_args_func)
    assert result == {}

    class TestClass:
        def func(self, a, b, c=3, d=4, **kwargs):
            pass

    result = construct_full_inputs(TestClass().func, 1, 2)
    assert result == {"a": 1, "b": 2}


def test_calculate_percentile():
    # Test empty list
    assert _calculate_percentile([], 0.5) == 0.0

    # Test single element
    assert _calculate_percentile([100], 0.25) == 100
    assert _calculate_percentile([100], 0.5) == 100
    assert _calculate_percentile([100], 0.75) == 100

    # Test two elements
    assert _calculate_percentile([10, 20], 0.0) == 10
    assert _calculate_percentile([10, 20], 0.5) == 15  # Linear interpolation
    assert _calculate_percentile([10, 20], 1.0) == 20

    # Test odd number of elements
    data = [10, 20, 30, 40, 50]
    assert _calculate_percentile(data, 0.0) == 10
    assert _calculate_percentile(data, 0.25) == 20
    assert _calculate_percentile(data, 0.5) == 30  # Median
    assert _calculate_percentile(data, 0.75) == 40
    assert _calculate_percentile(data, 1.0) == 50

    # Test even number of elements
    data = [10, 20, 30, 40]
    assert _calculate_percentile(data, 0.0) == 10
    assert _calculate_percentile(data, 0.25) == 17.5  # Between 10 and 20
    assert _calculate_percentile(data, 0.5) == 25  # Between 20 and 30
    assert _calculate_percentile(data, 0.75) == 32.5  # Between 30 and 40
    assert _calculate_percentile(data, 1.0) == 40

    # Test with larger dataset
    data = list(range(1, 101))  # 1 to 100
    assert _calculate_percentile(data, 0.25) == 25.75
    assert _calculate_percentile(data, 0.5) == 50.5


def test_parse_trace_id_v4():
    test_trace_id = "tr-original-trace-123"

    v4_id_uc_schema = f"{TRACE_ID_V4_PREFIX}catalog.schema/{test_trace_id}"
    location, parsed_id = parse_trace_id_v4(v4_id_uc_schema)
    assert location == "catalog.schema"
    assert parsed_id == test_trace_id

    v4_id_experiment = f"{TRACE_ID_V4_PREFIX}experiment_id/{test_trace_id}"
    location, parsed_id = parse_trace_id_v4(v4_id_experiment)
    assert location == "experiment_id"
    assert parsed_id == test_trace_id

    location, parsed_id = parse_trace_id_v4(test_trace_id)
    assert location is None
    assert parsed_id == test_trace_id


def test_parse_trace_id_v4_invalid_format():
    with pytest.raises(MlflowException, match="Invalid trace ID format"):
        parse_trace_id_v4(f"{TRACE_ID_V4_PREFIX}123")

    with pytest.raises(MlflowException, match="Invalid trace ID format"):
        parse_trace_id_v4(f"{TRACE_ID_V4_PREFIX}123/")

    with pytest.raises(MlflowException, match="Invalid trace ID format"):
        parse_trace_id_v4(f"{TRACE_ID_V4_PREFIX}catalog.schema/../invalid-trace-id")

    with pytest.raises(MlflowException, match="Invalid trace ID format"):
        parse_trace_id_v4(f"{TRACE_ID_V4_PREFIX}catalog.schema/invalid-trace-id/invalid-format")


def test_get_otel_attribute_existing_attribute():
    # Create a mock span with attributes
    span = Mock(spec=trace_api.Span)
    span.attributes = {
        "test_key": json.dumps({"data": "value"}),
        "string_key": json.dumps("simple_string"),
        "number_key": json.dumps(42),
        "boolean_key": json.dumps(True),
        "list_key": json.dumps([1, 2, 3]),
    }

    # Test various data types
    result = get_otel_attribute(span, "test_key")
    assert result == {"data": "value"}

    result = get_otel_attribute(span, "string_key")
    assert result == "simple_string"

    result = get_otel_attribute(span, "number_key")
    assert result == 42

    result = get_otel_attribute(span, "boolean_key")
    assert result is True

    result = get_otel_attribute(span, "list_key")
    assert result == [1, 2, 3]


def test_get_otel_attribute_missing_attribute():
    # Create a mock span with empty attributes
    span = Mock(spec=trace_api.Span)
    span.attributes = {}

    result = get_otel_attribute(span, "nonexistent_key")
    assert result is None


def test_get_otel_attribute_none_attribute():
    # Create a mock span where attributes.get() returns None
    span = Mock(spec=trace_api.Span)
    span.attributes = Mock()
    span.attributes.get.return_value = None

    result = get_otel_attribute(span, "any_key")
    assert result is None


def test_get_otel_attribute_invalid_json():
    # Create a mock span with invalid JSON
    span = Mock(spec=trace_api.Span)
    span.attributes = {
        "invalid_json": "not valid json {",
        "empty_string": "",
    }

    result = get_otel_attribute(span, "invalid_json")
    assert result is None

    result = get_otel_attribute(span, "empty_string")
    assert result is None


def test_get_otel_attribute_non_string_attribute():
    # In some edge cases, attributes might contain non-string values
    span = Mock(spec=trace_api.Span)
    span.attributes = {
        "number_value": 123,  # Not a JSON string
        "boolean_value": True,  # Not a JSON string
    }

    # These should fail gracefully and return None
    result = get_otel_attribute(span, "number_value")
    assert result is None

    result = get_otel_attribute(span, "boolean_value")
    assert result is None


def test_generate_trace_id_v4_with_uc_schema():
    span = create_mock_otel_span(trace_id=12345, span_id=1)
    uc_schema = "catalog.schema"

    with mock.patch(
        "mlflow.tracing.utils.construct_trace_id_v4", return_value="trace:/catalog.schema/abc123"
    ) as mock_construct:
        result = generate_trace_id_v4(span, uc_schema)

        mock_construct.assert_called_once_with(uc_schema, mock.ANY)
        assert result == "trace:/catalog.schema/abc123"


def test_get_spans_table_name_for_trace_with_destination():
    mock_destination = UCSchemaLocation(catalog_name="catalog", schema_name="schema")

    with mock.patch("mlflow.tracing.provider._MLFLOW_TRACE_USER_DESTINATION") as mock_ctx:
        mock_ctx.get.return_value = mock_destination

        result = get_active_spans_table_name()
        assert result == "catalog.schema.mlflow_experiment_trace_otel_spans"


def test_get_spans_table_name_for_trace_no_destination():
    with mock.patch("mlflow.tracing.provider._MLFLOW_TRACE_USER_DESTINATION") as mock_ctx:
        mock_ctx.get.return_value = None

        result = get_active_spans_table_name()
        assert result is None


@pytest.mark.parametrize(
    ("tracking_uri", "expected"),
    [
        ("databricks", True),
        ("arn:aws:sagemaker:us-east-1:123456789012:mlflow-tracking-server/my-server", True),
        ("arn:aws:sagemaker:us-east-1:123456789012:endpoint/my-endpoint", False),
        ("sagemaker:/us-east-1", False),
        ("https://tracking.example.com", False),
    ],
)
def test_should_compute_cost_client_side(tracking_uri, expected):
    with mock.patch(
        "mlflow.tracking._tracking_service.utils.get_tracking_uri", return_value=tracking_uri
    ):
        assert should_compute_cost_client_side() is expected


@pytest.mark.skipif(IS_TRACING_SDK_ONLY, reason="mock_litellm_cost requires litellm")
def test_sagemaker_cost_computed_when_span_ends(mock_litellm_cost):
    span = LiveSpan(create_mock_otel_span(123, 456), trace_id="tr-123", span_type=SpanType.LLM)
    span.set_attribute(SpanAttributeKey.MODEL, "gpt-5")
    span.set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {TokenUsageKey.INPUT_TOKENS: 100, TokenUsageKey.OUTPUT_TOKENS: 50},
    )

    with mock.patch(
        "mlflow.tracking._tracking_service.utils.get_tracking_uri",
        return_value="arn:aws:sagemaker:us-east-1:123456789012:mlflow-tracking-server/my-server",
    ):
        span.end()

    assert span.get_attribute(SpanAttributeKey.LLM_COST) == {
        CostKey.INPUT_COST: 100.0,
        CostKey.OUTPUT_COST: 100.0,
        CostKey.TOTAL_COST: 200.0,
    }


@pytest.mark.skipif(IS_TRACING_SDK_ONLY, reason="mock_litellm_cost requires litellm")
@pytest.mark.parametrize(
    "manual_cost",
    [
        None,
        {
            CostKey.INPUT_COST: 0.01,
            CostKey.OUTPUT_COST: 0.02,
            CostKey.TOTAL_COST: 0.03,
        },
    ],
)
def test_sagemaker_preserves_manual_cost_when_span_ends(mock_litellm_cost, manual_cost):
    span = LiveSpan(create_mock_otel_span(123, 456), trace_id="tr-123", span_type=SpanType.LLM)
    span.set_attribute(SpanAttributeKey.MODEL, "gpt-5")
    span.set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {TokenUsageKey.INPUT_TOKENS: 100, TokenUsageKey.OUTPUT_TOKENS: 50},
    )
    span.set_attribute(SpanAttributeKey.LLM_COST, manual_cost)

    with mock.patch(
        "mlflow.tracking._tracking_service.utils.get_tracking_uri",
        return_value="arn:aws:sagemaker:us-east-1:123456789012:mlflow-tracking-server/my-server",
    ):
        span.end()

    assert SpanAttributeKey.LLM_COST in span._span.attributes
    assert span.get_attribute(SpanAttributeKey.LLM_COST) == manual_cost
    mock_litellm_cost.assert_not_called()


@pytest.mark.skipif(IS_TRACING_SDK_ONLY, reason="mock_litellm_cost cannot affect server-side cost")
@pytest.mark.parametrize("is_databricks", [True, False])
def test_cost_not_computed_client_side(is_databricks, mock_litellm_cost):
    # Mock should_compute_cost_client_side in the span module (where it's bound at import time)
    # rather than is_databricks_uri. Mocking is_databricks_uri captures the reference in
    # mlflow_v3.py during lazy import and causes _export_spans_incrementally to skip spans.
    with (
        mock.patch(
            "mlflow.entities.span.should_compute_cost_client_side", return_value=is_databricks
        ),
        mock.patch(
            "mlflow.tracing.processor.base_mlflow.should_compute_cost_client_side",
            return_value=is_databricks,
        ),
        mock.patch(
            "mlflow.entities.span.set_span_cost_attribute", wraps=lambda span: None
        ) as mock_set_cost,
    ):
        with mlflow.start_span(name="llm_span") as span:
            span.set_attribute(SpanAttributeKey.MODEL, "gpt-5")
            span.set_attribute(
                SpanAttributeKey.CHAT_USAGE,
                {
                    TokenUsageKey.INPUT_TOKENS: 100,
                    TokenUsageKey.OUTPUT_TOKENS: 50,
                    TokenUsageKey.TOTAL_TOKENS: 150,
                },
            )
        # Cost should be computed at server side if not in Databricks
        if is_databricks:
            mock_set_cost.assert_called_once()
        else:
            mock_set_cost.assert_not_called()

    trace = mlflow.get_trace(trace_id=span.trace_id, flush=True)
    # cost should be set
    assert trace.info.cost is not None
    assert CostKey.INPUT_COST in trace.info.cost
    assert CostKey.OUTPUT_COST in trace.info.cost
    assert CostKey.TOTAL_COST in trace.info.cost


def test_generate_trace_id_v4_from_otel_trace_id():
    otel_trace_id = 0x12345678901234567890123456789012
    location = "catalog.schema"

    result = generate_trace_id_v4_from_otel_trace_id(otel_trace_id, location)

    # Verify the format is trace:/<location>/<hex_trace_id>
    assert result.startswith(f"{TRACE_ID_V4_PREFIX}{location}/")

    # Extract and verify the hex trace ID part
    expected_hex_id = encode_trace_id(otel_trace_id)
    assert result == f"{TRACE_ID_V4_PREFIX}{location}/{expected_hex_id}"

    # Verify it can be parsed back
    parsed_location, parsed_id = parse_trace_id_v4(result)
    assert parsed_location == location
    assert parsed_id == expected_hex_id


def test_builtin_cost_fallback_when_litellm_unavailable():
    with mock.patch.dict("sys.modules", {"litellm": None}):
        result = calculate_cost_by_model_and_token_usage(
            "gpt-4o", {"input_tokens": 1000, "output_tokens": 500}
        )
    assert result is not None
    assert result["input_cost"] == pytest.approx(0.0025)
    assert result["output_cost"] == pytest.approx(0.005)
    assert result["total_cost"] == pytest.approx(0.0075)


def test_builtin_cost_fallback_for_typesafe_preview_model():
    with mock.patch.dict("sys.modules", {"litellm": None}):
        result = calculate_cost_by_model_and_token_usage(
            "jev-preview",
            {"input_tokens": 1_000_000, "output_tokens": 0},
            model_provider="typesafe",
        )
    assert result == {
        "input_cost": pytest.approx(0.042),
        "output_cost": 0,
        "total_cost": pytest.approx(0.042),
    }


def test_builtin_cost_fallback_returns_none_for_unknown_model():
    with mock.patch.dict("sys.modules", {"litellm": None}):
        result = calculate_cost_by_model_and_token_usage(
            "unknown-model", {"input_tokens": 100, "output_tokens": 50}
        )
    assert result is None


def test_builtin_cost_fallback_with_cache_tokens():
    with mock.patch.dict("sys.modules", {"litellm": None}):
        result = calculate_cost_by_model_and_token_usage(
            "gpt-4o",
            {
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_read_input_tokens": 200,
            },
        )
    assert result is not None
    assert result["input_cost"] == pytest.approx(0.00225)


def test_builtin_cost_normalizes_disjoint_cache_token_counts():
    # Anthropic-style disjoint counts: input_tokens excludes the cache tokens.
    disjoint = {
        "input_tokens": 229,
        "output_tokens": 118001,
        "cache_read_input_tokens": 4899982,
        "cache_creation_input_tokens": 909507,
    }
    inclusive = {**disjoint, "input_tokens": 229 + 4899982 + 909507}
    with mock.patch.dict("sys.modules", {"litellm": None}):
        disjoint_result = calculate_cost_by_model_and_token_usage(
            "claude-opus-4-6", disjoint, model_provider="anthropic"
        )
        inclusive_result = calculate_cost_by_model_and_token_usage(
            "claude-opus-4-6", inclusive, model_provider="anthropic"
        )
    assert inclusive_result is not None
    assert disjoint_result == inclusive_result


def test_disjoint_cache_token_counts_passed_to_litellm_as_inclusive(mock_litellm_cost):
    if mock_litellm_cost is None:
        pytest.skip("litellm is not installed")
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 200,
        "cache_creation_input_tokens": 50,
    }
    calculate_cost_by_model_and_token_usage("claude-opus-4-6", usage)
    mock_litellm_cost.assert_called()
    assert all(call.kwargs["prompt_tokens"] == 260 for call in mock_litellm_cost.call_args_list)


@pytest.mark.parametrize(
    ("input_tokens", "cache_read_input_tokens"),
    [(None, None), (None, 200), ("100", None), ("100", 200), (100, "50")],
)
def test_builtin_cost_with_malformed_token_counts_returns_none(
    input_tokens, cache_read_input_tokens
):
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": 5,
        "cache_read_input_tokens": cache_read_input_tokens,
    }
    with mock.patch.dict("sys.modules", {"litellm": None}):
        result = calculate_cost_by_model_and_token_usage("gpt-4o", usage)
    assert result is None


# 250 == cache_read + cache_creation: the boundary where counts are already inclusive.
@pytest.mark.parametrize("input_tokens", [250, 1000])
def test_inclusive_cache_token_counts_passed_to_litellm_unchanged(mock_litellm_cost, input_tokens):
    if mock_litellm_cost is None:
        pytest.skip("litellm is not installed")
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": 5,
        "cache_read_input_tokens": 200,
        "cache_creation_input_tokens": 50,
    }
    calculate_cost_by_model_and_token_usage("claude-opus-4-6", usage)
    mock_litellm_cost.assert_called()
    assert all(
        call.kwargs["prompt_tokens"] == input_tokens for call in mock_litellm_cost.call_args_list
    )


@pytest.mark.parametrize("cost", [(-1.0, 2.0), (1.0, -2.0)])
def test_negative_cost_returns_none(cost):
    with (
        mock.patch.dict("sys.modules", {"litellm": None}),
        mock.patch(
            "mlflow.tracing.utils.builtin_cost_per_token", return_value=cost
        ) as cost_per_token,
    ):
        result = calculate_cost_by_model_and_token_usage(
            "gpt-4o", {"input_tokens": 100, "output_tokens": 50}, model_provider="openai"
        )
    cost_per_token.assert_called_once()
    assert result is None


def test_builtin_cost_prices_1hr_cache_creation_higher():
    # claude-haiku-4-5 publishes a 1-hour cache-creation rate higher than the 5-minute rate,
    # so pricing part of the cache-creation tokens at the 1-hour rate raises the input cost.
    model = "claude-haiku-4-5"
    base_usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "cache_creation_input_tokens": 300,
    }
    with mock.patch.dict("sys.modules", {"litellm": None}):
        without_1hr = calculate_cost_by_model_and_token_usage(
            model, base_usage, model_provider="anthropic"
        )
        with_1hr = calculate_cost_by_model_and_token_usage(
            model,
            {**base_usage, "cache_creation_input_tokens_above_1hr": 300},
            model_provider="anthropic",
        )
    assert without_1hr is not None
    assert with_1hr is not None
    assert with_1hr["input_cost"] > without_1hr["input_cost"]


def test_1hr_cache_creation_not_forwarded_to_litellm(mock_litellm_cost):
    if mock_litellm_cost is None:
        pytest.skip("litellm is not installed")
    usage = {
        "input_tokens": 1000,
        "output_tokens": 500,
        "cache_creation_input_tokens": 300,
        "cache_creation_input_tokens_above_1hr": 100,
    }
    calculate_cost_by_model_and_token_usage("gpt-4o", usage)
    mock_litellm_cost.assert_called()
    # litellm's cost_per_token does not accept the MLflow-specific 1-hour breakdown kwarg.
    assert all(
        "cache_creation_input_tokens_above_1hr" not in call.kwargs
        for call in mock_litellm_cost.call_args_list
    )


def test_builtin_cost_fallback_with_provider():
    with mock.patch.dict("sys.modules", {"litellm": None}):
        result = calculate_cost_by_model_and_token_usage(
            "gpt-4o",
            {"input_tokens": 1000, "output_tokens": 500},
            model_provider="openai",
        )
    assert result is not None
    assert result["total_cost"] == pytest.approx(0.0075)


@pytest.mark.parametrize("model_provider", ["OpenAI", "OPENAI", "openai"])
def test_builtin_cost_fallback_with_provider_case_insensitive(model_provider):
    with mock.patch.dict("sys.modules", {"litellm": None}):
        result = calculate_cost_by_model_and_token_usage(
            "gpt-4o",
            {"input_tokens": 1000, "output_tokens": 500},
            model_provider=model_provider,
        )
    assert result is not None
    assert result["total_cost"] == pytest.approx(0.0075)


def test_builtin_cost_uses_databricks_catalog_for_databricks_names_with_provider_hint(monkeypatch):
    # Like mlflow-tracing, which bundles no catalogs for the provider-less fallback scan.
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    with (
        mock.patch.dict("sys.modules", {"litellm": None}),
        mock.patch("mlflow.utils.providers._scan_bundled_providers", return_value=None) as scan,
        mock.patch(
            "mlflow.tracing.utils.builtin_cost_per_token", wraps=builtin_cost_per_token
        ) as cost_per_token,
    ):
        result = calculate_cost_by_model_and_token_usage(
            "databricks-claude-sonnet-4-6",
            {"input_tokens": 1000, "output_tokens": 500},
            model_provider="anthropic",
        )
    scan.assert_not_called()
    cost_per_token.assert_called_once_with(
        model="databricks-claude-sonnet-4-6",
        prompt_tokens=1000,
        completion_tokens=500,
        custom_llm_provider="databricks",
    )
    assert result is not None
    assert result["total_cost"] > 0


def test_builtin_cost_for_vertex_ai_publisher_prefixed_model(monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    with mock.patch.dict("sys.modules", {"litellm": None}):
        result = calculate_cost_by_model_and_token_usage(
            "zai-org/glm-5.2-maas",
            {"input_tokens": 1000, "output_tokens": 500},
            model_provider="vertex_ai",
        )
    assert result is not None
    assert result["total_cost"] > 0


@pytest.fixture
def custom_model_catalog(tmp_path, monkeypatch):
    catalog = {
        "schema_version": 1,
        "models": {
            "my-model": {
                "mode": "chat",
                "pricing": {
                    "input_per_million_tokens": 10.0,
                    "output_per_million_tokens": 10.0,
                    "cache_write_per_million_tokens": 20.0,
                    "cache_write_1hr_per_million_tokens": 40.0,
                },
            },
            "free-model": {
                "mode": "chat",
                "pricing": {"input_per_million_tokens": 0.0, "output_per_million_tokens": 0.0},
            },
            "unpriced-model": {"mode": "chat"},
            "acme/prefixed-model": {
                "mode": "chat",
                "pricing": {"input_per_million_tokens": 10.0, "output_per_million_tokens": 10.0},
            },
            "acme/my-model": {
                "mode": "chat",
                "pricing": {"input_per_million_tokens": 90.0, "output_per_million_tokens": 90.0},
            },
        },
    }
    (tmp_path / "ollama.json").write_text(json.dumps(catalog))
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", tmp_path.as_uri())
    _get_remote_cache().clear()
    yield
    _get_remote_cache().clear()


@pytest.fixture
def litellm_cost(mock_litellm_cost):
    if mock_litellm_cost is None:
        pytest.skip("litellm is not installed")
    return mock_litellm_cost


@pytest.mark.usefixtures("custom_model_catalog")
@pytest.mark.parametrize(
    ("model_name", "expected_cost"),
    [
        ("my-model", 0.01),
        ("ollama/my-model", 0.01),
        ("free-model", 0.0),
        ("acme/prefixed-model", 0.01),
        # The stripped name "my-model" takes precedence over the full-name key
        ("acme/my-model", 0.01),
    ],
)
def test_custom_model_catalog_price_takes_precedence_over_litellm(
    litellm_cost, model_name, expected_cost
):
    usage = {"input_tokens": 1000, "output_tokens": 1000}
    result = calculate_cost_by_model_and_token_usage(model_name, usage, model_provider="ollama")
    assert result == {
        "input_cost": pytest.approx(expected_cost),
        "output_cost": pytest.approx(expected_cost),
        "total_cost": pytest.approx(expected_cost * 2),
    }
    litellm_cost.assert_not_called()


@pytest.mark.usefixtures("custom_model_catalog")
@pytest.mark.parametrize(
    ("model_name", "model_provider"),
    [
        # Not in the custom catalog
        ("other-model", "ollama"),
        # Listed without a price
        ("unpriced-model", "ollama"),
        # Provider has no file in the custom catalog; bundled prices are not used instead
        ("gpt-4o", "openai"),
    ],
)
def test_custom_model_catalog_falls_back_to_litellm(litellm_cost, model_name, model_provider):
    usage = {"input_tokens": 10, "output_tokens": 5}
    result = calculate_cost_by_model_and_token_usage(model_name, usage, model_provider)
    assert result == {"input_cost": 10.0, "output_cost": 10.0, "total_cost": 20.0}
    litellm_cost.assert_called_once_with(
        model=model_name,
        prompt_tokens=10,
        completion_tokens=5,
        custom_llm_provider=model_provider,
    )


@pytest.mark.usefixtures("custom_model_catalog")
def test_custom_model_catalog_not_used_without_provider(litellm_cost):
    usage = {"input_tokens": 10, "output_tokens": 5}
    result = calculate_cost_by_model_and_token_usage("my-model", usage)
    assert result == {"input_cost": 10.0, "output_cost": 10.0, "total_cost": 20.0}
    litellm_cost.assert_called_once_with(model="my-model", prompt_tokens=10, completion_tokens=5)


@pytest.mark.parametrize("uri", [None, "", MLFLOW_MODEL_CATALOG_URI.default])
def test_litellm_used_when_model_catalog_not_customized(litellm_cost, monkeypatch, uri):
    if uri is None:
        monkeypatch.delenv("MLFLOW_MODEL_CATALOG_URI", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", uri)
    with mock.patch("mlflow.utils.providers._fetch_remote_provider") as fetch:
        result = calculate_cost_by_model_and_token_usage(
            "gpt-4o", {"input_tokens": 10, "output_tokens": 5}, model_provider="openai"
        )
    fetch.assert_not_called()
    assert result == {"input_cost": 10.0, "output_cost": 10.0, "total_cost": 20.0}


def test_invalid_model_catalog_uri_warns_once_and_uses_litellm(litellm_cost, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "s3://bucket/catalog")
    _get_remote_cache().clear()
    _warn_model_catalog_error.cache_clear()
    usage = {"input_tokens": 10, "output_tokens": 5}
    with mock.patch("mlflow.tracing.utils._logger.warning") as warning:
        results = [
            calculate_cost_by_model_and_token_usage("my-model", usage, model_provider="ollama")
            for _ in range(2)
        ]
    _warn_model_catalog_error.cache_clear()
    assert results == [{"input_cost": 10.0, "output_cost": 10.0, "total_cost": 20.0}] * 2
    warning.assert_called_once()
    assert "s3://bucket/catalog" in warning.call_args[0][0]


@pytest.mark.usefixtures("custom_model_catalog")
def test_custom_model_catalog_prices_1hr_cache_creation(litellm_cost):
    usage = {
        "input_tokens": 1000,
        "output_tokens": 500,
        "cache_creation_input_tokens": 300,
        "cache_creation_input_tokens_above_1hr": 100,
    }
    result = calculate_cost_by_model_and_token_usage("my-model", usage, model_provider="ollama")
    # 700 regular input tokens at $10/M, 200 5-minute cache writes at $20/M, and 100 1-hour
    # cache writes at $40/M.
    assert result == {
        "input_cost": pytest.approx(0.015),
        "output_cost": pytest.approx(0.005),
        "total_cost": pytest.approx(0.02),
    }
    litellm_cost.assert_not_called()


@pytest.mark.usefixtures("custom_model_catalog")
def test_custom_model_catalog_without_litellm_uses_builtin_once():
    usage = {"input_tokens": 1000, "output_tokens": 1000}
    with (
        mock.patch.dict("sys.modules", {"litellm": None}),
        mock.patch(
            "mlflow.tracing.utils.builtin_cost_per_token", wraps=builtin_cost_per_token
        ) as builtin,
    ):
        result = calculate_cost_by_model_and_token_usage("my-model", usage, model_provider="ollama")
    assert result["total_cost"] == pytest.approx(0.02)
    builtin.assert_called_once_with(
        model="my-model",
        prompt_tokens=1000,
        completion_tokens=1000,
        custom_llm_provider="ollama",
    )


@pytest.mark.parametrize("model_name", ["gateway:/my-endpoint", "endpoints:/my-endpoint"])
def test_cost_skipped_for_internal_routing_uris(model_name):
    result = calculate_cost_by_model_and_token_usage(
        model_name, {"input_tokens": 1000, "output_tokens": 500}
    )
    assert result is None


def test_litellm_provider_list_not_printed_during_cost_calculation(capsys):
    litellm.suppress_debug_info = False

    calculate_cost_by_model_and_token_usage(
        model_name="unknown-model",
        usage={TokenUsageKey.INPUT_TOKENS: 10, TokenUsageKey.OUTPUT_TOKENS: 5},
    )

    captured = capsys.readouterr()
    assert "Provider List" not in captured.out
    assert litellm.suppress_debug_info is False


def test_litellm_provider_list_printed_when_debug_logging(capsys):
    litellm.suppress_debug_info = True

    _logger = logging.getLogger("mlflow.tracing.utils")
    original_level = _logger.level
    _logger.setLevel(logging.DEBUG)
    try:
        calculate_cost_by_model_and_token_usage(
            model_name="unknown-model",
            usage={TokenUsageKey.INPUT_TOKENS: 10, TokenUsageKey.OUTPUT_TOKENS: 5},
        )
    finally:
        _logger.setLevel(original_level)

    captured = capsys.readouterr()
    assert "Provider List" in captured.out
    assert litellm.suppress_debug_info is True


def test_litellm_debug_info_stays_suppressed_during_concurrent_cost_calculation(monkeypatch):
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    suppressed = []

    def cost_per_token(**kwargs):
        time.sleep(0.001)
        suppressed.append(litellm.suppress_debug_info)
        return (0.1, 0.2)

    def calculate_costs():
        for _ in range(20):
            calculate_cost_by_model_and_token_usage(
                model_name="unknown-model",
                usage={TokenUsageKey.INPUT_TOKENS: 10, TokenUsageKey.OUTPUT_TOKENS: 5},
            )

    with mock.patch("litellm.cost_per_token", side_effect=cost_per_token) as mock_cost:
        with ThreadPoolExecutor(max_workers=6, thread_name_prefix="test-cost") as executor:
            futures = [executor.submit(calculate_costs) for _ in range(6)]
        for future in futures:
            future.result()

    assert mock_cost.call_count == 120
    assert all(suppressed)
    assert litellm.suppress_debug_info is False


def test_dump_span_attribute_value_handles_circular_reference():
    cyclic = {"name": "run_context"}
    cyclic["self"] = cyclic

    with pytest.raises(ValueError, match="Circular reference detected"):
        json.dumps(cyclic)

    # Must not raise; fall back result is a valid JSON string containing repr(value).
    result = dump_span_attribute_value(cyclic)
    loaded = json.loads(result)
    assert isinstance(loaded, str)
    assert "run_context" in loaded


def test_dump_span_attribute_value_handles_type_error():
    value = {frozenset({"listener"}): "handler"}

    with pytest.raises(TypeError, match="frozenset"):
        json.dumps(value)

    result = dump_span_attribute_value(value)

    # Must not raise; fall back result is a valid JSON string containing repr(value).
    assert result == json.dumps(repr(value), ensure_ascii=False)


@pytest.mark.parametrize(
    ("model_name", "model_provider", "expected_provider"),
    [
        ("databricks-claude-opus-4-8", None, "databricks"),
        ("databricks/databricks-claude-opus-4-8", None, "databricks"),
        ("databricks-claude-opus-4-8", "databricks", "databricks"),
        ("databricks-claude-opus-4-8", "anthropic", "databricks"),
        ("databricks/databricks-claude-opus-4-8", "anthropic", "databricks"),
        ("gpt-4o", None, None),
    ],
)
def test_cost_calculation_uses_expected_provider(model_name, model_provider, expected_provider):
    with mock.patch("litellm.cost_per_token", wraps=litellm.cost_per_token) as cost_per_token:
        result = calculate_cost_by_model_and_token_usage(
            model_name,
            {TokenUsageKey.INPUT_TOKENS: 1_000, TokenUsageKey.OUTPUT_TOKENS: 500},
            model_provider,
        )

    kwargs = {
        "model": model_name,
        "prompt_tokens": 1_000,
        "completion_tokens": 500,
    }
    if expected_provider:
        kwargs["custom_llm_provider"] = expected_provider
    cost_per_token.assert_called_once_with(**kwargs)
    assert result is not None
    assert result[CostKey.TOTAL_COST] > 0


def test_trace_json_encoder_does_not_warn_on_pydantic_type_mismatch():
    class Delta(BaseModel):
        content: str | None = None

    content = [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "I"}]}]
    delta = Delta.model_construct(content=content)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = json.dumps(delta, cls=TraceJSONEncoder)

    assert json.loads(result) == {"content": content}


def test_trace_json_encoder_serializes_numpy_objects():
    np = pytest.importorskip("numpy")

    value = {
        "array": np.arange(5000),
        "embedding": np.full((2, 3), 0.5, dtype=np.float32),
        "float32": np.float32(0.5),
        "int64": np.int64(7),
        "bool": np.bool_(True),
    }

    assert json.loads(json.dumps(value, cls=TraceJSONEncoder)) == {
        "array": list(range(5000)),
        "embedding": [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
        "float32": 0.5,
        "int64": 7,
        "bool": True,
    }


def test_trace_json_encoder_serializes_extended_precision_numpy_objects():
    np = pytest.importorskip("numpy")

    value = {
        "longdouble": np.longdouble(1.5),
        "clongdouble": np.clongdouble(1 + 2j),
        "array": np.array([1.5, 2.5], dtype=np.longdouble),
    }

    assert json.loads(json.dumps(value, cls=TraceJSONEncoder)) == {
        "longdouble": str(np.longdouble(1.5)),
        "clongdouble": str(np.clongdouble(1 + 2j)),
        "array": [str(np.longdouble(1.5)), str(np.longdouble(2.5))],
    }


def test_trace_decorator_records_numpy_inputs_and_outputs():
    np = pytest.importorskip("numpy")

    @mlflow.trace
    def embed(n):
        return {"vector": np.arange(n), "score": np.float32(0.5)}

    embed(np.int64(3))

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id(), flush=True)
    span = trace.data.spans[0]
    assert span.inputs == {"n": 3}
    assert span.outputs == {"vector": [0, 1, 2], "score": 0.5}


@pytest.mark.parametrize(
    "location",
    [
        None,
        "",
        "global",
        "GLOBAL",
        "eu",
        "europe-west4",
        "bogus",
        123,
        True,
        1.5,
        ["eu"],
        {"region": "eu"},
    ],
)
@pytest.mark.parametrize("use_litellm", [False, True])
def test_cost_regional_endpoint_uplift(location, monkeypatch, use_litellm):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    usage = {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 200}
    with mock.patch.dict("sys.modules", {} if use_litellm else {"litellm": None}):
        base = calculate_cost_by_model_and_token_usage("gemini-3.5-flash", usage, "vertex_ai")
        result = calculate_cost_by_model_and_token_usage(
            "gemini-3.5-flash", usage, "vertex_ai", model_region=location
        )
    assert base is not None
    multiplier = 1.1 if location in ("eu", "europe-west4", "bogus") else 1.0
    assert result == pytest.approx({key: value * multiplier for key, value in base.items()})


@pytest.mark.parametrize("location", [None, "", "global", "GLOBAL", "eu", "europe-west4", "bogus"])
@pytest.mark.parametrize("multiplier", [None, 1.1])
@pytest.mark.parametrize("model", ["gemini-3.1-pro-preview", "not-in-native-catalog"])
def test_regional_endpoint_preserves_older_litellm_tier_pricing(location, multiplier, model):
    usage = {"input_tokens": 300000, "output_tokens": 1000, "cache_read_input_tokens": 1000}

    # This explicit older signature rejects vertex_location. Its tier-aware result differs
    # from the native calculator's flat rate, and must survive adding endpoint metadata.
    def older_cost_per_token(
        model, prompt_tokens, completion_tokens, custom_llm_provider, cache_read_input_tokens
    ):
        return 1.2, 0.018

    info = {"regional_endpoint_uplift_multiplier": multiplier} if multiplier else None
    with (
        mock.patch("litellm.cost_per_token", side_effect=older_cost_per_token) as litellm_cost,
        mock.patch(
            "mlflow.tracing.utils._lookup_model_info", return_value=info
        ) as lookup_model_info,
        mock.patch("mlflow.tracing.utils._cost_from_model_info") as native_cost,
    ):
        result = calculate_cost_by_model_and_token_usage(
            model, usage, "vertex_ai", model_region=location
        )
    litellm_cost.assert_called_once_with(
        model=model,
        prompt_tokens=300000,
        completion_tokens=1000,
        custom_llm_provider="vertex_ai",
        cache_read_input_tokens=1000,
    )
    native_cost.assert_not_called()
    regional = location in ("eu", "europe-west4", "bogus")
    if regional:
        lookup_model_info.assert_called_once_with(model, "vertex_ai")
    else:
        lookup_model_info.assert_not_called()
    uplift = multiplier if regional and multiplier else 1.0
    assert result == pytest.approx({
        "input_cost": 1.2 * uplift,
        "output_cost": 0.018 * uplift,
        "total_cost": 1.218 * uplift,
    })


@pytest.mark.parametrize("use_litellm", [False, True])
def test_regional_endpoint_uplift_from_custom_catalog(tmp_path, monkeypatch, use_litellm):
    catalog = {
        "schema_version": "1.0",
        "models": {
            "gemini-test": {
                "pricing": {
                    "input_per_million_tokens": 10.0,
                    "output_per_million_tokens": 20.0,
                    "cache_read_per_million_tokens": 1.0,
                    "regional_endpoint_uplift_multiplier": 1.1,
                }
            }
        },
    }
    (tmp_path / "vertex_ai.json").write_text(json.dumps(catalog))
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", tmp_path.as_uri())
    _get_remote_cache().clear()
    try:
        with (
            mock.patch("litellm.cost_per_token") as litellm_cost,
            mock.patch.dict("sys.modules", {} if use_litellm else {"litellm": None}),
        ):
            result = calculate_cost_by_model_and_token_usage(
                "gemini-test",
                {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 200},
                "vertex_ai",
                model_region="eu",
            )
            litellm_cost.assert_not_called()
        assert result == pytest.approx({
            "input_cost": (0.008 + 0.0002) * 1.1,
            "output_cost": 0.01 * 1.1,
            "total_cost": (0.008 + 0.0002 + 0.01) * 1.1,
        })
    finally:
        _get_remote_cache().clear()


def test_calculate_span_cost_forwards_model_region(monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    span = mock.Mock(spec=LiveSpan)
    attributes = {
        SpanAttributeKey.MODEL: "gemini-3.5-flash",
        SpanAttributeKey.MODEL_PROVIDER: "vertex_ai",
        SpanAttributeKey.MODEL_REGION: "eu",
        SpanAttributeKey.CHAT_USAGE: {"input_tokens": 1000},
    }
    span.get_attribute.side_effect = attributes.get
    with mock.patch.dict("sys.modules", {"litellm": None}):
        cost = calculate_span_cost(span)
        expected = calculate_cost_by_model_and_token_usage(
            "gemini-3.5-flash", {"input_tokens": 1000}, "vertex_ai", model_region="eu"
        )
    assert cost == expected


def test_vertex_claude_regional_cost_with_and_without_litellm(monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    model = "claude-sonnet-4-5"
    usage = {"input_tokens": 1000, "output_tokens": 500}
    base = builtin_cost_per_token(model, 1000, 500, custom_llm_provider="vertex_ai")
    with mock.patch.dict("sys.modules", {"litellm": None}):
        native_cost = calculate_cost_by_model_and_token_usage(
            model, usage, "vertex_ai", model_region="us-east5"
        )
    with mock.patch("litellm.cost_per_token", return_value=base) as litellm_cost:
        cost = calculate_cost_by_model_and_token_usage(
            model, usage, "vertex_ai", model_region="us-east5"
        )
    litellm_cost.assert_called_once_with(
        model=model, prompt_tokens=1000, completion_tokens=500, custom_llm_provider="vertex_ai"
    )
    assert native_cost == pytest.approx(cost)
    assert cost["total_cost"] == pytest.approx(sum(base) * 1.1)


@pytest.mark.parametrize("location", ["global", "eu"])
@pytest.mark.parametrize(
    "model",
    ["gemini-flash-latest", "gemini-pro-latest", "gemini-flash-lite-latest", "gemma-3-27b-it"],
)
def test_vertex_gemini_alias_priced_with_litellm(model, location, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    result = calculate_cost_by_model_and_token_usage(
        model, {"input_tokens": 1000, "output_tokens": 500}, "vertex_ai", model_region=location
    )
    expected = builtin_cost_per_token(model, 1000, 500, custom_llm_provider="gemini")
    assert result == pytest.approx({
        "input_cost": expected[0],
        "output_cost": expected[1],
        "total_cost": sum(expected),
    })
    if model == "gemini-flash-latest":
        assert result["total_cost"] == pytest.approx(0.002625)


@pytest.mark.parametrize("location", ["global", "eu"])
@pytest.mark.parametrize("missing_price", [None, ValueError("Model not priced by LiteLLM")])
@pytest.mark.parametrize("model", ["gemini-flash-latest", "gemini-3.5-flash"])
def test_native_catalog_fills_missing_litellm_price(model, location, missing_price, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    usage = {
        "input_tokens": 1000,
        "output_tokens": 500,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 100,
        "cache_creation_input_tokens_above_1hr": 50,
    }
    expected = builtin_cost_per_token(
        model,
        1000,
        500,
        cache_read_input_tokens=100,
        cache_creation_input_tokens=100,
        cache_creation_input_tokens_above_1hr=50,
        custom_llm_provider="vertex_ai" if model == "gemini-3.5-flash" else "gemini",
        vertex_location=location,
    )
    with (
        mock.patch(
            "litellm.cost_per_token", side_effect=missing_price, return_value=None
        ) as litellm_cost,
        mock.patch(
            "mlflow.tracing.utils._cost_from_model_info", wraps=_cost_from_model_info
        ) as native_cost,
        mock.patch(
            "mlflow.tracing.utils._load_bundled_provider", wraps=_load_bundled_provider
        ) as load_provider,
    ):
        result = calculate_cost_by_model_and_token_usage(
            model, usage, "vertex_ai", model_region=location
        )
    assert litellm_cost.call_count == 2
    provider = "vertex_ai" if model == "gemini-3.5-flash" else "gemini"
    native_cost.assert_called_once_with(
        _load_bundled_provider(provider)[model],
        1000,
        500,
        cache_read_input_tokens=100,
        cache_creation_input_tokens=100,
        cache_creation_input_tokens_above_1hr=50,
        vertex_location=location,
    )
    assert load_provider.call_args_list == (
        [mock.call("vertex_ai")]
        if provider == "vertex_ai"
        else [mock.call("vertex_ai"), mock.call("gemini")]
    )
    assert result == pytest.approx({
        "input_cost": expected[0],
        "output_cost": expected[1],
        "total_cost": sum(expected),
    })


@pytest.mark.parametrize(
    "model",
    [
        "deep-research-max-preview-04-2026",
        "gemini-1.5-flash",
        "gemini-2.0-flash-exp-image-generation",
        "gemini-2.5-flash-native-audio-latest",
        "gemini-2.5-flash-native-audio-preview-09-2025",
        "gemini-2.5-flash-native-audio-preview-12-2025",
        "gemini-3.1-flash-live-preview",
        "gemini-3.5-live-translate-preview",
        "gemini-exp-1114",
        "gemini-exp-1206",
        "gemini-flash-latest",
        "gemini-flash-lite-latest",
        "gemini-gemma-2-27b-it",
        "gemini-gemma-2-9b-it",
        "gemini-pro-latest",
        "gemini-robotics-er-1.6-preview",
        "gemini-robotics-er-2-streaming-preview",
        "gemma-3-27b-it",
        "gemma-4-31b-it",
        "genie-4",
        "learnlm-1.5-pro-experimental",
        "lyria-3-clip-preview",
        "lyria-3-pro-preview",
        "lyria-3.5",
        "lyria-3.5-clip-preview",
        "lyria-3.5-pro-preview",
        "lyria-realtime-exp",
        "nano-banana-pro-preview",
        "veo-3.1-lite-generate-preview",
    ],
)
def test_vertex_gemini_only_catalog_models_have_fallback(model, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    usage = {"input_tokens": 1000, "output_tokens": 500}
    expected = builtin_cost_per_token(
        model, 1000, 500, custom_llm_provider="gemini", vertex_location="eu"
    )
    with mock.patch("litellm.cost_per_token", return_value=None) as litellm_cost:
        result = calculate_cost_by_model_and_token_usage(
            model, usage, "vertex_ai", model_region="eu"
        )
    assert litellm_cost.call_count == 2
    assert expected is not None
    assert result == pytest.approx({
        "input_cost": expected[0],
        "output_cost": expected[1],
        "total_cost": sum(expected),
    })


@pytest.mark.parametrize("provider", ["custom_vllm", "anthropic", "gemini", None, "vertex_ai"])
def test_missing_litellm_price_does_not_scan_unrelated_catalogs(provider, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    model = "claude-3-haiku-20240307"
    assert sum(builtin_cost_per_token(model, 1000, 500, custom_llm_provider="anthropic")) == (
        pytest.approx(0.000875)
    )
    with (
        mock.patch("litellm.cost_per_token", side_effect=ValueError("Unpriced model")),
        mock.patch(
            "mlflow.tracing.utils._load_bundled_provider", wraps=_load_bundled_provider
        ) as load_provider,
    ):
        result = calculate_cost_by_model_and_token_usage(
            model, {"input_tokens": 1000, "output_tokens": 500}, provider
        )
    assert result is None
    if provider == "vertex_ai":
        assert load_provider.call_args_list == [mock.call("vertex_ai"), mock.call("gemini")]
    else:
        load_provider.assert_not_called()


@pytest.mark.parametrize("use_litellm", [False, True])
@pytest.mark.parametrize("location", ["global", "eu"])
@pytest.mark.parametrize("gemini_multiplier", [None, 1.1])
@pytest.mark.parametrize("vertex_entry", ["missing", "model_missing", "unpriced", "priced", "free"])
def test_custom_gemini_catalog_prices_vertex_calls(
    tmp_path, monkeypatch, use_litellm, location, gemini_multiplier, vertex_entry
):
    model = "gemini-2.5-flash"
    gemini_pricing = {"input_per_million_tokens": 100.0, "output_per_million_tokens": 100.0}
    if gemini_multiplier is not None:
        gemini_pricing["regional_endpoint_uplift_multiplier"] = gemini_multiplier
    (tmp_path / "gemini.json").write_text(
        json.dumps({"schema_version": "1.0", "models": {model: {"pricing": gemini_pricing}}})
    )
    if vertex_entry != "missing":
        vertex_pricing = {
            "input_per_million_tokens": 0.0 if vertex_entry == "free" else 300.0,
            "output_per_million_tokens": 0.0 if vertex_entry == "free" else 400.0,
            "regional_endpoint_uplift_multiplier": 1.2,
        }
        entry = {"mode": "chat"} if vertex_entry == "unpriced" else {"pricing": vertex_pricing}
        (tmp_path / "vertex_ai.json").write_text(
            json.dumps({
                "schema_version": "1.0",
                "models": {"other-model" if vertex_entry == "model_missing" else model: entry},
            })
        )
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", tmp_path.as_uri())
    _get_remote_cache().clear()
    try:
        with (
            mock.patch("litellm.cost_per_token") as litellm_cost,
            mock.patch("mlflow.tracing.utils.builtin_cost_per_token") as builtin_cost,
            mock.patch("mlflow.tracing.utils._load_bundled_provider") as bundled_catalog,
            mock.patch.dict("sys.modules", {} if use_litellm else {"litellm": None}),
        ):
            result = calculate_cost_by_model_and_token_usage(
                model,
                {"input_tokens": 1_000_000, "output_tokens": 1_000_000},
                "vertex_ai",
                model_region=location,
            )
        litellm_cost.assert_not_called()
        builtin_cost.assert_not_called()
        bundled_catalog.assert_not_called()
        if vertex_entry in ("priced", "free"):
            input_cost = 0.0 if vertex_entry == "free" else 300.0
            output_cost = 0.0 if vertex_entry == "free" else 400.0
            multiplier = 1.2
        else:
            input_cost = output_cost = 100.0
            multiplier = gemini_multiplier or 1.0
        uplift = multiplier if location == "eu" else 1.0
        assert result == pytest.approx({
            "input_cost": input_cost * uplift,
            "output_cost": output_cost * uplift,
            "total_cost": (input_cost + output_cost) * uplift,
        })
    finally:
        _get_remote_cache().clear()


@pytest.mark.parametrize("use_litellm", [False, True])
def test_custom_catalog_provider_selection_preserves_invalid_provider_fallback(
    monkeypatch, use_litellm
):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    usage = {"input_tokens": 1000, "output_tokens": 500}
    with mock.patch.dict("sys.modules", {} if use_litellm else {"litellm": None}):
        expected = calculate_cost_by_model_and_token_usage("gpt-4o", usage)
        result = calculate_cost_by_model_and_token_usage("gpt-4o", usage, 123)
    assert expected is not None
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("use_litellm", [False, True])
@pytest.mark.parametrize("provider", [123, True, 1.5, ["vertex_ai"], {"provider": "vertex_ai"}])
@pytest.mark.parametrize("model", ["gpt-4o", "no-such-model-xyz"])
def test_malformed_provider_metadata_uses_bare_model_pricing(
    monkeypatch, use_litellm, provider, model
):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    usage = {"input_tokens": 1000, "output_tokens": 500}
    with mock.patch.dict("sys.modules", {} if use_litellm else {"litellm": None}):
        expected = calculate_cost_by_model_and_token_usage(model, usage)
        result = calculate_cost_by_model_and_token_usage(model, usage, provider)
    if model == "no-such-model-xyz":
        assert expected is None
        assert result is None
    else:
        assert expected is not None
        assert result == pytest.approx(expected)
