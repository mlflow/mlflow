import json

import pytest

from mlflow.gateway.uc_function_utils import (
    ParseResult,
    join_uc_functions,
    parse_uc_functions,
    prepend_uc_functions,
)


@pytest.mark.parametrize("prefix", ["", "prefix\n"])
@pytest.mark.parametrize("suffix", ["", "\nsuffix"])
def test_parse_uc_functions_preserves_multiline_pairs(prefix, suffix):
    pairs = [
        ({"name": "first", "arguments": {"value": "a\nb"}}, {"value": 1}),
        ({"name": "second", "arguments": {}}, {"error": "unavailable"}),
    ]
    content = prefix + join_uc_functions(pairs) + suffix
    assert parse_uc_functions(content) == ParseResult(
        tool_calls=[call for call, _ in pairs],
        tool_messages=[result for _, result in pairs],
    )


@pytest.mark.parametrize("num_pairs", [1, 3])
@pytest.mark.parametrize("prepend_content", [None, "", "Synthetic answer"])
def test_parse_uc_functions_round_trip(num_pairs, prepend_content):
    pairs = [
        (
            {
                "id": f"call_synthetic_{i}",
                "name": "test_catalog.test_schema.test_function",
                "arguments": "{}",
            },
            {"tool_call_id": f"call_synthetic_{i}", "content": str(i)},
        )
        for i in range(num_pairs)
    ]
    content = (
        join_uc_functions(pairs)
        if prepend_content is None
        else prepend_uc_functions(prepend_content, pairs)
    )
    assert parse_uc_functions(content) == ParseResult(
        tool_calls=[call for call, _ in pairs],
        tool_messages=[result for _, result in pairs],
    )


@pytest.mark.parametrize(
    "content",
    [
        "",
        "no function calls",
        "\n<uc_function_call>\n{}\n</uc_function_call>\n",
        "\n<uc_function_call>\n{}\n</uc_function_call>\n\n<uc_function_result>\n{}",
        "\n<uc_function_call>\n{}\n</uc_function_call>\n<uc_function_result>\n{}\n</uc_function_result>\n",
    ],
)
def test_parse_uc_functions_requires_complete_pairs(content):
    assert parse_uc_functions(content) is None


def test_parse_uc_functions_rejects_invalid_json():
    content = (
        "\n<uc_function_call>\ninvalid\n</uc_function_call>\n"
        "\n<uc_function_result>\n{}\n</uc_function_result>\n"
    )
    with pytest.raises(json.JSONDecodeError, match="Expecting value"):
        parse_uc_functions(content)


@pytest.mark.timeout(5)
@pytest.mark.parametrize("result_start", ["", "\n</uc_function_call>\n\n<uc_function_result>\n"])
def test_parse_uc_functions_handles_many_unclosed_markers(result_start):
    content = "\n<uc_function_call>\n" * 65536 + result_start
    assert parse_uc_functions(content) is None
