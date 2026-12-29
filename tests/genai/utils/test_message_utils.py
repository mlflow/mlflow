from enum import Enum

import pydantic
import pytest

from mlflow.genai.utils.message_utils import (
    _enforce_strict_json_schema,
    pydantic_to_response_format,
    serialize_messages_to_prompts,
)
from mlflow.types.llm import ChatMessage, FunctionToolCallArguments, ToolCall


@pytest.mark.parametrize(
    ("messages", "expected_user_prompt", "expected_system_prompt"),
    [
        # Basic user message (object)
        (
            [ChatMessage(role="user", content="Hello")],
            "Hello",
            None,
        ),
        # Basic user message (dict)
        (
            [{"role": "user", "content": "Hello"}],
            "Hello",
            None,
        ),
        # System + user messages (object)
        (
            [
                ChatMessage(role="system", content="You are helpful."),
                ChatMessage(role="user", content="Hello"),
            ],
            "Hello",
            "You are helpful.",
        ),
        # System + user messages (dict)
        (
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ],
            "Hello",
            "You are helpful.",
        ),
        # Multiple user messages (object)
        (
            [
                ChatMessage(role="user", content="First"),
                ChatMessage(role="user", content="Second"),
            ],
            "First\n\nSecond",
            None,
        ),
        # Multiple user messages (dict)
        (
            [
                {"role": "user", "content": "First"},
                {"role": "user", "content": "Second"},
            ],
            "First\n\nSecond",
            None,
        ),
        # Empty messages
        (
            [],
            "",
            None,
        ),
    ],
    ids=[
        "basic_user_object",
        "basic_user_dict",
        "system_user_object",
        "system_user_dict",
        "multiple_users_object",
        "multiple_users_dict",
        "empty_messages",
    ],
)
def test_serialize_messages_basic(messages, expected_user_prompt, expected_system_prompt):
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == expected_user_prompt
    assert system_prompt == expected_system_prompt


def test_assistant_message_with_content_object():
    messages = [
        ChatMessage(role="user", content="Hello"),
        ChatMessage(role="assistant", content="Hi there!"),
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == "Hello\n\nAssistant: Hi there!"
    assert system_prompt is None


def test_assistant_message_with_content_dict():
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == "Hello\n\nAssistant: Hi there!"
    assert system_prompt is None


def test_assistant_message_with_tool_calls():
    tool_call = ToolCall(
        function=FunctionToolCallArguments(name="search", arguments='{"query": "test"}')
    )
    messages = [
        ChatMessage(role="user", content="Search for info"),
        ChatMessage(role="assistant", tool_calls=[tool_call]),
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == "Search for info\n\nAssistant: [Called tools]"
    assert system_prompt is None


def test_assistant_message_with_tool_calls_dict():
    messages = [
        {"role": "user", "content": "Search for info"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "function": {}}]},
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == "Search for info\n\nAssistant: [Called tools]"
    assert system_prompt is None


def test_tool_message_with_name_object():
    messages = [
        ChatMessage(role="user", content="Search"),
        ChatMessage(role="tool", name="search_tool", content='{"results": ["a", "b"]}'),
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == 'Search\n\nTool search_tool: {"results": ["a", "b"]}'
    assert system_prompt is None


def test_tool_message_with_name_dict():
    messages = [
        {"role": "user", "content": "Search"},
        {"role": "tool", "name": "search_tool", "content": '{"results": ["a", "b"]}'},
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == 'Search\n\nTool search_tool: {"results": ["a", "b"]}'
    assert system_prompt is None


def test_tool_message_without_name_dict():
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "tool", "content": "Tool result"},
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == "Hello\n\ntool: Tool result"
    assert system_prompt is None


def test_custom_role_dict():
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "developer", "content": "Custom message"},
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == "Hello\n\ndeveloper: Custom message"
    assert system_prompt is None


def test_full_conversation_object():
    tool_call = ToolCall(
        function=FunctionToolCallArguments(name="search", arguments='{"query": "test"}')
    )
    messages = [
        ChatMessage(role="system", content="Be helpful"),
        ChatMessage(role="user", content="Query"),
        ChatMessage(role="assistant", content="Response"),
        ChatMessage(role="user", content="Search please"),
        ChatMessage(role="assistant", tool_calls=[tool_call]),
        ChatMessage(role="tool", name="search", content="Results"),
        ChatMessage(role="user", content="Follow-up"),
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    expected = (
        "Query\n\nAssistant: Response\n\nSearch please\n\n"
        "Assistant: [Called tools]\n\nTool search: Results\n\nFollow-up"
    )
    assert user_prompt == expected
    assert system_prompt == "Be helpful"


def test_full_conversation_dict():
    messages = [
        {"role": "system", "content": "Be helpful"},
        {"role": "user", "content": "Query"},
        {"role": "assistant", "content": "Response"},
        {"role": "user", "content": "Follow-up"},
    ]
    user_prompt, system_prompt = serialize_messages_to_prompts(messages)
    assert user_prompt == "Query\n\nAssistant: Response\n\nFollow-up"
    assert system_prompt == "Be helpful"


def test_pydantic_to_response_format():
    class MySchema(pydantic.BaseModel):
        name: str
        score: int

    result = pydantic_to_response_format(MySchema)

    assert result["type"] == "json_schema"
    assert result["json_schema"]["name"] == "MySchema"
    # OpenAI / Azure strict structured outputs (used by the MLflow AI Gateway) reject
    # the request unless the schema declares strict=True and additionalProperties=False.
    assert result["json_schema"]["strict"] is True
    schema = result["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert "name" in schema["properties"]
    assert "score" in schema["properties"]


def test_pydantic_to_response_format_sets_additional_properties_on_nested_objects():
    class Address(pydantic.BaseModel):
        city: str

    class Person(pydantic.BaseModel):
        name: str
        addresses: list[Address]
        primary_address: Address

    result = pydantic_to_response_format(Person)
    schema = result["json_schema"]["schema"]

    assert result["json_schema"]["strict"] is True
    assert schema["additionalProperties"] is False
    # Every nested object - including those under $defs reached via list items and
    # direct references - must also declare additionalProperties=False under strict mode.
    assert schema["$defs"]["Address"]["additionalProperties"] is False


def test_pydantic_to_response_format_removes_keywords_from_ref_nodes():
    class Severity(str, Enum):
        LOW = "low"
        HIGH = "high"

    class Result(pydantic.BaseModel):
        severity: Severity = pydantic.Field(description="Severity of the result")

    result = pydantic_to_response_format(Result)
    schema = result["json_schema"]["schema"]

    assert schema["properties"]["severity"] == {"$ref": "#/$defs/Severity"}


def test_enforce_strict_json_schema_detects_objects_without_explicit_type():
    # Object nodes that omit an explicit "type": "object" (identified by the presence
    # of "properties") must still get additionalProperties=False under strict mode.
    schema = {
        "properties": {
            "nested": {"properties": {"x": {"type": "string"}}},
        },
        "title": "NoType",
    }
    _enforce_strict_json_schema(schema)

    assert schema["additionalProperties"] is False
    assert schema["properties"]["nested"]["additionalProperties"] is False


def test_enforce_strict_json_schema_preserves_free_form_map_fields():
    class ModelWithTags(pydantic.BaseModel):
        tags: dict[str, str]

    schema = pydantic_to_response_format(ModelWithTags)["json_schema"]["schema"]

    assert schema["additionalProperties"] is False
    assert schema["properties"]["tags"]["additionalProperties"] == {"type": "string"}


def test_enforce_strict_json_schema_does_not_modify_schema_maps():
    class ModelWithPropertiesField(pydantic.BaseModel):
        properties: str

    schema = pydantic_to_response_format(ModelWithPropertiesField)["json_schema"]["schema"]

    assert "additionalProperties" not in schema["properties"]
    assert schema["properties"]["properties"]["type"] == "string"


def test_enforce_strict_json_schema_leaves_literal_data_unchanged():
    literal = {"default": 1, "properties": {"x": 1}}
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "object", "const": literal, "examples": [literal], "enum": [literal]},
        },
    }

    _enforce_strict_json_schema(schema)

    assert schema["additionalProperties"] is False
    prop = schema["properties"]["a"]
    assert prop["const"] == literal
    assert prop["examples"] == [literal]
    assert prop["enum"] == [literal]


def test_enforce_strict_json_schema_requires_all_properties_in_nested_defs():
    class Inner(pydantic.BaseModel):
        a: int
        b: str = "x"

    class Outer(pydantic.BaseModel):
        inner: Inner
        items: list[Inner] = []

    schema = pydantic_to_response_format(Outer)["json_schema"]["schema"]

    assert schema["required"] == ["inner", "items"]
    assert "default" not in schema["properties"]["items"]
    assert schema["$defs"]["Inner"]["required"] == ["a", "b"]
    assert "default" not in schema["$defs"]["Inner"]["properties"]["b"]


def test_enforce_strict_json_schema_keeps_nullable_optional_fields_nullable():
    class WithOptional(pydantic.BaseModel):
        note: str | None = None

    schema = pydantic_to_response_format(WithOptional)["json_schema"]["schema"]

    assert schema["required"] == ["note"]
    assert schema["properties"]["note"] == {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        "title": "Note",
    }


def test_enforce_strict_json_schema_strips_non_null_default():
    class WithDefault(pydantic.BaseModel):
        score: int = 3

    schema = pydantic_to_response_format(WithDefault)["json_schema"]["schema"]

    assert schema["required"] == ["score"]
    assert schema["properties"]["score"] == {"title": "Score", "type": "integer"}


def test_enforce_strict_json_schema_keeps_property_named_default():
    class WithDefaultField(pydantic.BaseModel):
        default: str

    schema = pydantic_to_response_format(WithDefaultField)["json_schema"]["schema"]

    assert schema["required"] == ["default"]
    assert schema["properties"]["default"]["type"] == "string"
