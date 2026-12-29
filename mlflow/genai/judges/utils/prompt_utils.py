"""Prompt formatting and manipulation utilities for judge models."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_origin

import pydantic

from mlflow.exceptions import MlflowException
from mlflow.genai.utils.message_utils import pydantic_to_response_format
from mlflow.protos.databricks_pb2 import BAD_REQUEST

if TYPE_CHECKING:
    from mlflow.genai.judges.base import JudgeField
    from mlflow.types.llm import ChatMessage


class DatabricksLLMJudgePrompts(NamedTuple):
    """Result of splitting ChatMessage list for Databricks API."""

    system_prompt: str | None
    user_prompt: str


def format_prompt(prompt: str, **values) -> str:
    """Format double-curly variables in the prompt template."""
    if not values:
        return prompt
    # Replace all variables in a single pass, so text inserted for one variable is never treated
    # as a placeholder for another (e.g. a value that contains "{{ context }}").
    pattern = re.compile(r"\{\{\s*(" + "|".join(map(re.escape, values)) + r")\s*\}\}")
    return pattern.sub(lambda match: str(values[match.group(1)]), prompt)


def is_pydantic_model_type(t: Any) -> bool:
    return isinstance(t, type) and issubclass(t, pydantic.BaseModel) and t is not pydantic.BaseModel


def format_type(value_type: Any) -> str:
    if value_type in (str, int, float, bool):
        return value_type.__name__
    elif get_origin(value_type) is Literal:
        return str(value_type).replace("typing.", "")
    elif is_pydantic_model_type(value_type):
        # Spell out the structure for models that don't get the schema as a response_format.
        # Use the strict schema so the prompt agrees with the response_format that is sent.
        # Wrap in an object: a recursive model's root is a bare $ref, and the strict-schema
        # pass would drop the sibling $defs it points to.
        wrapper = pydantic.create_model("ResponseFormat", result=(value_type, ...))
        schema = pydantic_to_response_format(wrapper)["json_schema"]["schema"]
        return f"JSON value matching the result property of this schema: {json.dumps(schema)}"
    # dict and list
    return str(value_type)


def add_output_format_instructions(prompt: str, output_fields: list["JudgeField"]) -> str:
    """
    Add structured output format instructions to a judge prompt.

    This ensures the LLM returns a JSON response with the expected fields,
    matching the expected format for the invoke_judge_model function.

    Args:
        prompt: The formatted prompt with template variables filled in
        output_fields: List of JudgeField objects defining output fields.

    Returns:
        The prompt with output format instructions appended
    """
    field_descriptions = "\n".join(
        f"- {field.name} ({format_type(field.value_type)}): {field.description}"
        for field in output_fields
    )

    output_format_instructions = f"""

You *must* format your evaluation rating as a JSON object with the following fields (no markdown). \
Pay close attention to the field type of the evaluation rating (string, boolean, numeric, etc.), \
and ensure that it conforms to the instructions.

{field_descriptions}"""
    return prompt + output_format_instructions


def _split_messages_for_databricks(messages: list["ChatMessage"]) -> DatabricksLLMJudgePrompts:
    """
    Split a list of ChatMessage objects into system and user prompts for Databricks API.

    Args:
        messages: List of ChatMessage objects to split.

    Returns:
        DatabricksLLMJudgePrompts namedtuple with system_prompt and user_prompt fields.
        The system_prompt may be None.

    Raises:
        MlflowException: If the messages list is empty or invalid.
    """
    from mlflow.types.llm import ChatMessage

    if not messages:
        raise MlflowException(
            "Invalid prompt format: expected non-empty list of ChatMessage",
            error_code=BAD_REQUEST,
        )

    system_prompt = None
    user_parts = []

    for msg in messages:
        if isinstance(msg, ChatMessage):
            if msg.role == "system":
                # Use the first system message as the actual system prompt for the API.
                # Any subsequent system messages are appended to the user prompt to preserve
                # their content and maintain the order in which they appear in the submitted
                # evaluation payload.
                if system_prompt is None:
                    system_prompt = msg.content
                else:
                    user_parts.append(f"System: {msg.content}")
            elif msg.role == "user":
                user_parts.append(msg.content)
            elif msg.role == "assistant":
                user_parts.append(f"Assistant: {msg.content}")

    user_prompt = "\n\n".join(user_parts) if user_parts else ""

    return DatabricksLLMJudgePrompts(system_prompt=system_prompt, user_prompt=user_prompt)
