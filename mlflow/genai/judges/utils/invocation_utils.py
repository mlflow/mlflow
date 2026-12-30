"""Main invocation utilities for judge models."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import pydantic

if TYPE_CHECKING:
    from mlflow.entities.trace import Trace
    from mlflow.genai.judges.tools.registry import JudgeToolRegistry
    from mlflow.types.llm import ChatMessage

from mlflow.entities.assessment import Feedback
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.adapters.base_adapter import AdapterInvocationInput
from mlflow.genai.judges.adapters.databricks_managed_judge_adapter import (
    _run_databricks_agentic_loop,
)
from mlflow.genai.judges.adapters.utils import get_adapter
from mlflow.genai.judges.constants import _DATABRICKS_DEFAULT_JUDGE_MODEL
from mlflow.genai.judges.model_api import ModelAPI, _parse_model_api, _select_model_api_mode
from mlflow.genai.judges.utils.parsing_utils import _strip_markdown_code_blocks
from mlflow.telemetry.events import InvokeCustomJudgeModelEvent
from mlflow.telemetry.track import record_usage_event

_logger = logging.getLogger(__name__)


class FieldExtraction(pydantic.BaseModel):
    """Schema for extracting inputs and outputs from traces using LLM."""

    inputs: str = pydantic.Field(description="The user's original request or question")
    outputs: str = pydantic.Field(description="The system's final response")


@record_usage_event(InvokeCustomJudgeModelEvent)
def invoke_judge_model(
    model_uri: str,
    prompt: str | list["ChatMessage"],
    assessment_name: str,
    trace: Trace | None = None,
    num_retries: int = 10,
    response_format: type[pydantic.BaseModel] | None = None,
    use_case: str | None = None,
    inference_params: dict[str, Any] | None = None,
    base_url: str | None = None,
    extra_headers: dict[str, str] | None = None,
    model_api: ModelAPI | None = None,
    max_iterations: int | None = None,
    tool_registry: "JudgeToolRegistry | None" = None,
) -> Feedback:
    """
    Invoke the judge model.

    Routes to the appropriate adapter based on the model URI and configuration.
    Uses a factory pattern to select the correct adapter:
    - DatabricksManagedJudgeAdapter: For the default Databricks judge
    - GatewayAdapter: For native AI Gateway providers
    - LiteLLMAdapter: Fallback for providers not supported by the gateway

    Args:
        model_uri: The model URI.
        prompt: The prompt to evaluate. Can be a string (single prompt) or
                a list of ChatMessage objects.
        assessment_name: The name of the assessment.
        trace: Optional trace object for context.
        num_retries: Number of retries on transient failures when using litellm.
        response_format: Optional Pydantic model class for structured output format.
        use_case: The use case for the chat completion. Only applicable when using the
            Databricks default judge and only used if supported by the installed
            databricks-agents version.
        inference_params: Optional dictionary of inference parameters to pass to the
            model (e.g., temperature, top_p, max_tokens). These parameters allow
            fine-grained control over the model's behavior during evaluation.
        base_url: Optional base URL to route requests through. When specified, all
            requests to the LLM provider will be routed through this URL.
        extra_headers: Optional dictionary of additional HTTP headers to include in
            requests to the LLM provider.
        model_api: Optional API route. ``ModelAPI.RESPONSES`` uses the OpenAI Responses API.
        max_iterations: Optional cap on the tool-calling loop. None uses the
            MLFLOW_JUDGE_MAX_ITERATIONS environment variable.
        tool_registry: Optional registry whose tools are offered and invoked when a trace is
            passed. None uses the global registry.

    Returns:
        Feedback object with the judge's assessment.

    Raises:
        MlflowException: If the model cannot be invoked or dependencies are missing.
    """
    # Validate only: the returned mode is discarded so routing is unchanged.
    _select_model_api_mode(model_uri, _parse_model_api(model_api))
    adapter = get_adapter(model_uri=model_uri, prompt=prompt)

    input_params = AdapterInvocationInput(
        model_uri=model_uri,
        prompt=prompt,
        assessment_name=assessment_name,
        trace=trace,
        num_retries=num_retries,
        response_format=response_format,
        use_case=use_case,
        inference_params=inference_params,
        base_url=base_url,
        extra_headers=extra_headers,
        model_api=model_api,
        max_iterations=max_iterations,
        tool_registry=tool_registry,
    )

    output = adapter.invoke(input_params)
    return output.feedback


def _invoke_databricks_structured_output(
    messages: list["ChatMessage"],
    output_schema: type[pydantic.BaseModel],
    trace: "Trace | None" = None,
) -> pydantic.BaseModel:
    """
    Invoke Databricks chat completions for structured output extraction.

    Uses the gpt-oss-120b model via the Databricks endpoint for agentic tool calling
    to examine trace spans.

    Args:
        messages: List of ChatMessage objects for the conversation.
        output_schema: Pydantic model class defining the expected output structure.
        trace: Optional trace object for context. When provided, enables tool
               calling to examine trace spans.

    Returns:
        Instance of output_schema with the structured data from the LLM.

    Raises:
        MlflowException: If databricks-agents is not installed or invocation fails.
    """
    from mlflow.types.llm import ChatMessage

    judge_messages = [ChatMessage(role=msg.role, content=msg.content) for msg in messages]

    # Add schema instructions to the system message
    schema_instruction = (
        f"\n\nYou must return your response as JSON matching this schema:\n"
        f"{json.dumps(output_schema.model_json_schema(), indent=2)}"
    )
    if judge_messages and judge_messages[0].role == "system":
        judge_messages[0] = ChatMessage(
            role="system",
            content=judge_messages[0].content + schema_instruction,
        )
    else:
        judge_messages.insert(
            0,
            ChatMessage(role="system", content=schema_instruction),
        )

    def parse_structured_output(content: str | None) -> pydantic.BaseModel:
        if not content:
            raise MlflowException("Empty content in final response from Databricks judge")
        try:
            cleaned = _strip_markdown_code_blocks(content)
            response_dict = json.loads(cleaned, strict=False)
            return output_schema(**response_dict)
        except json.JSONDecodeError as e:
            raise MlflowException(
                f"Failed to parse JSON response from Databricks judge: {e}\n\nResponse: {content}"
            ) from e
        except pydantic.ValidationError as e:
            raise MlflowException(
                f"Response does not match expected schema: {e}\n\nResponse: {content}"
            ) from e

    return _run_databricks_agentic_loop(judge_messages, trace, parse_structured_output)


def get_chat_completions_with_structured_output(
    model_uri: str,
    messages: list["ChatMessage"],
    output_schema: type[pydantic.BaseModel],
    trace: Trace | None = None,
    num_retries: int = 10,
    inference_params: dict[str, Any] | None = None,
) -> pydantic.BaseModel:
    """
    Get chat completions from an LLM with structured output conforming to a Pydantic schema.

    This function invokes an LLM and ensures the response matches the provided Pydantic schema.
    When a trace is provided, the LLM can use tool calling to examine trace spans.

    Args:
        model_uri: The model URI (e.g., "openai:/gpt-4", "anthropic:/claude-3",
                   or "databricks" for the default Databricks judge).
        messages: List of ChatMessage objects for the conversation with the LLM.
        output_schema: Pydantic model class defining the expected output structure.
                       The LLM will be instructed to return data matching this schema.
        trace: Optional trace object for context. When provided, enables tool
               calling to examine trace spans.
        num_retries: Number of retries on transient failures. Defaults to 10 with
                     exponential backoff.
        inference_params: Optional dictionary of inference parameters to pass to the
                       model (e.g., temperature, top_p, max_tokens).

    Returns:
        Instance of output_schema with the structured data from the LLM.

    Raises:
        MlflowException: If the LLM invocation fails or the response is not valid JSON.
        ValidationError: If the LLM response does not match the output schema.

    Example:
        .. code-block:: python

            from pydantic import BaseModel, Field
            from mlflow.genai.judges.utils import get_chat_completions_with_structured_output
            from mlflow.types.llm import ChatMessage


            class FieldExtraction(BaseModel):
                inputs: str = Field(description="The user's original request")
                outputs: str = Field(description="The system's final response")


            # Extract fields from a trace where root span lacks input/output
            # but nested spans contain the actual data
            result = get_chat_completions_with_structured_output(
                model_uri="openai:/gpt-4",
                messages=[
                    ChatMessage(role="system", content="Extract fields from the trace"),
                    ChatMessage(role="user", content="Find the inputs and outputs"),
                ],
                output_schema=FieldExtraction,
                trace=trace,  # Trace with nested spans containing actual data
            )
            print(result.inputs)  # Extracted from inner span
            print(result.outputs)  # Extracted from inner span
    """
    # Handle Databricks default judge model
    if model_uri == _DATABRICKS_DEFAULT_JUDGE_MODEL:
        return _invoke_databricks_structured_output(messages, output_schema, trace)

    from mlflow.genai.judges.adapters.gateway_adapter import GatewayAdapter

    if GatewayAdapter.is_applicable(model_uri=model_uri, prompt=messages):
        return GatewayAdapter().invoke_with_structured_output(
            model_uri=model_uri,
            messages=messages,
            output_schema=output_schema,
            trace=trace,
            num_retries=num_retries,
            inference_params=inference_params,
        )

    # Fallback to litellm for providers not supported by the gateway
    from mlflow.genai.judges.adapters.litellm_adapter import (
        _invoke_litellm_and_handle_tools,
        _is_litellm_available,
    )
    from mlflow.metrics.genai.model_utils import _parse_model_uri

    if not _is_litellm_available():
        raise MlflowException(
            f"No suitable adapter found for model_uri='{model_uri}'. "
            "Some providers may require LiteLLM. Install it with: `pip install litellm`",
        )

    model_provider, model_name = _parse_model_uri(model_uri)
    output = _invoke_litellm_and_handle_tools(
        provider=model_provider,
        model_name=model_name,
        messages=messages,
        trace=trace,
        num_retries=num_retries,
        response_format=output_schema,
        inference_params=inference_params,
    )
    cleaned_response = _strip_markdown_code_blocks(output.response)
    try:
        response_dict = json.loads(cleaned_response, strict=False)
    except json.JSONDecodeError as e:
        raise MlflowException(
            f"Failed to parse response from judge model. Response: {output.response}",
        ) from e
    return output_schema(**response_dict)
