import types
from typing import TYPE_CHECKING, Any, Literal, Union, get_args, get_origin

from mlflow.genai.judges.base import Judge
from mlflow.genai.judges.instructions_judge import InstructionsJudge
from mlflow.genai.judges.model_api import ModelAPI
from mlflow.genai.judges.utils.prompt_utils import is_pydantic_model_type
from mlflow.telemetry.events import MakeJudgeEvent
from mlflow.telemetry.track import record_usage_event

if TYPE_CHECKING:
    from mlflow.genai.judges.tools.base import JudgeTool


def _is_optional_pb_value_type(t: Any, pb_value_types: tuple[type, ...]) -> bool:
    """Return True if ``t`` is ``Optional[T]`` or ``T | None`` where ``T`` is a single
    primitive PbValueType (int, float, str, or bool).

    Works for both ``typing.Optional[T]`` and the Python 3.10+ ``T | None`` syntax because
    ``get_args`` returns ``(T, NoneType)`` for both forms uniformly.
    """
    origin = get_origin(t)
    if origin is not Union and origin is not types.UnionType:
        return False
    args = get_args(t)
    non_none_args = [a for a in args if a is not type(None)]
    return len(args) == 2 and len(non_none_args) == 1 and non_none_args[0] in pb_value_types


def _validate_feedback_value_type(feedback_value_type: Any) -> None:
    """
    Validate that feedback_value_type is one of the supported types for serialization.

    Supported types match FeedbackValueType:
    - PbValueType: int, float, str, bool
    - T | None / Optional[T] where T is a single PbValueType
    - Literal types with PbValueType values
    - dict[str, PbValueType]
    - list[PbValueType]
    - a pydantic BaseModel subclass (the value is the validated answer as a dict)
    """

    from mlflow.entities.assessment import PbValueType

    if is_pydantic_model_type(feedback_value_type):
        try:
            feedback_value_type.model_json_schema()
        except Exception as e:
            from mlflow.exceptions import MlflowException

            raise MlflowException.invalid_parameter_value(
                f"feedback_value_type {feedback_value_type.__name__} has no JSON schema, so the "
                f"judge can't ask the model for it: {e}"
            ) from e
        return

    # Check for basic PbValueType (float, int, str, bool)
    pb_value_types = get_args(PbValueType)
    if feedback_value_type in pb_value_types:
        return

    # Check for Optional[T] / T | None where T is a single primitive PbValueType
    if _is_optional_pb_value_type(feedback_value_type, pb_value_types):
        return

    # Check for Literal type
    origin = get_origin(feedback_value_type)
    if origin is Literal:
        # Validate that all literal values are of PbValueType
        literal_values = get_args(feedback_value_type)
        for value in literal_values:
            if not isinstance(value, pb_value_types):
                from mlflow.exceptions import MlflowException

                raise MlflowException.invalid_parameter_value(
                    "The `feedback_value_type` argument does not support a Literal type"
                    f"with non-primitive types, but got {type(value).__name__}. "
                    f"Literal values must be str, int, float, or bool."
                )
        return

    # Check for dict[str, PbValueType]
    if origin is dict:
        args = get_args(feedback_value_type)
        if len(args) == 2:
            key_type, value_type = args
            # Key must be str
            if key_type != str:
                from mlflow.exceptions import MlflowException

                raise MlflowException.invalid_parameter_value(
                    f"dict key type must be str, got {key_type}"
                )
            # Value must be a PbValueType
            if value_type not in pb_value_types:
                from mlflow.exceptions import MlflowException

                raise MlflowException.invalid_parameter_value(
                    "The `feedback_value_type` argument does not support a dict type"
                    f"with non-primitive values, but got {value_type.__name__}"
                )
            return

    # Check for list[PbValueType]
    if origin is list:
        args = get_args(feedback_value_type)
        if len(args) == 1:
            element_type = args[0]
            # Element must be a PbValueType
            if element_type not in pb_value_types:
                from mlflow.exceptions import MlflowException

                raise MlflowException.invalid_parameter_value(
                    "The `feedback_value_type` argument does not support a list type"
                    f"with non-primitive values, but got {element_type.__name__}"
                )
            return

    # If we get here, it's an unsupported type
    from mlflow.exceptions import MlflowException

    raise MlflowException.invalid_parameter_value(
        f"Unsupported feedback_value_type: {feedback_value_type}. "
        f"Supported types (FeedbackValueType): str, int, float, bool, Literal[...], "
        f"a dict and list of these types, or a pydantic BaseModel subclass."
    )


@record_usage_event(MakeJudgeEvent)
def make_judge(
    name: str,
    instructions: str,
    model: str | None = None,
    description: str | None = None,
    feedback_value_type: Any = None,
    inference_params: dict[str, Any] | None = None,
    base_url: str | None = None,
    extra_headers: dict[str, str] | None = None,
    include_timing_in_conversation: bool = False,
    generate_rationale_first: bool = False,
    session_level: str | None = None,
    model_api: ModelAPI | str = ModelAPI.DEFAULT,
    max_iterations: int | None = None,
    tools: list["JudgeTool"] | None = None,
) -> Judge:
    """
    Create a custom MLflow judge instance.

    Args:
        name: The name of the judge
        instructions: Natural language instructions for evaluation. Must contain at least one
                      template variable: {{ inputs }}, {{ outputs }}, {{ expectations }},
                      {{ conversation }}, or {{ trace }} to reference evaluation data. Custom
                      variables are not supported.
                      Note: {{ conversation }} can only coexist with {{ expectations }}.
                      It cannot be used together with {{ inputs }}, {{ outputs }}, or {{ trace }}.
        model: The model identifier to use for evaluation (e.g., "openai:/gpt-4")
        description: A description of what the judge evaluates
        feedback_value_type: Type specification for the 'value' field in the Feedback
                        object. The judge will use structured outputs to enforce this type.
                        If unspecified, the feedback value type is determined by the judge.
                        It is recommended to explicitly specify the type.

                        Supported types (matching FeedbackValueType):

                        - int: Integer ratings (e.g., 1-5 scale)
                        - float: Floating point scores (e.g., 0.0-1.0)
                        - str: Text responses
                        - bool: Yes/no evaluations
                        - T | None / Optional[T]: Nullable primitive (e.g., ``float | None``
                          for a score that may be absent)
                        - Literal[values]: Enum-like choices (e.g., Literal["good", "bad"])
                        - dict[str, int | float | str | bool]: Dictionary with string keys and
                          int, float, str, or bool values.
                        - list[int | float | str | bool]: List of int, float, str, or bool values
                        - A pydantic ``BaseModel`` subclass: the model must answer in that
                          structure (a strict JSON schema), and ``Feedback.value`` is the
                          validated answer as a JSON-compatible dict
                          (``model_dump(mode="json")``). Use it to answer several items in
                          one call, e.g. a model with a ``units: list[Answer]`` field. An answer
                          that fails validation raises an ``MlflowException``. Keys follow
                          field aliases where set. The bare ``BaseModel`` class is rejected.
                          A judge with a BaseModel type cannot be serialized or registered:
                          ``evaluate()`` records no scorer definition digest for it, and
                          ensembles or optimizers that serialize their judges raise.
                          Limitations: a field whose ``validation_alias`` differs from its
                          serialization alias (including ``AliasPath``) cannot be answered, and
                          neither can ``validate_by_alias=False`` on pydantic before 2.13.
                          OpenAI strict mode can reject ``dict[str, X]`` fields, discriminated
                          unions and fixed tuples; on the gateway path a rejected schema
                          disables structured output for that model for the rest of the process.
        inference_params: Optional dictionary of inference parameters to pass to the model
                        (e.g., temperature, top_p, max_tokens). These parameters allow
                        fine-grained control over the model's behavior during evaluation.
                        For example, setting a lower temperature can produce more
                        deterministic and reproducible evaluation results.
        base_url: Optional base URL to route requests through. When specified, all
                        requests to the LLM provider will be routed through this URL.
                        This is useful when LLM access must go through an internal gateway,
                        security proxy, or custom API endpoint.
                        For chat providers such as ``openai:/``, this can be either the full
                        endpoint URL (e.g. ``http://localhost:11434/v1/chat/completions``) or
                        an API base (e.g. ``http://localhost:11434/v1``). MLflow sends the
                        request to the URL as given first; if that does not return a chat
                        response, it retries with the provider's chat path appended and uses
                        whichever URL answers for the rest of the process.
                        Not supported for Databricks-backed models (including Databricks
                        endpoints, the default managed judge model, or "databricks:/..."
                        model URIs).
        extra_headers: Optional dictionary of additional HTTP headers to include in
                        requests to the LLM provider. Can be used for authentication,
                        tracking, or other custom requirements.
                        Not supported for Databricks-backed models (including Databricks
                        endpoints, the default managed judge model, or "databricks:/..."
                        model URIs).
        include_timing_in_conversation: If True, append timing information (duration and
                        slowest spans) to assistant responses when evaluating conversations.
                        Useful for latency-aware evaluation. Default is False for backward
                        compatibility. Only applies when using {{ conversation }} template variable.
        generate_rationale_first: If True, the judge emits its rationale before the final
                        result value, so the verdict is conditioned on the reasoning. If False
                        (the default, for backward compatibility), the result value is emitted
                        first. Setting this to True can produce more consistent results by
                        preventing the value from contradicting its own rationale.
        session_level: Name of a session-hierarchy level (e.g. "episode") to group traces
                        by during ``mlflow.genai.evaluate``, instead of the full
                        ``mlflow.trace.session`` value. Only valid for conversation judges
                        (using ``{{ conversation }}``); the experiment must declare the level
                        in its ``mlflow.experiment.sessionHierarchy`` tag (see
                        ``mlflow.genai.set_session_hierarchy``).
        model_api: API route for the judge model. ``ModelAPI.DEFAULT`` uses Chat Completions
                        for OpenAI and other chat providers, TypeSafe's System One API for
                        ``typesafe:/`` models, and endpoint detection for ``gateway:/`` models.
                        ``ModelAPI.DECISIONS`` explicitly selects OpenAI's Decision API,
                        Gemini's Decisions API, or TypeSafe's System One API, according to
                        the provider. Databricks System One model services use
                        ``databricks:/<catalog>.<schema>.<model>`` with
                        ``ModelAPI.DECISIONS`` and Databricks workspace authentication.
                        Decision models return probabilities but no rationale and do not support
                        ``{{ trace }}`` tool calling. ``ModelAPI.CHAT_COMPLETIONS`` requires
                        the chat route. ``ModelAPI.RESPONSES`` uses OpenAI's Responses API
                        (``openai:/`` models only), including for ``{{ trace }}`` tool calling,
                        for reasoning models that accept tools with ``reasoning_effort`` only
                        there. With ``RESPONSES``, a ``base_url`` ending in
                        ``/chat/completions`` has that suffix replaced by ``/responses``, and any
                        other ``base_url`` not ending in ``/responses`` gets ``/responses``
                        appended. String values are also accepted.
        max_iterations: Optional cap on the tool-calling loop for this judge, as a positive
                        integer. Only applies to ``{{ trace }}`` judges, which call tools to
                        inspect the trace. The loop raises an error once the model has made
                        this many requests without a final answer. ``None`` (default) uses
                        the ``MLFLOW_JUDGE_MAX_ITERATIONS`` environment variable (default 30).
        tools: Optional list of ``JudgeTool`` instances offered to a ``{{ trace }}`` judge.
                        ``None`` (default) offers every tool in the global registry: the
                        built-in tools plus any added with ``register_judge_tool``. A list
                        offers exactly those tools, and the judge invokes them from that list
                        rather than the global registry. Tool names must be unique. An empty
                        list offers no tools; since the trace can only be read through tools,
                        a judge whose instructions contain ``{{ trace }}`` cannot inspect its
                        trace then, and a warning is logged at creation. ``tools`` has no
                        effect on a judge that does not read a trace. A judge with custom
                        ``tools`` is not serializable, so ``register`` and ``model_dump``
                        raise, and it gets no scorer definition digest.

    Returns:
        An InstructionsJudge instance configured with the provided parameters

    Example:
        .. code-block:: python

            import mlflow
            from mlflow.genai.judges import make_judge
            from typing import Literal

            # Create a judge that evaluates response quality using template variables
            quality_judge = make_judge(
                name="response_quality",
                instructions=(
                    "Evaluate if the response in {{ outputs }} correctly answers "
                    "the question in {{ inputs }}. The response should be accurate, "
                    "complete, and professional."
                ),
                model="openai:/gpt-4",
                feedback_value_type=Literal["yes", "no"],
            )

            # Evaluate a response
            result = quality_judge(
                inputs={"question": "What is machine learning?"},
                outputs="ML is basically when computers learn stuff on their own",
            )

            # Create a judge that compares against expectations
            correctness_judge = make_judge(
                name="correctness",
                instructions=(
                    "Compare the {{ outputs }} against the {{ expectations }}. "
                    "Rate how well they match on a scale of 1-5."
                ),
                model="openai:/gpt-4",
                feedback_value_type=int,
            )

            # Evaluate with expectations (must be dictionaries)
            result = correctness_judge(
                inputs={"question": "What is the capital of France?"},
                outputs={"answer": "The capital of France is Paris."},
                expectations={"expected_answer": "Paris"},
            )

            # Create a judge that evaluates based on trace context
            trace_judge = make_judge(
                name="trace_quality",
                instructions="Evaluate the overall quality of the {{ trace }} execution.",
                model="openai:/gpt-4",
                feedback_value_type=Literal["good", "needs_improvement"],
            )

            # Use with search_traces() - evaluate each trace
            traces = mlflow.search_traces(locations=["1"], return_type="list")
            for trace in traces:
                feedback = trace_judge(trace=trace)
                print(f"Trace {trace.info.trace_id}: {feedback.value} - {feedback.rationale}")

            # Create a multi-turn judge that detects user frustration
            frustration_judge = make_judge(
                name="user_frustration",
                instructions=(
                    "Analyze the {{ conversation }} to detect signs of user frustration. "
                    "Look for indicators such as repeated questions, negative language, "
                    "or expressions of dissatisfaction."
                ),
                model="openai:/gpt-4",
                feedback_value_type=Literal["frustrated", "not frustrated"],
            )

            # Evaluate a multi-turn conversation using session traces
            session = mlflow.search_traces(
                locations=["1"],
                filter_string="metadata.`mlflow.trace.session` = 'session_123'",
                return_type="list",
            )
            result = frustration_judge(session=session)

            # Align a judge with human feedback
            aligned_judge = quality_judge.align(traces)

            # To see detailed optimization output during alignment, enable DEBUG logging:
            # import logging
            # logging.getLogger("mlflow.genai.judges.optimizers.memalign").setLevel(logging.DEBUG)
    """
    # Default feedback_value_type to str if not specified (consistent with MLflow <= 3.5.x)
    # TODO: Implement logic to allow the LLM to choose the appropriate value type if not specified
    if feedback_value_type is None:
        feedback_value_type = str

    _validate_feedback_value_type(feedback_value_type)

    # numeric/bool types support meaningful mean aggregation, categorical/string types do not.
    default_aggregations = ["mean"] if feedback_value_type in (bool, int, float) else []

    judge = InstructionsJudge(
        name=name,
        instructions=instructions,
        model=model,
        description=description,
        feedback_value_type=feedback_value_type,
        aggregations=default_aggregations,
        include_timing_in_conversation=include_timing_in_conversation,
        generate_rationale_first=generate_rationale_first,
        inference_params=inference_params,
        base_url=base_url,
        extra_headers=extra_headers,
        session_level=session_level,
        model_api=model_api,
        max_iterations=max_iterations,
        tools=tools,
    )
    # A judge's level is only known once its template is parsed, so this cannot be
    # checked at construction; fail eagerly here instead of at evaluate time.
    judge._validate_session_level()
    return judge
