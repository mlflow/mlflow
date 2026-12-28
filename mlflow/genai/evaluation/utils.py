import json
import logging
import math
from typing import TYPE_CHECKING, Any, Callable, Collection

from mlflow.entities import Assessment, Trace, TraceData
from mlflow.entities.assessment import DEFAULT_FEEDBACK_NAME, Feedback
from mlflow.entities.assessment_error import AssessmentError
from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
from mlflow.entities.evaluation_dataset import EvaluationDataset as EntityEvaluationDataset
from mlflow.exceptions import MlflowException
from mlflow.genai.datasets import EvaluationDataset as ManagedEvaluationDataset
from mlflow.genai.evaluation.constant import (
    AgentEvaluationReserverKey,
)
from mlflow.genai.scorers import Scorer
from mlflow.genai.scorers.base import SCORER_BACKEND_TRACKING, _to_python_scalar
from mlflow.genai.scorers.scorer_utils import get_scorer_definition_digest
from mlflow.models import EvaluationMetric
from mlflow.tracing.constant import AssessmentMetadataKey
from mlflow.tracing.utils.search import traces_to_df

try:
    # `pandas` is not required for `mlflow-skinny`.
    import pandas as pd
except ImportError:
    pass

if TYPE_CHECKING:
    from mlflow.entities.evaluation_dataset import EvaluationDataset as EntityEvaluationDataset
    from mlflow.genai.datasets import EvaluationDataset as ManagedEvaluationDataset
    from mlflow.genai.simulators import ConversationSimulator

    try:
        import pyspark.sql.dataframe

        EvaluationDatasetTypes = (
            pd.DataFrame
            | pyspark.sql.dataframe.DataFrame
            | list[dict]
            | list[Trace]
            | ManagedEvaluationDataset
            | EntityEvaluationDataset
            | ConversationSimulator
            | None
        )
    except ImportError:
        EvaluationDatasetTypes = (
            pd.DataFrame
            | list[dict]
            | list[Trace]
            | ManagedEvaluationDataset
            | EntityEvaluationDataset
            | ConversationSimulator
            | None
        )


_logger = logging.getLogger(__name__)

USER_DEFINED_ASSESSMENT_NAME_KEY = "_user_defined_assessment_name"
PGBAR_FORMAT = (
    "{l_bar}{bar}| {n_fmt}/{total_fmt} [Elapsed: {elapsed}, Remaining: {remaining}]{postfix}"
)


def _get_eval_data_type(data: "EvaluationDatasetTypes") -> str:
    data_type = type(data)

    if data_type is list:
        if len(data) > 0 and all(isinstance(item, Trace) for item in data):
            return "list[Trace]"
        return "list[dict]"

    if data_type is EntityEvaluationDataset:
        return "EntityEvaluationDataset"
    if data_type is ManagedEvaluationDataset:
        return "EvaluationDataset"

    module = data_type.__module__
    qualname = data_type.__qualname__

    if qualname == "DataFrame":
        if module.startswith("pandas"):
            return "pd.DataFrame"
        if module.startswith("pyspark"):
            return "pyspark.sql.DataFrame"

    if qualname == "ConversationSimulator":
        return "ConversationSimulator"

    return "unknown"


def _get_eval_data_size_and_fields(df: "pd.DataFrame") -> dict[str, Any]:
    input_columns = set(df.columns.tolist())
    relevant_fields = {"inputs", "outputs", "trace", "expectations"}
    return {
        "eval_data_size": len(df),
        "eval_data_provided_fields": sorted(input_columns & relevant_fields),
    }


def _convert_eval_set_to_df(data: "EvaluationDatasetTypes") -> "pd.DataFrame":
    """
    Takes in a dataset in the format that `mlflow.genai.evaluate()` expects and
    converts it into a pandas DataFrame.
    """
    if isinstance(data, list):
        if all(isinstance(item, Trace) for item in data):
            data = traces_to_df(data)
        else:
            for item in data:
                if not isinstance(item, dict):
                    raise MlflowException.invalid_parameter_value(
                        "Every item in the list must be a dictionary."
                    )
        df = pd.DataFrame(data)
    elif isinstance(data, pd.DataFrame):
        # Data is already a pd DataFrame, just copy it
        df = data.copy()
    elif isinstance(data, (EntityEvaluationDataset, ManagedEvaluationDataset)):
        df = data.to_df()
    else:
        try:
            from mlflow.utils.spark_utils import get_spark_dataframe_type

            if isinstance(data, get_spark_dataframe_type()):
                df = _deserialize_inputs_and_expectations_column(data.toPandas())
            else:
                raise MlflowException.invalid_parameter_value(
                    "Invalid type for parameter `data`. Expected a list of dictionaries, "
                    f"a pandas DataFrame, or a Spark DataFrame. Got: {type(data)}"
                )
        except ImportError:
            raise ImportError(
                "The `pyspark` package is required to use mlflow.genai.evaluate() "
                "Please install it with `pip install pyspark`."
            )

    if len(df) == 0:
        raise MlflowException.invalid_parameter_value(
            "The dataset is empty. Please provide a non-empty dataset."
        )

    if not any(col in df.columns for col in ("trace", "inputs")):
        raise MlflowException.invalid_parameter_value(
            "Either `inputs` or `trace` column is required in the dataset. Please provide inputs "
            "for every datapoint or provide a trace."
        )

    return df


def _convert_to_eval_set(data: "EvaluationDatasetTypes") -> "pd.DataFrame":
    """
    Takes in a dataset in the multiple format that mlflow.genai.evaluate() expects and converts
    it into a standardized Pandas DataFrame.
    """
    df = _convert_eval_set_to_df(data)

    return (
        df
        .pipe(_deserialize_trace_column_if_needed)
        .pipe(_extract_request_response_from_trace)
        .pipe(_extract_expectations_from_trace)
    )


def _deserialize_inputs_and_expectations_column(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Deserialize the `inputs` and `expectations` string columns from the dataframe.

    When managed datasets are read as Spark DataFrames, the `inputs` and `expectations` columns
    are loaded as string columns of JSON strings. This function deserializes these columns into
    dictionaries expected by mlflow.genai.evaluate().
    """
    target_columns = ["inputs", "expectations"]
    for col in target_columns:
        if col not in df.columns or not isinstance(df[col][0], str):
            continue

        try:
            df[col] = df[col].apply(json.loads)
        except json.JSONDecodeError as e:
            if col == "inputs":
                msg = (
                    "The `inputs` column must be a valid JSON string of field names and values. "
                    "For example, `{'question': 'What is the capital of France?'}`"
                )
            else:
                msg = (
                    "The `expectations` column must be a valid JSON string of assessment names and "
                    "values. For example, `{'expected_facts': ['fact1', 'fact2']}`"
                )
            raise MlflowException.invalid_parameter_value(
                f"Failed to parse `{col}` column. Error: {e}\nHint: {msg}"
            )

    return df


def _deserialize_trace(t):
    match t:
        case str():
            return Trace.from_json(t)
        case dict():
            return Trace.from_dict(t)
        case _:
            return t


def _deserialize_trace_column_if_needed(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Deserialize the `trace` column from the dataframe if it is a string or dict.

    Since MLflow 3.2.0, mlflow.search_traces() returns a pandas DataFrame with a `trace`
    column that is a trace json representation rather than the Trace object itself. This
    function deserializes the `trace` column into a Trace object.

    Additionally, when a Spark DataFrame with a trace column (StructType) is converted
    to pandas via .toPandas(), the trace column becomes a dict. This function handles
    that case as well by calling Trace.from_dict().
    """
    if "trace" in df.columns:
        df["trace"] = df["trace"].apply(_deserialize_trace)
    return df


def _fill_missing_from_trace(
    df: "pd.DataFrame", column: str, extract: Callable[[Trace], Any]
) -> list[Any]:
    """
    Return the values of `column`, extracting from the row's trace where the value is missing.

    This is decided per row, not per column, because pandas fills the missing keys with NaN when
    only some of the rows have a trace.
    """
    values = df[column] if column in df.columns else [None] * len(df)
    return [
        extract(trace) if is_none_or_nan(value) and not is_none_or_nan(trace) else value
        for value, trace in zip(values, df["trace"])
    ]


def _extract_request_response_from_trace(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Fill missing `inputs` and `outputs` from the trace of each row, if the row has one.
    """
    if "trace" not in df.columns:
        return df

    def _extract_attribute(trace_data: TraceData, attribute_name: str) -> Any:
        if att := getattr(trace_data, attribute_name, None):
            return json.loads(att)
        return None

    def _safe_extract_from_root_span(trace: Trace, attribute: str) -> Any:
        """Safely extract an attribute from the root span, returning None if root span is None."""
        root_span = trace.data._get_root_span()
        if root_span is None:
            return None
        return getattr(root_span, attribute, None)

    for column in ("inputs", "outputs"):
        df[column] = _fill_missing_from_trace(
            df, column, lambda trace: _safe_extract_from_root_span(trace, column)
        )

    # Warn once if any traces have missing root spans
    missing_count = sum(
        not is_none_or_nan(trace) and trace.data._get_root_span() is None for trace in df["trace"]
    )
    if missing_count > 0:
        _logger.warning(
            f"{missing_count} trace(s) do not have a root span, so input and output data may be"
            " missing for these traces. This may occur if traces were fetched using"
            " search_traces(..., include_spans=False) and, if so, it can be resolved by fetching"
            " traces using search_traces(..., include_spans=True)."
        )

    return df


def _extract_expectations_from_trace(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Fill missing `expectations` from the assessments stored in the trace of each row, if the row
    has one.
    """
    if "trace" not in df.columns:
        return df

    def _extract_expectations(trace: Trace) -> dict[str, Any]:
        return {
            assessment.name: assessment.expectation.value
            for assessment in trace.info.assessments or []
            # valid=False means another assessment overrode this one.
            if assessment.expectation is not None and assessment.valid is not False
        }

    expectations_column = _fill_missing_from_trace(df, "expectations", _extract_expectations)
    # If no trace has assessments, not add the column
    if "expectations" not in df.columns and not any(expectations_column):
        return df

    df["expectations"] = expectations_column
    return df


def _convert_scorer_to_legacy_metric(scorer: Scorer) -> EvaluationMetric:
    """
    Takes in a Scorer object and converts it into a legacy MLflow 2.x
    Metric object.
    """
    try:
        from databricks.agents.evals import metric
    except ImportError:
        raise ImportError(
            "The `databricks-agents` package is required to use mlflow.genai.evaluate() "
            "Please install it with `pip install databricks-agents`."
        )

    from mlflow.genai.scorers.builtin_scorers import BuiltInScorer
    from mlflow.types.llm import ChatCompletionRequest

    def eval_fn(
        request_id: str,
        request: ChatCompletionRequest | str,
        response: Any | None,
        expected_response: Any | None,
        trace: Trace | None,
        guidelines: list[str] | dict[str, list[str]] | None,
        expected_facts: list[str] | None,
        expected_retrieved_context: list[dict[str, str]] | None,
        custom_expected: dict[str, Any] | None,
        **kwargs,
    ) -> int | float | bool | str | Assessment | list[Assessment]:
        # Condense all expectations into a single dict
        expectations = {}
        if expected_response is not None:
            expectations[AgentEvaluationReserverKey.EXPECTED_RESPONSE] = expected_response
        if expected_facts is not None:
            expectations[AgentEvaluationReserverKey.EXPECTED_FACTS] = expected_facts
        if expected_retrieved_context is not None:
            expectations[AgentEvaluationReserverKey.EXPECTED_RETRIEVED_CONTEXT] = (
                expected_retrieved_context
            )
        if guidelines is not None:
            expectations[AgentEvaluationReserverKey.GUIDELINES] = guidelines
        if custom_expected is not None:
            expectations.update(custom_expected)

        merged = {
            "inputs": request,
            "outputs": response,
            "expectations": expectations,
            "trace": trace,
        }
        return scorer.run(**merged)

    metric_instance = metric(
        eval_fn=eval_fn,
        name=scorer.name,
    )
    # Add aggregations as an attribute since the metric decorator doesn't accept it
    metric_instance.aggregations = scorer.aggregations
    # Add attribute to indicate if this is a built-in scorer
    metric_instance._is_builtin_scorer = isinstance(scorer, BuiltInScorer)

    return metric_instance


def standardize_scorer_value(scorer_name: str, value: Any) -> list[Feedback]:
    feedbacks = _standardize_scorer_value(scorer_name, value)
    for feedback in feedbacks:
        _replace_nan_value_with_error(feedback)
    return feedbacks


def _replace_nan_value_with_error(feedback: Feedback) -> None:
    # NaN and infinity cannot be serialized into the trace (protobuf Value rejects them), which
    # drops the whole per-row result table. Record it as a scorer error so the row stays visible.
    value = feedback.value
    if feedback.error is None and isinstance(value, float) and not math.isfinite(value):
        error = AssessmentError(
            error_code="INVALID_SCORER_VALUE",
            error_message="Scorer returned NaN or infinity, which is not a valid feedback value.",
        )
        feedback.value = None
        feedback.error = error
        feedback.feedback.error = error


def _standardize_scorer_value(scorer_name: str, value: Any) -> list[Feedback]:
    """
    Convert the scorer return value to a list of MLflow Assessment (Feedback) objects.

    Scorer can return:
    - A number, boolean, or string, a list of them.
    - An Feedback object
    - A list of Feedback objects

    All of the above will be converted to a list of Feedback objects.
    """
    # None is a valid metric value, return an empty list
    if value is None:
        return []

    value = _to_python_scalar(value)

    # Primitives are valid metric values
    if isinstance(value, (int, float, bool, str)):
        return [
            Feedback(
                name=scorer_name,
                source=make_code_type_assessment_source(scorer_name),
                value=value,
            )
        ]

    if isinstance(value, Feedback):
        value.name = _get_custom_assessment_name(value, scorer_name)
        return [value]

    if isinstance(value, Collection):
        assessments = []
        for item in value:
            if isinstance(item, Feedback):
                # Scorer returns multiple assessments as a list.
                item.name = _get_custom_assessment_name(item, scorer_name)
                assessments.append(item)
            else:
                # If the item is not assessment, the list represents a single assessment
                # value of list type. Convert it to a Feedback object.
                assessments.append(
                    Feedback(
                        name=scorer_name,
                        source=make_code_type_assessment_source(scorer_name),
                        value=item,
                    )
                )
        return assessments

    raise MlflowException.invalid_parameter_value(
        f"Got unsupported result from scorer '{scorer_name}'. "
        f"Expected the metric value to be a number, or a boolean, or a string, "
        "or an Feedback, or a list of Feedbacks. "
        f"Got {value}.",
    )


def add_scorer_metadata(scorer: "Scorer", feedbacks: list[Feedback]) -> None:
    """
    Attach scorer provenance to generated feedbacks: the definition digest of every scorer, plus
    the name, version, experiment ID or resource name of a registered scorer.
    """
    metadata = {}
    if scorer_digest := get_scorer_definition_digest(scorer):
        metadata[AssessmentMetadataKey.SCORER_DIGEST] = scorer_digest
    if (scorer_version := getattr(scorer, "scorer_version", None)) is not None:
        metadata[AssessmentMetadataKey.SCORER_NAME] = scorer.name
        metadata[AssessmentMetadataKey.SCORER_VERSION] = str(scorer_version)
        if getattr(scorer, "_registered_backend", None) == SCORER_BACKEND_TRACKING and (
            experiment_id := getattr(scorer, "_experiment_id", None)
        ):
            metadata[AssessmentMetadataKey.SCORER_EXPERIMENT_ID] = experiment_id
        if scorer_resource_name := getattr(scorer, "canonical_resource_name", None):
            metadata[AssessmentMetadataKey.SCORER_RESOURCE_NAME] = scorer_resource_name
        if scorer_resource_name_type := getattr(scorer, "canonical_resource_name_type", None):
            metadata[AssessmentMetadataKey.SCORER_RESOURCE_NAME_TYPE] = scorer_resource_name_type
    if not metadata:
        return

    for feedback in feedbacks:
        feedback.metadata = {
            **(feedback.metadata or {}),
            **metadata,
        }


def _get_custom_assessment_name(assessment: Feedback, scorer_name: str) -> str:
    """Get the name of the custom assessment. Use assessment name if present and not a builtin judge
    name, otherwise use the scorer name.

    Args:
        assessment: The assessment to get the name for.
        scorer_name: The name of the scprer.
    """
    # If the user didn't provide a name, use the scorer name
    if assessment.name == DEFAULT_FEEDBACK_NAME or (
        assessment.metadata is not None
        and assessment.metadata.get(USER_DEFINED_ASSESSMENT_NAME_KEY) == "false"
    ):
        return scorer_name
    return assessment.name


def make_code_type_assessment_source(scorer_name: str) -> AssessmentSource:
    return AssessmentSource(source_type=AssessmentSourceType.CODE, source_id=scorer_name)


def is_none_or_nan(value: Any) -> bool:
    """
    Checks whether a value is None or NaN.

    NB: This function does not handle pandas.NA.
    """
    # isinstance(value, float) check is needed to ensure that math.isnan is not called on an array.
    return value is None or (isinstance(value, float) and math.isnan(value))


def validate_tags(tags: Any) -> None:
    """
    Validate that tags are in the expected format: dict[str, str].

    Args:
        tags: The tags to validate.

    Raises:
        MlflowException: If tags are not in the correct format.
    """
    if is_none_or_nan(tags):
        return

    if not isinstance(tags, dict):
        raise MlflowException.invalid_parameter_value(
            f"Tags must be a dictionary, got {type(tags).__name__}. "
        )

    errors = [
        f"Key {key!r} has type {type(key).__name__}; expected str."
        for key in tags.keys()
        if not isinstance(key, str)
    ]

    if errors:
        raise MlflowException.invalid_parameter_value("Invalid tags:\n  - " + "\n  - ".join(errors))
