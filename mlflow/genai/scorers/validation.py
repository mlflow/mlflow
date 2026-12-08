import importlib
import logging
from collections import Counter, defaultdict
from typing import Any, Callable

from mlflow.exceptions import MlflowException
from mlflow.genai.scorers.base import AggregationFunc, Scorer
from mlflow.genai.scorers.builtin_scorers import (
    BuiltInScorer,
    MissingColumnsException,
    get_all_scorers,
)

try:
    # `pandas` is not required for `mlflow-skinny`.
    import pandas as pd
except ImportError:
    pass

_logger = logging.getLogger(__name__)


IS_DBX_AGENTS_INSTALLED = importlib.util.find_spec("databricks.agents") is not None


def validate_scorers(scorers: list[Any]) -> list[Scorer]:
    """
    Validate a list of specified scorers.

    Args:
        scorers: A list of scorers to validate.

    Returns:
        A list of valid scorers.
    """
    if not isinstance(scorers, list):
        raise MlflowException.invalid_parameter_value(
            "The `scorers` argument must be a list of scorers. If you are unsure about which "
            "scorer to use, you can specify `scorers=mlflow.genai.scorers.get_all_scorers()` "
            "to jump start with all available built-in scorers."
        )

    if len(scorers) == 0:
        return []

    valid_scorers = []
    legacy_metrics = []

    for scorer in scorers:
        if isinstance(scorer, Scorer):
            valid_scorers.append(scorer)
        else:
            if IS_DBX_AGENTS_INSTALLED:
                from databricks.rag_eval.evaluation.metrics import Metric

                if isinstance(scorer, Metric):
                    legacy_metrics.append(scorer)
                    valid_scorers.append(scorer)
                    continue

            # Show helpful error message for common mistakes
            if isinstance(scorer, list) and (scorer == get_all_scorers()):
                # Common mistake 1: scorers=[get_all_scorers()]
                if len(scorers) == 1:
                    hint = (
                        "\nHint: Use `scorers=get_all_scorers()` to pass all "
                        "builtin scorers at once."
                    )
                # Common mistake 2: scorers=[get_all_scorers(), scorer1, scorer2]
                elif len(scorer) > 1:
                    hint = (
                        "\nHint: Use `scorers=[*get_all_scorers(), scorer1, scorer2]` to pass "
                        "all builtin scorers at once along with your custom scorers."
                    )
            # Common mistake 3: scorers=[RetrievalRelevance, Correctness]
            elif isinstance(scorer, type) and issubclass(scorer, BuiltInScorer):
                hint = (
                    "\nHint: It looks like you passed a scorer class instead of an instance. "
                    f"Correct way to pass scorers is `scorers=[{scorer.__name__}()]`."
                )
            else:
                hint = ""

            raise MlflowException.invalid_parameter_value(
                f"The `scorers` argument must be a list of scorers. The specified "
                f"list contains an invalid item with type: {type(scorer).__name__}."
                f"{hint}"
            )

    _validate_unique_scorer_names(valid_scorers)

    if legacy_metrics:
        legacy_metric_names = [metric.name for metric in legacy_metrics]
        _logger.warning(
            f"Scorers {legacy_metric_names} are legacy metrics and will soon be deprecated "
            "in future releases. Please use the builtin scorers defined in `mlflow.genai.scorers` "
            "or custom scorers defined with the @scorer decorator instead."
        )

    return valid_scorers


def _validate_unique_scorer_names(scorers: list[Any]) -> None:
    # A scorer's name becomes the assessment name, which is used as the column key in the
    # results table and as the metric key in the aggregated metrics. Scorers that share a name
    # at the same session level are therefore merged into one column and one metric, so reject
    # the configuration before the run starts rather than logging misleading results.
    # Same-named scorers at different session levels stay supported, since their counts are
    # reported per level.
    counts = Counter(
        (scorer.name, scorer.session_level) for scorer in scorers if isinstance(scorer, Scorer)
    )
    duplicates = sorted({name for (name, _), count in counts.items() if count > 1})
    if not duplicates:
        return

    names = ", ".join(f"`{name}`" for name in duplicates)
    raise MlflowException.invalid_parameter_value(
        f"Duplicate scorer names found in `scorers`: {names}. Scorer names are used as "
        "assessment names, so scorers that share a name at the same session level produce a "
        "single results column and a single aggregated metric. Give each scorer a unique name, "
        'e.g. `Correctness(name="correctness_gpt4o")` or `@scorer(name="my_scorer")`.'
    )


def valid_data_for_builtin_scorers(
    data: "pd.DataFrame",
    builtin_scorers: list[BuiltInScorer],
    predict_fn: Callable[..., Any] | None = None,
) -> None:
    """
    Validate that the required columns are present in the data for running the builtin scorers.

    Args:
        data: The data to validate. This must be a pandas DataFrame converted to
            the legacy evaluation set schema via `_convert_to_eval_set`.
        builtin_scorers: The list of builtin scorers to validate the data for.
        predict_fn: The predict function to validate the data for.
    """
    input_columns = set(data.columns.tolist())

    # Revert the replacement of "inputs"->"request" and "outputs"->"response"
    # in the upstream processing.
    if "request" in input_columns:
        input_columns.remove("request")
        input_columns.add("inputs")
    if "response" in input_columns:
        input_columns.remove("response")
        input_columns.add("outputs")

    if predict_fn is not None:
        # If the predict function is provided, the data doesn't need to
        # contain the "outputs" column.
        input_columns.add("outputs")

    if "trace" in input_columns:
        # Inputs and outputs are inferred from the trace.
        input_columns |= {"inputs", "outputs"}

    if predict_fn is not None:
        input_columns |= {"trace"}

    # Explode keys in the "expectations" column for easier processing.
    if "expectations" in input_columns:
        for value in data["expectations"].values:
            if pd.isna(value):
                continue
            if not isinstance(value, dict):
                raise MlflowException.invalid_parameter_value(
                    "The 'expectations' column must be a dictionary of each expectation name "
                    "to its value. For example, `{'expected_response': 'answer to the question'}`."
                )
            for k in value:
                input_columns.add(f"expectations/{k}")

    # Missing column -> list of scorers that require the column.
    missing_col_to_scorers = defaultdict(list)
    for scorer in builtin_scorers:
        try:
            scorer.validate_columns(input_columns)
        except MissingColumnsException as e:
            for col in e.missing_columns:
                missing_col_to_scorers[col].append(scorer.name)

    if missing_col_to_scorers:
        msg = (
            "The input data is missing following columns that are required by the specified "
            "scorers. The results will be null for those scorers."
        )
        for col, scorers in missing_col_to_scorers.items():
            if col.startswith("expectations/"):
                col = col.replace("expectations/", "")
                msg += (
                    f"\n - `{col}` field in `expectations` column "
                    f"is required by [{', '.join(scorers)}]."
                )
            else:
                msg += f"\n - `{col}` column is required by [{', '.join(scorers)}]."
        _logger.info(msg)


def validate_aggregations(aggregations: list[str | AggregationFunc] | None) -> None:
    """
    Validate that aggregations are either valid string names or callable functions.

    Args:
        aggregations: List of aggregation functions to validate. Can be strings from
                     the standard set or callable functions.
    """
    if not aggregations:
        return

    from mlflow.genai.scorers.aggregation import _AGGREGATE_FUNCTIONS

    valid_aggregation_names = set(_AGGREGATE_FUNCTIONS.keys())

    for agg in aggregations:
        if isinstance(agg, str):
            if agg not in valid_aggregation_names:
                raise MlflowException.invalid_parameter_value(
                    f"Invalid aggregation '{agg}'. Valid aggregations are: "
                    f"{sorted(valid_aggregation_names)}"
                )
        elif not callable(agg):
            raise MlflowException.invalid_parameter_value(
                f"Aggregation must be either a string from {sorted(valid_aggregation_names)} "
                f"or a callable function, got {type(agg).__name__}"
            )
