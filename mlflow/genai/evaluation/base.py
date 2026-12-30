import inspect
import logging
import os
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import mlflow
from mlflow.data.dataset import Dataset
from mlflow.entities import Dataset as DatasetEntity
from mlflow.entities.dataset_input import DatasetInput
from mlflow.entities.evaluation_dataset import EvaluationDataset as EntityEvaluationDataset
from mlflow.entities.logged_model_input import LoggedModelInput
from mlflow.environment_variables import MLFLOW_GENAI_EVAL_MAX_WORKERS
from mlflow.exceptions import MlflowException
from mlflow.genai.datasets.evaluation_dataset import EvaluationDataset
from mlflow.genai.evaluation.constant import InputDatasetColumn
from mlflow.genai.evaluation.lineage import (
    AGENT_URI_ATTR,
    get_dataset_entity_from_attrs,
    log_lineage_tags,
)
from mlflow.genai.evaluation.quality_criteria import (
    build_quality_criteria_tag,
    get_extra_aggregations,
    parse_quality_criteria,
    warn_on_unmeasured_quality_criteria,
)
from mlflow.genai.evaluation.session_utils import validate_session_level_evaluation_inputs
from mlflow.genai.evaluation.utils import (
    _convert_to_eval_set,
    _get_eval_data_size_and_fields,
)
from mlflow.genai.scorers import Scorer
from mlflow.genai.scorers.base import flatten_scorers
from mlflow.genai.scorers.builtin_scorers import BuiltInScorer
from mlflow.genai.scorers.validation import valid_data_for_builtin_scorers, validate_scorers
from mlflow.genai.simulators import ConversationSimulator
from mlflow.genai.utils.display_utils import display_evaluation_output
from mlflow.genai.utils.trace_utils import _wrap_async_predict_fn, convert_predict_fn
from mlflow.models.evaluation.base import (
    _is_model_deployment_endpoint_uri,
    _start_run_or_reuse_active_run,
)
from mlflow.models.evaluation.utils.trace import configure_autologging_for_evaluation
from mlflow.telemetry.events import GenAIEvaluateEvent
from mlflow.telemetry.track import record_usage_event
from mlflow.telemetry.utils import _log_error
from mlflow.tracing.constant import (
    DATABRICKS_OPTIONS_KEY,
    DATABRICKS_OUTPUT_KEY,
    RETURN_TRACE_OPTION_KEY,
)
from mlflow.tracing.utils.copy import copy_trace_to_experiment
from mlflow.tracking.client import MlflowClient
from mlflow.tracking.fluent import _get_experiment_id, _set_active_model
from mlflow.utils.databricks_utils import invoke_databricks_app
from mlflow.utils.mlflow_tags import (
    MLFLOW_GENAI_EVALUATE_QUALITY_CRITERIA,
    MLFLOW_RUN_TYPE,
    MLFLOW_RUN_TYPE_GENAI_EVALUATE,
)

if TYPE_CHECKING:
    from mlflow.genai.evaluation.entities import EvaluationResult
    from mlflow.genai.evaluation.utils import EvaluationDatasetTypes


logger = logging.getLogger(__name__)


def evaluate(
    data: "EvaluationDatasetTypes",
    scorers: list[Scorer],
    predict_fn: Callable[..., Any] | None = None,
    model_id: str | None = None,
    quality_criteria: str | None = None,
) -> "EvaluationResult":
    """
    Evaluate the performance of a generative AI model/application using specified
    data and scorers.

    This function allows you to evaluate a model's performance on a given dataset
    using various scoring criteria. It supports both built-in scorers provided by
    MLflow and custom scorers. The evaluation results include metrics and detailed
    per-row assessments.

    There are three different ways to use this function:

    **1. Use Traces to evaluate the model/application.**

    The `data` parameter takes a DataFrame with `trace` column, which contains a
    single trace object corresponding to the prediction for the row. This dataframe
    is easily obtained from the existing traces stored in MLflow, by using the
    :py:func:`mlflow.search_traces` function.

    .. code-block:: python

        import mlflow
        from mlflow.genai.scorers import Correctness, Safety
        import pandas as pd

        # model_id is a string starting with "m-", e.g. "m-074689226d3b40bfbbdf4c3ff35832cd"
        trace_df = mlflow.search_traces(model_id="<my-model-id>")

        mlflow.genai.evaluate(
            data=trace_df,
            scorers=[Correctness(), Safety()],
        )

    Built-in scorers will understand the model inputs, outputs, and other intermediate
    information e.g. retrieved context, from the trace object. You can also access to
    the trace object from the custom scorer function by using the `trace` parameter.

    .. code-block:: python

        from mlflow.genai.scorers import scorer


        @scorer
        def faster_than_one_second(inputs, outputs, trace):
            return trace.info.execution_duration < 1000

    **2. Use DataFrame or dictionary with "inputs", "outputs", "expectations" columns.**

    Alternatively, you can pass inputs, outputs, and expectations (ground truth) as
    a column in the dataframe (or equivalent list of dictionaries).

    .. code-block:: python

        import mlflow
        from mlflow.genai.scorers import Correctness
        import pandas as pd

        data = pd.DataFrame([
            {
                "inputs": {"question": "What is MLflow?"},
                "outputs": "MLflow is an ML platform",
                "expectations": "MLflow is an ML platform",
            },
            {
                "inputs": {"question": "What is Spark?"},
                "outputs": "I don't know",
                "expectations": "Spark is a data engine",
            },
        ])

        mlflow.genai.evaluate(
            data=data,
            scorers=[Correctness()],
        )

    **3. Pass `predict_fn` and input samples (and optionally expectations).**

    If you want to generate the outputs and traces on-the-fly from your input samples,
    you can pass a callable to the `predict_fn` parameter. In this case, MLflow will
    pass the inputs to the `predict_fn` as keyword arguments. Therefore, the "inputs"
    column must be a dictionary with the parameter names as keys.

    .. code-block:: python

        import mlflow
        from mlflow.genai.scorers import Correctness, Safety
        import openai

        # Create a dataframe with input samples
        data = pd.DataFrame([
            {"inputs": {"question": "What is MLflow?"}},
            {"inputs": {"question": "What is Spark?"}},
        ])


        # Define a predict function to evaluate. The "inputs" column will be
        # passed to the prediction function as keyword arguments.
        def predict_fn(question: str) -> str:
            response = openai.OpenAI().chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": question}],
            )
            return response.choices[0].message.content


        mlflow.genai.evaluate(
            data=data,
            predict_fn=predict_fn,
            scorers=[Correctness(), Safety()],
        )

    **4. Pass a ConversationSimulator for multi-turn evaluation.**

    For multi-turn evaluation, you can pass a ConversationSimulator to the `data`
    parameter along with a `predict_fn`. The simulator will generate conversations
    by simulating user interactions with your agent, and the resulting traces will
    be evaluated.

    The `predict_fn` must follow the OpenAI Responses API format
    (https://platform.openai.com/docs/api-reference/responses):

    - It must accept an ``input`` parameter containing the conversation history
      as a list of message dictionaries (e.g., ``[{"role": "user", "content": "..."}]``)
    - It may accept additional keyword arguments from the test case's ``context`` field
    - It should return a response (the assistant's message content will be extracted)

    .. code-block:: python

        import mlflow
        from mlflow.genai.simulators import ConversationSimulator
        from mlflow.genai.scorers import Safety

        simulator = ConversationSimulator(
            test_cases=[
                {
                    "goal": "Learn about MLflow tracking",
                    "persona": "A beginner",
                    "context": {"user_id": "123"},  # passed as kwargs to predict_fn
                },
            ],
            max_turns=3,
        )


        def predict_fn(input: list[dict], **kwargs) -> dict:
            # input is the conversation history: [{"role": "user", "content": "..."}, ...]
            # kwargs contains context from test case (e.g., user_id="123")
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=input,
            )
            return response


        mlflow.genai.evaluate(
            data=simulator,
            predict_fn=predict_fn,
            scorers=[Safety()],
        )

    Args:
        data: Dataset for the evaluation. Must be one of the following formats:

            * An EvaluationDataset entity
            * Pandas DataFrame
            * Spark DataFrame
            * List of dictionaries
            * List of `Trace` objects
            * A ConversationSimulator (requires `predict_fn`)

            The dataset must include either of the following columns:

            1. `trace` column that contains a single trace object corresponding
                to the prediction for the row.

                If this column is present, MLflow extracts inputs, outputs, assessments,
                and other intermediate information e.g. retrieved context, from the trace
                object and uses them for scoring. When this column is present, the
                `predict_fn` parameter must not be provided.

            2. `inputs`, `outputs`, `expectations` columns.

                Alternatively, you can pass inputs, outputs, and expectations(ground
                truth) as a column in the dataframe (or equivalent list of dictionaries).

                - inputs (required): Column containing inputs for evaluation. The value
                  must be a dictionary. When `predict_fn` is provided, MLflow will pass
                  the inputs to the `predict_fn` as keyword arguments. For example,

                  * predict_fn: `def predict_fn(question: str, context: str) -> str`
                  * inputs: `{"question": "What is MLflow?", "context": "MLflow is an ML platform"}`
                  * `predict_fn` will receive "What is MLflow?" as the first argument
                    (`question`) and "MLflow is an ML platform" as the second argument (`context`)

                - outputs (optional): Column containing model or app outputs.
                  If this column is present, `predict_fn` must not be provided.

                - expectations (optional): Column containing a dictionary of ground truths.

            For list of dictionaries, each dict should follow the above schema.

            Optional columns:
                - tags (optional): Column containing a dictionary of tags. The tags will be logged
                                   to the respective traces.

        scorers: A list of Scorer objects that produces evaluation scores from
            inputs, outputs, and other additional contexts. MLflow provides pre-defined
            scorers, but you can also define custom ones.

        predict_fn: The target function to be evaluated. The specified function will be
            executed for each row in the input dataset, and outputs will be used for
            scoring.

            The function must emit a single trace per call. If it doesn't, decorate
            the function with @mlflow.trace decorator to ensure a trace to be emitted.

            Both synchronous and asynchronous (async def) functions are supported. Async
            functions are automatically detected and wrapped to run synchronously with a
            configurable timeout (default: 300 seconds). Set the timeout using the
            MLFLOW_GENAI_EVAL_ASYNC_TIMEOUT environment variable.

        model_id: Optional model identifier (e.g. "m-074689226d3b40bfbbdf4c3ff35832cd")
            to associate with the evaluation results. Can be also set globally via the
            :py:func:`mlflow.set_active_model` function.

        quality_criteria: *Experimental (added in MLflow 3.18.0)* This parameter may
            change or be removed in a future release. The run-level metrics that the
            evaluation run must clear, in a syntax like trace search filters: conditions joined by
            ``AND``, each comparing a metric with ``>=`` or ``<=``. A bare scorer name checks
            the scorer's mean. To check another aggregation, write
            ``<scorer name>/<aggregation>`` in backticks, where the aggregation is one of
            ``min``, ``max``, ``mean``, ``median``, ``variance``, or ``p90``. ``OR`` isn't
            supported, and each metric can have only one condition. Each scorer name
            must match exactly one scorer in ``scorers``. The run counts as passing only when
            every condition holds: a condition that doesn't hold, or whose metric this
            evaluation didn't produce, makes ``result.passed`` ``False`` and is named in
            ``result.reason``, alongside any row that failed its scorer. The criteria are
            recorded on the evaluation run; they don't change how rows are scored.

            .. code-block:: python

                mlflow.genai.evaluate(
                    data=data,
                    predict_fn=predict_fn,
                    scorers=[Correctness(), latency],
                    quality_criteria="correctness >= 0.9 AND `latency/p90` <= 2",
                )

    Returns:
        An :py:class:`mlflow.genai.evaluation.entities.EvaluationResult` object.

    Note:
        Certain advanced features of this function are only supported on Databricks.
        The tracking URI must be set to Databricks to use these features.

    .. warning::

        This function is not thread-safe. Please do not use it in multi-threaded
        environments.
    """
    result, _ = _run_harness(data, scorers, predict_fn, model_id, quality_criteria)
    return result


@record_usage_event(GenAIEvaluateEvent)
def _run_harness(
    data, scorers, predict_fn, model_id, quality_criteria=None
) -> tuple["EvaluationResult", dict[str, Any]]:
    """
    Internal harness for running evaluation.

    Returns:
        A tuple containing:
            - EvaluationResult: The evaluation result object with metrics and assessments
            - dict: Telemetry data dictionary containing evaluation metadata (data size, fields,
              etc.). This is used by the @record_usage_event decorator.
    """
    from mlflow.genai.evaluation import harness

    scorers = validate_scorers(scorers)
    # Validate before the run starts so bad quality criteria don't leave an empty run behind.
    quality_criteria_rules = parse_quality_criteria(scorers, quality_criteria)
    quality_criteria_tag = build_quality_criteria_tag(quality_criteria_rules)
    # Lineage records the user's function; `predict_fn` is wrapped or cleared for simulation below.
    original_predict_fn = predict_fn

    # Handle ConversationSimulator: prepare for simulation, but run it inside the run context
    # so that traces are logged to the correct run.
    simulator = None
    simulator_source_dataset = None
    sim_predict_fn = None
    precomputed_digest = None
    precomputed_dataset_name = None
    if isinstance(data, ConversationSimulator):
        if predict_fn is None:
            raise MlflowException.invalid_parameter_value(
                "predict_fn is required when using ConversationSimulator as data. "
                "The simulator needs a predict function to generate conversations."
            )

        # Compute digest from test cases BEFORE simulation. This ensures the same test cases
        # produce the same digest regardless of LLM non-determinism in generated conversations.
        precomputed_digest = data._compute_test_case_digest()
        precomputed_dataset_name = data._get_dataset_name()
        simulator_source_dataset = data._source_dataset

        # Wrap async predict_fn for synchronous execution during simulation
        sim_predict_fn = predict_fn
        if inspect.iscoroutinefunction(predict_fn):
            sim_predict_fn = _wrap_async_predict_fn(predict_fn)

        simulator = data

    with (
        _start_run_or_reuse_active_run() as run,
        _set_active_model(model_id=model_id) if model_id else nullcontext(),
        # NB: Auto-logging should be enabled outside the thread pool to avoid race conditions.
        configure_autologging_for_evaluation(enable_tracing=True),
    ):
        # Run simulation inside the run context so traces are logged to this run
        if simulator is not None:
            all_traces = simulator.simulate(sim_predict_fn)
            logger.debug(
                f"Simulation produced {len(all_traces)} conversation(s) with "
                f"{[len(traces) for traces in all_traces]} trace(s) each"
            )
            data = [trace for traces in all_traces for trace in traces]

            if not data:
                raise MlflowException.invalid_parameter_value(
                    "Simulation produced no traces. This may indicate that all conversations "
                    "failed during simulation. Check the logs above for error details."
                )
            # Set predict_fn to None since the simulation already invoked it for each conversation
            # turn. The resulting traces contain all the prediction outputs, so the evaluation
            # harness will use those traces directly rather than calling predict_fn again.
            predict_fn = None

        is_managed_dataset = isinstance(data, (EvaluationDataset, EntityEvaluationDataset))

        # Validate session-level input if session-level scorers are present
        validate_session_level_evaluation_inputs(scorers, predict_fn)

        # A DataFrame from `EvaluationDataset.to_df()` keeps the dataset identity if unchanged.
        dataset_entity = None if is_managed_dataset else get_dataset_entity_from_attrs(data)
        df = _convert_to_eval_set(data)

        builtin_scorers = [
            scorer for scorer in flatten_scorers(scorers) if isinstance(scorer, BuiltInScorer)
        ]
        valid_data_for_builtin_scorers(df, builtin_scorers, predict_fn)

        sample_input = df.iloc[0][InputDatasetColumn.INPUTS]

        # Only check 'inputs' column when it is not derived from the trace object
        if "trace" not in df.columns and not isinstance(sample_input, dict):
            raise MlflowException.invalid_parameter_value(
                "The 'inputs' column must be a dictionary of field names and values. "
                "For example: {'query': 'What is MLflow?'}"
            )

        # If the input dataset is a managed dataset, we pass the original dataset
        # to the evaluate function to preserve metadata like dataset name.
        data = data if is_managed_dataset else df

        if predict_fn:
            predict_fn = convert_predict_fn(predict_fn=predict_fn, sample_input=sample_input)

        # NB: The "RAG_EVAL_MAX_WORKERS" env var is used in the DBX agent harness, but is
        # deprecated in favor of the new "MLFLOW_GENAI_EVAL_MAX_WORKERS" env var. The old
        # one is not publicly documented, but we keep it for backward compatibility.
        if "RAG_EVAL_MAX_WORKERS" in os.environ:
            logger.warning(
                "The `RAG_EVAL_MAX_WORKERS` environment variable is deprecated. "
                f"Please use `{MLFLOW_GENAI_EVAL_MAX_WORKERS.name}` instead."
            )
            os.environ[MLFLOW_GENAI_EVAL_MAX_WORKERS.name] = os.environ["RAG_EVAL_MAX_WORKERS"]

        if simulator_source_dataset is not None:
            # Keep the generated traces as evaluation rows while logging the managed dataset
            # that supplied the simulator's test cases as the run input.
            mlflow_dataset = simulator_source_dataset
            df = data
        elif isinstance(data, (EvaluationDataset, EntityEvaluationDataset)):
            mlflow_dataset = data
            df = data.to_df()
        elif dataset_entity is not None:
            mlflow_dataset = dataset_entity
            df = data
        else:
            # Use precomputed name from ConversationSimulator, or default "dataset" for
            # other sources. Pass precomputed_digest if available (from ConversationSimulator).
            dataset_name = precomputed_dataset_name or "dataset"
            mlflow_dataset = mlflow.data.from_pandas(
                df=data, name=dataset_name, digest=precomputed_digest
            )
            df = data

        try:
            telemetry_data = _get_eval_data_size_and_fields(df)
        except Exception:
            _log_error("Failed to get evaluation data size and fields for GenAIEvaluateEvent")
            telemetry_data = {}

        run_id = run.info.run_id
        _log_dataset_input(mlflow_dataset, run_id, model_id)

        # NB: Set this tag before run finishes to suppress the generic run URL printing.
        if run.data.tags.get(MLFLOW_RUN_TYPE) is None:
            MlflowClient().set_tag(run_id, MLFLOW_RUN_TYPE, MLFLOW_RUN_TYPE_GENAI_EVALUATE)
        log_lineage_tags(run_id, scorers, original_predict_fn)
        # NB: Record the quality criteria before the harness runs, so a run that fails partway still
        # shows the bar it was evaluated against (its criteria read as incomplete). The tags
        # are read from the store rather than `run.data.tags` because a reused active run can
        # predate a tag written by an earlier `evaluate` on the same run.
        client = MlflowClient()
        if quality_criteria_tag is not None:
            # Synchronous, so the stale-tag check of a later `evaluate` on this run sees it.
            client.set_tag(
                run_id,
                MLFLOW_GENAI_EVALUATE_QUALITY_CRITERIA,
                quality_criteria_tag,
                synchronous=True,
            )
        elif MLFLOW_GENAI_EVALUATE_QUALITY_CRITERIA in client.get_run(run_id).data.tags:
            # This call sets no quality criteria, so a tag from an earlier `evaluate` on this run
            # would judge the new metrics against a stale bar.
            client.delete_tag(run_id, MLFLOW_GENAI_EVALUATE_QUALITY_CRITERIA)

        result = harness.run(
            predict_fn=predict_fn,
            eval_df=df,
            scorers=scorers,
            run_id=run_id,
            dataset=mlflow_dataset
            if is_managed_dataset
            or dataset_entity is not None
            or simulator_source_dataset is not None
            else None,
            extra_aggregations=get_extra_aggregations(quality_criteria_rules),
            quality_criteria=quality_criteria_rules,
        )
        warn_on_unmeasured_quality_criteria(quality_criteria_rules, result.metrics)

    try:
        display_evaluation_output(run_id)
    except Exception:
        logger.debug("Failed to display summary and usage instructions", exc_info=True)

    return result, telemetry_data


def _log_dataset_input(
    data: Dataset | DatasetEntity,
    run_id: str,
    model_id: str | None = None,
):
    client = MlflowClient()
    entity = data if isinstance(data, DatasetEntity) else data._to_mlflow_entity()
    dataset_input = DatasetInput(dataset=entity)
    client.log_inputs(
        run_id=run_id,
        datasets=[dataset_input],
        models=[LoggedModelInput(model_id=model_id)] if model_id else None,
    )


class DatabricksAppConfig(NamedTuple):
    """Configuration for a Databricks App."""

    app_invocation_url: str
    config: Any


def _setup_databricks_app_client(app_name: str) -> DatabricksAppConfig:
    """
    Set up the Databricks App client and return the app URL and config.

    Args:
        app_name: Name of the Databricks App

    Returns:
        DatabricksAppConfig with app_invocation_url and config fields
    """
    from databricks.sdk import WorkspaceClient

    from mlflow.utils.databricks_utils import check_databricks_sdk_supports_scopes

    check_databricks_sdk_supports_scopes()

    try:
        # Create WorkspaceClient with all-apis scopes passed in
        # so notebook oauth token generation works
        w = WorkspaceClient(scopes=["all-apis"])
        app = w.apps.get(name=app_name)
    except Exception as e:
        raise MlflowException.invalid_parameter_value(
            f"Failed to get Databricks App '{app_name}'. "
            f"Make sure the app exists and you have permission to access it. "
            f"Error: {e}",
        ) from e

    if not app.url:
        raise MlflowException.invalid_parameter_value(
            f"App '{app_name}' does not have a URL. Please ensure the app is deployed.",
        )

    # Append /invocations to endpoint
    return DatabricksAppConfig(
        app_invocation_url=f"{app.url}/invocations",
        config=w.config,
    )


def _create_app_predict_fn(app_invocation_url: str, config) -> Callable[..., Any]:
    """
    Create a predict function for invoking a Databricks App.

    Args:
        app_invocation_url: Full invocation URL for the app
        config: Databricks SDK config object for authentication

    Returns:
        A predict function that invokes the Databricks App
    """

    def predict_fn(**kwargs):
        """
        A wrapper function for invoking the Databricks App.

        Args:
            **kwargs: Parameters to pass to the app
        """
        return mlflow.trace(invoke_databricks_app, name="predict")(
            app_invocation_url, kwargs, config
        )

    return predict_fn


def to_predict_fn(endpoint_uri: str) -> Callable[..., Any]:
    """
    Convert an endpoint URI to a predict function.

    Args:
        endpoint_uri: The endpoint URI to convert. Supports:
            - "endpoints:/<endpoint-name>" for Databricks model serving endpoints
            - "apps:/<app-name>" for Databricks Apps

    Returns:
        A predict function that can be used to make predictions.

    Example for model serving endpoints:

        The following example assumes that the model serving endpoint accepts a JSON
        object with a `messages` key. Please adjust the input based on the actual
        schema of the model serving endpoint.

        .. code-block:: python

            from mlflow.genai.scorers import get_all_scorers

            data = [
                {
                    "inputs": {
                        "messages": [
                            {"role": "system", "content": "You are a helpful assistant."},
                            {"role": "user", "content": "What is MLflow?"},
                        ]
                    }
                },
                {
                    "inputs": {
                        "messages": [
                            {"role": "system", "content": "You are a helpful assistant."},
                            {"role": "user", "content": "What is Spark?"},
                        ]
                    }
                },
            ]
            predict_fn = mlflow.genai.to_predict_fn("endpoints:/chat")
            mlflow.genai.evaluate(
                data=data,
                predict_fn=predict_fn,
                scorers=get_all_scorers(),
            )

        You can also directly invoke the function to validate if the endpoint works
        properly with your input schema.

        .. code-block:: python

            predict_fn(**data[0]["inputs"])

    Example for Databricks Apps:

        .. code-block:: python

            from mlflow.genai.scorers import RelevanceToQuery, Safety

            data = [
                {
                    "inputs": {"input": [{"role": "user", "content": "Calculate 15th Fibonacci"}]},
                }
            ]
            predict_fn = mlflow.genai.to_predict_fn("apps:/agent-app")
            mlflow.genai.evaluate(
                data=data,
                predict_fn=predict_fn,
                scorers=[RelevanceToQuery(), Safety()],
            )
    """
    if not _is_model_deployment_endpoint_uri(endpoint_uri):
        raise ValueError(
            f"Invalid endpoint URI: {endpoint_uri}. The endpoint URI must be a valid model "
            f"deployment endpoint URI or Databricks App URI (endpoints:/<name> or apps:/<name>)."
        )

    from mlflow.metrics.genai.model_utils import _parse_model_uri

    schema, path = _parse_model_uri(endpoint_uri)

    match schema:
        case "apps":
            app_config = _setup_databricks_app_client(path)
            predict_fn = _create_app_predict_fn(app_config.app_invocation_url, app_config.config)
        case "endpoints":
            predict_fn = _create_endpoint_predict_fn(endpoint_uri, path)
        case _:
            raise ValueError(
                f"Unsupported endpoint schema: {schema}. Expected 'endpoints' or 'apps'."
            )
    setattr(predict_fn, AGENT_URI_ATTR, endpoint_uri)
    return predict_fn


def _create_endpoint_predict_fn(endpoint_uri: str, endpoint: str) -> Callable[..., Any]:
    """
    Create a predict function for invoking a Databricks model serving endpoint.

    Args:
        endpoint_uri: The original endpoint URI (for docstring)
        endpoint: The endpoint name

    Returns:
        A predict function that invokes the endpoint
    """
    from mlflow.deployments import get_deploy_client

    client = get_deploy_client("databricks")
    endpoint_info = client.get_endpoint(endpoint)

    # Databricks Foundation Model API does not allow passing "databricks_options" in the payload,
    # so we need to handle this case separately.
    is_fmapi = False
    if isinstance(endpoint_info, dict):
        is_fmapi = endpoint_info.get("endpoint_type") == "FOUNDATION_MODEL_API"

    # NB: Wrap the function to show better docstring and change signature to `model_inputs`
    #   to unnamed keyword arguments. This is necessary because we pass input samples as
    #   keyword arguments to the predict function.
    def predict_fn(**kwargs):
        start_time_ms = int(time.time_ns() / 1e6)
        # Inject `{"databricks_options": {"return_trace": True}}` to the input payload
        # to return the trace in the response.
        databricks_options = {DATABRICKS_OPTIONS_KEY: {RETURN_TRACE_OPTION_KEY: True}}
        payload = kwargs if is_fmapi else kwargs | databricks_options
        result = client.predict(endpoint=endpoint, inputs=payload)
        end_time_ms = int(time.time_ns() / 1e6)

        # If the endpoint returns a trace, check if we need to copy it to the current experiment.
        if trace_dict := result.pop(DATABRICKS_OUTPUT_KEY, {}).get("trace"):
            # Check if the trace is already in the current experiment (dual-write mode).
            # This happens when the endpoint has MLFLOW_EXPERIMENT_ID set and writes
            # traces to both inference table and MLflow experiment.
            trace_experiment_id = (
                (info := trace_dict.get("info"))
                and (trace_loc := info.get("trace_location"))
                and (ml_exp := trace_loc.get("mlflow_experiment"))
                and ml_exp.get("experiment_id")
            )
            current_experiment_id = _get_experiment_id()

            # If the trace is already in the current experiment, we can reuse it
            # instead of copying it again (avoiding duplicate traces).
            if trace_experiment_id and trace_experiment_id == current_experiment_id:
                logger.debug(
                    "Trace from endpoint is already in the current experiment "
                    f"(experiment_id={current_experiment_id}). Reusing existing trace "
                    "instead of copying."
                )
                return result

            # Otherwise, copy the trace to the current experiment.
            try:
                copy_trace_to_experiment(trace_dict)
                return result
            except Exception:
                logger.debug(
                    "Failed to copy trace from the endpoint response to the current experiment. "
                    "Trace will only have a root span with request and response.",
                    exc_info=True,
                )

        # If the endpoint doesn't return a trace, manually create a trace with request/response.
        span = mlflow.start_span_no_context(
            name="predict",
            inputs=kwargs,
            start_time_ns=start_time_ms * 1000000,
        )
        span.end(
            outputs=result,
            end_time_ns=end_time_ms * 1000000,
        )
        return result

    predict_fn.__doc__ = f"""
A wrapper function for invoking the model serving endpoint `{endpoint_uri}`.

Args:
    **kwargs: The input samples to be passed to the model serving endpoint.
        For example, if the endpoint accepts a JSON object with a `messages` key,
        the function also expects to get `messages` as an argument.
    """
    return predict_fn
