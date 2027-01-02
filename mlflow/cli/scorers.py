import json
import sys
from contextlib import redirect_stdout
from typing import Any, Literal

import click

from mlflow.environment_variables import MLFLOW_EXPERIMENT_ID
from mlflow.exceptions import MlflowException
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import list_scorers as list_scorers_api
from mlflow.genai.scorers.builtin_scorers import _builtin_scorer_catalog
from mlflow.mcp.decorator import mlflow_mcp
from mlflow.utils.string_utils import _create_table


class DictParamType(click.ParamType):
    name = "dict"

    def __init__(self, *, require_str_values: bool = True) -> None:
        self.require_str_values = require_str_values

    def convert(self, value, param, ctx):
        if isinstance(value, dict):
            return value
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            example = '{"key": "value"}'
            self.fail(
                f"Invalid JSON. Expected a JSON object, e.g. '{example}'.",
                param,
                ctx,
            )
        if not isinstance(parsed, dict):
            self.fail("Expected a JSON object (dict), not an array or scalar.", param, ctx)
        if not self.require_str_values:
            return parsed
        for k, v in parsed.items():
            if not isinstance(k, str) or not isinstance(v, str):
                self.fail(
                    f"Keys and values must all be strings, "
                    f"got key={k!r} ({type(k).__name__}), value={v!r} ({type(v).__name__}).",
                    param,
                    ctx,
                )
        return parsed


@click.group("scorers")
def commands():
    """
    Manage scorers, including LLM judges. To manage scorers associated with a tracking
    server, set the MLFLOW_TRACKING_URI environment variable to the URL of the desired server.
    """


@commands.command("list")
@mlflow_mcp(tool_name="list_scorers")
@click.option(
    "--experiment-id",
    "-x",
    envvar=MLFLOW_EXPERIMENT_ID.name,
    type=click.STRING,
    required=False,
    help="Experiment ID for which to list scorers. Can be set via MLFLOW_EXPERIMENT_ID env var.",
)
@click.option(
    "--builtin",
    "-b",
    is_flag=True,
    default=False,
    help="List built-in scorers instead of registered scorers for an experiment.",
)
@click.option(
    "--output",
    type=click.Choice(["table", "json"]),
    default="table",
    help="Output format: 'table' for formatted table (default) or 'json' for JSON format",
)
def list_scorers(
    experiment_id: str | None, builtin: bool, output: Literal["table", "json"]
) -> None:
    """
    List registered scorers for an experiment, or list all built-in scorers.

    With ``--builtin``, the output describes every built-in scorer: the columns it
    requires, whether it is session-level, and any arguments needed to construct it
    (e.g. ``Guidelines`` needs ``guidelines``). Scorers with required arguments are
    included, unlike ``get_all_scorers()``, which only returns those instantiable with
    defaults.

    \b
    Examples:

    .. code-block:: bash

        # List built-in scorers (table format)
        mlflow scorers list --builtin
        mlflow scorers list -b

        # List built-in scorers (JSON format)
        mlflow scorers list --builtin --output json

        # List registered scorers in table format (default)
        mlflow scorers list --experiment-id 123

        # List registered scorers in JSON format
        mlflow scorers list --experiment-id 123 --output json

        # Using environment variable for experiment ID
        export MLFLOW_EXPERIMENT_ID=123
        mlflow scorers list
    """
    # Validate mutual exclusivity
    if builtin and experiment_id:
        raise click.UsageError(
            "Cannot specify both --builtin and --experiment-id. "
            "Use --builtin to list built-in scorers or --experiment-id to list "
            "registered scorers for an experiment."
        )

    if not builtin and not experiment_id:
        raise click.UsageError(
            "Must specify either --builtin or --experiment-id. "
            "Use --builtin to list built-in scorers or --experiment-id to list "
            "registered scorers for an experiment."
        )

    if builtin:
        scorer_data = _builtin_scorer_catalog()
        if output == "json":
            click.echo(json.dumps({"scorers": scorer_data}, indent=2))
        else:
            table = [
                [
                    s["name"],
                    ", ".join(s["required_columns"]) or "-",
                    "yes" if s["session_level"] else "no",
                    ", ".join(s["required_args"]) or "-",
                    s["description"] or "",
                ]
                for s in scorer_data
            ]
            click.echo(
                _create_table(
                    table,
                    headers=["Scorer Name", "Requires", "Session", "Args", "Description"],
                )
            )
        return

    scorers = list_scorers_api(experiment_id=experiment_id)
    scorer_data = [{"name": scorer.name, "description": scorer.description} for scorer in scorers]
    if output == "json":
        click.echo(json.dumps({"scorers": scorer_data}, indent=2))
    else:
        table = [[s["name"], s["description"] or ""] for s in scorer_data]
        click.echo(_create_table(table, headers=["Scorer Name", "Description"]))


@commands.command("register-llm-judge")
@mlflow_mcp(tool_name="register_llm_judge_scorer")
@click.option(
    "--name",
    "-n",
    type=click.STRING,
    required=True,
    help="Name for the judge scorer",
)
@click.option(
    "--instructions",
    "-i",
    type=click.STRING,
    required=True,
    help=(
        "Instructions for evaluation. Must contain at least one template variable: "
        "``{{ inputs }}``, ``{{ outputs }}``, ``{{ expectations }}``, or ``{{ trace }}``. "
        "See the make_judge documentation for variable interpretations."
    ),
)
@click.option(
    "--model",
    "-m",
    type=click.STRING,
    required=False,
    help=(
        "Model identifier to use for evaluation (e.g., ``openai:/gpt-4``). "
        "If not provided, uses the default model."
    ),
)
@click.option(
    "--experiment-id",
    "-x",
    envvar=MLFLOW_EXPERIMENT_ID.name,
    type=click.STRING,
    required=True,
    help="Experiment ID to register the judge in. Can be set via MLFLOW_EXPERIMENT_ID env var.",
)
@click.option(
    "--description",
    "-d",
    type=click.STRING,
    required=False,
    help="Description of what the judge evaluates.",
)
@click.option(
    "--base-url",
    type=click.STRING,
    required=False,
    help=(
        "Base URL to route requests through. Useful for enterprise environments "
        "requiring LLM access through internal gateways or security proxies. "
        "Note: This value is not persisted when the judge is registered."
    ),
)
@click.option(
    "--extra-headers",
    type=DictParamType(),
    required=False,
    help=(
        "JSON string of additional HTTP headers to include in requests to the LLM provider. "
        'Example: \'{{"X-API-Key": "secret"}}\'. '
        "Note: This value is not persisted when the judge is registered."
    ),
)
@click.option(
    "--inference-params",
    type=DictParamType(require_str_values=False),
    help=(
        "JSON object of inference parameters for the judge model. "
        'Example: \'{"temperature": 0, "max_tokens": 256}\'.'
    ),
)
def register_llm_judge(
    name: str,
    instructions: str,
    model: str | None,
    experiment_id: str,
    description: str | None,
    base_url: str | None,
    extra_headers: dict[str, str] | None,
    inference_params: dict[str, Any] | None,
) -> None:
    """
    Register an LLM judge scorer in the specified experiment.

    This command creates an LLM judge using natural language instructions and registers
    it in an experiment for use in evaluation workflows. The instructions must contain at
    least one template variable (``{{ inputs }}``, ``{{ outputs }}``, ``{{ expectations }}``,
    or ``{{ trace }}``) to define what the judge will evaluate.

    \b
    Examples:

    .. code-block:: bash

        # Register a basic quality judge
        mlflow scorers register-llm-judge -n quality_judge \\
            -i "Evaluate if {{ outputs }} answers {{ inputs }}. Return yes or no." -x 123

        # Register a judge with custom model
        mlflow scorers register-llm-judge -n custom_judge \\
            -i "Check whether {{ outputs }} is professional and formal. Rate pass, fail, or na" \\
            -m "openai:/gpt-4" -x 123

        # Register a judge with description
        mlflow scorers register-llm-judge -n quality_judge \\
            -i "Evaluate if {{ outputs }} answers {{ inputs }}. Return yes or no." \\
            -d "Evaluates response quality and relevance" -x 123

        # Using environment variable
        export MLFLOW_EXPERIMENT_ID=123
        mlflow scorers register-llm-judge -n my_judge \\
            -i "Check whether {{ outputs }} contains PII"
    """
    judge = make_judge(
        name=name,
        instructions=instructions,
        model=model,
        description=description,
        feedback_value_type=str,
        base_url=base_url,
        extra_headers=extra_headers,
        inference_params=inference_params,
    )
    registered_judge = judge.register(experiment_id=experiment_id)
    click.echo(
        f"Successfully created and registered judge scorer '{registered_judge.name}' "
        f"in experiment {experiment_id}"
    )


@commands.command("align")
@mlflow_mcp(tool_name="align_scorer")
@click.option(
    "--experiment-id",
    "-x",
    envvar=MLFLOW_EXPERIMENT_ID.name,
    required=True,
    help="Experiment containing the traces. Can be set via MLFLOW_EXPERIMENT_ID env var.",
)
@click.option("--scorer-name", "-n", required=True, help="Name of the registered scorer to align.")
@click.option("--model", "-m", default=None, help="Model URI for the alignment optimizer.")
@click.option(
    "--embedding-model",
    default=None,
    help="Embedding model URI for MemAlign. Defaults to MemAlign's default.",
)
@click.option(
    "--optimizer",
    type=click.Choice(["memalign", "gepa", "simba"]),
    default="memalign",
    help="Alignment optimizer to use.",
)
@click.option("--max-traces", type=click.INT, default=50, help="Maximum recent traces to review.")
@click.option("--filter-string", default=None, help="Trace search filter.")
@click.option(
    "--test-fraction",
    type=click.FLOAT,
    default=0.3,
    help="Fraction of labeled traces held out for testing.",
)
@click.option(
    "--seed",
    type=int,
    default=0,
    help=(
        "Seed for the train/test split; keep it fixed across reruns so traces stay on the "
        "same side."
    ),
)
@click.option(
    "--output",
    type=click.Choice(["table", "json"]),
    default="table",
    help="Output format: 'table' for formatted table (default) or 'json' for JSON format",
)
def align(
    experiment_id: str,
    scorer_name: str,
    model: str | None,
    embedding_model: str | None,
    optimizer: Literal["memalign", "gepa", "simba"],
    max_traces: int,
    filter_string: str | None,
    test_fraction: float,
    seed: int,
    output: Literal["table", "json"],
) -> None:
    """[Experimental] Align a registered scorer with human feedback from review queues.

    Register the scorer first with ``mlflow scorers register-llm-judge``.

    \b
    Examples:

    .. code-block:: bash

        mlflow scorers align -x 123 --scorer-name relevance --optimizer gepa
    """
    click.secho(
        "[Experimental] `mlflow scorers align` is experimental and may change without notice.",
        fg="yellow",
        err=True,
    )
    from mlflow.cli.scorer_alignment import align_scorer

    try:
        with redirect_stdout(sys.stderr):
            result = align_scorer(
                experiment_id=experiment_id,
                scorer_name=scorer_name,
                model=model,
                embedding_model=embedding_model,
                optimizer=optimizer,
                max_traces=max_traces,
                filter_string=filter_string,
                test_fraction=test_fraction,
                seed=seed,
            )
    except MlflowException as e:
        raise click.ClickException(str(e)) from None
    if output == "json":
        click.echo(json.dumps(result, indent=2))
    elif result["status"] == "awaiting_labels":
        click.echo(result["message"])
    else:
        rows = [
            [
                key,
                f"{result[key]['agreement']:.3f}" if "agreement" in result[key] else "n/a",
                str(result[key]["n_scored"]),
                str(result[key]["n_errored"]),
            ]
            for key in ("baseline", "aligned")
        ]
        click.echo(_create_table(rows, headers=["Scorer", "Test agreement", "Traces", "Errors"]))
        click.echo(result["message"])


@commands.command("evaluate")
@mlflow_mcp(tool_name="evaluate_scorer")
@click.option(
    "--experiment-id",
    "-x",
    envvar=MLFLOW_EXPERIMENT_ID.name,
    required=True,
    help=(
        "Experiment containing the traces to evaluate. Can be set via MLFLOW_EXPERIMENT_ID env var."
    ),
)
@click.option(
    "--scorer-name", "-n", required=True, help="Name of the registered scorer to evaluate."
)
@click.option("--repeats", type=click.INT, default=5, help="Scorer runs per trace.")
@click.option("--max-traces", type=click.INT, default=50, help="Maximum human-labeled traces.")
@click.option(
    "--output",
    type=click.Choice(["table", "json"]),
    default="table",
    help="Output format: 'table' for formatted table (default) or 'json' for JSON format",
)
def evaluate(
    experiment_id: str,
    scorer_name: str,
    repeats: int,
    max_traces: int,
    output: Literal["table", "json"],
) -> None:
    """[Experimental] Measure a scorer's agreement with human feedback on traces.

    Scores all labeled traces, including ones used to align the scorer.

    \b
    Examples:

    .. code-block:: bash

        mlflow scorers evaluate -x 123 --scorer-name relevance --output json
    """
    click.secho(
        "[Experimental] `mlflow scorers evaluate` is experimental and may change without notice.",
        fg="yellow",
        err=True,
    )
    from mlflow.cli.scorer_alignment import evaluate_scorer

    try:
        with redirect_stdout(sys.stderr):
            summary = evaluate_scorer(
                experiment_id=experiment_id,
                scorer_name=scorer_name,
                repeats=repeats,
                max_traces=max_traces,
            )
    except MlflowException as e:
        raise click.ClickException(str(e)) from None
    if output == "json":
        click.echo(json.dumps(summary, indent=2))
        return
    rows = [
        [
            key.replace("_", " "),
            "-".join(f"{bound:.3f}" for bound in value)
            if isinstance(value, tuple)
            else f"{value:.3f}"
            if isinstance(value, float)
            else str(value if value is not None else "n/a"),
        ]
        for key, value in summary.items()
        if key != "per_class"
    ]
    for label, metrics in summary.get("per_class", {}).items():
        for metric, value in metrics.items():
            rows.append([f"class {label!r} {metric}", f"{value:.3f}"])
    click.echo(_create_table(rows, headers=["metric", "value"]))
