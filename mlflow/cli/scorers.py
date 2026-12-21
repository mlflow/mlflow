import json
from typing import Any, Literal

import click

from mlflow.environment_variables import MLFLOW_EXPERIMENT_ID
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import list_scorers as list_scorers_api
from mlflow.genai.scorers.builtin_scorers import _builtin_scorer_catalog
from mlflow.mcp.decorator import mlflow_mcp
from mlflow.utils.string_utils import _create_table


class DictParamType(click.ParamType):
    name = "dict"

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
def register_llm_judge(
    name: str,
    instructions: str,
    model: str | None,
    experiment_id: str,
    description: str | None,
    base_url: str | None,
    extra_headers: dict[str, str] | None,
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
    )
    registered_judge = judge.register(experiment_id=experiment_id)
    click.echo(
        f"Successfully created and registered judge scorer '{registered_judge.name}' "
        f"in experiment {experiment_id}"
    )


@commands.command("align")
@mlflow_mcp(tool_name="align_scorer")
@click.option("--experiment-id", required=True, help="Experiment containing the traces.")
@click.option("--name", required=True, help="Name of the scorer to align.")
@click.option(
    "--instructions",
    default=None,
    help="Scorer instructions. Required on the first run; reused from state afterwards.",
)
@click.option(
    "--model", default=None, help="Scorer model URI, e.g. databricks:/<serving endpoint>."
)
@click.option(
    "--value-type",
    type=click.Choice(["bool", "numeric", "categorical"]),
    default="bool",
    help="Scorer feedback value type; the label schema collects the same type.",
)
@click.option(
    "--categories",
    default=None,
    help="Comma-separated options, required with --value-type categorical.",
)
@click.option(
    "--optimizer",
    type=click.Choice(["memalign", "agent"]),
    default="memalign",
    help="Stage-5 alignment optimizer.",
)
@click.option("--max-traces", type=int, default=50, help="Number of traces to sample for labeling.")
@click.option("--filter-string", default=None, help="Trace search filter for sampling.")
@click.option(
    "--test-fraction", type=float, default=0.3, help="Fraction of labeled traces held out."
)
@click.option("--seed", type=int, default=0, help="Seed for the deterministic split.")
@click.option(
    "--reflection-model",
    default=None,
    help="MemAlign reflection model URI. Default: databricks:/databricks-claude-sonnet-4-5.",
)
@click.option(
    "--embedding-model",
    default=None,
    help="MemAlign embedding model URI. Default: databricks:/databricks-gte-large-en.",
)
@click.option(
    "--optimizer-model",
    default=None,
    help="Agent-optimizer model URI. Default: databricks:/databricks-claude-sonnet-4-5.",
)
@click.option(
    "--embedding-dim",
    type=int,
    default=None,
    help="Embedding dimension of --embedding-model (must match the model).",
)
@click.option("--iterations", type=int, default=5, help="Agent-optimizer hill-climb iterations.")
@click.option(
    "--force-realign",
    is_flag=True,
    default=False,
    help="Redo alignment even if the scorer is already aligned.",
)
def align(
    experiment_id,
    name,
    instructions,
    model,
    value_type,
    categories,
    optimizer,
    max_traces,
    filter_string,
    test_fraction,
    seed,
    reflection_model,
    embedding_model,
    embedding_dim,
    optimizer_model,
    iterations,
    force_realign,
):
    """Align a scorer with human feedback collected via the review app."""
    from mlflow.genai.judges.alignment.align import align_judge

    result = align_judge(
        experiment_id=experiment_id,
        name=name,
        instructions=instructions,
        model=model,
        value_type=value_type,
        categories=categories.split(",") if categories else None,
        optimizer=optimizer,
        max_traces=max_traces,
        filter_string=filter_string,
        test_fraction=test_fraction,
        seed=seed,
        reflection_model=reflection_model,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
        optimizer_model=optimizer_model,
        iterations=iterations,
        force_realign=force_realign,
        log=click.echo,
    )
    click.echo(result["message"])


@commands.command("evaluate")
@mlflow_mcp(tool_name="evaluate_scorer")
@click.option(
    "--experiment-id", required=True, help="Experiment containing the traces to evaluate."
)
@click.option("--name", required=True, help="Name of the registered scorer to evaluate.")
@click.option(
    "--split",
    type=click.Choice(["test", "train", "all"]),
    default="all",
    help="Which part of the persisted train/test split to evaluate.",
)
@click.option("--repeats", type=int, default=5, help="Number of scorer runs per trace.")
@click.option("--confidence", type=float, default=0.95, help="Confidence level for intervals.")
@click.option("--seed", type=int, default=0, help="Seed for bootstrap resampling.")
def evaluate(experiment_id, name, split, repeats, confidence, seed):
    """Measure a scorer's agreement with human feedback on traces."""
    from mlflow.genai.judges.alignment.evaluate import evaluate_judge

    summary = evaluate_judge(
        experiment_id=experiment_id,
        name=name,
        split=split,
        repeats=repeats,
        confidence=confidence,
        seed=seed,
    )
    click.echo(_format_alignment_summary(summary))


def _format_alignment_summary(summary: dict[str, Any]) -> str:
    header = ["metric", "value"]
    rows = [
        ["value type", summary["value_type"]],
        ["traces x repeats", f"{summary['n_traces']} x {summary['n_repeats']}"],
        ["agreement (pooled)", f"{summary['pooled']['agreement']:.3f}"],
        [
            "agreement bootstrap CI (pooled)",
            f"[{summary['pooled']['agreement_ci'][0]:.3f}, "
            f"{summary['pooled']['agreement_ci'][1]:.3f}]",
        ],
        [
            "agreement mean across repeats",
            f"{summary['agreement_mean']:.3f} "
            f"[{summary['agreement_ci_t'][0]:.3f}, {summary['agreement_ci_t'][1]:.3f}]",
        ],
        ["self-consistency", f"{summary['self_consistency']:.3f}"],
    ]
    if summary.get("scorer_errors"):
        rows.append(["scorer errors (skipped traces)", str(summary["scorer_errors"])])
    if summary["pooled"].get("kappa") is not None:
        rows.append(["Cohen's kappa (pooled)", f"{summary['pooled']['kappa']:.3f}"])
    if summary["pooled"].get("mae") is not None:
        rows.append(["MAE (pooled)", f"{summary['pooled']['mae']:.3f}"])
    for label, pr in (summary["pooled"].get("per_class") or {}).items():
        precision = "n/a" if pr["precision"] is None else f"{pr['precision']:.3f}"
        rows.append([f"class {label!r} precision/recall", f"{precision} / {pr['recall']:.3f}"])
    return _create_table(rows, header)
