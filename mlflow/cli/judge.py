from typing import Any

import click

from mlflow.utils.string_utils import _create_table


@click.group("judge")
def commands():
    """Align and evaluate judges against human feedback on traces."""


@commands.command("evaluate")
@click.option(
    "--experiment-id", required=True, help="Experiment containing the traces to evaluate."
)
@click.option("--name", required=True, help="Name of the registered judge (scorer) to evaluate.")
@click.option(
    "--split",
    type=click.Choice(["test", "train", "all"]),
    default="all",
    help="Which part of the persisted train/test split to evaluate.",
)
@click.option("--repeats", type=int, default=5, help="Number of judge runs per trace.")
@click.option("--confidence", type=float, default=0.95, help="Confidence level for intervals.")
@click.option("--seed", type=int, default=0, help="Seed for bootstrap resampling.")
def evaluate(experiment_id, name, split, repeats, confidence, seed):
    """Measure a judge's agreement with human feedback on traces."""
    from mlflow.genai.judges.alignment.evaluate import evaluate_judge

    summary = evaluate_judge(
        experiment_id=experiment_id,
        name=name,
        split=split,
        repeats=repeats,
        confidence=confidence,
        seed=seed,
    )
    click.echo(_format_summary(summary))


@commands.command("align")
@click.option("--experiment-id", required=True, help="Experiment containing the traces.")
@click.option("--name", required=True, help="Name of the judge to align.")
@click.option(
    "--instructions",
    default=None,
    help="Judge instructions. Required on the first run; reused from state afterwards.",
)
@click.option("--model", default=None, help="Judge model URI, e.g. databricks:/<serving endpoint>.")
@click.option(
    "--value-type",
    type=click.Choice(["bool", "numeric", "categorical"]),
    default="bool",
    help="Judge feedback value type; the label schema collects the same type.",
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
    help="Redo alignment even if the judge is already aligned.",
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
    """Align a judge with human feedback collected via the review app."""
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


def _format_summary(summary: dict[str, Any]) -> str:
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
    if summary.get("judge_errors"):
        rows.append(["judge errors (skipped traces)", str(summary["judge_errors"])])
    if summary["pooled"].get("kappa") is not None:
        rows.append(["Cohen's kappa (pooled)", f"{summary['pooled']['kappa']:.3f}"])
    if summary["pooled"].get("mae") is not None:
        rows.append(["MAE (pooled)", f"{summary['pooled']['mae']:.3f}"])
    for label, pr in (summary["pooled"].get("per_class") or {}).items():
        precision = "n/a" if pr["precision"] is None else f"{pr['precision']:.3f}"
        rows.append([f"class {label!r} precision/recall", f"{precision} / {pr['recall']:.3f}"])
    return _create_table(rows, header)
