"""All stages of `mlflow scorers align` (see mlflow/cli/scorers.py): setup, collect,
review queue, split, align.

Resumable: state is persisted after each stage (see state.py); rerunning the
same command picks up where it stopped.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Literal

from packaging.version import Version

from mlflow.exceptions import MlflowException
from mlflow.genai.judges.alignment.evaluate import (
    _ensure_active_experiment,
    _human_label,
    _judge_values,
)
from mlflow.genai.judges.alignment.metrics import agreement, summarize
from mlflow.genai.judges.alignment.state import load_state, save_state
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracing.fluent import search_traces
from mlflow.tracking import MlflowClient
from mlflow.utils.uri import is_databricks_uri

StageLogger = Callable[[str], None]


def _is_rate_limited(error: BaseException) -> bool:
    status = getattr(error, "status_code", None)
    if status is None:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
    if status == 429:
        return True
    text = str(error)
    return any(
        marker in text
        for marker in (
            "RESOURCE_EXHAUSTED",
            "Too many requests",
            "REQUEST_LIMIT_EXCEEDED",
            "RateLimitError",
        )
    )


def _with_retry(
    fn: Callable[[], Any],
    attempts: int = 5,
    initial_delay: float = 2.0,
    max_delay: float = 32.0,
) -> Any:
    """Run `fn`, retrying with exponential backoff (doubling, capped) on
    rate-limit errors (429/RESOURCE_EXHAUSTED/REQUEST_LIMIT_EXCEEDED). Other
    errors propagate immediately.
    """
    delay = initial_delay
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == attempts or not _is_rate_limited(e):
                raise
            time.sleep(delay)
            delay = min(delay * 2, max_delay)
    raise AssertionError("unreachable")


DEFAULT_REFLECTION_MODEL = "databricks:/databricks-claude-sonnet-4-5"
DEFAULT_EMBEDDING_MODEL = "databricks:/databricks-gte-large-en"  # gte-large-en: 1024 dims
DEFAULT_EMBEDDING_DIM = 1024
DEFAULT_OPTIMIZER_MODEL = "databricks:/databricks-claude-sonnet-4-5"


def make_split(
    trace_ids: list[str], test_fraction: float = 0.3, seed: int = 0
) -> dict[str, list[str]]:
    """Deterministic train/test split: SHA-256 of (trace_id, seed) uniform sample."""
    train = []
    test = []
    for trace_id in trace_ids:
        digest = hashlib.sha256(f"{trace_id}:{seed}".encode()).digest()
        if int.from_bytes(digest[:8], "big") / 2**64 < test_fraction:
            test.append(trace_id)
        else:
            train.append(trace_id)
    return {"train": train, "test": test}


def _schema_input(value_type: str, categories: list[str] | None, on_databricks: bool):
    from mlflow.genai.label_schemas import InputCategorical, InputNumeric, InputPassFail

    if value_type == "bool":
        # InputPassFail has no Databricks ReviewApp counterpart; there the
        # schema is categorical true/false and _human_label coerces to bool.
        if on_databricks:
            return InputCategorical(options=["true", "false"])
        return InputPassFail(positive_label="Pass", negative_label="Fail")
    if value_type == "numeric":
        return InputNumeric()
    return InputCategorical(options=categories or [])


def _feedback_value_type(value_type: str, categories: list[str] | None) -> Any:
    if value_type == "bool":
        return bool
    if value_type == "numeric":
        return float
    if not categories:
        raise MlflowException("--categories is required with --value-type categorical.")
    return Literal[tuple(categories)]


def _ensure_label_schema(name: str, value_type: str, categories: list[str] | None, experiment_id):
    from mlflow.genai.label_schemas import create_label_schema, get_label_schema
    from mlflow.tracking import get_tracking_uri

    on_databricks = is_databricks_uri(get_tracking_uri())
    try:
        if on_databricks:
            get_label_schema(name=name)
        else:
            get_label_schema(name=name, experiment_id=experiment_id)
        return  # already exists from a previous run
    except MlflowException as e:
        # e.error_code is the error-code NAME; RESOURCE_DOES_NOT_EXIST is the enum int
        if e.error_code != ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            raise
    create_label_schema(
        name=name,
        type="feedback",
        input=_schema_input(value_type, categories, on_databricks),
        title=name if on_databricks else None,
        experiment_id=None if on_databricks else experiment_id,
    )


def align_judge(
    experiment_id: str,
    name: str,
    instructions: str | None = None,
    model: str | None = None,
    value_type: str = "bool",
    categories: list[str] | None = None,
    optimizer: str = "memalign",
    max_traces: int = 50,
    filter_string: str | None = None,
    test_fraction: float = 0.3,
    seed: int = 0,
    min_labels: int = 10,
    reflection_model: str | None = None,
    embedding_model: str | None = None,
    embedding_dim: int | None = None,
    optimizer_model: str | None = None,
    iterations: int = 5,
    force_realign: bool = False,
    log: StageLogger = print,
) -> dict[str, Any]:
    """Run all align stages, resuming from persisted state.

    Returns {"status": "awaiting_labels" | "aligned", ...}.
    """
    client = MlflowClient()
    # The Databricks labeling store resolves sessions against the ACTIVE
    # experiment, and registered MemAlign judges fetch their episodic-memory
    # traces by plain trace ID, which also resolves via the active experiment.
    # A fresh process starts with some other default, so set it before stage 1.
    _ensure_active_experiment(experiment_id)
    state = load_state(experiment_id, name) or {}
    # explicitly passed models/dims override saved state (use when switching
    # to an endpoint with a different dimension or availability)
    if reflection_model is not None:
        state["reflection_model"] = reflection_model
    if embedding_model is not None:
        state["embedding_model"] = embedding_model
    if optimizer_model is not None:
        state["optimizer_model"] = optimizer_model
    if embedding_dim is not None:
        state["embedding_dim"] = embedding_dim
    state.setdefault("reflection_model", DEFAULT_REFLECTION_MODEL)
    state.setdefault("embedding_model", DEFAULT_EMBEDDING_MODEL)
    state.setdefault("embedding_dim", DEFAULT_EMBEDDING_DIM)
    state.setdefault("optimizer_model", DEFAULT_OPTIMIZER_MODEL)

    # Stage 1: setup — build and register the judge, persist its configuration.
    if "instructions" not in state:
        if instructions is None:
            raise MlflowException(
                f"No align state for scorer '{name}' in experiment {experiment_id}. "
                "First run must include --instructions (and optionally --model)."
            )
        state.update(
            name=name,
            experiment_id=experiment_id,
            instructions=instructions,
            model=model,
            value_type=value_type,
            categories=categories,
            optimizer=optimizer,
            max_traces=max_traces,
            filter_string=filter_string,
            test_fraction=test_fraction,
            seed=seed,
            iterations=iterations,
        )
        from mlflow.genai.judges import make_judge

        judge = make_judge(
            name=name,
            instructions=instructions,
            model=model,
            feedback_value_type=_feedback_value_type(value_type, categories),
        )
        judge.register(name=name, experiment_id=experiment_id)
        save_state(client, experiment_id, name, state)
        log(f"Stage 1/4: scorer '{name}' built and registered.")
    else:
        log(f"Stage 1/4: resuming scorer '{name}' from saved state.")

    # Stage 2: collect traces (reused from state on rerun).
    if not state.get("trace_ids"):
        traces = search_traces(
            experiment_ids=[experiment_id],
            filter_string=state["filter_string"],
            max_results=state["max_traces"],
            return_type="list",
        )
        if not traces:
            raise MlflowException(
                f"No traces found in experiment {experiment_id}"
                + (f" with filter '{state['filter_string']}'" if state["filter_string"] else "")
                + ". Log traces to the experiment before aligning."
            )
        state["trace_ids"] = [t.info.trace_id for t in traces]
        save_state(client, experiment_id, name, state)
        log(f"Stage 2/4: collected {len(traces)} traces.")
    else:
        log(f"Stage 2/4: reusing {len(state['trace_ids'])} collected traces.")

    trace_ids = set(state["trace_ids"])
    all_traces = search_traces(experiment_ids=[experiment_id], return_type="list")
    traces = [t for t in all_traces if t.info.trace_id in trace_ids]

    # Stage 3: review queue — label schema + labeling session, then wait for labels.
    from mlflow.genai.labeling import (
        create_labeling_session,
        get_labeling_session,
    )

    if state.get("labeling_session_run_id") is None:
        _ensure_label_schema(name, state["value_type"], state.get("categories"), experiment_id)
        session = create_labeling_session(name=f"align-{name}", label_schemas=[name])
        # get_labeling_session() looks sessions up by their MLflow run ID
        state["labeling_session_run_id"] = session.mlflow_run_id
        save_state(client, experiment_id, name, state)
    session = _with_retry(lambda: get_labeling_session(state["labeling_session_run_id"]))
    if not state.get("traces_added"):
        try:
            _with_retry(lambda: session.add_traces(traces))
            state["traces_added"] = True
            save_state(client, experiment_id, name, state)
        except Exception as e:
            # The review app listing behind the labeling store rate-limits
            # easily; if the labels we need are already on the traces, the
            # queue is redundant and alignment can proceed.
            labeled_now = [t for t in traces if _human_label(t, name) is not None]
            if len(labeled_now) >= min_labels:
                log(
                    f"WARNING: review queue could not be populated: {e}; continuing "
                    f"because {len(labeled_now)} traces are already labeled."
                )
            else:
                raise

    labeled = [t for t in traces if _human_label(t, name) is not None]
    log(f"Stage 3/4: review queue at {session.url}")
    if len(labeled) < min_labels:
        return {
            "status": "awaiting_labels",
            "labeled": len(labeled),
            "total": len(traces),
            "min_labels": min_labels,
            "url": session.url,
            "message": (
                f"Labeled {len(labeled)}/{len(traces)} traces; at least {min_labels} needed "
                f"({min_labels - len(labeled)} more). Label them at {session.url}, "
                "then rerun this command."
            ),
        }

    # Stage 4: deterministic split over the labeled traces.
    # The split is frozen over the labels present at split time so the test
    # set stays stable; later-arriving labels are excluded (reported below).
    if not state.get("split"):
        split = make_split(
            [t.info.trace_id for t in labeled], state["test_fraction"], state["seed"]
        )
        state["split"] = split
        save_state(client, experiment_id, name, state)
        log(
            f"Stage 4/4: split {len(split['train'])} train / {len(split['test'])} test "
            f"traces (seed {state['seed']}; frozen over the {len(labeled)} labeled "
            "traces at split time)."
        )
    else:
        frozen_ids = set(state["split"]["train"]) | set(state["split"]["test"])
        excluded = sum(1 for t in labeled if t.info.trace_id not in frozen_ids)
        log(
            f"Stage 4/4: reusing split {len(state['split']['train'])} train / "
            f"{len(state['split']['test'])} test (frozen at split time"
            + (f"; {excluded} later-labeled traces excluded" if excluded else "")
            + ")."
        )

    # Stage 5: align, then report baseline vs aligned agreement on the test split.
    return _align_stage_five(client, experiment_id, name, state, labeled, force_realign, log)


def _check_judge_failures(n_failed: int, n_total: int, context: str) -> None:
    """Fail loudly when the majority of scorer calls error (broken endpoint)."""
    if n_failed * 2 > n_total:
        raise MlflowException(
            f"{n_failed} of {n_total} scorer calls failed while {context}; "
            "the scorer model endpoint is likely broken."
        )
    if n_failed == n_total:
        raise MlflowException(
            f"all {n_total} scorer calls failed while {context}; "
            "the scorer model endpoint is likely broken."
        )


def _agreement_with_errors(human: list[Any], values: list[Any]) -> tuple[float, int]:
    """Agreement over the pairs where the scorer produced a value (None skipped)."""
    n_failed = sum(1 for v in values if v is None)
    _check_judge_failures(n_failed, len(values), "scoring the train split")
    pairs = [(h, v) for h, v in zip(human, values) if v is not None]
    return agreement([p[0] for p in pairs], [p[1] for p in pairs]), n_failed


def _trace_summary(trace) -> str:
    from mlflow.genai.utils.trace_utils import (
        extract_request_from_trace,
        extract_response_from_trace,
    )

    return (
        f"Request: {extract_request_from_trace(trace)}\n"
        f"Response: {extract_response_from_trace(trace)}"
    )


def _content_to_text(content: Any) -> str:
    """Chat message content to text: plain strings pass through; Anthropic-style
    responses return a LIST of blocks, so join the "text" ones (skip reasoning).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if texts:
            return "".join(texts)
    raise MlflowException(
        f"Model response contained no text content ({type(content).__name__}); "
        "cannot extract the reply."
    )


def _ask_model(endpoint: str, prompt: str) -> str:
    """One-shot chat completion on a Databricks serving endpoint.

    `endpoint` may be a "databricks:/<name>" model URI or a bare endpoint name.
    """
    name = endpoint.split("databricks:/")[-1]
    from mlflow.deployments import get_deploy_client

    client = get_deploy_client("databricks")
    resp = client.predict(endpoint=name, inputs={"messages": [{"role": "user", "content": prompt}]})
    if isinstance(resp, dict):
        # chat-completion shape from serving endpoints
        if resp.get("choices"):
            return _content_to_text(resp["choices"][0]["message"]["content"])
        if preds := resp.get("predictions"):
            pred = preds[0]
            return _content_to_text(pred.get("content")) if isinstance(pred, dict) else str(pred)
    return str(resp)


def _revise_instructions(endpoint, name, instructions, disagreements) -> str:
    examples = "\n\n".join(
        f"--- Example {i + 1} ---\n{summary}\nHuman label: {h!r}\nScorer output: {j!r}"
        for i, (summary, h, j) in enumerate(disagreements[:20])
    )
    prompt = (
        f"You are improving the instructions for an LLM scorer named {name!r}.\n\n"
        f"Current instructions:\n{instructions}\n\n"
        f"The scorer disagreed with the human label on these examples:\n{examples}\n\n"
        "Rewrite the instructions so the scorer matches the human labels. Keep at least "
        "one template variable ({{ inputs }}, {{ outputs }}, {{ expectations }}, "
        "{{ trace }}, or {{ conversation }}). Reply with ONLY the new instructions, "
        "no commentary."
    )
    return _ask_model(endpoint, prompt).strip()


def _agent_optimize(
    name,
    base_instructions,
    judge_model,
    value_type,
    categories,
    optimizer_model,
    train_traces,
    human_train,
    iterations,
    log: StageLogger,
) -> tuple[str, float]:
    """Hill-climb scorer instructions on the train split only."""
    from mlflow.genai.judges import make_judge

    feedback_value_type = _feedback_value_type(value_type, categories)

    def build(instructions):
        return make_judge(
            name=name,
            instructions=instructions,
            model=judge_model,
            feedback_value_type=feedback_value_type,
        )

    best_instructions = base_instructions
    best_agreement, _ = _agreement_with_errors(
        human_train, _judge_values(build(base_instructions), train_traces)
    )
    log(f"Stage 5/5: baseline train agreement {best_agreement:.3f}")
    current = base_instructions
    for i in range(iterations):
        values = _judge_values(build(current), train_traces)
        disagreements = [
            (_trace_summary(t), h, v)
            for t, h, v in zip(train_traces, human_train, values)
            if v is not None and h != v
        ]
        if not disagreements:
            log(f"iteration {i + 1}: no disagreements left on train; stopping")
            break
        candidate = _revise_instructions(optimizer_model, name, current, disagreements)
        try:
            candidate_judge = build(candidate)
        except MlflowException as e:
            log(f"iteration {i + 1}: candidate instructions invalid ({e}); stopping")
            break
        candidate_agreement, _ = _agreement_with_errors(
            human_train, _judge_values(candidate_judge, train_traces)
        )
        if candidate_agreement > best_agreement:
            best_instructions = candidate
            best_agreement = candidate_agreement
            current = candidate
            log(f"iteration {i + 1}: train agreement {candidate_agreement:.3f} (improved)")
        else:
            log(
                f"iteration {i + 1}: train agreement {candidate_agreement:.3f} "
                "(no improvement; stopping)"
            )
            break
    return best_instructions, best_agreement


def _align_stage_five(client, experiment_id, name, state, labeled, force_realign, log: StageLogger):
    from mlflow.genai.judges import make_judge

    if state.get("aligned") and not force_realign:
        report = state["report"]
        log("Stage 5/5: already aligned (rerun with --force-realign to redo).")
        return {"status": "aligned", **report, "message": report["message"]}

    split_ids = {"train": set(state["split"]["train"]), "test": set(state["split"]["test"])}
    train_traces = [t for t in labeled if t.info.trace_id in split_ids["train"]]
    test_traces = [t for t in labeled if t.info.trace_id in split_ids["test"]]
    if not train_traces or not test_traces:
        raise MlflowException(
            "Train and test splits must both be non-empty; re-align with a different "
            "--seed or more labeled traces."
        )
    human_train = [_human_label(t, name) for t in train_traces]
    human_test = [_human_label(t, name) for t in test_traces]

    feedback_value_type = _feedback_value_type(state["value_type"], state.get("categories"))
    base_judge = make_judge(
        name=name,
        instructions=state["instructions"],
        model=state.get("model"),
        feedback_value_type=feedback_value_type,
    )

    if state["optimizer"] == "memalign":
        import dspy

        # shortcut: dspy>=3.5 removed the lm(messages=[...]) API MemAlign uses,
        # and memalign swallows the failure, silently dropping semantic memory.
        from mlflow.genai.judges.optimizers import MemAlignOptimizer

        if Version(dspy.__version__) >= Version("3.5"):
            raise MlflowException(
                f"MemAlign requires dspy<3.5 (found {dspy.__version__}); "
                "semantic memory is silently dropped on dspy>=3.5. "
                "Install it with: pip install 'dspy<3.5'"
            )

        optimizer_kwargs = {
            "reflection_lm": state["reflection_model"],
            "embedding_model": state["embedding_model"],
        }
        if state.get("embedding_dim"):
            optimizer_kwargs["embedding_dim"] = state["embedding_dim"]
        optimizer = MemAlignOptimizer(**optimizer_kwargs)
        log(f"Stage 5/5: aligning with MemAlign over {len(train_traces)} train traces...")
        # The workspace-wide embedding QPS limit (REQUEST_LIMIT_EXCEEDED) needs
        # a longer backoff to clear, so retry the whole MemAlign pass with
        # slower exponential backoff.
        aligned_judge = _with_retry(
            lambda: base_judge.align(train_traces, optimizer),
            attempts=6,
            initial_delay=10.0,
            max_delay=120.0,
        )
        aligned_instructions = state["instructions"]  # memalign keeps instructions; memory changes
        kind = "memalign"
    else:
        log(
            f"Stage 5/5: aligning with the agent optimizer over {len(train_traces)} train traces..."
        )
        aligned_instructions, train_agreement = _agent_optimize(
            name,
            state["instructions"],
            state.get("model"),
            state["value_type"],
            state.get("categories"),
            state["optimizer_model"],
            train_traces,
            human_train,
            state["iterations"],
            log,
        )
        aligned_judge = make_judge(
            name=name,
            instructions=aligned_instructions,
            model=state.get("model"),
            feedback_value_type=feedback_value_type,
        )
        kind = "agent"

    def _test_summary(judge):
        """Summarize on the test split, skipping failed scorer calls (None)."""
        values = _judge_values(judge, test_traces)
        n_failed = sum(1 for v in values if v is None)
        _check_judge_failures(n_failed, len(values), "scoring the test split")
        pairs = [(h, v) for h, v in zip(human_test, values) if v is not None]
        summary = summarize([p[0] for p in pairs], [[p[1] for p in pairs]], seed=state["seed"])
        summary["scorer_errors"] = n_failed
        return summary

    baseline_summary = _test_summary(base_judge)
    aligned_summary = _test_summary(aligned_judge)
    baseline_agreement = baseline_summary["agreement_mean"]
    aligned_agreement = aligned_summary["agreement_mean"]
    scorer_errors = baseline_summary["scorer_errors"] + aligned_summary["scorer_errors"]
    aligned_judge.register(name=name, experiment_id=experiment_id)

    report = {
        "optimizer": kind,
        "n_test": len(test_traces),
        "baseline_test_agreement": baseline_agreement,
        "aligned_test_agreement": aligned_agreement,
        "scorer_errors": scorer_errors,
        "message": (
            f"Aligned: test agreement {baseline_agreement:.3f} -> {aligned_agreement:.3f} "
            f"on {len(test_traces)} held-out test traces. The aligned scorer is registered "
            f"as a new version of '{name}'. Run 'mlflow scorers evaluate --name {name} "
            f"--experiment-id {experiment_id} --split test' for confidence intervals."
        ),
    }
    state["aligned"] = True
    state["aligned_instructions"] = aligned_instructions
    state["report"] = report
    run_id = save_state(client, experiment_id, name, state)
    client.log_metric(run_id, "baseline_test_agreement", float(baseline_agreement))
    client.log_metric(run_id, "aligned_test_agreement", float(aligned_agreement))
    client.log_metric(run_id, "scorer_errors", float(scorer_errors))
    client.log_dict(
        run_id,
        {"base": state["instructions"], "aligned": aligned_instructions},
        "instructions.json",
    )
    client.log_dict(run_id, report, "alignment_report.json")
    log(f"Stage 5/5: {report['message']}")
    return {"status": "aligned", **report}
