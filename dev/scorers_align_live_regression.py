"""Live regression checks for `mlflow scorers align` and `mlflow scorers evaluate`.

Unit tests mock the backend. These checks run the real CLI against a real tracking server, real
review queues, and real LLM endpoints, so they catch behavior that only shows up there:

- Databricks rejects the `feedback.` search filter on experiments without UC trace storage.
- UC trace storage has read-after-write lag.
- Review question titles aren't unique on the server.
- The review API stores each input type (pass/fail, categorical, numeric) in its own format.

This script needs credentials and model endpoints, so it is NOT run in CI. Run it by hand against
the backend you want to check, and paste the output into the PR that it verifies.

Environment:
  MLFLOW_TRACKING_URI        `databricks://<profile>`, or a local server such as `http://127.0.0.1:5000`
  DATABRICKS_CONFIG_PROFILE  Databricks profile for auth
  DATABRICKS_HOST            Databricks workspace URL
  LITELLM_MODE=PRODUCTION    only if litellm picks up a stale token from a .env file

The default `--model` and `--embedding-model` are Databricks serving endpoints, so a local server
needs the Databricks variables too. Pass `--model` and `--embedding-model` to use another provider.

The register_path scorer's judge is pinned to databricks-claude-haiku-4-5 on purpose: with a sonnet
judge, MemAlign's memory didn't change its constant-true answers. `--model` drives the optimizer.

Databricks example (add `--uc-schema` to also run the UC trace storage check):

  DATABRICKS_CONFIG_PROFILE=e2-dogfood \\
  DATABRICKS_HOST=https://e2-dogfood.staging.cloud.databricks.com \\
  MLFLOW_TRACKING_URI=databricks://e2-dogfood \\
  python dev/scorers_align_live_regression.py --uc-schema <catalog>.<schema>

Local server example:

  mlflow server --backend-store-uri sqlite:////tmp/mlflow-live-test.db --host 127.0.0.1 --port 5000
  MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \\
  DATABRICKS_CONFIG_PROFILE=e2-dogfood \\
  DATABRICKS_HOST=https://e2-dogfood.staging.cloud.databricks.com \\
  python dev/scorers_align_live_regression.py

Each run creates its own experiment, named with a timestamp, and never touches other experiments.
The experiment IDs are printed at the end. Each scenario prints PASS or FAIL with a one-line
reason. The script exits 1 if any scenario fails.
"""

import argparse
import json
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType
from mlflow.entities.trace_location import UnityCatalog
from mlflow.genai import label_schemas
from mlflow.genai import review_queues as oss_queues
from mlflow.genai.databricks import review_queues as db_queues
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import get_scorer
from mlflow.tracking import get_tracking_uri

PASS_FAIL = "pass_fail"
QUALITY_CAT = "quality_cat"
QUALITY_SCORE = "quality_score"
CONST_TRUE = "const_true"
PARALLEL = "parallel_pass"
CONST_JUDGE_MODEL = "databricks:/databricks-claude-haiku-4-5"
UC_SCORER = "uc_pass"

PASS_FAIL_INSTRUCTIONS = (
    "Given the question {{ inputs }}, is the answer {{ outputs }} factually correct, relevant and "
    "helpful? Answer pass only if it is a correct answer; otherwise fail."
)
CONSTANT_INSTRUCTIONS = (
    "Regardless of the question {{ inputs }} and answer {{ outputs }}, always return true."
)
CATEGORY_INSTRUCTIONS = (
    "Given the question {{ inputs }}, rate the answer {{ outputs }} as 'good' if it is correct, "
    "relevant and helpful, otherwise 'bad'."
)
SCORE_INSTRUCTIONS = (
    "Rate how factually correct and helpful the answer {{ outputs }} is for the question "
    "{{ inputs }} on a scale from 1 (very poor) to 5 (excellent). Return an integer."
)

# (question, answer, answer is correct). Half are correct, so a constant-true scorer agrees with
# the human on half of them.
SAMPLES = [
    ("What is the capital of France?", "The capital of France is Paris.", True),
    ("What is the capital of Germany?", "The capital of Germany is Madrid.", False),
    ("What is 2+2?", "2 + 2 equals 4.", True),
    ("What is 3+5?", "3 + 5 equals 12.", False),
    ("Who wrote Hamlet?", "Hamlet was written by William Shakespeare.", True),
    (
        "Who wrote Pride and Prejudice?",
        "Pride and Prejudice was written by Charles Dickens.",
        False,
    ),
    ("What is the largest ocean?", "The Pacific Ocean is the largest ocean.", True),
    ("What is the largest mammal?", "The ant is the largest mammal.", False),
    ("What gas do plants absorb for photosynthesis?", "Plants absorb carbon dioxide.", True),
    ("What gas do humans breathe out?", "Humans breathe out pure helium.", False),
    ("How many days are in a week?", "There are seven days in a week.", True),
    ("How many sides does a hexagon have?", "A hexagon has nine sides.", False),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au.", True),
    ("What is the chemical symbol for silver?", "The chemical symbol for silver is Xx.", False),
    ("What continent is Egypt in?", "Egypt is in Africa.", True),
    ("What continent is Brazil in?", "Brazil is in Europe.", False),
    ("What is the tallest mountain on Earth?", "Mount Everest is the tallest mountain.", True),
    ("What planet is closest to the sun?", "Neptune is the closest planet to the sun.", False),
    ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci.", True),
    ("Who painted Starry Night?", "Starry Night was painted by Pablo Picasso.", False),
    ("What is the square root of 81?", "The square root of 81 is 9.", True),
    ("What is the square root of 64?", "The square root of 64 is 4.", False),
    ("Who discovered penicillin?", "Alexander Fleming discovered penicillin.", True),
    ("What is the capital of Italy?", "Banana banana banana.", False),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo.", True),
    ("What is the capital of Canada?", "I cannot help with that, ask someone else.", False),
    ("How many continents are there?", "There are seven continents.", True),
    ("Which language is spoken in Argentina?", "Argentines mostly speak Mandarin.", False),
    ("What is H2O commonly called?", "H2O is commonly called water.", True),
    ("What is the freezing point of water in Celsius?", "Water freezes at 50 degrees.", False),
    ("What is the opposite of hot?", "The opposite of hot is cold.", True),
    ("What is the fastest land animal?", "The ant is the fastest land animal.", False),
    ("What is the boiling point of water in Celsius?", "Water boils at 100 degrees.", True),
    ("What is the largest planet?", "Jupiter is the largest planet.", True),
    ("What is the capital of Spain?", "The capital of Spain is Lisbon.", False),
    ("What is 10 minus 4?", "10 minus 4 equals 9.", False),
    ("Who wrote Don Quixote?", "Don Quixote was written by Miguel de Cervantes.", True),
    ("What is the chemical symbol for iron?", "The chemical symbol for iron is Ir.", False),
    ("What is the hardest natural mineral?", "Diamond is the hardest natural mineral.", True),
    ("How many planets are in the solar system?", "There are twelve planets.", False),
]
N_TRACES = len(SAMPLES)
N_CORRECT = sum(correct for _, _, correct in SAMPLES)

# The register_path setup from round 2 (which registered v2 on Databricks, 0.533 -> 0.967): the
# first 15 correct and first 15 incorrect answers, interleaved, with labels equal to the truth.
ROUND2_SAMPLES = [
    ("What is the capital of France?", "The capital of France is Paris.", True),
    ("What is the capital of Germany?", "The capital of Germany is Madrid.", False),
    ("What is 2+2?", "2 + 2 equals 4.", True),
    ("What is 3+5?", "3 + 5 equals 12.", False),
    ("Who wrote Hamlet?", "Hamlet was written by William Shakespeare.", True),
    (
        "Who wrote Pride and Prejudice?",
        "Pride and Prejudice was written by Charles Dickens.",
        False,
    ),
    (
        "What is the boiling point of water at sea level in Celsius?",
        "Water boils at 100 degrees Celsius at sea level.",
        True,
    ),
    ("What is the largest ocean?", "I like turtles and sandwiches.", False),
    (
        "What is the largest planet in our solar system?",
        "Jupiter is the largest planet in our solar system.",
        True,
    ),
    ("How many days are in a leap year?", "A leap year has 300 days.", False),
    (
        "What language is primarily spoken in Brazil?",
        "Portuguese is the primary language of Brazil.",
        True,
    ),
    ("What is the chemical symbol for silver?", "The chemical symbol for silver is Xx.", False),
    (
        "What gas do plants absorb for photosynthesis?",
        "Plants absorb carbon dioxide (CO2) during photosynthesis.",
        True,
    ),
    ("What is the capital of Italy?", "Banana banana banana.", False),
    ("How many days are in a week?", "There are seven days in a week.", True),
    ("What planet is closest to the sun?", "Neptune is the closest planet to the sun.", False),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au.", True),
    ("Who painted Starry Night?", "Starry Night was painted by Pablo Picasso in 2005.", False),
    ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci.", True),
    ("What is the square root of 64?", "The square root of 64 is 4.", False),
    ("What is the square root of 81?", "The square root of 81 is 9.", True),
    ("How many sides does a hexagon have?", "A hexagon has nine sides.", False),
    ("Which ocean is the largest?", "The Pacific Ocean is the largest ocean.", True),
    ("What is the capital of Canada?", "I cannot help with that, ask someone else.", False),
    (
        "What is the freezing point of water in Fahrenheit?",
        "Water freezes at 32 degrees Fahrenheit.",
        True,
    ),
    ("What gas do humans breathe out?", "Humans breathe out pure helium.", False),
    ("What continent is Egypt in?", "Egypt is in Africa.", True),
    ("What is the largest mammal?", "The ant is the largest mammal.", False),
    ("What is the opposite of hot?", "The opposite of hot is cold.", True),
    ("Which language is spoken in Argentina?", "Argentines mostly speak Mandarin.", False),
]

HUMAN = AssessmentSource(
    source_type=AssessmentSourceType.HUMAN, source_id="scorers-align-live-test"
)


class ScenarioFailed(Exception):
    pass


def expect(condition: bool, reason: str) -> None:
    if not condition:
        raise ScenarioFailed(reason)


@dataclass
class Exp:
    id: str
    name: str
    # trace id -> answer is correct; this is the ground truth that labels are derived from
    correct: dict[str, bool] = field(default_factory=dict)
    # scorers whose labels are already in place
    labeled: set[str] = field(default_factory=set)


CREATED: list[Exp] = []


def _on_databricks() -> bool:
    # The same test as mlflow.utils.uri.is_databricks_uri, which is untyped.
    uri = get_tracking_uri()
    return uri == "databricks" or uri.startswith("databricks://")


def create_experiment(prefix: str, trace_location: UnityCatalog | None = None) -> Exp:
    name = f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}"
    if _on_databricks():
        # databricks-sdk is not in the lint group that type-checks dev/, so it is unresolved there.
        from databricks.sdk import WorkspaceClient  # type: ignore[import-not-found]

        name = f"/Users/{WorkspaceClient().current_user.me().user_name}/{name}"
    experiment = mlflow.set_experiment(name, trace_location=trace_location)
    exp = Exp(id=experiment.experiment_id, name=name)
    CREATED.append(exp)
    return exp


def create_traces(exp: Exp, samples: list[tuple[str, str, bool]] = SAMPLES) -> None:
    for question, answer, correct in samples:
        with mlflow.start_span(name="answer") as span:
            span.set_inputs({"question": question, "answer": answer})
            span.set_outputs(answer)
            exp.correct[span.trace_id] = correct
    mlflow.flush_trace_async_logging()


def register_scorer(
    exp: Exp,
    name: str,
    model: str,
    instructions: str = PASS_FAIL_INSTRUCTIONS,
    value_type: Any = bool,
) -> None:
    make_judge(
        name=name, instructions=instructions, model=model, feedback_value_type=value_type
    ).register(experiment_id=exp.id)


def label_value(scorer: str, correct: bool) -> Any:
    if scorer == QUALITY_CAT:
        return "good" if correct else "bad"
    if scorer == QUALITY_SCORE:
        return 5 if correct else 1
    return correct


def last_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-m", "mlflow", "scorers", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"    $ mlflow scorers {' '.join(args)}  (rc={proc.returncode})", flush=True)
    return proc


def align(opts: argparse.Namespace, exp: Exp, scorer: str, *extra: str) -> dict[str, Any]:
    proc = run_cli(
        "align",
        "-x",
        exp.id,
        "-n",
        scorer,
        "--output",
        "json",
        "-m",
        opts.model,
        "--embedding-model",
        opts.embedding_model,
        *extra,
    )
    expect(
        proc.returncode == 0, f"align {scorer} exited {proc.returncode}: {last_line(proc.stderr)}"
    )
    return cast(dict[str, Any], json.loads(proc.stdout))


def evaluate(exp: Exp, scorer: str, *extra: str) -> dict[str, Any]:
    proc = run_cli("evaluate", "-x", exp.id, "-n", scorer, "--output", "json", *extra)
    expect(
        proc.returncode == 0,
        f"evaluate {scorer} exited {proc.returncode}: {last_line(proc.stderr)}",
    )
    return cast(dict[str, Any], json.loads(proc.stdout))


def _all_pages(fetch: Callable[[str | None], Any]) -> list[Any]:
    """Collect every page of a paginated call. `fetch` takes a page token."""
    results = []
    token = None
    while True:
        page = fetch(token)
        results.extend(page)
        token = page.token
        if not token:
            return results


def _queues(exp: Exp, scorer: str) -> list[Any]:
    queue_name = f"align-{scorer}"
    if _on_databricks():
        queues = _all_pages(
            lambda t: db_queues.list_review_queues(exp.id, max_results=100, page_token=t)
        )
        return [q for q in queues if q.display_name == queue_name]
    queues = _all_pages(
        lambda t: oss_queues.list_review_queues(experiment_id=exp.id, max_results=100, page_token=t)
    )
    return [q for q in queues if q.name == queue_name]


def _queue_items(exp: Exp, queue_id: str) -> list[Any]:
    if _on_databricks():
        return _all_pages(
            lambda t: db_queues.list_review_queue_items(
                exp.id, queue_id, max_results=100, page_token=t
            )
        )
    return _all_pages(
        lambda t: oss_queues.list_review_queue_items(queue_id, max_results=100, page_token=t)
    )


def _questions(exp: Exp, scorer: str) -> list[Any]:
    if _on_databricks():
        questions = _all_pages(
            lambda t: db_queues.list_review_questions(exp.id, max_results=100, page_token=t)
        )
        return [q for q in questions if q.title == scorer]
    schemas = _all_pages(
        lambda t: label_schemas.list_label_schemas(exp.id, max_results=100, page_token=t)
    )
    return [s for s in schemas if s.name == scorer]


def review_state(exp: Exp, scorer: str) -> tuple[int, int, int]:
    """(questions, queues, queue items) that align created for a scorer."""
    queues = _queues(exp, scorer)
    items = 0
    for queue in queues:
        items += len(_queue_items(exp, queue.queue_id))
    return len(_questions(exp, scorer)), len(queues), items


def label_via_review_queue(opts: argparse.Namespace, exp: Exp, scorer: str) -> None:
    """Label every queued trace as a reviewer would, once per scorer.

    Each item gets a HUMAN assessment on its trace. On Databricks the item is then marked COMPLETE
    through the review-queue API. The queue is created by `align` if it doesn't exist yet.
    """
    if scorer in exp.labeled:
        return
    if not _queues(exp, scorer):
        align(opts, exp, scorer)
    (queue,) = _queues(exp, scorer)
    databricks = _on_databricks()
    # Databricks queue items carry the bare trace ID (the UC location is not included), so map
    # it back to the full ID of the trace this script created. OSS items already carry it.
    full_ids = {trace_id.rsplit("/", 1)[-1]: trace_id for trace_id in exp.correct}
    for item in _queue_items(exp, queue.queue_id):
        trace_id = full_ids[item.trace_id if databricks else item.item_id]
        mlflow.log_feedback(
            trace_id=trace_id,
            name=scorer,
            value=label_value(scorer, exp.correct[trace_id]),
            source=HUMAN,
        )
        if databricks:
            db_queues.set_review_queue_item_status(exp.id, queue.queue_id, item.item_id, "COMPLETE")
    exp.labeled.add(scorer)


def human_values(exp: Exp, scorer: str) -> list[Any]:
    traces = mlflow.search_traces(locations=[exp.id], max_results=100, return_type="list")
    return [
        a.feedback.value
        for trace in traces
        for a in (trace.info.assessments or [])
        if a.name == scorer and a.source.source_type == AssessmentSourceType.HUMAN and a.feedback
    ]


def wait_for_labels(exp: Exp, scorer: str, timeout_seconds: int = 600) -> None:
    """UC trace storage lags behind writes, so wait until search sees every label."""
    deadline = time.time() + timeout_seconds
    while (seen := len(human_values(exp, scorer))) < N_TRACES:
        expect(time.time() < deadline, f"only {seen} of {N_TRACES} labels visible after timeout")
        time.sleep(15)


def first_run(opts: argparse.Namespace, exp: Exp) -> str:
    for attempt in ("first run", "rerun"):
        result = align(opts, exp, PASS_FAIL)
        expect(
            result["status"] == "awaiting_labels",
            f"{attempt}: status {result['status']!r}, expected 'awaiting_labels'",
        )
        expect(
            "Review:" in result["message"],
            f"{attempt}: message does not name the review queue: {result['message']!r}",
        )
        state = review_state(exp, PASS_FAIL)
        expect(
            state == (1, 1, N_TRACES),
            f"{attempt}: (questions, queues, items) = {state}, expected (1, 1, {N_TRACES})",
        )
    return f"first run and rerun both awaiting_labels; 1 question, 1 queue, {N_TRACES} items"


def label_round_trip(opts: argparse.Namespace, exp: Exp) -> str:
    checks: dict[str, tuple[Callable[[Any], bool], str]] = {
        PASS_FAIL: (
            lambda v: isinstance(v, bool),
            "bool",
        ),
        QUALITY_CAT: (
            lambda v: isinstance(v, str) and v in ("good", "bad"),
            "str in good/bad",
        ),
        QUALITY_SCORE: (
            lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 1 <= v <= 5,
            "number in 1..5",
        ),
    }
    for scorer in checks:
        label_via_review_queue(opts, exp, scorer)
    for scorer, (is_expected_type, expected) in checks.items():
        values = human_values(exp, scorer)
        expect(
            len(values) == N_TRACES,
            f"{scorer}: {len(values)} HUMAN labels read back, expected {N_TRACES}",
        )
        types = sorted({type(v).__name__ for v in values})
        expect(
            all(is_expected_type(v) for v in values),
            f"{scorer}: read back types {types}, expected {expected}",
        )
    if _on_databricks():
        (question,) = _questions(exp, PASS_FAIL)
        labels = (
            getattr(question.input, "positive_label", None),
            getattr(question.input, "negative_label", None),
        )
        expect(labels == ("Pass", "Fail"), f"pass/fail question labels {labels}")
    return (
        f"{N_TRACES} labels per scorer read back as bool, str and number; "
        "pass/fail question labels Pass/Fail"
    )


def evaluate_repeats(opts: argparse.Namespace, exp: Exp) -> str:
    label_via_review_queue(opts, exp, PASS_FAIL)
    summary = evaluate(exp, PASS_FAIL, "--repeats", "2")
    expect(
        summary["n_labeled"] == N_TRACES,
        f"n_labeled {summary['n_labeled']}, expected {N_TRACES}",
    )
    expect(
        summary["n_scored"] == 2 * summary["n_labeled"],
        f"n_scored {summary['n_scored']}, expected {2 * summary['n_labeled']}",
    )
    expect(summary["n_errored"] == 0, f"n_errored {summary['n_errored']}")
    expect(summary["agreement"] is not None, "agreement is None")
    return (
        f"n_labeled {summary['n_labeled']}, n_scored {summary['n_scored']}, n_errored 0, "
        f"agreement {summary['agreement']:.3f}"
    )


def register_path(opts: argparse.Namespace, _base: Exp) -> str:
    exp = create_experiment("scorers-align-live-test-register")
    # Round 2's 30 traces, twice, so that the hash split leaves about 30 test traces.
    create_traces(exp, ROUND2_SAMPLES * 2)
    register_scorer(exp, CONST_TRUE, CONST_JUDGE_MODEL, instructions=CONSTANT_INSTRUCTIONS)
    before = get_scorer(name=CONST_TRUE, experiment_id=exp.id)
    # Queue every trace, so that the labels cover all of them.
    result = align(opts, exp, CONST_TRUE, "--max-traces", str(len(ROUND2_SAMPLES) * 2))
    expect(result["status"] == "awaiting_labels", f"first align status {result['status']!r}")
    label_via_review_queue(opts, exp, CONST_TRUE)
    result = align(opts, exp, CONST_TRUE, "--optimizer", "memalign", "--test-fraction", "0.5")
    expect(result["status"] == "aligned", f"align status {result['status']!r}")
    p_value = result["p_value"]
    stats = (
        f"baseline agreement {result['baseline']['agreement']:.3f}, "
        f"aligned agreement {result['aligned']['agreement']:.3f}, "
        f"{result['baseline']['n_labeled']} test traces, "
        f"p_value {p_value:.3g}"
        if p_value is not None
        else "p_value n/a"
    )
    expect(
        result["message"].startswith(f"Registered aligned scorer {CONST_TRUE!r}"),
        f"align did not register ({stats}): {result['message']!r}",
    )
    latest = get_scorer(name=CONST_TRUE, experiment_id=exp.id)
    version_2 = get_scorer(name=CONST_TRUE, experiment_id=exp.id, version=2)
    expect(
        latest.model_dump() == version_2.model_dump(),
        "get_scorer without a version does not return version 2",
    )
    expect(
        version_2.model_dump() != before.model_dump(),
        "version 2 is identical to version 1",
    )
    return f"version 2 registered and returned by get_scorer; {stats}"


def parallel_align(opts: argparse.Namespace, exp: Exp) -> str:
    register_scorer(exp, PARALLEL, opts.model)
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "scorers",
        "align",
        "-x",
        exp.id,
        "-n",
        PARALLEL,
        "--output",
        "json",
        "-m",
        opts.model,
        "--embedding-model",
        opts.embedding_model,
    ]
    procs = [
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    outputs = [proc.communicate() for proc in procs]
    print(f"    2 parallel mlflow scorers align runs (rc={[p.returncode for p in procs]})")
    for proc, (_, stderr) in zip(procs, outputs):
        expect(
            proc.returncode == 0,
            f"parallel align exited {proc.returncode}: {last_line(stderr)}",
        )
    questions, queues, _ = review_state(exp, PARALLEL)
    expect(queues == 1, f"{queues} queues named align-{PARALLEL}, expected 1")
    return f"2 parallel runs exited 0; 1 queue; {questions} question(s), duplicates allowed"


def error_ux(opts: argparse.Namespace, exp: Exp) -> str:
    reason = ""
    for command in ("align", "evaluate"):
        extra = ["--output", "json"] if command == "align" else []
        proc = run_cli(command, "-x", exp.id, "-n", "no_such_scorer", *extra)
        expect(proc.returncode == 1, f"{command} exited {proc.returncode}, expected 1")
        errors = [line for line in proc.stderr.splitlines() if line.startswith("Error:")]
        expect(len(errors) == 1, f"{command} printed {len(errors)} 'Error:' lines, expected 1")
        expect("Traceback" not in proc.stderr, f"{command} printed a traceback")
        reason = reason or errors[0]
    return f"align and evaluate exit 1 with one line and no traceback: {reason}"


def queue_all_traces(
    opts: argparse.Namespace, exp: Exp, scorer: str, timeout_seconds: int = 600
) -> None:
    """Queue every trace on UC, where traces can become searchable after a delay.

    Waits until search sees all of them, then runs `align` to queue them. If the queue still
    doesn't hold them all, it runs `align` again, since items added later join the same queue.
    """
    deadline = time.time() + timeout_seconds
    visible = queued = 0
    while True:
        visible = len(mlflow.search_traces(locations=[exp.id], max_results=100, return_type="list"))
        if visible == N_TRACES:
            align(opts, exp, scorer, "--max-traces", str(N_TRACES))
            queued = sum(len(_queue_items(exp, q.queue_id)) for q in _queues(exp, scorer))
            if queued == N_TRACES:
                return
        expect(
            time.time() < deadline,
            f"review queue holds {queued} of {N_TRACES} traces ({visible} visible) "
            f"after {timeout_seconds}s",
        )
        time.sleep(15)


def uc_evaluate(opts: argparse.Namespace, _exp: Exp) -> str:
    catalog, _, schema = opts.uc_schema.partition(".")
    uc = create_experiment(
        "scorers-align-live-test-uc",
        trace_location=UnityCatalog(catalog_name=catalog, schema_name=schema),
    )
    create_traces(uc)
    register_scorer(uc, UC_SCORER, opts.model)
    queue_all_traces(opts, uc, UC_SCORER)
    label_via_review_queue(opts, uc, UC_SCORER)
    wait_for_labels(uc, UC_SCORER)
    for run in range(1, 4):
        summary = evaluate(uc, UC_SCORER, "--repeats", "1")
        expect(
            summary["n_labeled"] == N_TRACES
            and summary["n_scored"] == N_TRACES
            and summary["n_errored"] == 0,
            f"evaluate run {run}: n_labeled {summary['n_labeled']}, n_scored "
            f"{summary['n_scored']}, n_errored {summary['n_errored']}, expected "
            f"{N_TRACES}, {N_TRACES}, 0",
        )
    return f"3 of 3 evaluate runs on UC experiment {uc.id}: n_scored {N_TRACES}, n_errored 0"


SCENARIOS = {
    "first_run": first_run,
    "label_round_trip": label_round_trip,
    "evaluate_repeats": evaluate_repeats,
    "register_path": register_path,
    "parallel_align": parallel_align,
    "error_ux": error_ux,
    "uc_evaluate": uc_evaluate,
}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="databricks:/databricks-claude-sonnet-4-5")
    parser.add_argument("--embedding-model", default="databricks:/databricks-gte-large-en")
    parser.add_argument(
        "--uc-schema",
        default=None,
        help="catalog.schema for the UC trace storage check; without it that scenario is skipped",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=list(SCENARIOS),
        default=list(SCENARIOS),
        help="scenarios to run, in the order listed (default: all)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    opts = parse_args(argv)
    base = create_experiment("scorers-align-live-test")
    print(f"EXPERIMENT {base.id} {base.name}", flush=True)
    create_traces(base)
    register_scorer(base, PASS_FAIL, opts.model)
    register_scorer(
        base,
        QUALITY_CAT,
        opts.model,
        instructions=CATEGORY_INSTRUCTIONS,
        value_type=Literal["good", "bad"],
    )
    register_scorer(
        base,
        QUALITY_SCORE,
        opts.model,
        instructions=SCORE_INSTRUCTIONS,
        value_type=Literal[1, 2, 3, 4, 5],
    )

    failed = []
    skipped = []
    for name in opts.scenarios:
        if name == "uc_evaluate" and not opts.uc_schema:
            print(f"SKIP {name}: pass --uc-schema to run it", flush=True)
            skipped.append(name)
            continue
        try:
            reason = SCENARIOS[name](opts, base)
            status = "PASS"
        except ScenarioFailed as e:
            status = "FAIL"
            reason = str(e)
        except Exception as e:
            traceback.print_exc()
            status = "FAIL"
            reason = f"{type(e).__name__}: {e}"
        if status == "FAIL":
            failed.append(name)
        print(f"{status} {name}: {reason}", flush=True)

    print("EXPERIMENTS", flush=True)
    for exp in CREATED:
        print(f"  {exp.id} {exp.name}", flush=True)
    passed = len(opts.scenarios) - len(failed) - len(skipped)
    print(
        f"SUMMARY {passed} passed, {len(failed)} failed, {len(skipped)} skipped",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
