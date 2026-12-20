---
last_proven: "636fbc07900c61ed48ffa2398dbd6bde958d4a2a"
paths:
  - mlflow/server/js/src/experiment-tracking/pages/experiment-evaluation-runs
  - mlflow/server/js/src/experiment-tracking/pages/eval-run-details
  - mlflow/genai/evaluation
---

# Evaluation runs

`mlflow.genai.evaluate` logs one run per evaluation, with a trace and the scorer feedback for each
row. An experiment's "Evaluation runs" tab lists these runs. Clicking a run opens its details page,
which has a traces table with one column per scorer and a "Run Details" sidebar listing the run's
scorers and artifacts. The details page's search box filters those traces by full text.

## Sub-features

- `list-eval-runs-ui` the Evaluation runs tab lists the run by name, with a "Select run <name>" checkbox and a column named after each scorer.
- `eval-run-details-ui` clicking the run's name opens `/experiments/<experiment_id>/evaluation-runs/<run_id>/details`, with a scorer column in the traces table and a "Run Details" sidebar that lists "Scorers (1)" and the run's artifacts.
- `search-eval-run-traces-ui` searching the details page's traces by text leaves only the traces that contain it.

## How to get to it (user POV)

- UI: open the experiment and choose "Evaluation runs" in the side nav, at `/experiments/<experiment_id>/evaluation-runs`. Click a run's name to open its details.
- SDK: `mlflow.genai.evaluate(data=..., scorers=...)`, which prints a link to the tab.

## Driving it with agent-browser and REST

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Run an evaluation with a code scorer over static outputs, which calls no model. Take `<experiment_id>` and `<run_id>` from the output:

```bash
NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 MLFLOW_TRACKING_URI=http://localhost:5000 \
  uv run python - <<'EOF'
import mlflow
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer
exp_id = mlflow.set_experiment("e2e-eval").experiment_id
@scorer
def is_short(outputs):
    return Feedback(value=len(outputs) < 20, rationale="length rationale-abc")
with mlflow.start_run(run_name="e2e-eval-run") as run:
    mlflow.genai.evaluate(
        data=[{"inputs": {"q": "What is MLflow?"}, "outputs": "An ML platform"},
              {"inputs": {"q": "Hi"}, "outputs": "I don't know, sorry about that"}],
        scorers=[is_short])
    mlflow.log_text("x", "notes.txt")
print(exp_id, run.info.run_id)
EOF
```

- `list-eval-runs-ui`: open the tab with `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/evaluation-runs"`, then `$browser wait 6000`. `$browser snapshot -i` shows the combobox "Search evaluation runs" and the checkbox "Select run e2e-eval-run". The table's name includes `e2e-eval-run` and `is_short/mean`.
- `eval-run-details-ui`: run `$browser find role link click --name "e2e-eval-run"`, then `$browser wait 5000`. `$browser get url` ends with `/evaluation-runs/<run_id>/details`. A full `$browser snapshot` shows the column headers "Input", "Output" and `is_short` (with `TRUE 50%`), the sidebar texts "Run Details", "Scorers (1)" and "Artifacts", and the link `notes.txt`.
- `search-eval-run-traces-ui`: fill the combobox "Type something to use full text search" by its ref with `"sorry"`, then `$browser press Enter` and `$browser wait 2500`. A full `$browser snapshot` contains `I don't know, sorry` and no longer contains `An ML platform`.

## Gotchas

- `mlflow.genai.evaluate` gives the run a random name unless it runs inside `mlflow.start_run(run_name=...)`.
- `evaluate` logs no artifacts of its own, and the sidebar's "Artifacts" section only shows when the run has some. Log one, as above, to see it.
- The tab lists every run in the experiment except issue-detection runs, so training runs in the same experiment show up too.
- The details page has no "Filters" button next to its search box, so `find role button --name "Filters"` fails there. Clicking the search combobox opens a "Suggestions" listbox instead.
- On the frontend dev server, the webpack "Uncaught runtime errors" overlay can cover this page too. Remove it as the driving conventions describe.
