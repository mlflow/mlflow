---
last_proven: "1e66af475dc4723915d1e564b92bb400bea060b6"
paths:
  - mlflow/server/js/src/experiment-tracking/pages/experiment-evaluation-runs
  - mlflow/genai/evaluation
  - mlflow/runs.py
---

# Evaluation runs

`mlflow.genai.evaluate` scores outputs and logs an evaluation run. The experiment's Evaluation runs
page lists those runs with their metrics. Users can set quality criteria on a run, such as a minimum
metric value, and the Quality column shows whether the run meets them. "Run evaluation" offers ways
to start an evaluation. `mlflow runs list` can filter the same runs by metric.

## Sub-features

- `evaluate-sdk` `mlflow.genai.evaluate` with a custom scorer logs a run with the scorer's mean metric.
- `evaluation-runs-list-ui` the Evaluation runs page lists the runs with their scorer values.
- `quality-criteria-ui` saving a rule in "Define run quality criteria" shows whether the run meets it and stores it on the run.
- `evaluation-setup-ui` "Run evaluation" opens a chooser with "Evaluate traces" and "Use code".
- `runs-list-cli-filter` `mlflow runs list --filter-string` lists only the matching runs.

## How to get to it (user POV)

- UI: open a GenAI experiment and choose Evaluation runs in the side nav, at `/experiments/<experiment_id>/evaluation-runs`.
- SDK: `mlflow.genai.evaluate(data=..., scorers=[...])`.
- CLI: `mlflow runs list --experiment-id <id> --filter-string <filter>`.

## Driving it with agent-browser, the CLI, and the SDK

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Log one passing and one failing evaluation run, and use the printed ids below:

```bash
cat > "$tmp_dir/work/seed_eval.py" <<'EOF'
import mlflow
from mlflow.genai.scorers import scorer
mlflow.set_tracking_uri("http://localhost:5000")
exp = mlflow.set_experiment("e2e-evalruns").experiment_id
mlflow.set_experiment_tag("mlflow.experimentKind", "genai_development")
@scorer
def is_short(outputs): return len(outputs) < 5
for out in ("ok", "far too long"):
    r = mlflow.genai.evaluate(data=[{"inputs": {"q": "a"}, "outputs": out}], scorers=[is_short])
    print(exp, r.run_id, r.metrics)
EOF
uv run python -I "$tmp_dir/work/seed_eval.py"
```

- `evaluate-sdk`: the script prints `is_short/mean` as 1.0 for the first run and 0.0 for the second.
- `evaluation-runs-list-ui`: `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/evaluation-runs"`, then `$browser wait 5000`. `$browser snapshot -i` shows two run rows, each with `button "Edit quality criteria: Not set"`, and an `is_short` column with the values 0 and 1.
- `quality-criteria-ui`: click the first `button "Edit quality criteria: Not set"` by its ref and run `$browser wait 600`. `dialog "Define run quality criteria"` has a rule already filled in: Metric `is_short/mean`, Passes when `≥`, and Target 0.9. Click "Save criteria" by its ref and run `$browser wait 1500`. Do the same for the other run. The buttons now read "Edit quality criteria: Does not meet quality criteria: is_short/mean" for the run with 0, and "Edit quality criteria: Meets all quality criteria" for the run with 1. Confirm with `curl -sS "http://localhost:5000/api/2.0/mlflow/runs/get?run_id=<run_id>"`, whose tags include `mlflow.genaiEvaluate.qualityCriteria`.
- `evaluation-setup-ui`: click `button "Run evaluation"` by its ref and run `$browser wait 700`. `dialog "Set up an evaluation"` has the buttons "Evaluate traces", "Use code", and "Cancel".
- `runs-list-cli-filter`: run `` MLFLOW_TRACKING_URI=http://localhost:5000 uv run mlflow runs list --experiment-id <experiment_id> --filter-string 'metrics.`is_short/mean` > 0.5' ``. The table lists only the first run.

## Gotchas

- `$browser snapshot -i` can print the Target value 0.9 as `0.8999999761581421`. The stored threshold is `0.9`.
- "Add rule" is disabled when every metric of the run already has a rule.
- A metric name that contains `/` needs backticks in a filter string.
- The page's rows have random run names. Match runs by the printed run ids or by their metric values.
