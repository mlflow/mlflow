# `mlflow scorers align` / `evaluate` — dev e2e

Prototype on branch `judge-align-prototype` of `~/mlflow-judge-align`.

## Setup

```bash
uv venv ~/mlflow-judge-align/.venv --python 3.11          # run uv OUTSIDE the clone (repo pins uv>=0.13.6)
cd ~ && uv pip install --python ~/mlflow-judge-align/.venv/bin/python \
  -e ~/mlflow-judge-align && uv pip install --python ~/mlflow-judge-align/.venv/bin/python \
  databricks-agents databricks-sdk "dspy<3.5" litellm pytest
```

Env for every workspace command (never print the token):
`MLFLOW_TRACKING_URI=databricks`, `MLFLOW_DISABLE_TELEMETRY=true`,
`DATABRICKS_HOST=https://<your workspace host>`,
`DATABRICKS_TOKEN` from `databricks auth token --profile <your profile>` (JSON-parse it),
`DATABRICKS_CLI_PATH=~/.cache/dbexec/databricks/latest/databricks`.

## The two commands

```bash
mlflow scorers align --experiment-id ID --name correctness \
  --instructions "Is {{ outputs }} correct for {{ inputs }}? true/false" \
  --model databricks:/databricks-claude-sonnet-4-5 --value-type bool
mlflow scorers evaluate --experiment-id ID --name correctness --split test --repeats 3
```

Defaults for the reflection/agent model `databricks:/databricks-claude-sonnet-4-5` and embedding
`databricks:/databricks-gte-large-en` (1024 dims); check they exist and are READY in your workspace.

## Resume flow

`align` is staged (setup → collect → review queue → split → align) and resumable: rerun the same
command and it picks up from persisted state (JSON artifact on the experiment's align run, pointer
tag `mlflow.scorerAlign.<name>`). First run exits with the review-app URL and "N more labels needed";
rerun after labeling completes the split + alignment. Rerun after aligned prints the stored result
(`--force-realign` to redo). Seeding/simulating labels is dev-only: `dev/judge_align_e2e.py`.

## Known issues

- dspy >= 3.5 silently drops MemAlign semantic memory (`lm(messages=...)` API removed) — keep
  `dspy<3.5` installed; the CLI now errors early if it finds >= 3.5.
- MemAlign needs `litellm` for embeddings (not a core mlflow dep).
- Embedding endpoints can be stopped on shared workspaces; override with `--embedding-model` and
  matching `--embedding-dim` (default gte-large-en = 1024).
- Registered MemAlign judges fetch episodic memory by plain trace ID, which resolves only against
  the ACTIVE experiment on Databricks — align/evaluate set it for you; other callers must too.
- ReviewApp label schemas are workspace-scoped by name (not per-experiment); bool schemas become
  categorical true/false there, coerced to bool when compared with scorer outputs.
