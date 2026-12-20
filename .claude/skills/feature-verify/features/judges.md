---
last_proven: "636fbc07900c61ed48ffa2398dbd6bde958d4a2a"
paths:
  - mlflow/server/js/src/experiment-tracking/pages/experiment-scorers
  - mlflow/genai/scorers/base.py
  - mlflow/server/handlers.py
---

# Judges

An experiment's Judges tab lists the judges (registered scorers) on the experiment. Each card shows
the judge's name, its type, its registered tags as `key: value` chips, and its version. A "Filter by
tags" control appears once a judge has tags. Users select judges with checkboxes and use the bulk
actions to start or stop monitoring or to delete them. Judges are registered with the SDK's
`.register(experiment_id=...)`, which calls no model, and are listed with
`GET /api/3.0/mlflow/scorers/list`.

## Sub-features

- `list-judges-ui` a judge registered through the SDK shows as a card with its name, "LLM-as-a-judge" and "Version 1".
- `judge-tags-ui` tags set through `scorers/update-tags` show on the card as `key: value`, and the "Filter by tags" control appears.
- `bulk-delete-judges-ui` selecting a judge and choosing "Delete" asks "Delete 1 selected judge? This action cannot be undone.", and confirming removes the judge from the page and from `scorers/list`.

## How to get to it (user POV)

- UI: open the experiment and choose "Judges" in the side nav, at `/experiments/<experiment_id>/judges`.
- SDK: `make_judge(...).register(experiment_id=...)`, or a `@scorer` function's `.register(...)`.
- REST: `GET /api/3.0/mlflow/scorers/list?experiment_id=<id>`, and `POST /api/3.0/mlflow/scorers/update-tags` with `experiment_id`, `name`, and a `tags` map.

## Driving it with agent-browser and REST

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Register an LLM judge with the SDK, which does not call the model, then tag it. Take `<experiment_id>` from the output:

```bash
NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 MLFLOW_TRACKING_URI=http://localhost:5000 \
  uv run python - <<'EOF'
import mlflow
from mlflow.genai.judges import make_judge
exp_id = mlflow.set_experiment("e2e-judges").experiment_id
make_judge(name="e2e_judge", instructions="Is {{ outputs }} polite?", model="openai:/gpt-4o-mini",
           feedback_value_type=bool).register(experiment_id=exp_id)
print(exp_id)
EOF
curl -sS -X POST http://localhost:5000/api/3.0/mlflow/scorers/update-tags \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"<experiment_id>","name":"e2e_judge","tags":{"team":"e2e"}}'
```

- `list-judges-ui`: open the tab with `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/judges"`, then `$browser wait 6000`. `$browser snapshot -i` shows the textbox "Search by judge name", the checkbox "Select judge e2e_judge", the heading `e2e_judge`, and the status `LLM-as-a-judge`. The card's text includes `Version 1`.
- `judge-tags-ui`: in the same snapshot, the card shows the status `team: e2e`, and the page has the combobox "Filter by tags".
- `bulk-delete-judges-ui`: run `$browser find role checkbox click --name "Select judge e2e_judge"`. The snapshot shows the buttons "Start monitoring (100%)", "Stop monitoring", "Delete" and "Clear selection". Run `$browser find role button click --name "Delete" --exact`. A full `$browser snapshot` shows a "Delete judges" dialog with "Delete 1 selected judge? This action cannot be undone." Click the dialog's "Delete" button by its ref, then run `$browser wait 2500`. The page shows the heading "Add a judge to your experiment to measure your GenAI app quality". Confirm with `curl -sS "http://localhost:5000/api/3.0/mlflow/scorers/list?experiment_id=<experiment_id>"`, which returns `{}`.

## Gotchas

- The Judges tab shows only when the AI Gateway is on (`MLFLOW_ENABLE_AI_GATEWAY`, on by default). With it off, the tab is hidden, and its URL shows a "Create and manage judges" placeholder.
- Registering a `@scorer` custom code judge is refused unless the server runs with `MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS`. Use `make_judge` to verify the page without that setting.
- `scorers/update-tags` takes `tags` as a JSON object (`{"team":"e2e"}`). A list of key and value pairs returns `INVALID_PARAMETER_VALUE`.
- "Filter by tags" is hidden until some judge has a tag.
- For the `make_judge` judge above, "Start monitoring (100%)" and "Stop monitoring" stay disabled. Only "Delete" and "Clear selection" can be clicked.
- After a judge is selected, the page has two "Delete" buttons: the bulk action, then the dialog's confirm button. Click the confirm button by its ref inside the "Delete judges" dialog.
- `scorers/list` returns `{}`, not an empty list, when the experiment has no judges.
