---
last_proven: "35bebb671faf11722f22f5c505189965223c8f26"
paths:
  - mlflow/server/js/src/experiment-tracking/pages/experiment-settings
  - mlflow/server/js/src/experiment-tracking/sdk/MlflowService.ts
  - mlflow/server/handlers.py
  - mlflow/store/tracking/sqlalchemy_store.py
  - mlflow/store/tracking/file_store.py
---

# Experiment rename

Renaming an experiment changes the name the tracking server stores, so the experiment list, the
experiment header, and the Settings page all show the new name after a refresh. In the UI, the
Settings tab's "Experiment name" field saves the new name on its own, a short delay after you stop
typing. The REST `experiments/update` endpoint stores the same change.

## Sub-features

- `rename-experiment-ui` renaming the experiment in the Settings tab's "Experiment name" field saves the new name without an error.
- `rename-experiment-rest` `POST /api/2.0/mlflow/experiments/update` with `new_name` stores the name that `experiments/get` returns.

## How to get to it (user POV)

- UI: open the experiment's `⋯` header menu and choose "Experiment settings", which opens `/experiments/<experiment_id>/settings`. The "Experiment name" field is under About.
- REST: `POST /api/2.0/mlflow/experiments/update` with `experiment_id` and `new_name`.

## Driving it with agent-browser and REST

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Run `rename-experiment-ui` first, on its own experiment, because `rename-experiment-rest` renames a second experiment. Create the UI experiment through REST and use its `experiment_id` (1 on a fresh server) in every UI command below:

```bash
curl -sS -X POST http://localhost:5000/api/2.0/mlflow/experiments/create \
  -H 'Content-Type: application/json' -d '{"name":"e2e-rename-src"}'
```

- `rename-experiment-ui`: open the Settings page with `$browser open http://localhost:3000/experiments#/experiments/<experiment_id>/settings`. Wait with `$browser wait 6000`. Run `$browser snapshot -i` and find the textbox named "Experiment name". Fill it by its ref with `$browser fill @<ref> "e2e-rename-dst"`, then run `$browser wait 2000`. The result is no "Unable to save the experiment name" message under the field, and the breadcrumb shows `e2e-rename-dst`. Confirm with `curl -sS "http://localhost:5000/api/2.0/mlflow/experiments/get?experiment_id=<experiment_id>"`, which must show `"name": "e2e-rename-dst"`.
- `rename-experiment-rest`: create a second experiment with the create command above, using `"name":"e2e-rename-rest-src"`, and use its id as `<rest_experiment_id>`. Run `curl -sS -X POST http://localhost:5000/api/2.0/mlflow/experiments/update -H 'Content-Type: application/json' -d '{"experiment_id":"<rest_experiment_id>","new_name":"e2e-rename-dst-rest"}'`. The result is `{}`. Confirm with `curl -sS "http://localhost:5000/api/2.0/mlflow/experiments/get?experiment_id=<rest_experiment_id>"`, which must show `"name": "e2e-rename-dst-rest"`.

## Gotchas

- The `#/experiments/<id>/settings` hash form opens the page directly. The path form `/experiments/<id>/settings` loads a blank page on the frontend dev server, with no interactive elements.
- The Settings name field autosaves about 500 ms after the last keystroke. Wait at least 1.5 seconds before you reload or read the value, or the save can be lost.
- An empty name is refused, not ignored. `experiments/update` with `"new_name":""` returns HTTP 400 `INVALID_PARAMETER_VALUE` ("Missing value for required parameter 'new_name'."), so a 400 means the rename was not stored.
- A broken rename can fail silently: `experiments/update` still returns `200 {}`, and the Settings field keeps the typed text with no error. Only the breadcrumb or the `experiments/get` read-back shows whether the name was stored.
- `$browser find label "Experiment name" fill ...` also reaches this field, but the steps above use the snapshot ref.
- The Settings field trims the name before it saves it, so leading or trailing spaces typed there do not change the stored name. REST `experiments/update` stores the name as sent, spaces included.
- A browser session that already has the same hash URL open keeps the old page, with the old name. After the backend is restarted, close the session with `$browser close` before you open the Settings URL.
- The experiment page's `⋯` menu has no "Edit experiment" item while the Settings page is enabled, which is the default. Use the Settings tab for a UI rename.
- The REST route is `experiments/update`. There is no `experiments/rename` route.
