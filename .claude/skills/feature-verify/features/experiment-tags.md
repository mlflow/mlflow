---
last_proven: "35bebb671faf11722f22f5c505189965223c8f26"
paths:
  - mlflow/server/js/src/experiment-tracking/components/experiment-page/components/header/ExperimentViewManageTagsButton.tsx
  - mlflow/server/js/src/experiment-tracking/pages/experiment-settings
  - mlflow/server/js/src/common/hooks/useTagAssignmentModal.tsx
  - mlflow/server/js/src/common/components/UnifiedTaggingForm.tsx
  - mlflow/server/handlers.py
  - mlflow/store/tracking/sqlalchemy_store.py
---

# Experiment tags

Experiment tags are key and value labels on an experiment. The experiment Settings page lists
them as chips in its Tags row, and its "Edit tags" button opens an "Add tags" modal where users add,
change, or remove tags. Every experiment page has a tag-icon "Manage experiment tags" button in the
breadcrumb bar that jumps to that Tags row. The REST API sets a tag with `set-experiment-tag` and
deletes one with `delete-experiment-tag`. System tags such as `mlflow.experimentKind` are hidden
from the chips and the editor but stay on the experiment.

## Sub-features

- `manage-tags-button` the "Manage experiment tags" button on an experiment page opens that experiment's Settings page at its Tags row.
- `set-experiment-tag-ui` adding a key and value in the Settings page's "Add tags" modal and saving stores the tag and shows its chip.
- `delete-experiment-tag-ui` removing a tag row in the "Add tags" modal and saving deletes the tag.
- `experiment-tag-rest` `POST /api/2.0/mlflow/experiments/set-experiment-tag` stores a tag that `experiments/get` returns, `delete-experiment-tag` removes it, and deleting a missing key returns `RESOURCE_DOES_NOT_EXIST`.

## How to get to it (user POV)

- UI: on any experiment page, click the tag-icon button "Manage experiment tags" in the breadcrumb bar. It opens `/experiments/<experiment_id>/settings#tags`. The Settings page's Tags row has a pencil "Edit tags" button.
- REST: `POST /api/2.0/mlflow/experiments/set-experiment-tag` with `experiment_id`, `key`, and `value`, and `POST /api/2.0/mlflow/experiments/delete-experiment-tag` with `experiment_id` and `key`.

## Driving it with agent-browser and REST

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Create an experiment through REST and use its `experiment_id` in every command below:

```bash
curl -sS -X POST http://localhost:5000/api/2.0/mlflow/experiments/create \
  -H 'Content-Type: application/json' -d '{"name":"e2e-exp-tags"}'
```

Read the experiment's tags with `curl -sS "http://localhost:5000/api/2.0/mlflow/experiments/get?experiment_id=<experiment_id>"`.

- `manage-tags-button`: open `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>"`, run `$browser wait 5000`, then `$browser find label "Manage experiment tags" click`. After `$browser wait 2000`, `$browser get url` prints `http://localhost:3000/experiments#/experiments/<experiment_id>/settings#tags`.
- `set-experiment-tag-ui`: on that Settings page, click `button "Edit tags"` by its ref from `$browser snapshot -i`. The `dialog "Add tags"` opens with one empty row: two unnamed textboxes (key, then value) and an unnamed trash button, then "Add new tag", "Cancel", and a disabled "Save". Fill the first textbox with `$browser fill @<key_ref> "e2e.team"` and the second with `$browser fill @<value_ref> "ui"`. "Save" becomes enabled. Click it by its ref and run `$browser wait 2500`. The dialog closes and the Tags row shows a `status "e2e.team"` chip. Confirm with the `experiments/get` command above, which must list `"key": "e2e.team"` with `"value": "ui"`.
- `delete-experiment-tag-ui`: click "Edit tags" again. The dialog lists the `e2e.team` row first (textboxes filled with `e2e.team` and `ui`), followed by an unnamed trash button, then an empty row. Click the trash button right after the `ui` textbox by its ref, then click "Save" by its ref from a new snapshot and run `$browser wait 2500`. The `e2e.team` chip is gone, and `experiments/get` no longer lists `e2e.team`.
- `experiment-tag-rest`: run `curl -sS -X POST http://localhost:5000/api/2.0/mlflow/experiments/set-experiment-tag -H 'Content-Type: application/json' -d '{"experiment_id":"<experiment_id>","key":"e2e.rest","value":"v1"}'`. The result is `{}`, and `experiments/get` lists `"key": "e2e.rest"` with `"value": "v1"`. Run `curl -sS -X POST http://localhost:5000/api/2.0/mlflow/experiments/delete-experiment-tag -H 'Content-Type: application/json' -d '{"experiment_id":"<experiment_id>","key":"e2e.rest"}'`, which returns `{}`. Running it again returns HTTP 404 with `RESOURCE_DOES_NOT_EXIST` and "No tag with name: e2e.rest in experiment with id <experiment_id>".

## Gotchas

- The experiment tag editor is the `useTagAssignmentModal` "Add tags" modal, not the run page's "Add/Edit tags" modal. Its rows have no labels, so find the key and value textboxes by their order in the dialog.
- "Save" stays disabled until a row changes. A value without a key is refused with "Key is required if value is present", and a duplicate key with "Key must be unique".
- Tags whose keys start with `mlflow.` or `_mlflow_` are hidden from the chips and the editor, so an experiment can show no chips while `experiments/get` lists tags.
- The "Manage experiment tags" button has no visible text. Find it by its label, not by text.
- The breadcrumb bar and the experiment header do not show tag chips. Only the Settings page's Tags row does.
- Use the hash URL form `http://localhost:3000/experiments#/experiments/<id>/settings`. The path form loads a blank page on the frontend dev server.
