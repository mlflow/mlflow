---
last_proven: "636fbc07900c61ed48ffa2398dbd6bde958d4a2a"
paths:
  - mlflow/server/js/src/experiment-tracking/components/run-page/overview
  - mlflow/server/js/src/common/hooks/useEditKeyValueTagsModal.tsx
  - mlflow/server/js/src/experiment-tracking/sdk/MlflowService.ts
  - mlflow/server/handlers.py
  - mlflow/store/tracking/sqlalchemy_store.py
  - mlflow/store/tracking/file_store.py
---

# Run tags

Tags are key and value labels on a run. The run page's Overview tab shows them in its Tags box, and
users add, change, or remove them in the "Add/Edit tags" modal. The REST API sets a tag with
`runs/set-tag` and deletes it with `runs/delete-tag`. System tags such as `mlflow.runName` are hidden
from the Tags box but remain on the run.

## Sub-features

- `set-run-tag-ui` adding a key and value in the run's tag editor and saving shows the tag as a chip in the Overview tab's Tags box.
- `delete-run-tag-ui` removing a tag in the tag editor and saving removes its chip from the Overview tab.
- `set-run-tag-rest` `POST /api/2.0/mlflow/runs/set-tag` stores the tag that `runs/get` returns.
- `delete-run-tag-rest` `POST /api/2.0/mlflow/runs/delete-tag` removes the tag from `runs/get`, and deleting a missing key returns `RESOURCE_DOES_NOT_EXIST`.

## How to get to it (user POV)

- UI: open a run, at `/experiments/<experiment_id>/runs/<run_id>`, and stay on its Overview tab. The Tags box has an "Add tags" button when the run has no visible tags, and a pencil "Edit tags" button once it has some.
- REST: `POST /api/2.0/mlflow/runs/set-tag` and `POST /api/2.0/mlflow/runs/delete-tag`, both with `run_id` and `key`.

## Driving it with agent-browser and REST

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Create an experiment and a run through REST, then use their ids in every command below:

```bash
curl -sS -X POST http://localhost:5000/api/2.0/mlflow/experiments/create \
  -H 'Content-Type: application/json' -d '{"name":"e2e-run-tags"}'
curl -sS -X POST http://localhost:5000/api/2.0/mlflow/runs/create \
  -H 'Content-Type: application/json' -d '{"experiment_id":"<experiment_id>"}'
```

Take `<run_id>` from `run.info.run_id` in the second response. Read a run's tags with `curl -sS "http://localhost:5000/api/2.0/mlflow/runs/get?run_id=<run_id>"`.

- `set-run-tag-ui`: open the run with `$browser open http://localhost:3000/experiments#/experiments/<experiment_id>/runs/<run_id>`, then `$browser wait 6000`. Click the "Add tags" button by its ref from `$browser snapshot -i`. In the "Add/Edit tags" dialog, fill the unnamed combobox under "Type a key" with `$browser fill @<key_ref> "e2e.owner"` and press `$browser press Enter`. Fill the "Value" textbox with `$browser fill @<value_ref> "setup-ui"`. Click "Add tag" by its ref, so the pair is staged, then click "Save tags" by its ref from a new snapshot, and run `$browser wait 2500`. The Overview tab's Tags box shows an `e2e.owner: setup-ui` chip. Confirm with the `runs/get` command above, which must list `{"key": "e2e.owner", "value": "setup-ui"}`.
- `delete-run-tag-ui`: on the run from the previous check, click the "Edit tags" button by its ref (`$browser snapshot -i` lists it as `button "Edit tags"`). The chip's remove button has no accessible name, so `snapshot -i` does not list it. Take a full `$browser snapshot`, find the `dialog "Add/Edit tags"` section, and click the button that follows the `e2e.owner: setup-ui` text inside that section, by its ref. Take a new snapshot and click "Save tags" by its ref, then run `$browser wait 2500`. The `e2e.owner` chip is gone, and the Tags box shows "Add tags" again. Confirm with `runs/get`, which must not list `e2e.owner`.
- `set-run-tag-rest`: after the UI checks, on the same run, run `curl -sS -X POST http://localhost:5000/api/2.0/mlflow/runs/set-tag -H 'Content-Type: application/json' -d '{"run_id":"<run_id>","key":"e2e.owner","value":"setup-rest"}'`. The result is `{}`. Confirm with `runs/get`, which must list `{"key": "e2e.owner", "value": "setup-rest"}`.
- `delete-run-tag-rest`: run `curl -sS -X POST http://localhost:5000/api/2.0/mlflow/runs/delete-tag -H 'Content-Type: application/json' -d '{"run_id":"<run_id>","key":"e2e.owner"}'`. The result is `{}`, and `runs/get` no longer lists `e2e.owner`. Running the same command again must return `RESOURCE_DOES_NOT_EXIST` with "No tag with name: e2e.owner in run with id <run_id>".

## Gotchas

- The shared tagging UI is off by default (`shouldUseSharedTaggingUI` returns `false` in [mlflow/server/js/src/common/utils/FeatureUtils.ts](../../../../mlflow/server/js/src/common/utils/FeatureUtils.ts)), so the older "Add/Edit tags" modal opens. If that flag changes, the modal and its labels change too.
- The run tag editor requires a value. A key with no value cannot be saved.
- "Save tags" stays disabled until you add or remove a tag. For a new tag, click "Add tag" first, or the save does nothing.
- The unsaved-tag popover on "Save tags" opens when the tags already differ from the saved ones (a tag added or removed) and a key or a value is typed but not added. The popover offers a "Yes, save and close" button.
- The `useEditKeyValueTagsModal.tsx` modal is shared with the experiment, trace, prompt, prompt-version metadata, skill-registry, MCP-server version metadata and model-version tag editors. This map covers only run tags, so a change to the shared modal can affect those editors without this entry catching it.
- The UI check uses the hash URL form `http://localhost:3000/experiments#/experiments/<id>/runs/<run_id>`. The path form `/experiments/<id>/runs/<run_id>` loads a blank page on the frontend dev server, the same as for Settings.
- After a REST write, a page already open on the same hash URL does not refresh. Reload the page before you read its tags.
- System tags such as `mlflow.runName` are not shown in the Tags box, so do not look for them there.
- The key combobox in the "Add/Edit tags" dialog has no accessible name. `snapshot -i` lists it as a `combobox` inside `generic "Type a key"`, so pick it by that ref.
- Wait for the chip to appear or disappear before you read `runs/get`. The Overview tab and the REST store can briefly differ right after a save.
