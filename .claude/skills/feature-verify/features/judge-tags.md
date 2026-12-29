---
last_proven: "1e66af475dc4723915d1e564b92bb400bea060b6"
paths:
  - mlflow/server/js/src/experiment-tracking/pages/experiment-scorers
  - mlflow/entities/scorer.py
  - mlflow/server/handlers.py
  - mlflow/store/tracking/sqlalchemy_store.py
---

# Registered judge tags

Judges (registered scorers) on a GenAI experiment can carry key and value tags. Each judge card on
the experiment's Judges page shows its tags as `key: value` pills next to an "Add tag" button.
Clicking a pill opens an "Edit judge tag" modal that can change or remove the tag. A "Filter by
tags" select limits the cards to judges with the chosen tags. The REST endpoint
`scorers/update-tags` sets and deletes tags, and `scorers/get` returns them.

## Sub-features

- `judge-tag-pills` a judge's tags show as `key: value` pills on its card on the Judges page.
- `add-judge-tag-ui` "Add tag" on a judge card opens "Add judge tag", and saving a key and value adds a pill and stores the tag.
- `remove-judge-tag-ui` clicking a pill opens "Edit judge tag", and "Remove tag" deletes the tag.
- `filter-judges-by-tag` choosing a tag in "Filter by tags" keeps the judges that have that tag.
- `judge-version-readonly` choosing an older version in an expanded card's "Judge version" select marks it "Read-only" and stops tag edits.
- `judge-tags-rest` `POST /api/3.0/mlflow/scorers/update-tags` sets `tags` and deletes `delete_keys`, and `scorers/get` returns the stored tags.
- `delete-judges-bulk` selecting judges by checkbox shows a bulk bar whose "Delete" removes them after confirmation.

## How to get to it (user POV)

- UI: open a GenAI experiment and choose Judges in the side nav, at `/experiments/<experiment_id>/judges`. The tag pills and "Add tag" are on each judge card. "Search by judge name" and "Filter by tags" sit above the cards.
- REST: `POST /api/3.0/mlflow/scorers/update-tags` with `experiment_id`, `name`, `tags` (an object of string values), and `delete_keys` (a list). Read back with `GET /api/3.0/mlflow/scorers/get?experiment_id=<id>&name=<name>`.

## Driving it with agent-browser and REST

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, started with `MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS=true` on the `mlflow server` command, and the frontend on `localhost:3000`. Register a custom code judge on a GenAI experiment with the SDK and use the printed `<experiment_id>` below:

```bash
cat > "$tmp_dir/work/seed_judge.py" <<'EOF'
import mlflow
from mlflow.genai.scorers import scorer
mlflow.set_tracking_uri("http://localhost:5000")
exp = mlflow.set_experiment("e2e-judges")
mlflow.set_experiment_tag("mlflow.experimentKind", "genai_development")
@scorer
def e2e_len_check(outputs) -> bool:
    return len(str(outputs)) > 0
e2e_len_check.register(name="e2e_len_check", experiment_id=exp.experiment_id)
print(exp.experiment_id)
EOF
uv run python -I "$tmp_dir/work/seed_judge.py"
```

Read the judge's tags with `curl -sS "http://localhost:5000/api/3.0/mlflow/scorers/get?experiment_id=<experiment_id>&name=e2e_len_check"`.

- `judge-tags-rest`: run `curl -sS -X POST http://localhost:5000/api/3.0/mlflow/scorers/update-tags -H 'Content-Type: application/json' -d '{"experiment_id":"<experiment_id>","name":"e2e_len_check","tags":{"team":"qa","tmp":"x"}}'`, then the same command with `{"experiment_id":"<experiment_id>","name":"e2e_len_check","delete_keys":["tmp"]}`. Both return `{}`, and `scorers/get` shows `"tags": {"team": "qa"}`. Run this check first, because the UI checks expect the `team: qa` tag.
- `judge-tag-pills`: `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/judges"`, then `$browser wait 6000`. `$browser snapshot -i` shows `heading "e2e_len_check"` with `button "Edit tag team: qa"` and `button "Add tag"` on its card.
- `add-judge-tag-ui`: click "Add tag" on the card by its ref. In `dialog "Add judge tag"`, fill `textbox "Tag key"` with `"stage"` and `textbox "Tag value"` with `"ui"` by their refs, then `$browser find role button click --name "Save"` and `$browser wait 2500`. The card shows `button "Edit tag stage: ui"`, and `scorers/get` shows `"tags": {"stage": "ui", "team": "qa"}`.
- `remove-judge-tag-ui`: click `button "Edit tag stage: ui"` by its ref. In `dialog "Edit judge tag"`, which shows the key and value filled in, run `$browser find role button click --name "Remove tag"`, then `$browser wait 2500`. The `stage: ui` pill is gone, and `scorers/get` shows `"tags": {"team": "qa"}`.
- `filter-judges-by-tag`: reload with `$browser reload` and `$browser wait 5000`. Run `$browser find role combobox click --name "Filter by tags"`, then `$browser press ArrowDown` and `$browser press Enter` to pick the only option, `team: qa`, and `$browser press Escape`. The select shows a `team: qa` chip, and the `e2e_len_check` card is still listed.
- `judge-version-readonly`: run the seed script again to register version 2. Open the Judges page again with `$browser reload` and `$browser wait 5000`, then click `heading "e2e_len_check"` by its ref to expand the card and run `$browser wait 1200`. `combobox "Judge version"` reads "Version 2 (current)". Click it, then click `option "Version 1"` by its ref. After `$browser wait 800`, the card shows "Read-only" and the `team: qa` tag as plain text, with no "Add tag" or "Edit tag" button (check with `$browser snapshot`).
- `delete-judges-bulk`: run this check last, because it deletes the judge. Reload the page, click `checkbox "Select judge e2e_len_check"` by its ref, and run `$browser wait 500`. A bar shows "Start monitoring (100%)", "Stop monitoring", "Delete", and "Clear selection". Click "Delete" by its ref. `dialog "Delete judges"` reads "Delete 1 selected judge? This action cannot be undone." Click the dialog's own "Delete" button by its ref and run `$browser wait 1500`. The card is gone, and `curl -sS "http://localhost:5000/api/3.0/mlflow/scorers/list?experiment_id=<experiment_id>"` returns `{}`.

## Gotchas

- Registering a decorator (`@scorer`) judge needs `MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS=true` on the server. Without it the server refuses the registration.
- `register()` takes no tags, and there is no SDK function for judge tags. Set them through `scorers/update-tags` or the UI.
- The Judges tab shows only for GenAI experiments. Set the `mlflow.experimentKind` tag to `genai_development` before you open it.
- "Filter by tags" appears only when at least one judge has a tag.
- Clicking an option in "Filter by tags" by its ref fails with "is covered by", because the option's inner item covers it. Pick it with the keyboard instead.
- `$browser find label "Search by judge name" fill ""` does not clear the search box. A leftover search makes the page show "No judges match your filters." Reload the page to clear it.
- "Start monitoring (100%)" and "Stop monitoring" stay disabled for custom code judges.
- The "Judge version" select shows only on an expanded card, and only when an older version exists.
- A key cannot be in `tags` and `delete_keys` in the same `update-tags` call.
