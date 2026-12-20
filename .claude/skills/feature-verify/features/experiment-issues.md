---
last_proven: "636fbc07900c61ed48ffa2398dbd6bde958d4a2a"
paths:
  - mlflow/server/js/src/experiment-tracking/pages/experiment-issues
  - mlflow/genai/issues.py
  - mlflow/server/handlers.py
  - mlflow/store/tracking/sqlalchemy_store.py
---

# Experiment issues

An experiment's Issues tab lists quality issues that have been found in its traces. Each row shows
the issue's severity, title, and trace count. Selecting an issue opens its details. A pending issue
has a "Close" menu with "Mark resolved" and "Not an issue", and a closed issue has a "Reopen" button.
The details also let users link a pull request to the issue. Issues come from issue detection,
which needs a model, or from the `mlflow.genai.create_issue` SDK call. REST reads them with
`GET /api/3.0/mlflow/issues/<issue_id>` and `POST /api/3.0/mlflow/issues/search`.

## Sub-features

- `list-issues-ui` the Issues tab lists an issue created through the SDK, with its severity, title and trace count.
- `resolve-reopen-issue-ui` "Close" → "Mark resolved" stores status `resolved`, and "Reopen" stores status `pending` again.
- `link-pull-request-ui` "Link pull request" saves a URL, which then shows as "View linked change" and is stored in the issue's `mlflow.issues.pullRequestUrl` metadata.
- `search-issues-rest` `POST /api/3.0/mlflow/issues/search` with `experiment_id` returns the issue.

## How to get to it (user POV)

- UI: open the experiment and choose "Issues" in the side nav, at `/experiments/<experiment_id>/issues`.
- SDK: `mlflow.genai.create_issue`, `mlflow.genai.update_issue`, `mlflow.genai.search_issues`, and `mlflow.log_issue` to link an issue to a trace.
- REST: `GET /api/3.0/mlflow/issues/<issue_id>`, `PATCH /api/3.0/mlflow/issues/<issue_id>`, and `POST /api/3.0/mlflow/issues/search`.

## Driving it with agent-browser and REST

Preconditions:

A fresh SQL-backed backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Create a trace and an issue linked to it with the SDK, which calls no model, and take `<experiment_id>` and `<issue_id>` from its output:

```bash
NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 MLFLOW_TRACKING_URI=http://localhost:5000 \
  uv run python - <<'EOF'
import mlflow
exp_id = mlflow.set_experiment("e2e-issues").experiment_id
@mlflow.trace
def app(q):
    return "answer"
app("hi")
mlflow.flush_trace_async_logging()
issue = mlflow.genai.create_issue("e2e-issue", severity="high", description="e2e issue description", experiment_id=exp_id)
mlflow.log_issue(trace_id=mlflow.get_last_active_trace_id(), issue_id=issue.issue_id)
print(exp_id, issue.issue_id)
EOF
```

Read an issue's status with `curl -sS "http://localhost:5000/api/3.0/mlflow/issues/<issue_id>"`.

- `list-issues-ui`: open the tab with `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/issues"`, then `$browser wait 6000`. `$browser snapshot -i` shows the textbox "Search issues by title" and a button whose name starts with `High severity e2e-issue` and ends with `1 trace`. The first issue's details are already open, with the heading `e2e-issue`.
- `resolve-reopen-issue-ui`: click the `Close` button that has `expanded=false` in `$browser snapshot -i` by its ref, then run `$browser find role menuitem click --name "Mark resolved"` and `$browser wait 2000`. The snapshot shows a "Reopen" button, and the read-back shows `"status": "resolved"`. Run `$browser find role button click --name "Reopen"` and `$browser wait 2000`. The read-back shows `"status": "pending"`.
- `link-pull-request-ui`: run `$browser find role button click --name "Link pull request"`. In the "Link pull request" dialog, fill the textbox "Pull request or merge request URL" by its ref with `"https://github.com/mlflow/mlflow/pull/12345"`, then run `$browser find role button click --name "Save link"` and `$browser wait 2000`. The details show the link "View linked change" and the button "Edit pull request link". The read-back lists `"mlflow.issues.pullRequestUrl": "https://github.com/mlflow/mlflow/pull/12345"`.
- `search-issues-rest`: run `curl -sS -X POST http://localhost:5000/api/3.0/mlflow/issues/search -H 'Content-Type: application/json' -d '{"experiment_id":"<experiment_id>"}'`. The result lists `"name": "e2e-issue"`.

## Gotchas

- The Issues tab shows only when the tracking server uses a SQL store. A file store hides it.
- "Close" is both the status menu in the issue's details and a dialog close button. Pick the one with `expanded=false`.
- "Run issue detection" needs a model through the AI Gateway. Create issues with the SDK to verify this tab without one.
- The unread dot only shows for pending issues that this browser has not opened. The read state is kept in local storage, so a reused browser session can hide it.
- `mlflow.log_issue` checks the issue first, so create the issue before you link it to a trace.
