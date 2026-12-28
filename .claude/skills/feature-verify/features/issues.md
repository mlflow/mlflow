---
last_proven: "1e66af475dc4723915d1e564b92bb400bea060b6"
paths:
  - mlflow/server/js/src/experiment-tracking/pages/experiment-issues
  - mlflow/protos/issues.proto
  - mlflow/server/handlers.py
  - mlflow/store/tracking/sqlalchemy_store.py
---

# Experiment issues

Issues record quality problems found in an experiment's traces. The experiment's Issues page lists
them with severity and category, opens one in a detail pane, and lets users resolve, reject, or
reopen it. The REST API creates, searches, and updates the same issues.

## Sub-features

- `issue-create-search-rest` issues created through REST are returned by `issues/search`, which can filter by severity.
- `issue-update-rest` `PATCH /api/3.0/mlflow/issues/<issue_id>` stores a new status.
- `issues-list-ui` the Issues page lists open issues, and selecting one shows its details.
- `issues-search-ui` "Search issues by title" narrows the list.
- `issue-status-ui` "Close" > "Mark resolved" resolves an issue, and "Reopen" makes it pending again.

## How to get to it (user POV)

- UI: open a GenAI experiment and choose Issues in the side nav, at `/experiments/<experiment_id>/issues`. A selected issue adds `?selectedIssueId=<issue_id>`.
- REST: `POST /api/3.0/mlflow/issues`, `POST /api/3.0/mlflow/issues/search`, and `GET` or `PATCH /api/3.0/mlflow/issues/<issue_id>`.

## Driving it with agent-browser and REST

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory and SQL storage, and the frontend on `localhost:3000`. Create a GenAI experiment and use the printed id as `<experiment_id>` below. Run the checks in order:

```bash
curl -sS -X POST http://localhost:5000/api/2.0/mlflow/experiments/create -H 'Content-Type: application/json' \
  -d '{"name":"e2e-issues","tags":[{"key":"mlflow.experimentKind","value":"genai_development"}]}'
```

- `issue-create-search-rest`: run `curl -sS -X POST http://localhost:5000/api/3.0/mlflow/issues -H 'Content-Type: application/json' -d '{"experiment_id":"<experiment_id>","name":"e2e-slow","description":"Too slow","severity":"high","status":"pending","categories":["latency"]}'`, then the same command with `"name":"e2e-wrong"`, `"description":"Wrong answer"`, `"severity":"low"`, and `"categories":["correctness"]`. Each returns an `issue` with an `issue_id`. `curl -sS -X POST http://localhost:5000/api/3.0/mlflow/issues/search -H 'Content-Type: application/json' -d '{"experiment_id":"<experiment_id>","severities":["high"],"include_total_count":true}'` returns only `e2e-slow`, with a total count of 1.
- `issue-update-rest`: run `curl -sS -X PATCH http://localhost:5000/api/3.0/mlflow/issues/<slow_issue_id> -H 'Content-Type: application/json' -d '{"issue_id":"<slow_issue_id>","status":"rejected"}'`. `curl -sS http://localhost:5000/api/3.0/mlflow/issues/<slow_issue_id>` shows `"status": "rejected"`. Send it again with `"status":"pending"` before the UI checks.
- `issues-list-ui`: `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/issues"`, then `$browser wait 4000`. If a "Detect Issues in Your Traces" popover is open, close it with `$browser find role button click --name "Got it"`. `$browser snapshot -i` lists `button "High severity e2e-slow ..."` and `button "Low severity e2e-wrong ..."` with a "Status: Open" filter. Click the `e2e-wrong` button by its ref and run `$browser wait 700`. The detail pane shows `heading "e2e-wrong"`, and `$browser get url` contains `selectedIssueId=`.
- `issue-status-ui`: click `button "High severity e2e-slow ..."` by its ref. In the detail pane, click the `button "Close"` that has `expanded=false`, next to `heading "e2e-slow"`, then `menuitem "Mark resolved"`, by their refs, and run `$browser wait 1200`. The issue leaves the open list, the pane shows "Reopen", and `issues/search` without `severities` shows `e2e-slow` as `resolved`. Click "Reopen" by its ref and run `$browser wait 1200`. `issues/search` shows it as `pending`.
- `issues-search-ui`: fill `textbox "Search issues by title"` with `wrong` by its ref and run `$browser wait 1200`. Only `e2e-wrong` is listed.

## Gotchas

- `PATCH` needs `issue_id` in the JSON body as well as in the path. Without it the server returns HTTP 400 "Missing value for required parameter 'issue_id'".
- "Close" in the detail pane opens a status menu. The Assistant panel has another "Close" button, which has no `expanded` state.
- In a new browser session, a "Detect Issues in Your Traces" popover opens as a modal and hides the rest of the page from `$browser snapshot`. An empty snapshot does not mean the list is empty.
- The list shows only open issues until the "Status: Open" filter is removed.
- Detecting issues from traces needs a working model endpoint. This entry does not cover it.
- The Issues page needs SQL storage. It shows an error on a FileStore backend.
