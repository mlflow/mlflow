---
last_proven: "636fbc07900c61ed48ffa2398dbd6bde958d4a2a"
paths:
  - mlflow/server/js/src/experiment-tracking/components/experiment-page/components/traces-v4
  - mlflow/server/js/src/shared/web-shared/model-trace-explorer
  - mlflow/server/js/src/shared/web-shared/traces-table
  - mlflow/server/handlers.py
---

# Trace explorer

An experiment's Traces tab lists the traces logged to it. Its search box filters the list by
full text, and clicking a trace opens the trace drawer. The drawer shows the span tree under
"Spans" and the selected span's "Inputs / Outputs" and "Attributes" tabs. Its "Find in trace" box
highlights matching text across spans and counts the matches. REST reads the same trace with
`GET /api/3.0/mlflow/traces/<trace_id>`.

## Sub-features

- `search-traces-ui` typing text in the Traces tab search box and pressing Enter lists only the traces whose input or output contains it.
- `open-trace-drawer-ui` clicking a trace's input cell opens the drawer with its span tree and the span's "Inputs / Outputs" tab, and adds `traceId=<trace_id>` to the URL.
- `find-in-trace-ui` "Find in trace" counts the matches for a term inside the trace's spans, and shows "No results found. Try using a different search term." for a term that is not there.
- `get-trace-rest` `GET /api/3.0/mlflow/traces/<trace_id>` returns the trace's `trace_info` with its `trace_id` and `state`.

## How to get to it (user POV)

- UI: open the experiment and choose "Traces" in the side nav, at `/experiments/<experiment_id>/traces`. A trace opens directly at `/experiments/<experiment_id>/traces?traceId=<trace_id>`.
- REST: `GET /api/3.0/mlflow/traces/<trace_id>`, and `POST /api/3.0/mlflow/traces/search` for the list.

## Driving it with agent-browser and REST

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Log a two-span trace with the SDK, and take `<experiment_id>` and `<trace_id>` from its output:

```bash
NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 MLFLOW_TRACKING_URI=http://localhost:5000 \
  uv run python - <<'EOF'
import mlflow
exp_id = mlflow.set_experiment("e2e-traces").experiment_id
@mlflow.trace
def retrieve(q):
    return f"doc about {q}"
@mlflow.trace(name="e2e_app")
def app(question):
    return "answer: " + retrieve(question + " needle-xyz")
app("what is mlflow")
mlflow.flush_trace_async_logging()
print(exp_id, mlflow.get_last_active_trace_id())
EOF
```

- `search-traces-ui`: open the tab with `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/traces"`, then `$browser wait 7000`. If a "Got it" button is in `$browser snapshot -i`, click it by its ref. Fill the combobox "Type something to use full text search" with `$browser fill @<ref> "what is mlflow"`, then `$browser press Enter` and `$browser wait 2500`. The links in `$browser snapshot -i` include `Open trace <trace_id> — input`, and the URL from `$browser get url` has `q=what+is+mlflow`.
- `open-trace-drawer-ui`: run `$browser find role link click --name "Open trace <trace_id> — input"`, then `$browser wait 3000`. `$browser get url` ends with `traceId=<trace_id>`. `$browser snapshot -i` shows the buttons "Find in trace" and "Close trace panel", the span rows `e2e_app` and `retrieve`, and the tabs "Inputs / Outputs" and "Attributes".
- `find-in-trace-ui`: in the open drawer, run `$browser find role button click --name "Find in trace"`. Fill the new textbox "Search" with `$browser fill @<ref> "needle-xyz"`, then `$browser wait 1500`. A full `$browser snapshot` shows the counter `1`, `/`, `3` after the textbox. Fill the same textbox with `"zzz-nomatch"` and wait 1500 ms. The snapshot then shows "No results found. Try using a different search term."
- `get-trace-rest`: run `curl -sS "http://localhost:5000/api/3.0/mlflow/traces/<trace_id>"`. The result is `{"trace":{"trace_info":{"trace_id":"<trace_id>", ...` with `"state":"OK"`.

## Gotchas

- The first visit to the Traces tab shows a "Detect Issues in Your Traces" guidance popover. Its "Got it" button must be clicked first, or `snapshot -i` lists only that popover.
- On the frontend dev server, opening a trace can raise the webpack "Uncaught runtime errors" overlay (a trace worker fails to `importScripts` a react-refresh chunk), and the overlay swallows every click. Remove it as the driving conventions describe, then click again.
- The Traces tab shows only the last 7 days by default. A trace with an older timestamp is hidden until you widen the time range.
- Full-text search is case-insensitive and matches trace inputs and outputs. In an experiment that also holds evaluation traces, a common word can match those too, so look for the link with your `<trace_id>` instead of counting rows.
- The "Find in trace" box has no accessible name other than its "Search" placeholder, and its previous and next match buttons have no names either. Scope the textbox to the drawer.
- The match counter counts every highlighted occurrence, not spans. `needle-xyz` appears three times in two spans.
- "Inputs / Outputs" and "Events" are hidden for spans that have no inputs, outputs, or events. Seed with traced functions that take arguments and return values.
