---
last_proven: "1e66af475dc4723915d1e564b92bb400bea060b6"
paths:
  - mlflow/cli/traces.py
  - mlflow/utils/search_utils.py
  - mlflow/server/js/src/experiment-tracking/components/experiment-page/components/traces-v4
  - mlflow/server/js/src/shared/web-shared/traces-table
---

# Trace search

Users find an experiment's traces in its Traces tab or with the `mlflow traces search` CLI. The
Traces tab lists the traces and has a filter popover where a field such as Trace name can use the
`IN` operator with several values. The CLI prints traces as a table, JSON, or JSON Lines. With
`--output jsonl` it writes one trace per line and can follow every page with `--all-pages`. Trace
name, status (`trace.status`), and span fields accept `IN`. Other tags do not.

## Sub-features

- `traces-tab-list` the experiment's Traces tab lists its traces with an "N of M traces" count.
- `traces-in-filter-ui` a "Trace name" `IN` filter applied from the filter popover narrows the list to the chosen names.
- `traces-column-regex-filter-ui` "Filter by this column" in a column's menu opens the filter popover on that field, and Input accepts an `RLIKE` regex.
- `traces-search-cli-jsonl` `mlflow traces search --output jsonl --all-pages` prints one JSON object per matching trace, follows every page, and prints no page token.
- `traces-search-cli-regex` `trace.request RLIKE '<regex>'` matches traces by their request preview.
- `traces-search-cli-page-token` `--output jsonl` without `--all-pages` prints one page and writes `Next page token: <token>` to stderr when more traces exist.
- `traces-search-cli-errors` `--all-pages` without `--output jsonl` is refused, and `IN` on a non-name tag returns `INVALID_PARAMETER_VALUE`.

## How to get to it (user POV)

- UI: open an experiment and choose Traces in the side nav, at `/experiments/<experiment_id>/traces`. Click the search box ("Type something to use full text search", placeholder "Add a filter") and then "Add a Filter" to open the filter popover, or open a column's "Column options" menu and choose "Filter by this column".
- CLI: `mlflow traces search --experiment-id <id>` (or `-x <id>`) with `--filter-string`, `--output table|json|jsonl`, `--max-results`, `--page-token`, `--all-pages`, and `--extract-fields`.

## Driving it with agent-browser and CLI

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Log three traces named `alpha`, `beta`, and `gamma` with the SDK, and use the printed `<experiment_id>` below:

```bash
cat > "$tmp_dir/work/seed_traces.py" <<'EOF'
import mlflow
mlflow.set_tracking_uri("http://localhost:5000")
exp = mlflow.set_experiment("e2e-traces")
@mlflow.trace(name="alpha")
def a(x): return x
@mlflow.trace(name="beta")
def b(x): return x
@mlflow.trace(name="gamma")
def c(x): return x
a(1); b(2); c(3)
print(exp.experiment_id)
EOF
uv run python -I "$tmp_dir/work/seed_traces.py"
```

Run the CLI checks with `MLFLOW_TRACKING_URI=http://localhost:5000` set on the command.

- `traces-tab-list`: `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/traces"`, then `$browser wait 7000`. If a "Detect Issues in Your Traces" popover is open, close it with `$browser find role button click --name "Got it"`. The table shows three rows and the footer reads "3 of 3 traces".
- `traces-in-filter-ui`: `$browser find role combobox click --name "Type something to use full text search"`, then `$browser find role button click --name "Add a Filter"`. In the popover, click `combobox "Filter field"` by its ref, then the `option "Trace name"` by its ref. Click `combobox "Filter operator"`, then `option "IN"`. Click `combobox "Values (match case)"`, then click `option "alpha` and `option "beta` by their refs, one at a time. `$browser snapshot -i` shows both checkboxes as `checked=true`. Run `$browser press Escape` and check that the combobox reads `alpha, beta`, then `$browser find role button click --name "Apply filters"` and `$browser wait 3000`. The search box shows a `trace_name IN ('alpha',…` chip, and the footer reads "2 of 3 traces".
- `traces-column-regex-filter-ui`: reload the Traces tab without filters, so the footer reads "3 of 3 traces". Click the "Column options" button inside `columnheader "Input ..."` by its ref, then `menuitem "Filter by this column"` by its ref. `combobox "Filter field"` reads "Input". Click `combobox "Filter operator"`, then `option "RLIKE"`, both by ref. Click `combobox "Filter value"` by its ref, then run `$browser keyboard type '"x": [12]'` and `$browser press Enter`. Run `$browser find role button click --name "Apply filters"` and `$browser wait 1500`. The search box shows an `input RLIKE '"x": [12]'` chip, and the footer reads "2 of 3 traces".
- `traces-search-cli-jsonl`: `mlflow traces search -x <experiment_id> --filter-string "trace.name IN ('alpha','beta')" --output jsonl --all-pages --max-results 1 --extract-fields info.trace_id`. Stdout has exactly two lines, each a JSON object like `{"info": {"trace_id": "tr-..."}}`, and stderr has no "Next page token" line.
- `traces-search-cli-regex`: `mlflow traces search -x <experiment_id> --filter-string "trace.request RLIKE '\"x\": [12]'" --output jsonl --extract-fields info.request_preview`. Stdout has two lines, whose previews are `{"x": 2}` and `{"x": 1}`.
- `traces-search-cli-page-token`: `mlflow traces search -x <experiment_id> --output jsonl --max-results 1 --extract-fields info.trace_id 2>"$tmp_dir/work/stderr.txt"`. Stdout has one line, and `$tmp_dir/work/stderr.txt` contains `Next page token: <token>`.
- `traces-search-cli-errors`: `mlflow traces search -x <experiment_id> --all-pages` exits with "Error: --all-pages requires --output jsonl". `mlflow traces search -x <experiment_id> --filter-string "tags.env IN ('a')" --output jsonl` fails with `INVALID_PARAMETER_VALUE: Invalid comparator 'IN' for tag 'env'`.

## Gotchas

- The Traces tab has no standalone "Filters" button. The filter popover opens from "Add a Filter" in the search box's dropdown.
- On a fresh server, a "Detect Issues in Your Traces" popover can open over the Traces tab and cover the table. Close it with "Got it" before you read the list.
- In the "Values (match case)" list, click the `option` row, not its checkbox. The checkbox is covered by the option wrapper, so `$browser click` on it fails with "is covered by".
- The values list is a listbox whose accessible name is "undefined options", so do not look for it by name.
- The applied filter chip reads `trace_name IN (...)`, not "Trace name IN".
- `IN` works on the trace name (`trace.name`, `name`, or `attributes.name`), the trace state (`trace.status`, not `trace.state`), and span fields such as `span.name`. `tags.<key> IN (...)` is refused.
- `RLIKE` on `trace.request` matches the stored preview, which can be truncated. The local FileStore and SQL Server refuse it.
- With `--all-pages`, `--max-results` is the page size, not a cap on the total.
- `--output jsonl` without `--all-pages` writes the next page token to stderr, so redirect stderr to see it.
