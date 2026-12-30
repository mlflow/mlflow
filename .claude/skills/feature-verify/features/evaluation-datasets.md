---
last_proven: "1e66af475dc4723915d1e564b92bb400bea060b6"
paths:
  - mlflow/genai/datasets
  - mlflow/server/js/src/experiment-tracking/pages/experiment-evaluation-datasets-v2
  - mlflow/server/handlers.py
  - mlflow/store/tracking/rest_store.py
  - mlflow/store/tracking/sqlalchemy_store.py
---

# Evaluation datasets

Evaluation datasets hold records of inputs and expectations for GenAI evaluation. Users create
them and add records with the `mlflow.genai.datasets` SDK, tag them, and browse them on the
experiment's Datasets page. Opening a record shows a side panel where each field can be shown as
JSON, YAML, or Pretty. Dataset tags can be set and deleted through the SDK or REST, including keys
that contain `/` or spaces.

## Sub-features

- `dataset-tags-sdk` `set_dataset_tags` adds tags, including keys with `/` and spaces, and `delete_dataset_tag` removes them, as `get_dataset(...).tags` shows.
- `dataset-tag-none-sdk` `set_dataset_tags` with a `None` value removes that tag.
- `dataset-tag-delete-rest-body` `DELETE /api/3.0/mlflow/datasets/<dataset_id>/tags` with the key in the JSON body removes a tag whose key contains `/`.
- `dataset-record-yaml-view` in a record's side panel, choosing YAML in the "Dataset record inputs format" menu shows the inputs as YAML.
- `dataset-records-from-traces` "Add record" > "From traces" on a dataset page saves the chosen traces as records.

## How to get to it (user POV)

- SDK: `mlflow.genai.datasets.create_dataset(name=..., experiment_id=..., tags=...)`, `EvaluationDataset.merge_records(...)`, `set_dataset_tags(dataset_id, tags)`, `delete_dataset_tag(dataset_id, key)`, and `get_dataset(dataset_id=...)`.
- REST: `PATCH /api/3.0/mlflow/datasets/<dataset_id>/tags` with `{"tags": "<JSON-encoded string>"}`, `DELETE /api/3.0/mlflow/datasets/<dataset_id>/tags` with `{"key": "<key>"}`, and `GET /api/3.0/mlflow/datasets/<dataset_id>`.
- UI: open an experiment, choose Datasets in the side nav, and open a dataset, at `/experiments/<experiment_id>/datasets/<dataset_id>`. Click a record's cell to open its side panel, which adds `?recordId=<record_id>` to the URL.

## Driving it with agent-browser, REST, and the SDK

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Create a dataset with two records and run the SDK tag check in the same script, then use the printed ids below:

```bash
cat > "$tmp_dir/work/seed_dataset.py" <<'EOF'
import mlflow
from mlflow.genai.datasets import create_dataset, delete_dataset_tag, get_dataset, set_dataset_tags
mlflow.set_tracking_uri("http://localhost:5000")
exp = mlflow.set_experiment("e2e-datasets")
ds = create_dataset(name="e2e_ds", experiment_id=exp.experiment_id, tags={"team": "a"})
ds.merge_records([{"inputs": {"q": "hi"}, "expectations": {"a": "hello"}},
                  {"inputs": {"q": "2+2"}, "expectations": {"a": "4"}}])
set_dataset_tags(ds.dataset_id, {"a/b": "1", "has space": "2"})
print("after set", get_dataset(dataset_id=ds.dataset_id).tags)
delete_dataset_tag(ds.dataset_id, "a/b")
delete_dataset_tag(ds.dataset_id, "has space")
print("after delete", get_dataset(dataset_id=ds.dataset_id).tags)
print(exp.experiment_id, ds.dataset_id)
EOF
uv run python -I "$tmp_dir/work/seed_dataset.py"
```

- `dataset-tags-sdk`: the script's `after set` line includes `'a/b': '1'` and `'has space': '2'`, and its `after delete` line has neither key but still has `'team': 'a'`.
- `dataset-tag-none-sdk`: run the command below with the dataset id. The first line includes `'drop': '1'`, and the second has no `drop` key but still has `'team': 'a'`.

  ```bash
  cat > "$tmp_dir/work/none_tag.py" <<'EOF'
  import sys
  import mlflow
  from mlflow.genai.datasets import get_dataset, set_dataset_tags
  mlflow.set_tracking_uri("http://localhost:5000")
  for value in ("1", None):
      set_dataset_tags(sys.argv[1], {"drop": value})
      print(get_dataset(dataset_id=sys.argv[1]).tags)
  EOF
  uv run python -I "$tmp_dir/work/none_tag.py" <dataset_id>
  ```

- `dataset-tag-delete-rest-body`: run `curl -sS -X PATCH http://localhost:5000/api/3.0/mlflow/datasets/<dataset_id>/tags -H 'Content-Type: application/json' -d '{"tags":"{\"x/y\":\"1\"}"}'`, then `curl -sS -X DELETE http://localhost:5000/api/3.0/mlflow/datasets/<dataset_id>/tags -H 'Content-Type: application/json' -d '{"key":"x/y"}'`. Both return `{}`. `curl -sS http://localhost:5000/api/3.0/mlflow/datasets/<dataset_id>` shows a `"tags"` string without `x/y`.
- `dataset-record-yaml-view`: `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/datasets/<dataset_id>"`, then `$browser wait 6000`. Click the first `button "Open dataset record <record_id> — inputs"` by its ref from `$browser snapshot -i`, then `$browser wait 1500`. Click `button "Dataset record inputs format"` by its ref. The menu lists `menuitemradio` items "Pretty", "JSON" (checked), and "YAML". Click "YAML" by its ref and run `$browser wait 800`. The format button reads "YAML", and the Inputs editor shows the opened record's inputs, `q: hi` or `q: 2+2` (capture it with `$browser screenshot`). Both records share a creation time, so either one can be listed first.
- `dataset-records-from-traces`: log a trace in the same experiment with the command below. Reopen the dataset page with the `$browser open` command above, then `$browser wait 5000`. Click `button "Add record"` by its ref, then `menuitem "From traces"` by its ref, and run `$browser wait 2000`. `heading "Add traces to e2e_ds"` appears with a traces table. Click the trace row's unnamed checkbox (after "Select all") by its ref, then `button "Add (1)"` by its ref from a new snapshot. After `$browser wait 1500`, the page shows "Saved 1 trace to the dataset" and a record with `{"q":"from-trace"}`. Confirm with `curl -sS "http://localhost:5000/api/3.0/mlflow/datasets/<dataset_id>/records?max_results=10"`, which contains `from-trace`.

  ```bash
  cat > "$tmp_dir/work/dataset_trace.py" <<'EOF'
  import mlflow
  mlflow.set_tracking_uri("http://localhost:5000")
  mlflow.set_experiment("e2e-datasets")
  @mlflow.trace(name="to-dataset")
  def f(q): return "answer"
  f("from-trace")
  mlflow.flush_trace_async_logging()
  EOF
  uv run python -I "$tmp_dir/work/dataset_trace.py"
  ```

## Gotchas

- The PATCH body's `tags` is a JSON-encoded string, not an object.
- `GET .../datasets/<dataset_id>` also returns `tags` as a JSON-encoded string, so search it for the key text instead of parsing it as an object.
- `get_dataset(...).tags` includes `mlflow.user`. Check only the keys you set.
- The format menu is a dropdown button named "<field> format", not a set of tabs. JSON is the default, and the button is disabled while the field holds invalid content.
- The YAML editor's text is not in the accessibility snapshot. Capture a screenshot to see it.
