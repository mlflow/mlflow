---
last_proven: "1e66af475dc4723915d1e564b92bb400bea060b6"
paths:
  - mlflow/server/js/src/experiment-tracking/pages/experiment-review-queue
  - mlflow/genai/review_queues
  - mlflow/server/handlers.py
  - mlflow/store/tracking/sqlalchemy_store.py
---

# Review queues

A review queue collects traces for people to review. Users create queues and add traces with the
`mlflow.genai.review_queues` SDK or on the experiment's Review page, assign reviewers to single
items, filter items by assignee, and step through them in a focused review view.

## Sub-features

- `review-queue-sdk` a custom queue created through the SDK holds the added traces, and `set_review_queue_item_status` completes one.
- `review-assign-rest` `items/set-assignees` stores an item's assignees and refuses a user who is not a reviewer of the queue.
- `review-auto-assign-preview` `items/auto-assign` with `validate_only` returns the planned assignments without storing them.
- `review-queue-list-ui` the Review page shows a queue's items with their status, assignees, and All / Needs review / Completed counts.
- `review-assign-ui` "Edit assignees" on a row stores the chosen reviewer, and "Filter by assignee" narrows the list to that reviewer.
- `review-focused-ui` "Start review" opens an item that needs review.

## How to get to it (user POV)

- UI: open a GenAI experiment and choose Review in the side nav, at `/experiments/<experiment_id>/review-queue`. The selected queue is in `?selectedQueueId=<queue_id>`.
- SDK: `create_review_queue`, `add_items_to_review_queue`, `list_review_queue_items`, and `set_review_queue_item_status` from `mlflow.genai.review_queues`.
- REST: `POST /api/3.0/mlflow/review-queues/items/set-assignees`, `POST /api/3.0/mlflow/review-queues/items/auto-assign`, and `GET /api/3.0/mlflow/review-queues/items/list?queue_id=<queue_id>&include_assignees=true`.

## Driving it with agent-browser, REST, and the SDK

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. Seed three traces and a queue with reviewers `alice` and `bob`, and use the printed experiment, queue, and trace ids below. Run the checks in order:

```bash
cat > "$tmp_dir/work/seed_review.py" <<'EOF'
import mlflow
from mlflow.genai.review_queues import (
    add_items_to_review_queue, create_review_queue, list_review_queue_items,
    set_review_queue_item_status,
)
mlflow.set_tracking_uri("http://localhost:5000")
exp = mlflow.set_experiment("e2e-review").experiment_id
mlflow.set_experiment_tag("mlflow.experimentKind", "genai_development")
@mlflow.trace(name="review-me")
def f(x): return x
ids = []
for i in range(3):
    f(i)
    ids.append(mlflow.get_last_active_trace_id())
mlflow.flush_trace_async_logging()
q = create_review_queue("e2e-queue", queue_type="custom", users=["alice", "bob"], experiment_id=exp)
add_items_to_review_queue(q.queue_id, item_ids=ids)
set_review_queue_item_status(q.queue_id, item_id=ids[0], status="complete", completed_by="alice")
print([(i.item_id, str(i.status), i.completed_by) for i in list_review_queue_items(q.queue_id)])
print(exp, q.queue_id, ids)
EOF
uv run python -I "$tmp_dir/work/seed_review.py"
```

- `review-queue-sdk`: the script's first output line lists three items, with the first trace id `complete` by `alice` and the other two `pending`.
- `review-assign-rest`: run `curl -sS -X POST http://localhost:5000/api/3.0/mlflow/review-queues/items/set-assignees -H 'Content-Type: application/json' -d '{"queue_id":"<queue_id>","item_id":"<second_trace_id>","assignees":["alice"]}'`, which returns `{"assignees":["alice"]}`. The same command with `["mallory"]` returns `INVALID_PARAMETER_VALUE` with "Assignees must belong to the review queue: ['mallory']."
- `review-auto-assign-preview`: run `curl -sS -X POST http://localhost:5000/api/3.0/mlflow/review-queues/items/auto-assign -H 'Content-Type: application/json' -d '{"queue_id":"<queue_id>","strategy":"round_robin","assignees_per_item":1,"validate_only":true}'`. It returns only the third trace, with `"assignees":["bob"]`. `curl -sS "http://localhost:5000/api/3.0/mlflow/review-queues/items/list?queue_id=<queue_id>&include_assignees=true"` still shows that trace with `"assignees": []`.
- `review-queue-list-ui`: `$browser open "http://localhost:3000/experiments#/experiments/<experiment_id>/review-queue"`, then `$browser wait 5000`. Click `button "e2e-queue 2"` by its ref from `$browser snapshot -i` and run `$browser wait 1500`. The radios read "All (3)", "Needs review (2)", and "Completed (1)". One row is "Reviewed", and one "Needs review" row shows `alice`.
- `review-assign-ui`: click `button "Edit assignees"` in the row whose request is `{"x": 2}` by its ref. In `dialog "Edit assignees"`, click `combobox "Select reviewers, ..."`, then the `option` whose name starts with `bob`, by their refs. Run `$browser press Escape`, click "Save" by its ref, and run `$browser wait 1200`. The `items/list` command above shows `["bob"]` for the third trace. Click `combobox "Filter by assignee"`, then `option "bob"`. Only the `{"x": 2}` row remains.
- `review-focused-ui`: set "Filter by assignee" back to "All assignees", then click `button "Start review"` by its ref and run `$browser wait 1500`. `$browser get url` contains `selectedItemId=<trace_id>` for an item that needs review, and the page shows "Previous trace", "Next trace", "Next unreviewed", and "Exit review".

## Gotchas

- The page opens on the "Default" queue, which is empty. Select `e2e-queue` in the sidebar first. The number in its button is the count of items that still need review.
- `items/list` returns assignees only with `include_assignees=true`.
- With `item_ids` instead of `item_id`, `set-assignees` also requires `operation`, such as `"add"`.
- Row order varies between runs, because the items share an added time. Find a row by its request text.
- The options in "Edit assignees" have trailing spaces in their names, so match the start of the name.
- "Submit" stays disabled in the focused view when the queue has no questions.
