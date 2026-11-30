# Dataset input tags

Use `mlflow.log_input(..., tags=...)` to attach audit results to individual dataset inputs. This
example logs two in-memory datasets in one run and reads each result back from a temporary SQLite
store.

From this directory:

```bash
python -m pip install mlflow pandas
python log_dataset_audit.py
```

Tested on MLflow 3.18.0 with SQLite. Expected output:

```text
train (training): pass
validation (validation): review
```

- Supply tags on the first `log_input` call for each dataset. In the tested SQLite backend, later
  calls in the same run with the same dataset name and digest were skipped as duplicates, even if
  the context changed.
- The MLflow 3.18.0 run views tested did not display custom input tags. Read them through
  `run.inputs.dataset_inputs[i].tags`.
- `mlflow.log_input` is experimental. The audit results in this example are illustrative.

For an example using a saved robotics dataset audit, see
[Kalanos Tracking](https://github.com/KalanosAI/kalanos-tracking/blob/v0.2.2/examples/mlflow_dataset_input.py).
