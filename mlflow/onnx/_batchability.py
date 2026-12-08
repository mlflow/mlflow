"""
Automatic batchability detection for ONNX models, run when the model is saved.

Detection answers whether each row's outputs depend only on that row, so that a serving system may
run rows from several requests in one call. It combines two checks:

1. A static analysis of the ONNX graph (``_batch_axis.py``), which proves independence for graphs
   built from known operators and finds operators that mix rows.
2. A row-independence test that runs the saved model on CPU with onnxruntime, through the same
   feed conversion as the pyfunc flavor. It compares rows alone with rows together, in both orders.

``true`` requires the static proof: the row test can lower the result but never raise it.
"""

import dataclasses
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Literal

import numpy as np
import pandas as pd

from mlflow.environment_variables import MLFLOW_DISABLE_BATCHABILITY_DETECTION
from mlflow.models.inference import BATCHABLE, SOURCE, VALUE, BatchableSource
from mlflow.utils.file_utils import get_total_file_size

_logger = logging.getLogger(__name__)

REASON_CODE = "reason_code"

TRAINING_MODE = "TRAINING_MODE"
FIXED_BATCH_DIM = "FIXED_BATCH_DIM"
INCONSISTENT_BATCH_DIM = "INCONSISTENT_BATCH_DIM"
ROWS_DEPENDENT = "ROWS_DEPENDENT"
ROWS_INDEPENDENT = "ROWS_INDEPENDENT"
ROWS_INCONCLUSIVE = "ROWS_INCONCLUSIVE"
INSUFFICIENT_EXAMPLE = "INSUFFICIENT_EXAMPLE"
UNSUPPORTED_OP = "UNSUPPORTED_OP"
DETECTION_ERROR = "DETECTION_ERROR"
DETECTION_SKIPPED = "DETECTION_SKIPPED"

UNKNOWN = "unknown"
TIME_BUDGET_SECONDS = 60
MAX_MODEL_BYTES = 10 * 1024**3

MAX_ROWS = 4
FAIL_FACTOR = 100.0
_RTOL = {np.float32: 1e-5, np.float64: 1e-7, np.float16: 1e-3}
_ATOL = {np.float32: 1e-6, np.float64: 1e-9, np.float16: 1e-3}


class GraphVerdict(str, Enum):
    """Verdict of the static graph analysis for the whole model."""

    # Every output is batched on axis 0 and no op mixes rows.
    PROVEN = "PROVEN"
    # An op mixes rows (for example a reduction or a softmax over the batch axis).
    MIXES = "MIXES"
    # The analysis can't tell, for example because an op isn't in its table.
    UNKNOWN = "UNKNOWN"
    # An input has a fixed first dimension.
    FIXED_BATCH = "FIXED_BATCH"
    # An output isn't batched on axis 0.
    INCONSISTENT = "INCONSISTENT"
    # A training-mode op, which uses batch statistics or randomness.
    TRAINING = "TRAINING"


# Results of the row test.
PASS = "PASS"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"
NOT_RUN = "NOT_RUN"
SKIPPED = "SKIPPED"


@dataclass(frozen=True)
class DetectionResult:
    """The outcome of batchability detection."""

    value: bool | Literal["unknown"]
    reason_code: str
    # Why, for logs: the graph verdict and the row-test result.
    detail: str


class _BudgetExceeded(Exception):
    pass


class _MissingDependency(Exception):
    """The static analysis cannot be imported, for example because sympy is not installed."""


# ---------------------------------------------------------------- row test
def _n_rows(feeds):
    return next(iter(feeds.values())).shape[0]


def _distinct_row_indices(feeds, limit):
    """Indices of the first ``limit`` rows that differ from every earlier row."""
    distinct = []
    for i in range(_n_rows(feeds)):
        row = [v[i] for v in feeds.values()]
        if not any(
            all(np.array_equal(a, v[j]) for a, v in zip(row, feeds.values())) for j in distinct
        ):
            distinct.append(i)
            if len(distinct) == limit:
                break
    return distinct


def _perturb_row(feeds, seed):
    """Build up to MAX_ROWS distinct rows from a one-row example.

    Floats are multiplied by ``1 + u`` with ``u`` uniform in ±10%. Zeros stay zero, since they
    are often masks or padding. An all-zero row gets small additive noise instead. Integers,
    booleans and strings are rolled along the last axis, so every value stays one the model has
    already seen (for example, token ids stay in the vocabulary). Returns ``(feeds, detail)``, or
    ``(None, detail)`` if no input could be varied.
    """
    rng = np.random.default_rng(seed)
    out = {k: [v[:1]] for k, v in feeds.items()}
    changed = False
    for r in range(1, MAX_ROWS):
        for k, v in feeds.items():
            x = v[:1]
            if np.issubdtype(x.dtype, np.floating):
                if np.any(x != 0):
                    y = x * (1 + rng.uniform(-0.1, 0.1, x.shape)).astype(x.dtype)
                else:
                    y = x + rng.normal(0, 0.1, x.shape).astype(x.dtype)
            elif x.ndim >= 2 and x.shape[-1] > 1:
                y = np.roll(x, r, axis=-1)
            else:
                y = x.copy()
            changed |= not np.array_equal(x, y)
            out[k].append(y)
    if not changed:
        return None, "no input could be varied (all values equal, or one scalar per row)"
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}, "perturbed example row"


def _build_rows(feeds, seed):
    # Identical rows would pass the test whether or not rows are independent, so only distinct
    # rows are used.
    indices = _distinct_row_indices(feeds, MAX_ROWS)
    if len(indices) >= 2:
        return {n: v[indices] for n, v in feeds.items()}, "example rows"
    return _perturb_row({n: v[:1] for n, v in feeds.items()}, seed)


def _err_ratio(a, b):
    """Largest ``|a - b| / (atol + rtol * max|b|)``. At most 1 passes. Exact for non-floats.

    The relative tolerance is scaled by the largest value of the output, not by each value, so
    that kernel noise on values near zero, which can differ with the batch size, doesn't count as
    a dependency between rows.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return np.inf
    if not np.issubdtype(b.dtype, np.floating):
        return 0.0 if np.array_equal(a, b) else np.inf
    t = b.dtype.type
    rt = _RTOL.get(t, 1e-5)
    at = _ATOL.get(t, 1e-6)
    if not b.size:
        return 0.0
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    if not np.all(np.isfinite(d)):
        return np.inf
    lim = at + rt * float(np.max(np.abs(b.astype(np.float64))))
    return float(np.max(d) / lim)


def _has_non_finite(outputs):
    return any(
        np.issubdtype(np.asarray(o).dtype, np.floating) and not np.all(np.isfinite(o))
        for o in outputs
    )


def _is_map_output(output):
    """Whether an output holds dicts (a sequence of maps), which aren't compared."""
    output = np.asarray(output, dtype=object) if isinstance(output, list) else np.asarray(output)
    return output.dtype == object and any(isinstance(v, dict) for v in output.ravel())


def row_test(predict, feeds, seed=0):
    """Run the row-independence test. ``predict`` maps a feed dict to a list of output arrays.

    Returns ``(result, detail)`` where result is PASS, FAIL, INCONCLUSIVE or NOT_RUN. Errors when
    the rows run one at a time, and non-finite outputs, give NOT_RUN: such a run can't show
    independence, and it can't show dependence either. An error only when rows run together is a
    FAIL.
    """
    rows, how = _build_rows(feeds, seed)
    if rows is None:
        return NOT_RUN, how
    n = _n_rows(rows)
    try:
        alone = [predict({k: v[i : i + 1] for k, v in rows.items()}) for i in range(n)]
    except _BudgetExceeded:
        raise
    except Exception as e:
        return NOT_RUN, f"predict failed on the test rows ({how}): {type(e).__name__}: {e}"[:300]
    try:
        together = predict(rows)
        again = predict(rows)
        reversed_out = predict({k: v[::-1].copy() for k, v in rows.items()})
    except _BudgetExceeded:
        raise
    except Exception as e:
        detail = f"predict failed on {n} rows together but not on each row alone ({how})"
        return FAIL, f"{detail}: {type(e).__name__}: {e}"[:300]
    if _has_non_finite(together) or any(_has_non_finite(a) for a in alone):
        return NOT_RUN, f"non-finite outputs on the test rows ({how})"

    comparable = [(a, b) for a, b in zip(again, together) if not _is_map_output(b)]
    if any(_err_ratio(a, b) > 1 for a, b in comparable):
        return FAIL, f"not deterministic: the same rows gave different outputs ({how})"

    worst, where = 0.0, ""
    compared = 0
    for j, out in enumerate(together):
        if _is_map_output(out):
            # For example the list of dicts of class probabilities from a skl2onnx ZipMap: the
            # values can't be compared with a tolerance, so this output is not compared.
            continue
        out = np.asarray(out)
        compared += 1
        if out.ndim == 0 or out.shape[0] != n:
            return FAIL, f"output {j} has shape {out.shape} for {n} rows (not split by row)"
        r = _err_ratio(np.asarray(reversed_out[j])[::-1], out)
        if r > worst:
            worst = r
            where = f"output {j}: reversed order"
        for i in range(n):
            r = _err_ratio(np.asarray(alone[i][j]), out[i : i + 1])
            if r > worst:
                worst = r
                where = f"output {j}: row {i} alone vs in the batch"
    if not compared:
        return INCONCLUSIVE, f"no output can be compared numerically ({how})"
    detail = f"{where or 'outputs match'}, error ratio {worst:.3g}, rows: {how}"
    if worst <= 1:
        return PASS, detail
    if worst >= FAIL_FACTOR:
        return FAIL, detail
    return INCONCLUSIVE, detail


# ---------------------------------------------------------------- combination
def combine(static, test):
    """Combine the static verdict with the row-test result.

    Returns ``(value, reason_code)``, where value is True, False or "unknown".
    """
    if test == SKIPPED:
        return UNKNOWN, DETECTION_SKIPPED
    if static == GraphVerdict.TRAINING:
        return False, TRAINING_MODE
    if static == GraphVerdict.FIXED_BATCH:
        return False, FIXED_BATCH_DIM
    if static == GraphVerdict.INCONSISTENT:
        return False, INCONSISTENT_BATCH_DIM
    if test == FAIL or static == GraphVerdict.MIXES:
        return False, ROWS_DEPENDENT
    if static == GraphVerdict.PROVEN:
        if test in (PASS, NOT_RUN):
            return True, ROWS_INDEPENDENT
        return UNKNOWN, ROWS_INCONCLUSIVE
    if test == NOT_RUN:
        return UNKNOWN, INSUFFICIENT_EXAMPLE
    return UNKNOWN, UNSUPPORTED_OP


# ---------------------------------------------------------------- entry points
def _with_deadline(predict, deadline, clock):
    def f(feeds):
        if clock() > deadline:
            raise _BudgetExceeded()
        try:
            return predict(feeds)
        finally:
            if clock() > deadline:
                raise _BudgetExceeded()

    return f


def detect_batchability(
    onnx_model,
    feeds: dict[str, np.ndarray] | None,
    predict_fn: Callable[[dict[str, np.ndarray]], list[np.ndarray]] | None,
    time_budget_seconds: float = TIME_BUDGET_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> DetectionResult:
    """Detect whether an ONNX model is batchable.

    Args:
        onnx_model: The ``onnx.ModelProto`` to analyze.
        feeds: The input example as a dict of input name to numpy array, or ``None``. With
            ``None``, only the graph analysis decides.
        predict_fn: Runs the model as served. Takes a feed dict and returns the list of output
            arrays, in output order. Not called when ``feeds`` is ``None``.
        time_budget_seconds: The budget for the whole detection.
        clock: A monotonic clock, injectable for tests.

    Returns:
        A ``DetectionResult``; its value is True, False or "unknown".

    Raises:
        _MissingDependency: If the graph analysis can't be imported.
    """
    deadline = clock() + time_budget_seconds
    # sympy is not an MLflow requirement, and only detection needs it.
    try:
        from mlflow.onnx._batch_axis import analyze_onnx
    except ImportError as e:
        raise _MissingDependency(str(e)) from e

    def check_deadline():
        if clock() > deadline:
            raise _BudgetExceeded()

    try:
        static, static_detail = analyze_onnx(onnx_model, check_deadline)
        check_deadline()
    except _BudgetExceeded:
        return DetectionResult(
            UNKNOWN, DETECTION_SKIPPED, "over the time budget in the graph analysis"
        )

    # Other static verdicts decide the result alone, so the row test is not run for them.
    test = NOT_RUN
    test_detail = "not run"
    if feeds is not None and static in (GraphVerdict.PROVEN, GraphVerdict.UNKNOWN):
        try:
            test, test_detail = row_test(_with_deadline(predict_fn, deadline, clock), feeds)
        except _BudgetExceeded:
            return DetectionResult(
                UNKNOWN, DETECTION_SKIPPED, "over the time budget in the row test"
            )
    value, code = combine(static, test)
    return DetectionResult(value, code, f"graph: {static_detail}; row test: {test_detail}")


def _example_to_feeds(input_example, input_names):
    """Convert an input example to a feed dict, following the pyfunc ONNX predict rules.

    Returns None when the example doesn't map to the model's inputs. Detection then runs without
    the row test.
    """
    if input_example is None:
        return None
    # An example may be given as (data, params), as for pyfunc models.
    if (
        isinstance(input_example, tuple)
        and len(input_example) == 2
        and isinstance(input_example[1], dict)
    ):
        input_example = input_example[0]
    if isinstance(input_example, dict):
        if any(n not in input_example for n in input_names):
            return None
        feeds = {n: np.asarray(input_example[n]) for n in input_names}
    elif isinstance(input_example, pd.DataFrame):
        if len(input_names) > 1:
            if any(n not in input_example.columns for n in input_names):
                return None
            feeds = {n: input_example[n].values for n in input_names}
        else:
            feeds = {input_names[0]: input_example.values}
    elif isinstance(input_example, (np.ndarray, list)) and len(input_names) == 1:
        feeds = {input_names[0]: np.asarray(input_example)}
    else:
        return None
    if any(np.ndim(v) == 0 for v in feeds.values()):
        return None
    return feeds


def _cpu_predict_fn(model_path):
    """Predict with onnxruntime on CPU, casting float64 feeds to float32 like the pyfunc flavor.

    The session is created on the first call, so it is only built when the row test runs. A
    failure to build it fails that call, which makes the row test NOT_RUN.
    """
    session = None

    def predict(feeds):
        nonlocal session
        if session is None:
            import onnxruntime

            session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        input_types = {i.name: i.type for i in session.get_inputs()}
        output_names = [o.name for o in session.get_outputs()]
        feeds = {
            k: v.astype(np.float32)
            if input_types.get(k) == "tensor(float)" and v.dtype == np.float64
            else v
            for k, v in feeds.items()
        }
        return session.run(output_names, feeds)

    return predict


def _run_detection(onnx_model, model_path, input_example, artifact_dir, clock=time.monotonic):
    """The ``DetectionResult`` for a saved ONNX model.

    The graph analysis never reads large weights, so it runs for every model. The row test loads
    the whole model, including external data, into an onnxruntime session, so it is skipped for
    models over ``MAX_MODEL_BYTES``; the graph analysis alone then decides.
    """
    initializers = {i.name for i in onnx_model.graph.initializer}
    input_names = [i.name for i in onnx_model.graph.input if i.name not in initializers]
    feeds = _example_to_feeds(input_example, input_names)
    size = get_total_file_size(artifact_dir)
    too_large = feeds is not None and size is not None and size > MAX_MODEL_BYTES
    if too_large:
        feeds = None
    predict_fn = _cpu_predict_fn(model_path) if feeds is not None else None
    result = detect_batchability(onnx_model, feeds, predict_fn, TIME_BUDGET_SECONDS, clock)
    if too_large:
        detail = f"{result.detail} (the model is {size} bytes, too large for the row test)"
        result = dataclasses.replace(result, detail=detail)
    return result


_MESSAGE = "Batchability of the ONNX model was detected as batchable=%s (%s): %s"


def _maybe_detect_batchability(mlflow_model, onnx_model, model_path, input_example, artifact_dir):
    """Record ``inference.batchable`` from detection. Never fails the save.

    Does nothing when ``inference.batchable`` is already set (for example by the user), when the
    ``inference`` section isn't a dict, or when ``MLFLOW_DISABLE_BATCHABILITY_DETECTION`` is set.
    """
    if MLFLOW_DISABLE_BATCHABILITY_DETECTION.get():
        return
    inference = mlflow_model.inference
    if inference is None:
        inference = {}
    elif not isinstance(inference, dict) or inference.get(BATCHABLE) is not None:
        return

    try:
        result = _run_detection(onnx_model, model_path, input_example, artifact_dir)
        value = result.value
        reason = result.reason_code
        log = _logger.warning if value == UNKNOWN else _logger.info
        log(_MESSAGE, value, reason, result.detail)
    except _MissingDependency as e:
        # Expected where sympy isn't installed, so it is not a warning.
        value = UNKNOWN
        reason = DETECTION_SKIPPED
        _logger.debug("Batchability detection skipped: dependency not importable: %s", e)
    except Exception as e:
        value = UNKNOWN
        reason = DETECTION_ERROR
        _logger.warning(_MESSAGE, value, reason, f"{type(e).__name__}: {e}")

    mlflow_model.inference = {
        **inference,
        BATCHABLE: {VALUE: value, SOURCE: BatchableSource.DETECTED.value, REASON_CODE: reason},
    }
