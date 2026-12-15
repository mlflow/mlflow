"""
Records ``inference.triton`` for ONNX models: the model file that Triton's onnxruntime backend can
run natively, without Python. See :py:mod:`mlflow.models.inference`.

The form is written only when the file itself can be served by Triton with dynamic batching:

- every operator domain is one that onnxruntime implements, or a function defined in the model;
- every graph input and output is a tensor of a type Triton supports, with a known rank and a
  variable first dimension, which Triton uses as the batch dimension.

What the form doesn't decide is left to the serving system, which reads the MLmodel file: whether
the model is batchable (``inference.batchable``) and whether the python path would give the same
answers (pyfunc code, ``onnx_session_options``, execution providers, column-based signatures).
"""

import logging

from mlflow.models.inference import (
    TRITON,
    TRITON_BACKEND,
    TRITON_BACKEND_ONNXRUNTIME,
    TRITON_FORMAT_VERSION,
    TRITON_FORMAT_VERSION_KEY,
    TRITON_PATH,
)

_logger = logging.getLogger(__name__)

# Operator domains that onnxruntime implements: the ONNX default domain, the ONNX-ML domain and
# onnxruntime's contrib operators.
_RUNTIME_DOMAINS = frozenset({"", "ai.onnx", "ai.onnx.ml", "com.microsoft"})


def _supported_elem_types():
    from onnx import TensorProto

    # The tensor types that Triton's onnxruntime backend maps to Triton data types.
    return frozenset({
        TensorProto.BOOL,
        TensorProto.UINT8,
        TensorProto.UINT16,
        TensorProto.UINT32,
        TensorProto.UINT64,
        TensorProto.INT8,
        TensorProto.INT16,
        TensorProto.INT32,
        TensorProto.INT64,
        TensorProto.FLOAT16,
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.BFLOAT16,
        TensorProto.STRING,
    })


def _io_problem(value_info, kind, elem_types):
    """Why a graph input or output can't be served natively with batching, or None."""
    name = value_info.name
    if value_info.type.WhichOneof("value") != "tensor_type":
        return f"{kind} `{name}` is not a tensor"
    tensor_type = value_info.type.tensor_type
    if tensor_type.elem_type not in elem_types:
        return f"{kind} `{name}` has element type {tensor_type.elem_type}, which Triton can't serve"
    if not tensor_type.HasField("shape") or not tensor_type.shape.dim:
        return f"{kind} `{name}` has no known rank"
    first = tensor_type.shape.dim[0]
    if first.HasField("dim_value"):
        return f"{kind} `{name}` has a fixed first dimension {first.dim_value}"
    return None


def native_form_problem(onnx_model):
    """
    Why ``onnx_model`` can't be served by Triton's onnxruntime backend with batching, or None if
    it can.

    Args:
        onnx_model: An ``onnx.ModelProto``. Its weights need not be loaded.
    """
    local_domains = {f.domain for f in onnx_model.functions}
    if unknown := sorted(
        o.domain
        for o in onnx_model.opset_import
        if o.domain not in _RUNTIME_DOMAINS and o.domain not in local_domains
    ):
        return f"the model uses operator domains that onnxruntime doesn't implement: {unknown}"
    graph = onnx_model.graph
    initializers = {i.name for i in graph.initializer}
    initializers.update(i.values.name for i in graph.sparse_initializer)
    inputs = [i for i in graph.input if i.name not in initializers]
    if not inputs or not graph.output:
        return "the graph has no inputs or no outputs"
    elem_types = _supported_elem_types()
    for kind, values in (("input", inputs), ("output", graph.output)):
        for value_info in values:
            if problem := _io_problem(value_info, kind, elem_types):
                return problem
    return None


def _maybe_record_triton_form(mlflow_model, onnx_model, model_data_subpath):
    """
    Record ``inference.triton`` for the saved ONNX file when Triton can run it natively. Never
    fails the save. Does nothing when the ``inference`` section isn't a dict or already has a
    ``triton`` entry.

    Args:
        mlflow_model: The :py:class:`Model <mlflow.models.Model>` being saved.
        onnx_model: The ``onnx.ModelProto`` that was saved.
        model_data_subpath: The file's path relative to the model directory.
    """
    inference = mlflow_model.inference
    if inference is None:
        inference = {}
    elif not isinstance(inference, dict) or TRITON in inference:
        return
    try:
        problem = native_form_problem(onnx_model)
    except Exception as e:
        problem = f"the graph could not be read ({type(e).__name__}: {e})"
    if problem:
        _logger.info("The ONNX model can't be served natively by Triton: %s.", problem)
        return
    mlflow_model.inference = {
        **inference,
        TRITON: {
            TRITON_FORMAT_VERSION_KEY: TRITON_FORMAT_VERSION,
            TRITON_BACKEND: TRITON_BACKEND_ONNXRUNTIME,
            TRITON_PATH: model_data_subpath,
        },
    }
