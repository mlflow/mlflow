import numpy as np
import onnx
import onnxruntime as ort
import pytest

import mlflow.onnx
import mlflow.pyfunc
from mlflow.models import Model


@pytest.mark.parametrize("graph_optimization_level", [None, 0, 1, 2, 99])
def test_save_load_pyfunc_with_session_options(tmp_path, graph_optimization_level):
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node("Relu", ["input"], ["output"])],
            "test_relu",
            [onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [None, 2])],
            [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [None, 2])],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 17)],
        ir_version=8,
    )
    options = {
        "execution_mode": "sequential",
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
    }
    expected_level = ort.SessionOptions().graph_optimization_level
    if graph_optimization_level is not None:
        options["graph_optimization_level"] = graph_optimization_level
        expected_level = ort.GraphOptimizationLevel(graph_optimization_level)

    model_path = tmp_path / "model"
    mlflow.onnx.save_model(
        model,
        model_path,
        onnx_session_options=options,
        onnx_execution_providers=["CPUExecutionProvider"],
        pip_requirements=[],
    )
    assert Model.load(model_path).flavors["onnx"]["onnx_session_options"] == options

    loaded_model = mlflow.pyfunc.load_model(model_path)
    session_options = loaded_model._model_impl.rt.get_session_options()
    assert session_options.graph_optimization_level == expected_level
    assert session_options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert session_options.intra_op_num_threads == 1
    assert session_options.inter_op_num_threads == 1
    np.testing.assert_array_equal(
        loaded_model.predict(np.array([[-2.0, 0.5]], dtype=np.float32))["output"],
        np.array([[0.0, 0.5]], dtype=np.float32),
    )
