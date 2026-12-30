import logging

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

import mlflow.onnx
from mlflow.models import Model
from mlflow.onnx._triton import native_form_problem

W = numpy_helper.from_array(np.ones((8, 4), dtype=np.float32), "w")
FORM = {
    "format_version": 1,
    "backend": "onnxruntime",
    "path": "model.onnx",
    "requires": {"onnx_ir_version": onnx.IR_VERSION, "onnx_opset": 17},
}


def _model(
    nodes=None,
    initializers=(W,),
    inputs=None,
    outputs=None,
    opsets=(("", 17),),
    functions=(),
):
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])] if nodes is None else nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 8])]
        if inputs is None
        else inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 4])]
        if outputs is None
        else outputs,
        initializer=list(initializers),
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid(d, v) for d, v in opsets],
        functions=list(functions),
    )


def _saved_inference(model, path, **kwargs):
    mlflow.onnx.save_model(model, path, pip_requirements=["onnx"], **kwargs)
    return Model.load(path).inference


def test_form_is_recorded_for_a_servable_model(tmp_path):
    inference = _saved_inference(_model(), tmp_path)
    assert inference["triton"] == FORM


def test_form_is_recorded_with_external_data(tmp_path):
    inference = _saved_inference(_model(), tmp_path, save_as_external_data=True)
    assert inference["triton"] == FORM


def test_form_is_recorded_alongside_user_batchability(tmp_path):
    mlflow.onnx.save_model(
        _model(),
        tmp_path,
        pip_requirements=["onnx"],
        mlflow_model=Model(inference={"batchable": {"value": True, "source": "user"}}),
    )
    inference = Model.load(tmp_path).inference
    assert inference["batchable"] == {"value": True, "source": "user"}
    assert inference["triton"] == FORM


def test_form_is_recorded_for_ml_and_contrib_domains():
    model = _model(opsets=(("", 17), ("ai.onnx.ml", 3), ("com.microsoft", 1)))
    assert native_form_problem(model) is None


def test_form_is_recorded_for_a_domain_defined_by_a_local_function():
    function = helper.make_function(
        "pkg.local",
        "Mm",
        ["a", "b"],
        ["c"],
        [helper.make_node("MatMul", ["a", "b"], ["c"])],
        [helper.make_opsetid("", 17)],
    )
    model = _model(
        nodes=[helper.make_node("Mm", ["x", "w"], ["y"], domain="pkg.local")],
        opsets=(("", 17), ("pkg.local", 1)),
        functions=[function],
    )
    onnx.checker.check_model(model)
    assert native_form_problem(model) is None


def test_requires_records_the_ml_opset_when_the_model_imports_it(tmp_path):
    model = _model(opsets=(("", 17), ("ai.onnx.ml", 3)))
    assert _saved_inference(model, tmp_path)["triton"]["requires"] == {
        "onnx_ir_version": onnx.IR_VERSION,
        "onnx_opset": 17,
        "onnx_ml_opset": 3,
    }


def test_requires_reads_the_default_opset_written_as_ai_onnx(tmp_path):
    model = _model(opsets=(("ai.onnx", 15),))
    assert _saved_inference(model, tmp_path)["triton"]["requires"]["onnx_opset"] == 15


def test_requires_records_the_ir_version_the_file_was_written_with(tmp_path):
    model = _model()
    model.ir_version = 8
    assert _saved_inference(model, tmp_path)["triton"]["requires"]["onnx_ir_version"] == 8


def test_declared_but_unused_domain_does_not_block_the_form():
    assert native_form_problem(_model(opsets=(("", 17), ("ai.onnx.contrib", 1)))) is None


def _function(domain, name, op_type, op_domain=""):
    return helper.make_function(
        domain,
        name,
        ["a", "b"],
        ["c"],
        [helper.make_node(op_type, ["a", "b"], ["c"], domain=op_domain)],
        [helper.make_opsetid("", 17), helper.make_opsetid(op_domain or "", 1)],
    )


def test_custom_op_called_by_a_local_function_blocks_the_form():
    model = _model(
        nodes=[helper.make_node("Mm", ["x", "w"], ["y"], domain="pkg.local")],
        opsets=(("", 17), ("pkg.local", 1), ("ai.onnx.contrib", 1)),
        functions=[_function("pkg.local", "Mm", "Tok", "ai.onnx.contrib")],
    )
    assert native_form_problem(model) == (
        "the model uses operators that onnxruntime doesn't implement: ['ai.onnx.contrib.Tok']"
    )


def test_undefined_op_in_a_local_function_domain_blocks_the_form():
    model = _model(
        nodes=[helper.make_node("Other", ["x", "w"], ["y"], domain="pkg.local")],
        opsets=(("", 17), ("pkg.local", 1)),
        functions=[_function("pkg.local", "Mm", "MatMul")],
    )
    assert native_form_problem(model) == (
        "the model uses operators that onnxruntime doesn't implement: ['pkg.local.Other']"
    )


def test_custom_op_in_a_subgraph_blocks_the_form():
    branch = helper.make_graph(
        [helper.make_node("Tok", ["x", "w"], ["z"], domain="ai.onnx.contrib")],
        "branch",
        [],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, ["N", 4])],
    )
    model = _model(
        nodes=[
            helper.make_node("Constant", [], ["c"], value=numpy_helper.from_array(np.array(True))),
            helper.make_node("If", ["c"], ["y"], then_branch=branch, else_branch=branch),
        ],
        opsets=(("", 17), ("ai.onnx.contrib", 1)),
    )
    assert native_form_problem(model) == (
        "the model uses operators that onnxruntime doesn't implement: ['ai.onnx.contrib.Tok']"
    )


def test_initializers_listed_as_graph_inputs_are_not_inputs():
    model = _model(
        inputs=[
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 8]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [8, 4]),
        ]
    )
    assert native_form_problem(model) is None


def test_unset_first_dimension_is_variable():
    model = _model(inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 8])])
    assert native_form_problem(model) is None


@pytest.mark.parametrize(
    ("model", "problem"),
    [
        (
            _model(
                nodes=[helper.make_node("Tok", ["x", "w"], ["y"], domain="ai.onnx.contrib")],
                opsets=(("", 17), ("ai.onnx.contrib", 1)),
            ),
            "the model uses operators that onnxruntime doesn't implement: ['ai.onnx.contrib.Tok']",
        ),
        (
            _model(inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])]),
            "input `x` has a fixed first dimension 1",
        ),
        (
            _model(inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, None)]),
            "input `x` has no known rank",
        ),
        (
            _model(inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [])]),
            "input `x` has no known rank",
        ),
        (
            _model(inputs=[helper.make_tensor_value_info("x", TensorProto.COMPLEX64, ["N", 8])]),
            "input `x` has element type 14, which Triton can't serve",
        ),
        (
            _model(
                outputs=[helper.make_tensor_sequence_value_info("y", TensorProto.FLOAT, ["N", 4])]
            ),
            "output `y` is not a tensor",
        ),
        (
            _model(
                nodes=[helper.make_node("Constant", [], ["y"], value=W)],
                inputs=[],
                initializers=(),
            ),
            "the graph has no inputs or no outputs",
        ),
    ],
)
def test_form_is_not_recorded_for_an_unservable_file(model, problem, tmp_path, caplog):
    assert native_form_problem(model) == problem
    with caplog.at_level(logging.INFO, logger="mlflow.onnx._triton"):
        mlflow.onnx.save_model(model, tmp_path, pip_requirements=["onnx"])
    assert "triton" not in (Model.load(tmp_path).inference or {})
    assert problem in caplog.text


def test_existing_triton_entry_is_kept(tmp_path):
    existing = {"format_version": 2, "backend": "other", "path": "x.bin"}
    mlflow.onnx.save_model(
        _model(),
        tmp_path,
        pip_requirements=["onnx"],
        mlflow_model=Model(inference={"triton": existing}),
    )
    assert Model.load(tmp_path).inference["triton"] == existing


def test_section_kept_as_is_on_load_is_left_unchanged(tmp_path, caplog):
    section = {"batchable": {"value": True, "source": "a_future_source"}}
    mlflow_model = Model.from_dict({"inference": section})
    with caplog.at_level(logging.INFO, logger="mlflow.onnx._triton"):
        mlflow.onnx.save_model(
            _model(), tmp_path, pip_requirements=["onnx"], mlflow_model=mlflow_model
        )
    assert Model.load(tmp_path).inference == section
    assert "The Triton form was not recorded" in caplog.text


def test_a_failing_check_never_fails_the_save(tmp_path, monkeypatch, caplog):
    def boom(_):
        raise RuntimeError("bad graph")

    monkeypatch.setattr("mlflow.onnx._triton.native_form_problem", boom)
    with caplog.at_level(logging.INFO, logger="mlflow.onnx._triton"):
        inference = _saved_inference(_model(), tmp_path)
    assert "triton" not in (inference or {})
    assert "RuntimeError: bad graph" in caplog.text
