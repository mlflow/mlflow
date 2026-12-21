import logging
import sys

import numpy as np
import onnx
import pandas as pd
import pytest
import sympy
from onnx import TensorProto, helper, numpy_helper

import mlflow.onnx
from mlflow.models import Model
from mlflow.models.inference import _validate_inference_section
from mlflow.onnx import _batch_axis, _batchability
from mlflow.onnx._batchability import (
    DETECTION_ERROR,
    DETECTION_SKIPPED,
    FIXED_BATCH_DIM,
    INSUFFICIENT_EXAMPLE,
    ROWS_DEPENDENT,
    ROWS_INDEPENDENT,
    UNSUPPORTED_OP,
    combine,
    detect_batchability,
    row_test,
)

RNG = np.random.default_rng(0)
W1 = RNG.normal(size=(8, 4)).astype(np.float32)
B1 = RNG.normal(size=(4,)).astype(np.float32)
W2 = RNG.normal(size=(4, 4)).astype(np.float32)
W8 = RNG.normal(size=(8, 4)).astype(np.float32)


def _make_model(nodes, initializers=(), in_shape=("N", 8), out_shape=("N", 4)):
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(in_shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(out_shape))],
        initializer=[numpy_helper.from_array(a, n) for n, a in initializers],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def _mlp(in_shape=("N", 8)):
    nodes = [
        helper.make_node("MatMul", ["x", "W1"], ["h"]),
        helper.make_node("Add", ["h", "B1"], ["h2"]),
        helper.make_node("Relu", ["h2"], ["h3"]),
        helper.make_node("MatMul", ["h3", "W2"], ["y"]),
    ]
    return _make_model(nodes, [("W1", W1), ("B1", B1), ("W2", W2)], in_shape=in_shape)


def _batch_mean_norm():
    nodes = [
        helper.make_node("ReduceMean", ["x"], ["m"], axes=[0], keepdims=1),
        helper.make_node("Sub", ["x", "m"], ["c"]),
        helper.make_node("MatMul", ["c", "W8"], ["y"]),
    ]
    return _make_model(nodes, [("W8", W8)])


def _attention_across_batch():
    nodes = [
        helper.make_node("Transpose", ["x"], ["xt"], perm=[1, 0]),
        helper.make_node("MatMul", ["x", "xt"], ["s"]),
        helper.make_node("Softmax", ["s"], ["p"], axis=-1),
        helper.make_node("MatMul", ["p", "x"], ["y"]),
    ]
    return _make_model(nodes, in_shape=("N", 8), out_shape=("N", 8))


def _nonzero_model():
    nodes = [
        helper.make_node("NonZero", ["x"], ["nz"]),
        helper.make_node("Cast", ["nz"], ["f"], to=TensorProto.FLOAT),
        helper.make_node("ReduceMean", ["f"], ["y"], axes=[0, 1], keepdims=0),
    ]
    return _make_model(nodes, out_shape=())


def _example(rows=1, seed=1):
    return np.random.default_rng(seed).normal(size=(rows, 8)).astype(np.float32)


def _saved_inference(path):
    return Model.load(path).inference


def test_independent_mlp_with_two_rows_is_batchable(tmp_path):
    mlflow.onnx.save_model(
        _mlp(), tmp_path, input_example=_example(rows=2), pip_requirements=["onnx"]
    )
    assert _saved_inference(tmp_path)["batchable"] == {
        "value": True,
        "source": "detected",
        "reason_code": ROWS_INDEPENDENT,
    }


def test_independent_mlp_with_one_row_example_uses_perturbed_rows(tmp_path):
    mlflow.onnx.save_model(
        _mlp(), tmp_path, input_example=_example(rows=1), pip_requirements=["onnx"]
    )
    assert _saved_inference(tmp_path)["batchable"] == {
        "value": True,
        "source": "detected",
        "reason_code": ROWS_INDEPENDENT,
    }


def test_batch_mean_normalization_is_not_batchable(tmp_path):
    mlflow.onnx.save_model(
        _batch_mean_norm(), tmp_path, input_example=_example(rows=2), pip_requirements=["onnx"]
    )
    assert _saved_inference(tmp_path)["batchable"] == {
        "value": False,
        "source": "detected",
        "reason_code": ROWS_DEPENDENT,
    }


def test_fixed_first_dimension_is_not_batchable(tmp_path):
    mlflow.onnx.save_model(
        _mlp(in_shape=(1, 8)), tmp_path, input_example=_example(rows=1), pip_requirements=["onnx"]
    )
    assert _saved_inference(tmp_path)["batchable"] == {
        "value": False,
        "source": "detected",
        "reason_code": FIXED_BATCH_DIM,
    }


def test_attention_across_the_batch_is_not_batchable(tmp_path):
    mlflow.onnx.save_model(
        _attention_across_batch(),
        tmp_path,
        input_example=_example(rows=2),
        pip_requirements=["onnx"],
    )
    assert _saved_inference(tmp_path)["batchable"]["value"] is False


def test_no_example_uses_graph_proof_only(tmp_path):
    mlflow.onnx.save_model(_mlp(), tmp_path, pip_requirements=["onnx"])
    assert _saved_inference(tmp_path)["batchable"] == {
        "value": True,
        "source": "detected",
        "reason_code": ROWS_INDEPENDENT,
    }


def test_no_example_and_unsupported_op_is_unknown(tmp_path):
    mlflow.onnx.save_model(_nonzero_model(), tmp_path, pip_requirements=["onnx"])
    assert _saved_inference(tmp_path)["batchable"] == {
        "value": "unknown",
        "source": "detected",
        "reason_code": INSUFFICIENT_EXAMPLE,
    }


def test_user_value_wins_over_detection(tmp_path):
    mlflow.onnx.save_model(
        _mlp(),
        tmp_path,
        input_example=_example(rows=2),
        mlflow_model=Model(inference={"batchable": {"value": False, "source": "user"}}),
        pip_requirements=["onnx"],
    )
    assert _saved_inference(tmp_path)["batchable"] == {"value": False, "source": "user"}


def test_env_var_disables_detection(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_BATCHABILITY_DETECTION", "true")
    mlflow.onnx.save_model(
        _mlp(), tmp_path, input_example=_example(rows=2), pip_requirements=["onnx"]
    )
    assert "batchable" not in (_saved_inference(tmp_path) or {})


def test_crash_in_detection_leaves_save_working(tmp_path, monkeypatch, caplog):
    def boom(*args):
        raise RuntimeError("analysis exploded")

    monkeypatch.setattr(_batch_axis, "analyze_onnx", boom)
    with caplog.at_level(logging.WARNING, logger="mlflow.onnx._batchability"):
        mlflow.onnx.save_model(
            _mlp(), tmp_path, input_example=_example(rows=2), pip_requirements=["onnx"]
        )
    assert _saved_inference(tmp_path)["batchable"] == {
        "value": "unknown",
        "source": "detected",
        "reason_code": DETECTION_ERROR,
    }
    assert any("analysis exploded" in r.getMessage() for r in caplog.records)
    prediction = mlflow.pyfunc.load_model(str(tmp_path)).predict(_example(rows=2))
    assert next(iter(prediction.values())).shape[0] == 2


def test_missing_sympy_skips_detection_without_warning(tmp_path, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "sympy", None)
    monkeypatch.delitem(sys.modules, "mlflow.onnx._batch_axis", raising=False)
    monkeypatch.delitem(sys.modules, "onnxruntime.tools.symbolic_shape_infer", raising=False)
    with caplog.at_level(logging.DEBUG, logger="mlflow.onnx._batchability"):
        mlflow.onnx.save_model(
            _mlp(), tmp_path, input_example=_example(rows=2), pip_requirements=["onnx"]
        )
    assert _saved_inference(tmp_path)["batchable"] == {
        "value": "unknown",
        "source": "detected",
        "reason_code": DETECTION_SKIPPED,
    }
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(r.levelno == logging.DEBUG and "skipped" in r.getMessage() for r in caplog.records)
    prediction = mlflow.pyfunc.load_model(str(tmp_path)).predict(_example(rows=2))
    assert next(iter(prediction.values())).shape[0] == 2


def test_oversized_model_skips_only_the_row_test(tmp_path, monkeypatch):
    import onnxruntime

    calls = []
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(_batchability, "MAX_MODEL_BYTES", 1)
    mlflow.onnx.save_model(
        _mlp(), tmp_path, input_example=_example(rows=2), pip_requirements=["onnx"]
    )
    assert _saved_inference(tmp_path)["batchable"]["reason_code"] == ROWS_INDEPENDENT
    assert calls == []


def test_reason_code_round_trips_through_mlmodel(tmp_path):
    mlflow.onnx.save_model(
        _batch_mean_norm(), tmp_path, input_example=_example(rows=2), pip_requirements=["onnx"]
    )
    reloaded = Model.load(tmp_path)
    assert reloaded.inference["batchable"]["reason_code"] == ROWS_DEPENDENT
    assert _validate_inference_section(reloaded.inference) == reloaded.inference


def test_detect_batchability_entry_point_with_feeds():
    feeds = {"x": _example(rows=3)}
    result = detect_batchability(_mlp(), feeds, _run_mlp)
    assert (result.value, result.reason_code) == (True, ROWS_INDEPENDENT)


def _run_mlp(feeds):
    x = feeds["x"]
    h = np.maximum(x @ W1 + B1, 0)
    return [h @ W2]


def test_row_test_fails_for_rows_that_depend_on_each_other():
    def mixing(feeds):
        x = feeds["x"]
        return [x - x.mean(axis=0, keepdims=True)]

    result, _ = row_test(mixing, {"x": _example(rows=3)})
    assert result == "FAIL"


def test_row_test_is_not_run_on_non_finite_outputs():
    def nan_model(feeds):
        return [np.full((feeds["x"].shape[0], 2), np.nan, dtype=np.float32)]

    result, _ = row_test(nan_model, {"x": _example(rows=3)})
    assert result == "NOT_RUN"


def test_time_budget_skips_detection():
    ticks = iter([0.0])
    result = detect_batchability(
        _mlp(), {"x": _example(rows=3)}, _run_mlp, clock=lambda: next(ticks, 1000.0)
    )
    assert (result.value, result.reason_code) == ("unknown", DETECTION_SKIPPED)


@pytest.mark.parametrize(
    ("static", "test", "expected"),
    [
        ("TRAINING", "PASS", (False, "TRAINING_MODE")),
        ("FIXED_BATCH", "NOT_RUN", (False, FIXED_BATCH_DIM)),
        ("MIXES", "NOT_RUN", (False, ROWS_DEPENDENT)),
        ("PROVEN", "FAIL", (False, ROWS_DEPENDENT)),
        ("PROVEN", "PASS", (True, ROWS_INDEPENDENT)),
        ("PROVEN", "NOT_RUN", (True, ROWS_INDEPENDENT)),
        ("PROVEN", "INCONCLUSIVE", ("unknown", "ROWS_INCONCLUSIVE")),
        ("UNKNOWN", "NOT_RUN", ("unknown", INSUFFICIENT_EXAMPLE)),
        ("UNKNOWN", "PASS", ("unknown", UNSUPPORTED_OP)),
    ],
)
def test_combination_table(static, test, expected):
    assert combine(static, test) == expected


@pytest.mark.parametrize(
    ("example", "expected_shape"),
    [
        (pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}), (2, 2)),
        ({"x": [[1.0]]}, (1, 1)),
        ((np.ones((2, 3), dtype=np.float32), {"temperature": 0.5}), (2, 3)),
    ],
)
def test_example_conversion_follows_pyfunc_rules(example, expected_shape):
    assert _batchability._example_to_feeds(example, ["x"])["x"].shape == expected_shape


@pytest.mark.parametrize(
    ("example", "input_names"),
    [
        (None, ["x"]),
        ({"z": [1.0]}, ["x"]),
        (pd.DataFrame({"a": [1.0], "c": [2.0]}), ["a", "b"]),
    ],
)
def test_example_that_does_not_match_the_inputs_gives_no_feeds(example, input_names):
    assert _batchability._example_to_feeds(example, input_names) is None


def test_analysis_proves_mlp_and_flags_batch_mean():
    assert _batch_axis.analyze_onnx(_mlp())[0] == "PROVEN"
    assert _batch_axis.analyze_onnx(_batch_mean_norm())[0] == "MIXES"
    assert (
        _batch_axis.analyze_onnx(onnx.load_from_string(_mlp().SerializeToString()))[0] == "PROVEN"
    )


def test_row_test_uses_distinct_rows_when_the_example_starts_with_repeats():
    def mixing(feeds):
        x = feeds["x"]
        return [x - x.mean(axis=0, keepdims=True)]

    row, other = _example(rows=2)
    example = np.stack([row] * 5 + [other])
    result, detail = row_test(mixing, {"x": example})
    assert result == "FAIL"
    assert "example rows" in detail


def test_section_that_is_not_a_dict_is_left_alone():
    model = Model()
    model._inference = "gpu"
    _batchability._maybe_detect_batchability(model, _mlp(), None, _example(rows=2), None)
    assert model.inference == "gpu"


def _analyze(nodes, initializers=(), in_shape=("N", 8), out_shape=("N", 8), opset=17):
    model = _make_model(nodes, initializers, in_shape=in_shape, out_shape=out_shape)
    model.opset_import[0].version = opset
    return _batch_axis.analyze_onnx(model)


def _i64(*values):
    return np.array(values, dtype=np.int64)


def test_dividing_by_the_batch_size_is_not_proven():
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Gather", ["s", "zero"], ["n"], axis=0),
        helper.make_node("Cast", ["n"], ["nf"], to=TensorProto.FLOAT),
        helper.make_node("Div", ["x", "nf"], ["y"]),
    ]
    verdict, _ = _analyze(nodes, [("zero", np.array(0, dtype=np.int64))])
    assert verdict == "UNKNOWN"


def test_a_non_batch_dimension_of_the_shape_is_a_constant():
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Gather", ["s", "one"], ["d"], axis=0),
        helper.make_node("Cast", ["d"], ["df"], to=TensorProto.FLOAT),
        helper.make_node("Div", ["x", "df"], ["y"]),
    ]
    verdict, _ = _analyze(nodes, [("one", np.array(1, dtype=np.int64))])
    assert verdict == "PROVEN"


def test_reshape_to_a_shape_computed_from_the_input_is_proven():
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Reshape", ["x", "s"], ["y"]),
    ]
    assert _analyze(nodes)[0] == "PROVEN"


def test_torch_exported_mlp_is_proven(tmp_path):
    torch = pytest.importorskip("torch")
    mlp = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2)).eval()
    x = torch.from_numpy(_example(rows=2))
    path = tmp_path / "mlp.onnx"
    torch.onnx.export(
        mlp,
        x,
        path,
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "n"}, "y": {0: "n"}},
    )
    assert _batch_axis.analyze_onnx(onnx.load(path))[0] == "PROVEN"


def test_constant_axes_given_as_ints_are_read():
    nodes = [
        helper.make_node("Constant", [], ["axes"], value_ints=[1]),
        helper.make_node("ReduceMean", ["x", "axes"], ["y"], keepdims=1),
    ]
    assert _analyze(nodes, out_shape=("N", 1), opset=18)[0] == "PROVEN"


def test_op_from_a_custom_domain_is_unknown():
    nodes = [helper.make_node("Relu", ["x"], ["y"], domain="custom")]
    model = _make_model(nodes, out_shape=("N", 8))
    model.opset_import.append(helper.make_opsetid("custom", 1))
    assert _batch_axis.analyze_onnx(model)[0] == "UNKNOWN"


def test_batch_normalization_with_statistics_outputs_is_training_mode():
    c = np.ones(8, dtype=np.float32)
    nodes = [
        helper.make_node(
            "BatchNormalization", ["x", "s", "b", "m", "v"], ["y", "rm", "rv", "sm", "sv"]
        )
    ]
    verdict, _ = _analyze(nodes, [("s", c), ("b", c), ("m", c), ("v", c)], opset=13)
    assert verdict == "TRAINING"


def test_input_without_a_shape_is_not_a_fixed_batch():
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, None)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    assert _batch_axis.analyze_onnx(model)[0] == "UNKNOWN"


def test_dim_names_that_sympy_knows_are_size_symbols():
    analyzer = _batch_axis.OnnxAnalyzer(_mlp())
    for name in ("N", "E", "S", "beta"):
        dim = analyzer._dim(onnx.TensorShapeProto.Dimension(dim_param=name))
        assert dim == sympy.Symbol(name, positive=True, integer=True)
    assert analyzer._dim(onnx.TensorShapeProto.Dimension(dim_param="B*2")) == 2 * _batch_axis.B


def test_row_test_ignores_kernel_noise_on_values_near_zero():
    def noisy(feeds):
        x = feeds["x"]
        out = np.stack([np.ones(x.shape[0]), np.zeros(x.shape[0])], axis=1).astype(np.float32)
        out[:, 1] += 1e-6 * x.shape[0]
        return [out]

    result, _ = row_test(noisy, {"x": _example(rows=3)})
    assert result == "PASS"


def test_session_failure_keeps_the_graph_verdict(tmp_path, monkeypatch):
    import onnxruntime

    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("no session")

    monkeypatch.setattr(onnxruntime, "InferenceSession", fail)
    mlflow.onnx.save_model(
        _mlp(), tmp_path, input_example=_example(rows=2), pip_requirements=["onnx"]
    )
    assert calls
    assert _saved_inference(tmp_path)["batchable"]["reason_code"] == ROWS_INDEPENDENT


def test_slice_that_reverses_the_batch_is_not_proven():
    nodes = [helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"])]
    inits = [("st", _i64(-1)), ("en", _i64(-(2**62))), ("ax", _i64(0)), ("sp", _i64(-1))]
    assert _analyze(nodes, inits)[0] == "UNKNOWN"


def test_slice_with_a_row_dependent_bound_is_not_proven():
    nodes = [
        helper.make_node("ArgMax", ["x"], ["k"], axis=1, keepdims=0),
        helper.make_node("Slice", ["x", "zero", "k", "one"], ["y"]),
    ]
    assert _analyze(nodes, [("zero", _i64(0)), ("one", _i64(1))])[0] == "UNKNOWN"


def test_constant_expanded_to_the_batch_size_is_not_a_constant():
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Expand", ["c", "s"], ["e"]),
        helper.make_node("ReduceSum", ["e"], ["t"], keepdims=0),
        helper.make_node("Div", ["x", "t"], ["y"]),
    ]
    assert _analyze(nodes, [("c", np.ones(1, dtype=np.float32))])[0] != "PROVEN"


def test_gemm_with_constant_weights_keeps_a_batched_bias():
    w = np.ones((8, 8), dtype=np.float32)
    nodes = [helper.make_node("Gemm", ["a", "w", "x"], ["y"])]
    assert _analyze(nodes, [("a", w), ("w", w)])[0] != "INCONSISTENT"


def test_softmax_before_opset_13_is_unknown():
    nodes = [helper.make_node("Softmax", ["x"], ["y"], axis=1)]
    assert _analyze(nodes, opset=11)[0] == "UNKNOWN"
    assert _analyze([helper.make_node("Relu", ["x"], ["y"])], opset=11)[0] == "PROVEN"


def test_layer_norm_with_a_scale_over_all_rows_is_not_proven():
    nodes = [
        helper.make_node("ReduceMean", ["x"], ["m"], axes=[0], keepdims=0),
        helper.make_node("LayerNormalization", ["x", "m"], ["y"], axis=-1),
    ]
    assert _analyze(nodes)[0] == "MIXES"


def test_shape_of_a_data_dependent_tensor_keeps_its_state():
    nodes = [
        helper.make_node("NonZero", ["x"], ["nz"]),
        helper.make_node("Shape", ["nz"], ["s"]),
        helper.make_node("Gather", ["s", "one"], ["k"], axis=0),
        helper.make_node("Unsqueeze", ["k", "zero"], ["k1"]),
        helper.make_node("Slice", ["x", "zero", "k1", "one"], ["y"]),
    ]
    inits = [("zero", _i64(0)), ("one", _i64(1))]
    assert _analyze(nodes, inits)[0] == "UNKNOWN"


def test_row_test_skips_outputs_of_dicts():
    def classifier(feeds):
        x = feeds["x"]
        probabilities = np.array([{0: float(v), 1: 1 - float(v)} for v in x[:, 0]], dtype=object)
        return [(x[:, 0] > 0).astype(np.int64), probabilities]

    result, _ = row_test(classifier, {"x": _example(rows=3)})
    assert result == "PASS"


def test_inputs_interleaving_the_batch_differently_are_not_proven():
    nodes = [
        helper.make_node("Reshape", ["x", "flat"], ["a"]),
        helper.make_node("Transpose", ["x"], ["xt"], perm=[1, 0]),
        helper.make_node("Reshape", ["xt", "flat"], ["b"]),
        helper.make_node("Add", ["a", "b"], ["s"]),
        helper.make_node("Reshape", ["s", "back"], ["y"]),
    ]
    inits = [("flat", _i64(-1)), ("back", _i64(-1, 8))]
    assert _analyze(nodes, inits)[0] != "PROVEN"


def test_constant_sliced_to_the_batch_size_is_not_proven():
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Slice", ["s", "zero", "one"], ["n"]),
        helper.make_node("Slice", ["c", "zero", "n"], ["cs"]),
        helper.make_node("Add", ["x", "cs"], ["y"]),
    ]
    c = np.arange(64 * 8, dtype=np.float32).reshape(64, 8)
    inits = [("zero", _i64(0)), ("one", _i64(1)), ("c", c)]
    assert _analyze(nodes, inits)[0] != "PROVEN"


def test_incomplete_shape_inference_writes_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nodes = [helper.make_node("Mystery", ["x"], ["y"], domain="custom")]
    model = _make_model(nodes, out_shape=("N", 8))
    model.opset_import.append(helper.make_opsetid("custom", 1))
    assert _batch_axis.analyze_onnx(model)[0] == "UNKNOWN"
    assert list(tmp_path.iterdir()) == []


def test_time_budget_stops_the_graph_analysis():
    def stop():
        raise _batchability._BudgetExceeded("over the time budget")

    with pytest.raises(_batchability._BudgetExceeded, match="time budget"):
        _batch_axis.analyze_onnx(_mlp(), stop)


def test_constant_of_a_batch_free_shape_is_a_constant():
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Slice", ["s", "one", "two"], ["d"]),
        helper.make_node("ConstantOfShape", ["d"], ["c"]),
        helper.make_node("Add", ["x", "c"], ["y"]),
    ]
    assert _analyze(nodes, [("one", _i64(1)), ("two", _i64(2))])[0] == "PROVEN"


def test_large_initializers_are_analyzed_without_their_values():
    big = RNG.normal(size=(8, 1024)).astype(np.float32)
    nodes = [
        helper.make_node("MatMul", ["x", "big"], ["h"]),
        helper.make_node("Add", ["h", "bias"], ["y"]),
    ]
    inits = [("big", big), ("bias", RNG.normal(size=(1, 1024)).astype(np.float32))]
    verdict, _ = _analyze(nodes, inits, out_shape=("N", 1024))
    assert verdict == "PROVEN"


def test_shape_inference_failure_is_unknown(monkeypatch):
    def fail(model, check_deadline):
        raise AssertionError("unsupported graph")

    monkeypatch.setattr(_batch_axis, "_infer_shapes", fail)
    verdict, detail = _batch_axis.analyze_onnx(_mlp())
    assert verdict == "UNKNOWN"
    assert "shape inference failed" in detail


def test_flatten_keeps_the_batch_through_shape_inference():
    nodes = [
        helper.make_node("Flatten", ["x"], ["f"], axis=2),
        helper.make_node("MatMul", ["f", "w"], ["h"]),
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Slice", ["s", "zero", "two"], ["bt"]),
        helper.make_node("Concat", ["bt", "four"], ["target"], axis=0),
        helper.make_node("Reshape", ["h", "target"], ["y"]),
    ]
    inits = [
        ("w", np.ones((8, 4), dtype=np.float32)),
        ("zero", _i64(0)),
        ("two", _i64(2)),
        ("four", _i64(4)),
    ]
    verdict, _ = _analyze(nodes, inits, in_shape=("N", "T", 8), out_shape=("N", "T", 4))
    assert verdict == "PROVEN"


def test_classic_ml_ops_are_row_wise():
    nodes = [
        helper.make_node(
            "LinearRegressor",
            ["x"],
            ["y"],
            domain="ai.onnx.ml",
            coefficients=[1.0] * 8,
            intercepts=[0.0],
        )
    ]
    model = _make_model(nodes, out_shape=("N", 1))
    model.opset_import.append(helper.make_opsetid("ai.onnx.ml", 1))
    assert _batch_axis.analyze_onnx(model)[0] == "PROVEN"


def test_unary_op_without_an_inferred_shape_keeps_its_input_layout():
    state = _batch_axis.batch(0)
    assert _batch_axis.rule_elementwise("Identity", [state], [None], None) == state
    assert _batch_axis.rule_elementwise("Add", [state, state], [None, None], None).kind == "unknown"


def _mask_gather_model(k_limit="t", stride="t"):
    # Transformers' padding mask: gather flat_mask[row * T + k] for row in range(B), k in range(T).
    inits = {
        "zero": np.array(0, dtype=np.int64),
        "one": np.array(1, dtype=np.int64),
        "two": np.array(2, dtype=np.int64),
        "ax123": _i64(1, 2, 3),
        "ax012": _i64(0, 1, 2),
    }
    nodes = [
        helper.make_node("Cast", ["m"], ["mf"], to=TensorProto.FLOAT),
        helper.make_node("Flatten", ["mf"], ["flat"], axis=2),
        helper.make_node("Shape", ["m"], ["s"]),
        helper.make_node("Gather", ["s", "zero"], ["b"], axis=0),
        helper.make_node("Gather", ["s", "one"], ["t"], axis=0),
        helper.make_node("Mul", ["t", "two"], ["t2"]),
        helper.make_node("Range", ["zero", "b", "one"], ["rows"]),
        helper.make_node("Unsqueeze", ["rows", "ax123"], ["rows4"]),
        helper.make_node("Mul", ["rows4", stride], ["offset"]),
        helper.make_node("Range", ["zero", k_limit, "one"], ["k"]),
        helper.make_node("Unsqueeze", ["k", "ax012"], ["k4"]),
        helper.make_node("Add", ["offset", "k4"], ["idx"]),
        helper.make_node("Gather", ["flat", "idx"], ["y"], axis=0),
    ]
    graph = helper.make_graph(
        nodes,
        "mask",
        [helper.make_tensor_value_info("m", TensorProto.INT64, ["N", "T"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        initializer=[numpy_helper.from_array(v, k) for k, v in inits.items()],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_attention_mask_gather_within_each_row_is_proven():
    assert _batch_axis.analyze_onnx(_mask_gather_model())[0] == "PROVEN"


@pytest.mark.parametrize(("k_limit", "stride"), [("t2", "t"), ("t", "t2")])
def test_gather_that_crosses_rows_is_not_proven(k_limit, stride):
    assert _batch_axis.analyze_onnx(_mask_gather_model(k_limit, stride))[0] != "PROVEN"


def test_squeeze_without_axes_is_unknown():
    nodes = [
        helper.make_node("Unsqueeze", ["x", "two"], ["u"]),
        helper.make_node("Squeeze", ["u"], ["y"]),
    ]
    assert _analyze(nodes, [("two", _i64(2))])[0] == "UNKNOWN"
    nodes[1] = helper.make_node("Squeeze", ["u", "two"], ["y"])
    assert _analyze(nodes, [("two", _i64(2))])[0] == "PROVEN"


@pytest.mark.parametrize(
    "dim",
    ["__import__('os').getcwd()", "B.__class__", "(lambda: 1)()", "x" * 500, "2**999999"],
)
def test_dimension_names_are_never_evaluated(dim, monkeypatch):
    calls = []
    monkeypatch.setattr("os.getcwd", lambda: calls.append(1))
    parsed = _batch_axis._parse_dim(dim)
    assert isinstance(parsed, sympy.Symbol)
    assert calls == []
    assert _batch_axis._parse_dim("floor(B/2) + seq*4") == sympy.floor(_batch_axis.B / 2) + 4 * (
        sympy.Symbol("seq", positive=True, integer=True)
    )


def test_large_constant_nodes_are_not_copied():
    big = numpy_helper.from_array(np.ones((8, 1024), dtype=np.float32), "w")
    nodes = [
        helper.make_node("Constant", [], ["w"], value=big),
        helper.make_node("MatMul", ["x", "w"], ["y"]),
    ]
    model = _make_model(nodes, out_shape=("N", 1024))
    analysis_model, opaque = _batch_axis.structure_only(model)
    assert opaque == {"w"}
    assert all(n.op_type != "Constant" for n in analysis_model.graph.node)
    assert _batch_axis.analyze_onnx(model)[0] == "PROVEN"


def test_random_values_are_not_proven():
    nodes = [
        helper.make_node("RandomNormal", [], ["r"], shape=[1, 8]),
        helper.make_node("Add", ["x", "r"], ["y"]),
    ]
    assert _analyze(nodes)[0] == "TRAINING"


def test_training_dropout_on_weights_is_not_proven():
    nodes = [
        helper.make_node("Dropout", ["w", "ratio", "on"], ["wd"]),
        helper.make_node("MatMul", ["x", "wd"], ["y"]),
    ]
    inits = [
        ("w", np.ones((8, 8), dtype=np.float32)),
        ("ratio", np.array(0.5, dtype=np.float32)),
        ("on", np.array(True)),
    ]
    assert _analyze(nodes, inits)[0] == "TRAINING"


def test_split_with_sizes_from_all_rows_is_not_proven():
    nodes = [
        helper.make_node("ReduceMax", ["x"], ["m"], keepdims=0),
        helper.make_node("Cast", ["m"], ["mi"], to=TensorProto.INT64),
        helper.make_node("Concat", ["mi", "mi"], ["sizes"], axis=0),
        helper.make_node("Split", ["x", "sizes"], ["y", "z"], axis=1),
    ]
    assert _analyze(nodes)[0] != "PROVEN"


def test_gather_elements_from_constant_data_is_not_proven():
    # Row i would read c[i]: its value depends on where the row sits in the batch.
    nodes = [helper.make_node("GatherElements", ["c", "x"], ["y"], axis=1)]
    model = _make_model(nodes, [("c", np.ones((8, 8), dtype=np.float32))])
    model.graph.input[0].type.tensor_type.elem_type = TensorProto.INT64
    assert _batch_axis.analyze_onnx(model)[0] == "UNKNOWN"


def test_gather_elements_from_data_expanded_to_the_batch_is_proven():
    # Transformers' token type ids: a buffer expanded to the batch, gathered along the sequence.
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Expand", ["c", "s"], ["e"]),
        helper.make_node("GatherElements", ["e", "x"], ["y"], axis=1),
    ]
    model = _make_model(nodes, [("c", np.ones((1, 8), dtype=np.float32))])
    model.graph.input[0].type.tensor_type.elem_type = TensorProto.INT64
    assert _batch_axis.analyze_onnx(model)[0] == "PROVEN"


def test_mask_gather_through_a_bool_cast_is_not_proven():
    model = _mask_gather_model()
    for n in model.graph.node:
        if n.op_type == "Unsqueeze" and n.output[0] == "rows4":
            n.input[0] = "rows_bool_back"
    model.graph.node.insert(
        7, helper.make_node("Cast", ["rows_bool"], ["rows_bool_back"], to=TensorProto.INT64)
    )
    model.graph.node.insert(
        7, helper.make_node("Cast", ["rows"], ["rows_bool"], to=TensorProto.BOOL)
    )
    assert _batch_axis.analyze_onnx(model)[0] != "PROVEN"


def test_row_test_fails_when_only_rows_together_fail():
    def one_row_only(feeds):
        if feeds["x"].shape[0] > 1:
            raise RuntimeError("initial state has batch size 1")
        return [feeds["x"]]

    result, _ = row_test(one_row_only, {"x": _example(rows=3)})
    assert result == "FAIL"


def test_row_test_compares_string_outputs():
    def labels(feeds):
        x = feeds["x"]
        return [np.array(["a" if v > 0 else "b" for v in x[:, 0]], dtype=object)]

    result, _ = row_test(labels, {"x": _example(rows=3)})
    assert result == "PASS"


def test_every_supported_op_is_a_real_onnx_op():
    import onnx.defs

    ops = _batch_axis.supported_ops()
    assert ("", "MatMul") in ops
    assert ("ai.onnx.ml", "TreeEnsembleClassifier") in ops
    unknown_ops = [(d, op) for d, op in ops if not onnx.defs.has(op, d)]
    assert unknown_ops == []


def test_op_without_a_rule_is_named_in_the_verdict():
    nodes = [helper.make_node("Hardmax", ["x"], ["y"], axis=1)]
    verdict, detail = _analyze(nodes)
    assert verdict == "UNKNOWN"
    assert "Hardmax" in detail
