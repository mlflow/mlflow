"""
Static batch-axis analysis for ONNX graphs, used by batchability detection.

The analysis walks the graph once, from the inputs to the outputs, and tracks for each tensor
where its rows (the batch) are and whether values of one row may depend on other rows.

Lattice per tensor value:
  const            -- does not depend on any batched input (weights, shapes, constants).
  bshape(axis)     -- a shape value that may depend on the batch size, such as ``Shape(x)`` of a
                      batched ``x``. ``axis`` is the element that holds the batch size, or -1 if
                      any element may. It may be used as a shape operand (Reshape, Expand, ...),
                      but not in data arithmetic, where it would make rows depend on the batch
                      size.
  batch(axis)      -- rows are independent along ``axis``. ``merged`` means the dimension is
                      B*c with B the outer factor (after a reshape that folds the batch into the
                      next dims, e.g. (B,T,D) -> (B*T,D)).
  mixed(why)       -- values of one row may depend on other rows.
  unknown(why)     -- the analysis cannot tell (op not in the table, data-dependent shape, ...).
  training(why)    -- a training-mode op (batch statistics or randomness).

The verdict for a whole graph is a ``GraphVerdict``.

This module imports ``sympy`` and ``onnxruntime``, which are not MLflow requirements. Import it
only from code that runs when batchability is detected.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import math

import numpy as np
import onnx
import sympy
from onnx import numpy_helper
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

from mlflow.onnx._batchability import GraphVerdict, _BudgetExceeded

B = sympy.Symbol("B", positive=True, integer=True)

# Initializers larger than this many elements are not copied into the analysis graph; only their
# shape and dtype are. The analysis needs values only for small operands (axes, perms, shapes).
MAX_INLINE_ELEMENTS = 4096
# Shape inference runs again after it merges symbols; this caps the number of passes.
MAX_SHAPE_INFERENCE_PASSES = 10

PROVEN = GraphVerdict.PROVEN
MIXES = GraphVerdict.MIXES
UNKNOWN = GraphVerdict.UNKNOWN
FIXED_BATCH = GraphVerdict.FIXED_BATCH
INCONSISTENT = GraphVerdict.INCONSISTENT
TRAINING = GraphVerdict.TRAINING


# ---------------------------------------------------------------- lattice
@dataclasses.dataclass(frozen=True)
class St:
    kind: str  # const | bshape | batch | mixed | unknown | training
    axis: int = -1
    merged: bool = False
    why: str = ""
    inner: object = 1  # B's stride inside its axis; 1 = B is the innermost factor

    def __str__(self):
        if self.kind == "batch":
            m = f"(merged, inner={self.inner})" if self.merged else ""
            return f"batch@{self.axis}{m}"
        return self.kind + (f"({self.why})" if self.why else "")


CONST = St("const")
RANK = {"const": 0, "bshape": 1, "batch": 1, "unknown": 2, "mixed": 3, "training": 4}


def batch(axis, merged=False, inner=1):
    return St("batch", axis, merged, inner=sympy.sympify(inner))


def bshape(axis=-1):
    return St("bshape", axis)


def mixed(why):
    return St("mixed", why=why)


def unknown(why):
    return St("unknown", why=why)


def training(why):
    return St("training", why=why)


def worst(states):
    """The worst non-batch state among inputs, or None if all are const or batch."""
    bad = [s for s in states if s.kind in ("mixed", "unknown", "training")]
    if not bad:
        return None
    return max(bad, key=lambda s: RANK[s.kind])


# ---------------------------------------------------------------- shape helpers
def has_b(d):
    return isinstance(d, sympy.Expr) and d.has(B)


def b_axes(shape):
    """Axes whose dimension mentions B, as (axis, merged) pairs. merged is None if unclear."""
    if shape is None:
        return None
    out = []
    for i, d in enumerate(shape):
        if has_b(d):
            q = sympy.simplify(d / B)
            if q == 1:
                out.append((i, False))
            elif not q.has(B):
                out.append((i, True))
            else:  # for example B**2 or B/2
                out.append((i, None))
    return out


def out_batch(shape, why_op, ins=None, in_shapes=None):
    """Batch state of an output from its symbolic shape: exactly one B axis is required."""
    axes = b_axes(shape)
    if axes is None:
        return unknown(f"{why_op}: no shape")
    if len(axes) == 0:
        if any(isinstance(d, sympy.Expr) and d.free_symbols for d in shape):
            # Shape inference may have replaced B with another symbol, such as unk__3.
            return unknown(f"{why_op}: batch dim not tracked by shape inference ({shape})")
        # The output lost the batch axis although an input was batched: rows were reduced together.
        return mixed(f"{why_op}: output has no batch axis")
    if len(axes) > 1:
        return mixed(f"{why_op}: output has {len(axes)} axes of size B (rows combined)")
    ax, merged = axes[0]
    if merged is None:
        return unknown(f"{why_op}: batch dim is {shape[ax]}")
    if not merged:
        return batch(ax)
    inners = {
        s.inner
        for s, sh in zip(ins or [], in_shapes or [])
        if s.kind == "batch" and sh is not None and sympy.simplify(sh[s.axis] - shape[ax]) == 0
    }
    if len(inners) == 1:
        return batch(ax, True, inners.pop())
    if len(inners) > 1:
        return unknown(f"{why_op}: inputs interleave the batch differently")
    return unknown(f"{why_op}: merged batch dim {shape[ax]} of unknown layout")


def norm_axis(a, rank):
    return a + rank if a < 0 else a


# ---------------------------------------------------------------- generic rules
def rule_elementwise(op, ins, in_shapes, out_shape):
    if w := worst(ins):
        return w
    bat = [(s, sh) for s, sh in zip(ins, in_shapes) if s.kind == "batch"]
    if not bat:
        return CONST
    if out_shape is None:
        if len(ins) == 1:
            # A unary op (Identity, Cast, ...) keeps the layout of its input.
            return ins[0]
        return unknown(f"{op}: no shape")
    r = len(out_shape)
    aligned = {s.axis - len(sh) for s, sh in bat if sh is not None}
    if len(aligned) > 1:
        return mixed(f"{op}: batched inputs broadcast on different axes")
    if len({(s.merged, s.inner) for s, _ in bat}) > 1:
        return unknown(f"{op}: batched inputs interleave the batch differently")
    o = out_batch(out_shape, op, ins, in_shapes)
    if o.kind != "batch":
        return o
    al = o.axis - r
    # Constant operands must be 1, or B-sized (shape-derived), on the batch axis.
    for s, sh in zip(ins, in_shapes):
        if s.kind == "const" and sh is not None and len(sh) >= -al:
            d = sh[len(sh) + al]
            if not (d == 1 or has_b(d)):
                return unknown(f"{op}: constant of size {d} along the batch axis (fixed batch)")
    return o


def rule_batch0(op, ins, in_shapes, out_shape, data_inputs=None):
    """Ops that treat axis 0 as independent samples (conv, pooling, eval batchnorm, attention)."""
    if w := worst(ins):
        return w
    idx = range(len(ins)) if data_inputs is None else data_inputs
    for i, s in enumerate(ins):
        if s.kind == "batch" and (i not in idx or s.axis != 0):
            return unknown(f"{op}: batched operand {i} on axis {s.axis}")
    if not any(ins[i].kind == "batch" for i in idx if i < len(ins)):
        return CONST
    return out_batch(out_shape, op, ins, in_shapes)


def rule_reduce(op, ins, in_shapes, out_shape, axes):
    if w := worst(ins):
        return w
    s = ins[0]
    if s.kind != "batch":
        return CONST
    r = len(in_shapes[0])
    if axes is None:  # reduces all axes
        return mixed(f"{op} over all axes")
    axes = [norm_axis(a, r) for a in axes]
    if s.axis in axes:
        return mixed(f"{op} over the batch axis")
    return out_batch(out_shape, op, ins, in_shapes)


def rule_axis_op(op, ins, in_shapes, out_shape, axis):
    """softmax, cumsum, topk, argmax...: mixes rows if and only if it runs along the batch axis."""
    if w := worst(ins):
        return w
    s = ins[0]
    if s.kind != "batch":
        return CONST
    if norm_axis(axis, len(in_shapes[0])) == s.axis:
        return mixed(f"{op} along the batch axis")
    return out_batch(out_shape, op, ins, in_shapes)


def rule_matmul(op, a, b, sa, sb, out_shape):
    if w := worst([a, b]):
        return w
    if a.kind == "const" and b.kind == "const":
        return CONST
    ra = len(sa)
    rb = len(sb)
    if (a.kind == "batch" and ra < 2) or (b.kind == "batch" and rb < 2):
        return unknown(f"{op}: 1-D batched operand")
    if a.kind == "batch" and a.axis == ra - 1:
        return mixed(f"{op}: contracts over the batch axis (A)")
    if b.kind == "batch" and b.axis == rb - 2:
        return mixed(f"{op}: contracts over the batch axis (B)")
    return out_batch(out_shape, op, [a, b], [sa, sb])


def rule_transpose(s, perm):
    if s.kind != "batch":
        return s
    return batch(perm.index(s.axis), s.merged, s.inner)


def _pos_int_expr(e):
    """True for a B-free expression that is a positive integer (or a product of size symbols)."""
    e = sympy.simplify(e)
    if e.has(B):
        return False
    if e.is_number:
        return e.is_integer and e >= 1
    num, den = sympy.fraction(sympy.factor(e))
    return den == 1 and all(c.is_integer and c > 0 for c in sympy.Poly(num).coeffs())


def _prod(xs):
    p = sympy.Integer(1)
    for x in xs:
        p = p * x
    return p


def rule_reshape(op, s, in_shape, out_shape):
    """Row-major reshape: follow B as one digit of the flattened index.

    In the input, the B digit has stride S = inner * prod(dims after the batch axis). It survives
    the reshape if and only if it falls wholly inside one output axis. Otherwise the reshape splits
    B across axes, which mixes rows.
    """
    if s.kind != "batch":
        return s
    if out_shape is None or in_shape is None:
        return unknown(f"{op}: no shape")
    S = s.inner * _prod(in_shape[s.axis + 1 :])
    for k, d in enumerate(out_shape):
        sk = _prod(out_shape[k + 1 :])
        inner = sympy.simplify(S / sk)
        outer = sympy.simplify(sk * d / (S * B))
        if _pos_int_expr(inner) and _pos_int_expr(outer):
            exact = inner == 1 and outer == 1
            return batch(k, not exact, inner)
    if not any(has_b(d) for d in out_shape) and any(
        isinstance(d, sympy.Expr) and d.free_symbols for d in out_shape
    ):
        return unknown(f"{op}: batch dim not tracked by shape inference ({out_shape})")
    return mixed(f"{op}: reshape splits the batch across axes ({in_shape} -> {out_shape})")


def rule_same_extent(op, ins, in_shapes, out_shape):
    """Slice, pad, expand, squeeze...: fine if the batch axis keeps its full extent."""
    if w := worst(ins):
        return w
    if any(x.kind == "batch" for x in ins[1:]):
        # A shape or index computed from row values would let rows control each other.
        return unknown(f"{op}: batched shape or index operand")
    s = ins[0]
    if s.kind != "batch":
        return CONST
    o = out_batch(out_shape, op, ins, in_shapes)
    if o.kind == "batch" and in_shapes[0] is not None:
        if sympy.simplify(out_shape[o.axis] - in_shapes[0][s.axis]) != 0:
            return mixed(f"{op} changes the batch extent")
    return o


def rule_concat(op, ins, in_shapes, out_shape, axis):
    if w := worst(ins):
        return w
    bat = [s for s in ins if s.kind == "batch"]
    if not bat:
        return CONST
    r = len(out_shape) if out_shape else len(in_shapes[0])
    ax = norm_axis(axis, r)
    if any(s.axis == ax for s in bat):
        return mixed(f"{op} along the batch axis")
    if len({s.axis for s in bat}) > 1:
        return unknown(f"{op}: inputs batched on different axes")
    return out_batch(out_shape, op, ins, in_shapes)


def rule_gather(op, data, idx, sd, si, out_shape, axis):
    if w := worst([data, idx]):
        return w
    if data.kind == "const" and idx.kind == "const":
        return CONST
    if data.kind == "batch" and norm_axis(axis, len(sd)) == data.axis:
        return mixed(f"{op} picks along the batch axis")
    return out_batch(out_shape, op, [data, idx], [sd, si])


def summarize(outputs):
    """outputs: list of (name, St, shape). Returns (verdict, detail)."""
    for kind, verdict in (("training", TRAINING), ("mixed", MIXES), ("unknown", UNKNOWN)):
        if hits := [(n, s) for n, s, _ in outputs if s.kind == kind]:
            n, s = hits[0]
            return verdict, f"{n}: {s.why}"
    for n, s, _ in outputs:
        if s.kind in ("const", "bshape"):
            return INCONSISTENT, f"{n}: output doesn't depend on the batch"
        if s.axis != 0 or s.merged:
            return INCONSISTENT, f"{n}: batch on axis {s.axis}{' (merged)' if s.merged else ''}"
    return PROVEN, "every output is batched on axis 0 and no op mixes rows"


# ================================================================ ONNX
ONNX_ELEMENTWISE = set(
    """Add Sub Mul Div Pow Mod Neg Abs Relu LeakyRelu PRelu Elu Selu Celu Gelu Sigmoid HardSigmoid
    HardSwish Mish Softplus Softsign Tanh Exp Log Sqrt Reciprocal Erf Sin Cos Tan Asin Acos Atan
    Sinh Cosh Floor Ceil Round Sign IsNaN IsInf Not And Or Xor Equal Less LessOrEqual Greater
    GreaterOrEqual Where Clip Cast CastLike Identity Max Min Sum Mean BitShift BitwiseAnd
    BitwiseOr BitwiseXor BitwiseNot ThresholdedRelu Shrink""".split()
)
ONNX_CONST = {"Constant"}
# A batch would share one draw instead of one per request.
ONNX_RANDOM = set(
    "RandomNormal RandomUniform RandomNormalLike RandomUniformLike Bernoulli Multinomial".split()
)
# The inputs of each op that are shape, index or axis operands, where a value that depends on the
# batch size may be used. Other inputs are data.
ONNX_SHAPE_OPERANDS = {
    "Reshape": {1},
    "Expand": {1},
    "Slice": {1, 2, 3, 4},
    "Squeeze": {1},
    "Unsqueeze": {1},
    "Split": {1},
    "CumSum": {1},
}
ONNX_BATCH0 = set(
    """Conv ConvTranspose MaxPool AveragePool GlobalAveragePool GlobalMaxPool InstanceNormalization
    GroupNormalization""".split()
)
ONNX_REDUCE = set(
    """ReduceMean ReduceSum ReduceMax ReduceMin ReduceProd ReduceL1 ReduceL2 ReduceLogSum
    ReduceLogSumExp ReduceSumSquare""".split()
)
ONNX_AXIS = {"Softmax": -1, "LogSoftmax": -1, "ArgMax": 0, "ArgMin": 0, "CumSum": None}
# Before opset 13 these flatten the input to 2-D and normalize over every axis from ``axis`` on.
ONNX_AXIS_SINCE_13 = {"Softmax", "LogSoftmax"}
# Classic ML ops (ai.onnx.ml, as produced by skl2onnx and onnxmltools) that compute each row of
# their first input on its own.
ONNX_ML_ROWWISE = set(
    """LinearClassifier LinearRegressor TreeEnsembleClassifier TreeEnsembleRegressor TreeEnsemble
    SVMClassifier SVMRegressor Normalizer Scaler Imputer Binarizer OneHotEncoder LabelEncoder
    CategoryMapper ZipMap""".split()
)
# Ops not listed above and ops of other domains give UNKNOWN, which is safe: the model is not
# batched. The table covers what common exporters produce.


def _with_tensor_constants(nodes):
    """``nodes`` with every ``Constant`` given as a ``value`` tensor.

    Shape inference reads only the ``value`` form, so ``value_ints`` and similar are converted.
    """
    out = []
    for n in nodes:
        attr = n.attribute[0] if n.op_type == "Constant" and len(n.attribute) == 1 else None
        if attr is not None and attr.name in (
            "value_int",
            "value_ints",
            "value_float",
            "value_floats",
        ):
            dtype = np.int64 if attr.name.startswith("value_int") else np.float32
            value = np.asarray(onnx.helper.get_attribute_value(attr), dtype=dtype)
            n = copy.deepcopy(n)
            del n.attribute[:]
            n.attribute.append(
                onnx.helper.make_attribute("value", numpy_helper.from_array(value, n.output[0]))
            )
        out.append(n)
    return out


_DIM_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: sympy.floor(a / b),
    ast.Mod: lambda a, b: sympy.Mod(a, b),
}
_DIM_FUNCS = {"floor": sympy.floor, "ceiling": sympy.ceiling, "Min": sympy.Min, "Max": sympy.Max}
MAX_DIM_TEXT = 200


def _dim_node_to_sympy(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return sympy.Integer(node.value)
    if isinstance(node, ast.Name):
        return B if node.id == "B" else sympy.Symbol(node.id, positive=True, integer=True)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _dim_node_to_sympy(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _DIM_BINOPS:
        left = _dim_node_to_sympy(node.left)
        right = _dim_node_to_sympy(node.right)
        return _DIM_BINOPS[type(node.op)](left, right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _DIM_FUNCS
        and not node.keywords
    ):
        return _DIM_FUNCS[node.func.id](*(_dim_node_to_sympy(a) for a in node.args))
    raise ValueError(f"unsupported dimension expression: {ast.dump(node)[:100]}")


def _parse_dim(text):
    """A dimension as a sympy expression. Symbolic dims can be expressions of B, such as "B*2".

    The text comes from the model file, so it is never evaluated: only names, integers, ``+ - * /
    // %`` and ``floor``, ``ceiling``, ``Min`` and ``Max`` are parsed. Every name other than B is a
    positive integer symbol. Anything else is one opaque symbol.
    """
    if len(text) <= MAX_DIM_TEXT:
        try:
            return _dim_node_to_sympy(ast.parse(text, mode="eval").body)
        except (SyntaxError, ValueError, TypeError, RecursionError, ZeroDivisionError):
            pass
    return sympy.Symbol(text, positive=True, integer=True)


def _infer_shapes(model, check_deadline):
    """``SymbolicShapeInference.infer_shapes`` without saving a file when inference is incomplete.

    The public function writes ``sym_shape_infer_temp.onnx`` to the current directory and raises
    when some shapes can't be inferred. Here the shapes that were inferred are kept, and the others
    stay unknown. The number of passes is capped and the deadline is checked between them. Returns
    ``(model, values)``, where ``values`` maps tensor names to their symbolic values, or None for
    models below opset 7, which it doesn't support.
    """
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    if not opset or opset < 7:
        return None
    inference = SymbolicShapeInference(2**31 - 1, True, True, 0)
    inference._preprocess(model)
    for _ in range(MAX_SHAPE_INFERENCE_PASSES):
        if not inference.run_:
            break
        check_deadline()
        inference._infer_impl()
    inference._update_output_from_vi()
    # sympy_data_ holds the symbolic values of small integer tensors computed from shapes.
    return inference.out_mp_, inference.sympy_data_


def structure_only(model):
    """Copy of ``model`` for analysis, without the weights of large initializers.

    Returns ``(proto, opaque)``. ``opaque`` holds the names of initializers and ``Constant``
    outputs whose values were left out. They become graph inputs with their shape and type, so
    that shape inference doesn't read their values, and the analysis treats them as constants of
    unknown value. This keeps the analysis cheap for large models.
    """
    out = onnx.ModelProto()
    out.ir_version = model.ir_version
    out.opset_import.extend(model.opset_import)
    out.functions.extend(model.functions)
    src = model.graph
    g = out.graph
    g.name = src.name
    g.input.extend(src.input)
    g.output.extend(src.output)
    g.value_info.extend(src.value_info)
    opaque = set()
    for n in _with_tensor_constants(src.node):
        attr = n.attribute[0] if n.op_type == "Constant" and len(n.attribute) == 1 else None
        tensor = attr.t if attr is not None and attr.name == "value" else None
        if tensor is not None and (
            math.prod(tensor.dims) > MAX_INLINE_ELEMENTS
            or tensor.data_location == onnx.TensorProto.EXTERNAL
        ):
            opaque.add(n.output[0])
            g.input.append(
                onnx.helper.make_tensor_value_info(n.output[0], tensor.data_type, list(tensor.dims))
            )
        else:
            g.node.append(n)
    input_names = {i.name for i in src.input}
    for init in src.initializer:
        n_elements = math.prod(init.dims)
        external = init.data_location == onnx.TensorProto.EXTERNAL
        if n_elements <= MAX_INLINE_ELEMENTS and not external:
            g.initializer.append(init)
            continue
        opaque.add(init.name)
        if init.name not in input_names:
            g.input.append(
                onnx.helper.make_tensor_value_info(init.name, init.data_type, list(init.dims))
            )
    return out, opaque


class OnnxAnalyzer:
    def __init__(self, model, opaque=frozenset(), check_deadline=None):
        self.model = model
        self.check_deadline = check_deadline or (lambda: None)
        self.opaque = set(opaque)
        self.inits = {}
        self.producers = {}
        self.fixed = []
        self.no_shape = set()
        self.values = {}
        self.opset = next(
            (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None
        )

    # --- shapes
    def _infer(self):
        m = copy.deepcopy(self.model)
        g = m.graph
        inits = {i.name for i in g.initializer} | self.opaque
        for inp in g.input:
            if inp.name in inits:
                continue
            if not inp.type.HasField("tensor_type") or not inp.type.tensor_type.HasField("shape"):
                self.no_shape.add(inp.name)
                continue
            dims = inp.type.tensor_type.shape.dim
            if len(dims) == 0:
                self.fixed.append((inp.name, "scalar input"))
                continue
            if dims[0].HasField("dim_value"):
                self.fixed.append((inp.name, f"first dim fixed at {dims[0].dim_value}"))
            dims[0].ClearField("dim_value")
            dims[0].dim_param = "B"
        # Drop stale value_info so that inference recomputes it from B.
        del g.value_info[:]
        for o in g.output:
            o.type.tensor_type.ClearField("shape")
        inferred = _infer_shapes(m, self.check_deadline)
        if inferred is not None:
            m, self.values = inferred
        self.shapes = {}

        def collect(graph):
            for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
                t = vi.type.tensor_type
                if not t.HasField("shape"):
                    continue
                self.shapes[vi.name] = [self._dim(d) for d in t.shape.dim]
            for n in graph.node:
                for a in n.attribute:
                    if a.type == onnx.AttributeProto.GRAPH:
                        collect(a.g)

        collect(m.graph)
        for i in m.graph.initializer:
            self.shapes[i.name] = [sympy.Integer(x) for x in i.dims]
        self._resolve_fresh_dims(m.graph)

    def _resolve_fresh_dims(self, graph):
        """Replace fresh symbols that shape inference gives some outputs with their value.

        onnxruntime names some output dims ``<Op>_<n>_o0__d0`` instead of computing them, which
        loses B: Flatten in transformer exports ((B, T, D) -> (B*T, D)), and the classic ML ops,
        whose first output dim is the batch of their first input.
        """
        subs = {}
        for n in graph.node:
            flatten = n.op_type == "Flatten"
            if not flatten and not (n.domain == "ai.onnx.ml" and n.op_type in ONNX_ML_ROWWISE):
                continue
            in_shape = self.shapes.get(n.input[0]) if n.input else None
            if not in_shape or None in in_shape:
                continue
            in_shape = [d.subs(subs) for d in in_shape]
            for o in n.output:
                out_shape = self.shapes.get(o)
                if not out_shape:
                    continue
                if flatten and len(out_shape) == 2:
                    axis = norm_axis(self.attr(n, "axis", 1), len(in_shape))
                    values = (_prod(in_shape[:axis]), _prod(in_shape[axis:]))
                elif not flatten:
                    values = (in_shape[0],)
                else:
                    continue
                for d, value in zip(out_shape, values):
                    if isinstance(d, sympy.Symbol) and d not in (B, value):
                        subs[d] = value
        if subs:
            self.shapes = {
                k: [d.subs(subs) if isinstance(d, sympy.Expr) else d for d in v]
                for k, v in self.shapes.items()
            }

    def _dim(self, d):
        if d.HasField("dim_value"):
            return sympy.Integer(d.dim_value)
        if d.dim_param:
            return _parse_dim(d.dim_param)
        return None

    def value(self, name):
        """The symbolic value of a scalar integer tensor, such as ``Gather(Shape(x), 1)``."""
        v = self.const_value(name)
        if v is not None:
            v = np.ravel(v)
            return sympy.Integer(int(v[0])) if v.size == 1 and v.dtype.kind in "iu" else None
        v = self.values.get(name)
        if isinstance(v, list):
            v = v[0] if len(v) == 1 else None
        return None if v is None else _parse_dim(str(v))

    def shape(self, name):
        sh = self.shapes.get(name)
        if sh is None or any(d is None for d in sh):
            return None
        return sh

    # --- constants (for axes, perm and shape operands)
    def const_value(self, name):
        if name in self.opaque:
            return None
        if name in self.inits:
            return numpy_helper.to_array(self.inits[name])
        n = self.producers.get(name)
        if n is not None and n.op_type == "Constant" and n.attribute:
            value = onnx.helper.get_attribute_value(n.attribute[0])
            if isinstance(value, onnx.TensorProto):
                return numpy_helper.to_array(value)
            if isinstance(value, onnx.SparseTensorProto):
                return None
            return np.asarray(value)
        return None

    def run(self):
        try:
            self._infer()
        except _BudgetExceeded:
            raise
        except Exception as e:
            # onnxruntime's symbolic shape inference doesn't support every graph, for example
            # torchvision's ViT. Without shapes nothing can be proven.
            return UNKNOWN, f"shape inference failed: {type(e).__name__}: {e}"[:300]
        g = self.model.graph
        env = {}
        for i in g.initializer:
            env[i.name] = CONST
        for inp in g.input:
            if inp.name in self.opaque:
                env[inp.name] = CONST
            elif inp.name not in env:
                no_shape = inp.name in self.no_shape
                env[inp.name] = unknown("input has no known shape") if no_shape else batch(0)
        self._graph(g, env)
        outs = [(o.name, env.get(o.name, unknown("missing")), self.shape(o.name)) for o in g.output]
        verdict, detail = summarize(outs)
        if self.fixed and verdict != MIXES:
            verdict = FIXED_BATCH
            detail = "; ".join(f"{n}: {w}" for n, w in self.fixed)
        return verdict, detail

    def _graph(self, g, env):
        for n in g.node:
            for o in n.output:
                self.producers[o] = n
        for i in g.initializer:
            env[i.name] = CONST
            self.inits[i.name] = i
        for n in g.node:
            self.check_deadline()
            ins = [env.get(x, CONST) if x else CONST for x in n.input]
            shapes = [self.shape(x) if x else None for x in n.input]
            outs = self._node(n, ins, shapes)
            if not isinstance(outs, list):
                outs = [outs] * len(n.output)
            for o, s in zip(n.output, outs):
                env[o] = s

    def attr(self, n, name, default=None):
        for a in n.attribute:
            if a.name == name:
                return onnx.helper.get_attribute_value(a)
        return default

    def _node(self, n, ins, shapes):
        op = n.op_type
        key = ("" if n.domain == "ai.onnx" else n.domain, op)
        osh = self.shape(n.output[0]) if n.output else None
        if rule := EARLY_RULES.get(key):
            return rule(self, n, ins, shapes, osh)
        rule = OP_RULES.get(key)
        if rule is None and key[0]:
            return [unknown(f"op {n.domain}.{op} is not in the analysis table")] * len(n.output)
        # Values computed from shapes, such as Shape(x)[0], may depend on the batch size. They
        # may be used as shape operands but not reach the data; this applies to every op.
        if op == "Gather" and ins[0].kind == "bshape" and ins[1].kind == "const":
            return self._gather_shape(n, ins[0], shapes[0])
        if op == "Slice" and ins[0].kind == "bshape" and all(x.kind == "const" for x in ins[1:]):
            return self._slice_shape(n, ins[0], shapes[0])
        if op == "ConstantOfShape" and ins[0].kind == "bshape":
            # Every row gets the same value, so rows are independent if B is the batch axis.
            o = out_batch(osh, op)
            return o if o.kind == "batch" else bshape()
        if op == "Gather" and self._gathers_within_rows(n, ins, shapes):
            return out_batch(osh, op)
        if op in ONNX_SHAPE_OPERANDS:
            positions = ONNX_SHAPE_OPERANDS[op]
            sized_by_batch = any(ins[i].kind == "bshape" for i in positions if i < len(ins))
            ins = [CONST if i in positions and s.kind == "bshape" else s for i, s in enumerate(ins)]
            if sized_by_batch and ins[0].kind == "const":
                if op != "Expand":
                    # For example Slice(c, 0, Shape(x)[0]): row i gets c[i], which depends on
                    # where the row sits in the batch.
                    return [unknown(f"{op} of a constant to the batch size")] * len(n.output)
                # Expand(c, Shape(x)) repeats c for every row: independent rows if B is the batch
                # axis.
                o = out_batch(osh, op)
                return o if o.kind == "batch" else bshape()
        kinds = {s.kind for s in ins}
        if kinds <= {"const", "bshape"} and op not in ("If", "Loop", "Scan", "Dropout"):
            return bshape() if "bshape" in kinds else CONST
        if "bshape" in kinds:
            # The batch size reaches data, so each row may depend on how many rows there are.
            return [worst(ins) or unknown(f"{op}: uses the batch size")] * len(n.output)
        if rule is None:
            return [unknown(f"op {op} is not in the analysis table")] * len(n.output)
        return rule(self, n, ins, shapes, osh)

    def _slice_keeps_row_order(self, n, ins):
        """Whether a Slice has step 1 on the batch axis of its data input (opset 10 and later)."""
        if len(n.input) < 5 or not n.input[4]:
            return True
        steps = self.const_value(n.input[4])
        if steps is None:
            return False
        rank = len(self.shape(n.input[0]) or ())
        if len(n.input) > 3 and n.input[3]:
            axes = self.const_value(n.input[3])
            if axes is None or not rank:
                return False
            axes = [norm_axis(int(a), rank) for a in np.ravel(axes)]
        else:
            axes = list(range(len(np.ravel(steps))))
        return all(int(st) == 1 for a, st in zip(axes, np.ravel(steps)) if a == ins[0].axis)

    def _shape_of(self, n, s, in_shape):
        """State of ``Shape(x)`` or ``Size(x)``: they depend on B if ``x`` has B in its shape."""
        if s.kind == "const":
            return CONST
        if s.kind in ("mixed", "unknown", "training"):
            # The shape may depend on other rows, for example after NonZero.
            return s
        if s.kind != "batch" or n.op_type == "Size" or in_shape is None:
            return bshape()
        rank = len(in_shape)
        start = norm_axis(self.attr(n, "start", 0), rank)
        end = norm_axis(self.attr(n, "end", rank), rank)
        if not start <= s.axis < end:
            return CONST
        return bshape(s.axis - start)

    # Ops that keep the values of their first input, only changing its layout or type.
    _VALUE_PRESERVING = ("Unsqueeze", "Squeeze", "Identity", "Expand")
    # Casts between these keep integer indices (row indices are far below 2**31).
    _INDEX_TYPES = (onnx.TensorProto.INT32, onnx.TensorProto.INT64)

    def _producer(self, name):
        """The node producing ``name``, skipping ops that keep the values of their first input."""
        n = self.producers.get(name)
        while n is not None and (
            n.op_type in self._VALUE_PRESERVING
            or (n.op_type == "Cast" and self.attr(n, "to") in self._INDEX_TYPES)
        ):
            n = self.producers.get(n.input[0])
        return n

    def _is_range_to(self, name, limit):
        """Whether ``name`` holds ``Range(0, limit, 1)``, possibly unsqueezed or cast."""
        n = self._producer(name)
        if n is None or n.op_type != "Range" or limit is None:
            return False
        start, end, step = (self.value(x) for x in n.input)
        return start == 0 and step == 1 and end is not None and sympy.simplify(end - limit) == 0

    def _gathers_within_rows(self, n, ins, shapes):
        """Whether a Gather on axis 0 of a flattened batch reads only each row's own values.

        Matches ``Gather(flat, row * W + k)``, where ``flat`` is batched data flattened to
        ``(B * W, ...)``, ``row`` is ``Range(0, B, 1)`` and ``k`` is ``Range(0, W, 1)``, so output
        row ``b`` reads ``flat[b * W : (b + 1) * W]``, which is input row ``b``. Transformers'
        attention masks are built this way.
        """
        data = ins[0]
        data_shape = shapes[0]
        if self.attr(n, "axis", 0) != 0 or data.kind != "batch" or not data.merged:
            return False
        if data.axis != 0 or data_shape is None:
            return False
        width = data.inner
        if sympy.simplify(data_shape[0] - B * width) != 0:
            return False
        add = self._producer(n.input[1])
        if add is None or add.op_type != "Add":
            return False
        for offset, within in (add.input, add.input[::-1]):
            mul = self._producer(offset)
            if mul is None or mul.op_type != "Mul":
                continue
            for row, stride in (mul.input, mul.input[::-1]):
                w = self.value(stride)
                if (
                    w is not None
                    and sympy.simplify(w - width) == 0
                    and self._is_range_to(row, B)
                    and self._is_range_to(within, width)
                ):
                    return True
        return False

    def _ml_rowwise(self, n, ins):
        if w := worst(ins):
            return [w] * len(n.output)
        if ins[0].kind == "const":
            return CONST
        if ins[0].kind != "batch" or ins[0].axis != 0 or ins[0].merged:
            return [unknown(f"{n.op_type}: batch on axis {ins[0].axis}")] * len(n.output)
        # One output row per input row, for every output (a ZipMap output is a sequence with one
        # map per row).
        return [batch(0) if o else CONST for o in n.output]

    def _slice_shape(self, n, s, in_shape):
        """``Slice`` of a 1-D shape value: CONST if it drops the element that holds B."""
        values = [self.const_value(x) if x else None for x in n.input[1:]]
        if s.axis < 0 or in_shape is None or not in_shape[0].is_number or None in values[:2]:
            return bshape()
        starts, ends = (np.ravel(v) for v in values[:2])
        steps = np.ravel(values[3]) if len(values) > 3 and values[3] is not None else [1]
        if len(starts) != 1 or len(steps) != 1 or int(steps[0]) != 1:
            return bshape()
        length = int(in_shape[0])
        start, end = (min(max(norm_axis(int(v[0]), length), 0), length) for v in (starts, ends))
        if not start <= s.axis < end:
            return CONST
        return bshape(s.axis - start)

    def _gather_shape(self, n, s, in_shape):
        """``Gather`` from a shape value: CONST if it picks only elements that don't hold B."""
        idx = self.const_value(n.input[1])
        if idx is None or s.axis < 0 or in_shape is None or not in_shape[0].is_number:
            return bshape()
        length = int(in_shape[0])
        picked = {norm_axis(int(i), length) for i in np.ravel(idx)}
        return bshape() if s.axis in picked else CONST


# ================================================================ op rules
# Each rule takes (analyzer, node, input states, input shapes, output shape) and returns the state
# of the node's outputs: one state for all of them, or a list with one per output.


def _same_for_all(n, state):
    return [state] * len(n.output)


def _op_constant(an, n, ins, shapes, osh):
    return CONST


def _op_random(an, n, ins, shapes, osh):
    # A batch would share one draw instead of one per request.
    return _same_for_all(n, training(f"{n.op_type}: random output"))


def _op_shape(an, n, ins, shapes, osh):
    return an._shape_of(n, ins[0], shapes[0])


def _op_ml_rowwise(an, n, ins, shapes, osh):
    return an._ml_rowwise(n, ins)


def _op_elementwise(an, n, ins, shapes, osh):
    return rule_elementwise(n.op_type, ins, shapes, osh)


def _op_batch0(an, n, ins, shapes, osh):
    return rule_batch0(n.op_type, ins, shapes, osh, data_inputs=[0])


def _op_max_pool(an, n, ins, shapes, osh):
    r = rule_batch0(n.op_type, ins, shapes, osh, data_inputs=[0])
    if any(n.output[1:]):
        # Indices point into the flattened input, so they depend on the row's position.
        return [r, unknown("MaxPool indices depend on the row's position in the batch")]
    return r


def _op_batch_norm(an, n, ins, shapes, osh):
    # Before opset 14, training mode is shown by the running and saved statistics outputs.
    if an.attr(n, "training_mode", 0) or any(n.output[1:]):
        return training("BatchNormalization training_mode=1 (uses batch statistics)")
    return rule_batch0(n.op_type, ins, shapes, osh, data_inputs=[0])


def _op_layer_norm(an, n, ins, shapes, osh):
    ax = norm_axis(an.attr(n, "axis", -1), len(shapes[0]))
    if w := worst(ins):
        return w
    if any(s.kind == "batch" for s in ins[1:]):
        return unknown("LayerNormalization: batched scale or bias")
    if ins[0].kind == "batch" and ins[0].axis >= ax:
        return mixed("LayerNormalization over the batch axis")
    return rule_elementwise(n.op_type, ins[:1], shapes[:1], osh)


def _op_reduce(an, n, ins, shapes, osh):
    op = n.op_type
    axes = an.attr(n, "axes")
    if axes is None and len(n.input) > 1 and n.input[1]:
        v = an.const_value(n.input[1])
        if v is None:
            return unknown(f"{op}: axes not constant")
        axes = [int(x) for x in v.ravel()]
    if axes is None or len(axes) == 0:
        if an.attr(n, "noop_with_empty_axes", 0):
            return ins[0]
        axes = None
    return rule_reduce(op, ins, shapes, osh, axes)


def _op_axis(an, n, ins, shapes, osh):
    op = n.op_type
    if op in ONNX_AXIS_SINCE_13 and (an.opset or 0) < 13:
        return unknown(f"{op} before opset 13 is not analyzed")
    if w := worst(ins):
        return _same_for_all(n, w)
    if any(s.kind == "batch" for s in ins[1:]):
        return _same_for_all(n, unknown(f"{op}: batched axis or K operand"))
    if op == "CumSum":
        v = an.const_value(n.input[1])
        if v is None:
            return unknown("CumSum: axis not constant")
        axis = int(v)
    else:
        axis = an.attr(n, "axis", ONNX_AXIS[op])
    return rule_axis_op(op, ins[:1], shapes[:1], osh, axis)


def _op_matmul(an, n, ins, shapes, osh):
    return rule_matmul(n.op_type, ins[0], ins[1], shapes[0], shapes[1], osh)


def _op_gemm(an, n, ins, shapes, osh):
    a = ins[0]
    b = ins[1]
    if an.attr(n, "transA", 0) and a.kind == "batch":
        a = batch(1 - a.axis, a.merged, a.inner)
    if an.attr(n, "transB", 0) and b.kind == "batch":
        b = batch(1 - b.axis, b.merged, b.inner)
    r = rule_matmul(n.op_type, a, b, shapes[0], shapes[1], osh)
    if r.kind in ("batch", "const") and len(ins) > 2:
        return rule_elementwise(n.op_type, [r, ins[2]], [osh, shapes[2]], osh)
    return r


def _op_transpose(an, n, ins, shapes, osh):
    perm = an.attr(n, "perm") or list(reversed(range(len(shapes[0]))))
    return rule_transpose(ins[0], list(perm))


def _op_reshape(an, n, ins, shapes, osh):
    w = worst(ins[1:])
    if w or any(s.kind == "batch" for s in ins[1:]):
        return unknown(f"{n.op_type}: shape depends on row values")
    return rule_reshape(n.op_type, ins[0], shapes[0], osh)


def _op_same_extent(an, n, ins, shapes, osh):
    return rule_same_extent(n.op_type, ins, shapes, osh)


def _op_squeeze(an, n, ins, shapes, osh):
    if ins[0].kind == "batch":
        axes = an.attr(n, "axes")
        if axes is None and len(n.input) > 1 and n.input[1]:
            axes = an.const_value(n.input[1])
        # Without axes, Squeeze also drops the batch axis of a one-row batch.
        if axes is None or ins[0].axis in {
            norm_axis(int(a), len(shapes[0] or ())) for a in np.ravel(axes)
        }:
            return unknown("Squeeze without constant axes, or on the batch axis")
    return rule_same_extent(n.op_type, ins, shapes, osh)


def _op_slice(an, n, ins, shapes, osh):
    if ins[0].kind == "batch" and not an._slice_keeps_row_order(n, ins):
        return unknown("Slice: step on the batch axis is not 1, or not constant")
    return rule_same_extent(n.op_type, ins, shapes, osh)


def _op_concat(an, n, ins, shapes, osh):
    return rule_concat(n.op_type, ins, shapes, osh, an.attr(n, "axis"))


def _op_split(an, n, ins, shapes, osh):
    if w := worst(ins):
        return _same_for_all(n, w)
    if any(s.kind == "batch" for s in ins[1:]):
        return _same_for_all(n, unknown("Split: sizes depend on row values"))
    r = rule_axis_op(n.op_type, ins[:1], shapes[:1], osh, an.attr(n, "axis", 0))
    if r.kind == "mixed":
        r = mixed("Split along the batch axis")
    return [out_batch(an.shape(o), n.op_type) if r.kind == "batch" else r for o in n.output]


def _op_gather(an, n, ins, shapes, osh):
    return rule_gather(n.op_type, ins[0], ins[1], shapes[0], shapes[1], osh, an.attr(n, "axis", 0))


def _op_gather_elements(an, n, ins, shapes, osh):
    # Output row i reads data row i only if both are batched on axis 0 and the gather runs along
    # another axis. Constant data would be read by the row's position instead.
    if w := worst(ins):
        return w
    axis = norm_axis(an.attr(n, "axis", 0), len(shapes[0] or ()))
    same_rows = all(s.kind == "batch" and s.axis == 0 and not s.merged for s in ins[:2])
    if same_rows and axis != 0:
        return out_batch(osh, n.op_type, ins, shapes)
    return unknown("GatherElements: data and indices not batched on axis 0 together")


def _op_rnn(an, n, ins, shapes, osh):
    if w := worst(ins):
        return _same_for_all(n, w)
    want = 0 if an.attr(n, "layout", 0) else 1
    if ins[0].kind == "batch" and ins[0].axis != want:
        return unknown(f"{n.op_type}: batch on axis {ins[0].axis}, layout wants {want}")
    return [out_batch(an.shape(o), n.op_type) if o else CONST for o in n.output]


def _op_range(an, n, ins, shapes, osh):
    return unknown("Range of row data")


def _op_constant_of_shape(an, n, ins, shapes, osh):
    # A shape value that depends on the batch size is handled before the rules.
    return unknown("ConstantOfShape of row data")


def _op_dropout(an, n, ins, shapes, osh):
    has_mode = len(n.input) > 2 and n.input[2]
    mode = an.const_value(n.input[2]) if has_mode else None
    if mode is not None and bool(mode):
        return training("Dropout in training mode")
    if has_mode and mode is None:
        return unknown("Dropout training_mode not constant")
    return [ins[0], ins[0]]


def _register(rules, ops, rule, domain=""):
    for op in ops:
        rules[(domain, op)] = rule


# Rules that run before the shape-value handling and the constants shortcut in ``_node``.
EARLY_RULES = {}
_register(EARLY_RULES, ONNX_CONST, _op_constant)
_register(EARLY_RULES, ONNX_RANDOM, _op_random)
_register(EARLY_RULES, ["Shape", "Size"], _op_shape)
_register(EARLY_RULES, ONNX_ML_ROWWISE, _op_ml_rowwise, domain="ai.onnx.ml")

# The analysis table, keyed by (domain, op type), with "" for the default ONNX domain. An op that
# isn't here gives UNKNOWN. To support an op that behaves like a family, add it to that family's
# set above (ONNX_ELEMENTWISE, ONNX_BATCH0, ONNX_REDUCE, ONNX_AXIS, ...); otherwise write a rule
# and register it here.
OP_RULES = {}
_register(OP_RULES, ONNX_ELEMENTWISE, _op_elementwise)
_register(OP_RULES, ONNX_BATCH0, _op_batch0)
_register(OP_RULES, ONNX_REDUCE, _op_reduce)
_register(OP_RULES, ONNX_AXIS, _op_axis)
_register(OP_RULES, ["MaxPool"], _op_max_pool)
_register(OP_RULES, ["BatchNormalization"], _op_batch_norm)
_register(OP_RULES, ["LayerNormalization"], _op_layer_norm)
_register(OP_RULES, ["MatMul"], _op_matmul)
_register(OP_RULES, ["Gemm"], _op_gemm)
_register(OP_RULES, ["Transpose"], _op_transpose)
_register(OP_RULES, ["Reshape", "Flatten"], _op_reshape)
_register(OP_RULES, ["Unsqueeze", "Expand"], _op_same_extent)
_register(OP_RULES, ["Squeeze"], _op_squeeze)
_register(OP_RULES, ["Slice"], _op_slice)
_register(OP_RULES, ["Concat"], _op_concat)
_register(OP_RULES, ["Split"], _op_split)
_register(OP_RULES, ["Gather"], _op_gather)
_register(OP_RULES, ["GatherElements"], _op_gather_elements)
_register(OP_RULES, ["LSTM", "GRU", "RNN"], _op_rnn)
_register(OP_RULES, ["Range"], _op_range)
_register(OP_RULES, ["ConstantOfShape"], _op_constant_of_shape)
_register(OP_RULES, ["Dropout"], _op_dropout)


def supported_ops():
    """The ``(domain, op type)`` pairs that have a rule, sorted. "" is the default ONNX domain."""
    return sorted({*EARLY_RULES, *OP_RULES})


def analyze_onnx(model, check_deadline=None):
    """Static batch-axis verdict for an ONNX ModelProto.

    ``check_deadline``, if given, is called before each node and may raise to stop the analysis.

    Returns ``(verdict, detail)``, where ``verdict`` is a ``GraphVerdict``. Exceptions from the
    analysis itself are not caught here.
    """
    analysis_model, opaque = structure_only(model)
    analyzer = OnnxAnalyzer(analysis_model, opaque, check_deadline)
    return analyzer.run()
