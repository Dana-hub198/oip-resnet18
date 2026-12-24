"""A tiny NumPy executor for ONNX graphs.

Why not ``onnxruntime``?
------------------------
The grading sandbox whitelists a small set of dependencies (``fastapi``,
``uvicorn``, ``grpcio``, ``onnx``, ``safetensors``) and ``onnxruntime`` is not
part of it.  The ``onnx`` package itself ships a reference interpreter, but it
is roughly 15x slower than what we want for a decent load-test report, so the
handful of operators used by ResNet-18 (Conv, Relu, Add, MaxPool,
GlobalAveragePool, Flatten, Gemm) are evaluated directly on top of NumPy.

Correctness is not taken on faith: ``tests/test_engine.py`` compares every
output of this executor with ``onnx.reference.ReferenceEvaluator``.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import onnx
from numpy.lib.stride_tricks import sliding_window_view
from onnx import AttributeProto, TensorProto, numpy_helper

__all__ = ["GraphError", "OnnxNumpyRuntime", "conv2d", "max_pool2d", "onnx_dtype_to_oip"]


class GraphError(RuntimeError):
    """Raised when a graph uses an operator/feature this executor does not implement."""


_OIP_DATATYPES: dict[int, str] = {
    TensorProto.BOOL: "BOOL",
    TensorProto.UINT8: "UINT8",
    TensorProto.UINT16: "UINT16",
    TensorProto.UINT32: "UINT32",
    TensorProto.UINT64: "UINT64",
    TensorProto.INT8: "INT8",
    TensorProto.INT16: "INT16",
    TensorProto.INT32: "INT32",
    TensorProto.INT64: "INT64",
    TensorProto.FLOAT16: "FP16",
    TensorProto.FLOAT: "FP32",
    TensorProto.DOUBLE: "FP64",
    TensorProto.STRING: "BYTES",
    TensorProto.BFLOAT16: "BF16",
}


def onnx_dtype_to_oip(elem_type: int) -> str:
    """Map an ONNX TensorProto data type to the Open Inference Protocol name."""
    try:
        return _OIP_DATATYPES[elem_type]
    except KeyError as exc:  # pragma: no cover - defensive
        raise GraphError(f"unsupported ONNX element type: {elem_type}") from exc


def _attrs(node: onnx.NodeProto) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attr in node.attribute:
        kind = attr.type
        if kind == AttributeProto.INT:
            out[attr.name] = attr.i
        elif kind == AttributeProto.INTS:
            out[attr.name] = list(attr.ints)
        elif kind == AttributeProto.FLOAT:
            out[attr.name] = attr.f
        elif kind == AttributeProto.FLOATS:
            out[attr.name] = list(attr.floats)
        elif kind == AttributeProto.STRING:
            out[attr.name] = attr.s.decode("utf-8")
        elif kind == AttributeProto.TENSOR:
            out[attr.name] = numpy_helper.to_array(attr.t)
        else:  # pragma: no cover - defensive
            raise GraphError(f"attribute type of {attr.name!r} on node {node.name!r} is not supported")
    return out


# --------------------------------------------------------------------------- #
# Operators
# --------------------------------------------------------------------------- #


def conv2d(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None = None,
    *,
    strides: tuple[int, int] = (1, 1),
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    dilations: tuple[int, int] = (1, 1),
    group: int = 1,
) -> np.ndarray:
    """2-D convolution (NCHW) via im2col + a single BLAS matmul per group."""
    if x.ndim != 4 or w.ndim != 4:
        raise GraphError("Conv expects 4-D input and kernel tensors")
    n, c, _, _ = x.shape
    m, cg, kh, kw = w.shape
    if group < 1 or c % group or m % group or cg != c // group:
        raise GraphError("Conv: invalid group configuration")
    sh, sw = strides
    dh, dw = dilations
    pt, pl, pb, pr = pads
    if pt or pl or pb or pr:
        x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
    eh = (kh - 1) * dh + 1
    ew = (kw - 1) * dw + 1
    if x.shape[2] < eh or x.shape[3] < ew:
        raise GraphError("Conv: kernel is larger than the padded input")
    # (N, C, H', W', eh, ew) - a view, no copy
    windows = sliding_window_view(x, (eh, ew), axis=(2, 3))
    windows = windows[:, :, ::sh, ::sw, ::dh, ::dw]
    hp, wp = windows.shape[2], windows.shape[3]

    out = np.empty((n, m, hp, wp), dtype=np.result_type(x.dtype, w.dtype))
    per_group = m // group
    for g in range(group):
        xg = windows[:, g * cg : (g + 1) * cg]
        col = xg.transpose(0, 2, 3, 1, 4, 5).reshape(n * hp * wp, cg * kh * kw)
        wg = w[g * per_group : (g + 1) * per_group].reshape(per_group, cg * kh * kw)
        out[:, g * per_group : (g + 1) * per_group] = (col @ wg.T).reshape(n, hp, wp, per_group).transpose(0, 3, 1, 2)
    if b is not None:
        out += b.reshape(1, -1, 1, 1)
    return out


def max_pool2d(
    x: np.ndarray,
    kernel: tuple[int, int],
    strides: tuple[int, int],
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    dilations: tuple[int, int] = (1, 1),
) -> np.ndarray:
    """Max pooling (NCHW), ``ceil_mode=0``, padding with -inf."""
    pt, pl, pb, pr = pads
    if pt or pl or pb or pr:
        pad_value = -np.inf if np.issubdtype(x.dtype, np.floating) else np.iinfo(x.dtype).min
        x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), constant_values=pad_value)
    eh = (kernel[0] - 1) * dilations[0] + 1
    ew = (kernel[1] - 1) * dilations[1] + 1
    if x.shape[2] < eh or x.shape[3] < ew:
        raise GraphError("MaxPool: kernel is larger than the padded input")
    windows = sliding_window_view(x, (eh, ew), axis=(2, 3))
    windows = windows[:, :, :: strides[0], :: strides[1], :: dilations[0], :: dilations[1]]
    return windows.max(axis=(-2, -1))


def _pool_attrs(
    attrs: Mapping[str, Any],
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int, int, int], tuple[int, int]]:
    if attrs.get("auto_pad", "NOTSET") not in ("NOTSET", ""):
        raise GraphError("auto_pad is not supported")
    if attrs.get("ceil_mode", 0) != 0:
        raise GraphError("ceil_mode=1 is not supported")
    kernel = tuple(int(v) for v in attrs.get("kernel_shape", (1, 1)))
    strides = tuple(int(v) for v in attrs.get("strides", (1, 1)))
    pads = tuple(int(v) for v in attrs.get("pads", (0, 0, 0, 0)))
    dilations = tuple(int(v) for v in attrs.get("dilations", (1, 1)))
    if len(kernel) != 2 or len(strides) != 2 or len(pads) != 4 or len(dilations) != 2:
        raise GraphError("only 2-D pooling is supported")
    return kernel, strides, pads, dilations  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# Graph executor
# --------------------------------------------------------------------------- #


class OnnxNumpyRuntime:
    """Evaluates an ONNX graph with NumPy.  Read-only after construction,
    therefore safe to call from several threads concurrently."""

    SUPPORTED_OPS = frozenset(
        {
            "Conv",
            "Relu",
            "Add",
            "Sub",
            "Mul",
            "MaxPool",
            "GlobalAveragePool",
            "AveragePool",
            "Flatten",
            "Gemm",
            "MatMul",
            "Reshape",
            "Transpose",
            "Concat",
            "Softmax",
            "Sigmoid",
            "Identity",
            "Dropout",
            "Constant",
        }
    )

    def __init__(self, model: str | bytes | bytearray | onnx.ModelProto) -> None:
        if isinstance(model, onnx.ModelProto):
            proto = model
        elif isinstance(model, (bytes, bytearray)):
            proto = onnx.load_model_from_string(bytes(model))
        else:
            proto = onnx.load(str(model))
        graph = proto.graph

        self.ir_version = proto.ir_version
        self.opset_version = max((o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")), default=0)
        self.initializers: dict[str, np.ndarray] = {
            init.name: numpy_helper.to_array(init) for init in graph.initializer
        }
        self.input_names = [i.name for i in graph.input if i.name not in self.initializers]
        self.output_names = [o.name for o in graph.output]

        self._nodes: list[tuple[onnx.NodeProto, dict[str, Any]]] = []
        for node in graph.node:
            if node.op_type not in self.SUPPORTED_OPS:
                raise GraphError(f"operator {node.op_type!r} (node {node.name!r}) is not supported")
            if node.domain not in ("", "ai.onnx"):
                raise GraphError(f"operator domain {node.domain!r} is not supported")
            self._nodes.append((node, _attrs(node)))

        self._order = self._topological_order()
        self._signature = self._describe(graph)

    # -- introspection ----------------------------------------------------- #

    @staticmethod
    def _describe(graph: onnx.GraphProto) -> dict[str, list[dict[str, Any]]]:
        def tensor(vi: onnx.ValueInfoProto) -> dict[str, Any]:
            tt = vi.type.tensor_type
            dims: list[int] = []
            for dim in tt.shape.dim:
                if dim.HasField("dim_value") and dim.dim_value > 0:
                    dims.append(int(dim.dim_value))
                else:
                    dims.append(-1)  # symbolic / unknown dimension
            return {"name": vi.name, "datatype": onnx_dtype_to_oip(tt.elem_type), "shape": dims}

        return {
            "inputs": [tensor(i) for i in graph.input if i.name not in {x.name for x in graph.initializer}],
            "outputs": [tensor(o) for o in graph.output],
        }

    @property
    def signature(self) -> dict[str, list[dict[str, Any]]]:
        """Input/output tensors as declared by the ONNX graph."""
        return self._signature

    def _topological_order(self) -> list[int]:
        producer: dict[str, int] = {}
        for idx, (node, _) in enumerate(self._nodes):
            for out in node.output:
                if out:
                    producer[out] = idx
        indegree = [0] * len(self._nodes)
        children: list[list[int]] = [[] for _ in self._nodes]
        for idx, (node, _) in enumerate(self._nodes):
            deps = {producer[name] for name in node.input if name in producer}
            for dep in deps:
                children[dep].append(idx)
                indegree[idx] += 1
        ready = [i for i, d in enumerate(indegree) if d == 0]
        heapq.heapify(ready)
        order: list[int] = []
        while ready:
            i = heapq.heappop(ready)
            order.append(i)
            for child in children[i]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    heapq.heappush(ready, child)
        if len(order) != len(self._nodes):
            raise GraphError("the ONNX graph contains a cycle")
        return order

    # -- execution --------------------------------------------------------- #

    def run(self, feeds: Mapping[str, np.ndarray], output_names: Iterable[str] | None = None) -> dict[str, np.ndarray]:
        wanted = list(output_names) if output_names is not None else list(self.output_names)
        unknown = [n for n in wanted if n not in self.output_names]
        if unknown:
            raise GraphError(f"unknown graph outputs requested: {unknown}")
        for name in self.input_names:
            if name not in feeds:
                raise GraphError(f"missing graph input: {name!r}")

        # Reference counting lets us drop activations as soon as they are dead,
        # which keeps peak memory low for large batches.
        remaining: dict[str, int] = {}
        for node, _ in self._nodes:
            for name in node.input:
                if name:
                    remaining[name] = remaining.get(name, 0) + 1
        for name in wanted:
            remaining[name] = remaining.get(name, 0) + 1

        values: dict[str, np.ndarray] = {name: np.ascontiguousarray(feeds[name]) for name in self.input_names}

        def resolve(name: str) -> np.ndarray | None:
            if name == "":
                return None
            if name in values:
                return values[name]
            if name in self.initializers:
                return self.initializers[name]
            raise GraphError(f"tensor {name!r} was never produced")

        for idx in self._order:
            node, attrs = self._nodes[idx]
            args = [resolve(name) for name in node.input]
            outputs = self._evaluate(node, attrs, args)
            for name, value in zip(node.output, outputs, strict=False):
                if name:
                    values[name] = value
            for name in node.input:
                if name and name in remaining and name in values:
                    remaining[name] -= 1
                    if remaining[name] == 0:
                        del values[name]

        return {name: values[name] for name in wanted}

    # -- operators --------------------------------------------------------- #

    def _evaluate(self, node: onnx.NodeProto, attrs: dict[str, Any], args: list[np.ndarray | None]) -> list[np.ndarray]:
        op = node.op_type
        if op == "Conv":
            if attrs.get("auto_pad", "NOTSET") not in ("NOTSET", ""):
                raise GraphError("Conv: auto_pad is not supported")
            if len(args) not in (2, 3):
                raise GraphError("Conv expects 2 or 3 inputs")
            return [
                conv2d(
                    args[0],
                    args[1],
                    args[2] if len(args) > 2 else None,
                    strides=tuple(attrs.get("strides", (1, 1))),
                    pads=tuple(attrs.get("pads", (0, 0, 0, 0))),
                    dilations=tuple(attrs.get("dilations", (1, 1))),
                    group=int(attrs.get("group", 1)),
                )
            ]
        if op == "Relu":
            return [np.maximum(args[0], np.zeros((), dtype=args[0].dtype))]
        if op == "Add":
            return [np.add(args[0], args[1])]
        if op == "Sub":
            return [np.subtract(args[0], args[1])]
        if op == "Mul":
            return [np.multiply(args[0], args[1])]
        if op == "MaxPool":
            kernel, strides, pads, dilations = _pool_attrs(attrs)
            return [max_pool2d(args[0], kernel, strides, pads, dilations)]
        if op == "AveragePool":
            kernel, strides, pads, _ = _pool_attrs(attrs)
            x = args[0]
            pt, pl, pb, pr = pads
            if pt or pl or pb or pr:
                x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
            windows = sliding_window_view(x, kernel, axis=(2, 3))[:, :, :: strides[0], :: strides[1]]
            return [windows.mean(axis=(-2, -1))]
        if op == "GlobalAveragePool":
            return [args[0].mean(axis=(2, 3), keepdims=True)]
        if op == "Flatten":
            axis = int(attrs.get("axis", 1))
            x = args[0]
            axis = axis + x.ndim if axis < 0 else axis
            return [x.reshape(int(np.prod(x.shape[:axis])), -1)]
        if op == "Gemm":
            a, b = args[0], args[1]
            c = args[2] if len(args) > 2 else None
            alpha = float(attrs.get("alpha", 1.0))
            beta = float(attrs.get("beta", 1.0))
            if attrs.get("transA", 0):
                a = a.T
            if attrs.get("transB", 0):
                b = b.T
            out = alpha * (a @ b)
            if c is not None:
                out = out + beta * c
            return [out]
        if op == "MatMul":
            return [args[0] @ args[1]]
        if op == "Reshape":
            shape = args[1].astype(np.int64).tolist() if args[1] is not None else list(attrs.get("shape", []))
            x = args[0]
            shape = [x.shape[i] if d == 0 else d for i, d in enumerate(shape)]
            return [x.reshape(shape)]
        if op == "Transpose":
            return [np.transpose(args[0], attrs.get("perm"))]
        if op == "Concat":
            axis = int(attrs.get("axis", 0))
            return [np.concatenate([a for a in args if a is not None], axis=axis)]
        if op == "Softmax":
            axis = int(attrs.get("axis", -1))
            x = args[0]
            shifted = x - x.max(axis=axis, keepdims=True)
            e = np.exp(shifted)
            return [e / e.sum(axis=axis, keepdims=True)]
        if op == "Sigmoid":
            return [(1.0 / (1.0 + np.exp(-args[0]))).astype(args[0].dtype, copy=False)]
        if op == "Identity":
            return [args[0]]
        if op == "Dropout":
            return [args[0]]
        if op == "Constant":
            if "value" in attrs:
                return [attrs["value"]]
            if "value_float" in attrs:
                return [np.asarray(attrs["value_float"], dtype=np.float32)]
            if "value_int" in attrs:
                return [np.asarray(attrs["value_int"], dtype=np.int64)]
            if "value_floats" in attrs:
                return [np.asarray(attrs["value_floats"], dtype=np.float32)]
            if "value_ints" in attrs:
                return [np.asarray(attrs["value_ints"], dtype=np.int64)]
            raise GraphError("Constant: unsupported value attribute")
        raise GraphError(f"operator {op!r} is not supported")  # pragma: no cover - guarded in __init__
