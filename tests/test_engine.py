"""Tests for the NumPy ONNX executor (``app/engine.py``).

Every operator implementation is compared against the reference interpreter
that ships with the ``onnx`` package; the full ResNet-18 graph is checked the
same way when the model file is available.
"""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from app.engine import GraphError, OnnxNumpyRuntime, conv2d, max_pool2d


def _model_with_single_node(
    op_type: str,
    x_shape: list[int],
    out_name: str,
    inputs: list[onnx.TensorProto],
    **attrs: object,
) -> onnx.ModelProto:
    node = helper.make_node(op_type, ["x", *[t.name for t in inputs]], ["y"], **attrs)
    graph = helper.make_graph(
        [node],
        "single",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, x_shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        inputs,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)


def _reference_output(model: onnx.ModelProto, x: np.ndarray) -> np.ndarray:
    return ReferenceEvaluator(model).run(None, {"x": x})[0]


# --------------------------------------------------------------------------- #
# Conv
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("x_shape", "w_shape", "attrs"),
    [
        ([1, 3, 8, 8], [4, 3, 3, 3], {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1]}),
        ([2, 3, 9, 9], [5, 3, 3, 3], {"kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1]}),
        ([1, 2, 10, 9], [3, 2, 3, 3], {"kernel_shape": [3, 3], "dilations": [2, 2], "pads": [2, 2, 2, 2]}),
        ([1, 4, 8, 8], [6, 2, 3, 3], {"kernel_shape": [3, 3], "group": 2, "pads": [1, 1, 1, 1]}),
        ([1, 2, 7, 11], [3, 2, 1, 5], {"kernel_shape": [1, 5], "pads": [0, 2, 0, 2]}),
        ([1, 2, 6, 6], [3, 2, 3, 3], {"kernel_shape": [3, 3], "pads": [0, 0, 0, 0]}),
    ],
)
def test_conv2d_matches_onnx_reference(x_shape, w_shape, attrs):
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal(w_shape).astype(np.float32), "w")
    b = numpy_helper.from_array(rng.standard_normal([w_shape[0]]).astype(np.float32), "b")
    model = _model_with_single_node("Conv", x_shape, "y", [w, b], **attrs)
    x = rng.standard_normal(x_shape).astype(np.float32)

    runtime = OnnxNumpyRuntime(model)
    ours = runtime.run({"x": x})["y"]
    theirs = _reference_output(model, x)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-5)


def test_conv2d_rejects_bad_group_configuration():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 3, 8, 8)).astype(np.float32)
    w = rng.standard_normal((4, 2, 3, 3)).astype(np.float32)
    with pytest.raises(GraphError):
        conv2d(x, w, group=2)


# --------------------------------------------------------------------------- #
# Pooling
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "attrs",
    [
        {"kernel_shape": [2, 2], "strides": [2, 2]},
        {"kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1]},
        {"kernel_shape": [2, 3], "strides": [1, 2], "pads": [0, 1, 1, 0]},
        {"kernel_shape": [3, 3], "strides": [1, 1], "dilations": [2, 2]},
    ],
)
def test_maxpool_matches_onnx_reference(attrs):
    rng = np.random.default_rng(1)
    x_shape = [1, 2, 9, 9]
    model = _model_with_single_node("MaxPool", x_shape, "y", [], **attrs)
    x = rng.standard_normal(x_shape).astype(np.float32)
    ours = OnnxNumpyRuntime(model).run({"x": x})["y"]
    np.testing.assert_allclose(ours, _reference_output(model, x))


def test_max_pool2d_handles_kernel_larger_than_input():
    x = np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)
    with pytest.raises(GraphError):
        max_pool2d(x, kernel=(3, 3), strides=(1, 1))


def test_unsupported_operator_is_rejected():
    graph = helper.make_graph(
        [helper.make_node("Sin", ["x"], ["y"])],
        "sin",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    with pytest.raises(GraphError, match="Sin"):
        OnnxNumpyRuntime(model)


# --------------------------------------------------------------------------- #
# Whole graphs
# --------------------------------------------------------------------------- #


def test_tiny_graph_matches_onnx_reference(tiny_onnx_path, tiny_runtime):
    model = onnx.load(tiny_onnx_path)
    rng = np.random.default_rng(7)
    for batch in (1, 3):
        x = rng.standard_normal((batch, 3, 8, 8)).astype(np.float32)
        ours = tiny_runtime.run({"pixel_values": x})["logits"]
        theirs = ReferenceEvaluator(model).run(None, {"pixel_values": x})[0]
        assert ours.shape == (batch, 10)
        np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-5)


def test_tiny_signature_is_described(tiny_runtime):
    sig = tiny_runtime.signature
    assert sig["inputs"] == [{"name": "pixel_values", "datatype": "FP32", "shape": [-1, 3, 8, 8]}]
    assert sig["outputs"] == [{"name": "logits", "datatype": "FP32", "shape": [-1, 10]}]


def test_batch_is_independent(tiny_runtime):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((3, 3, 8, 8)).astype(np.float32)
    batched = tiny_runtime.run({"pixel_values": x})["logits"]
    for i in range(3):
        single = tiny_runtime.run({"pixel_values": x[i : i + 1]})["logits"]
        np.testing.assert_allclose(batched[i], single[0], rtol=1e-5, atol=1e-5)


def test_missing_input_is_reported(tiny_runtime):
    with pytest.raises(GraphError, match="missing graph input"):
        tiny_runtime.run({})


def test_unknown_output_is_reported(tiny_runtime):
    x = np.zeros((1, 3, 8, 8), dtype=np.float32)
    with pytest.raises(GraphError, match="unknown graph outputs"):
        tiny_runtime.run({"pixel_values": x}, output_names=["nope"])


# --------------------------------------------------------------------------- #
# ResNet-18 itself
# --------------------------------------------------------------------------- #


@pytest.mark.real_model
def test_resnet18_matches_onnx_reference(real_model_path):
    model = onnx.load(real_model_path)
    runtime = OnnxNumpyRuntime(model)
    # The exported graph uses symbolic dimensions, so the runtime reports them
    # as -1; the concrete shape (3x224x224 -> 1000) is asserted against the
    # output of an actual run below.
    inputs = runtime.signature["inputs"]
    outputs = runtime.signature["outputs"]
    assert [(t["name"], t["datatype"]) for t in inputs] == [("pixel_values", "FP32")]
    assert [(t["name"], t["datatype"]) for t in outputs] == [("logits", "FP32")]
    assert all(d == -1 for d in inputs[0]["shape"]) and len(inputs[0]["shape"]) == 4
    assert outputs[0]["shape"][0] == -1 and outputs[0]["shape"][1] == 1000

    rng = np.random.default_rng(2024)
    x = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)
    ours = runtime.run({"pixel_values": x})["logits"]
    theirs = ReferenceEvaluator(model).run(None, {"pixel_values": x})[0]
    assert ours.shape == (1, 1000)
    np.testing.assert_allclose(ours, theirs, rtol=1e-4, atol=1e-4)
    assert int(ours.argmax()) == int(theirs.argmax())


@pytest.mark.real_model
def test_resnet18_batch_two_equals_two_single_runs(real_model_path):
    runtime = OnnxNumpyRuntime(real_model_path)
    rng = np.random.default_rng(11)
    x = rng.random((2, 3, 224, 224)).astype(np.float32)
    batched = runtime.run({"pixel_values": x})["logits"]
    first = runtime.run({"pixel_values": x[:1]})["logits"]
    second = runtime.run({"pixel_values": x[1:]})["logits"]
    np.testing.assert_allclose(batched[0], first[0], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(batched[1], second[0], rtol=1e-4, atol=1e-4)
