"""Tests for ``app/model_service.py``: card/graph consistency, error mapping, sanitising."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from app.engine import OnnxNumpyRuntime
from app.errors import BadRequest, NotFound, OIPError
from app.model_service import ModelCard, ModelService
from app.tensors import TensorSpec


def _zeros(shape) -> np.ndarray:
    return np.zeros(shape, dtype=np.float32)


def tiny_card(**overrides) -> ModelCard:
    values = {
        "name": "tiny",
        "version": "1",
        "platform": "onnx_onnxv1",
        "inputs": (TensorSpec("pixel_values", "FP32", (-1, 3, 8, 8)),),
        "outputs": (TensorSpec("logits", "FP32", (-1, 10)),),
    }
    values.update(overrides)
    return ModelCard(**values)


# --------------------------------------------------------------------------- #
# construction
# --------------------------------------------------------------------------- #


def test_service_accepts_a_consistent_card(tiny_onnx_path):
    service = ModelService(tiny_card(), OnnxNumpyRuntime(tiny_onnx_path), max_batch_size=4)
    assert service.metadata()["inputs"] == [{"name": "pixel_values", "datatype": "FP32", "shape": [-1, 3, 8, 8]}]


@pytest.mark.parametrize(
    "override",
    [
        {"inputs": (TensorSpec("not_the_input", "FP32", (-1, 3, 8, 8)),)},
        {"inputs": (TensorSpec("pixel_values", "FP64", (-1, 3, 8, 8)),)},
        {"inputs": (TensorSpec("pixel_values", "FP32", (3, 8, 8)),)},
        {"inputs": (TensorSpec("pixel_values", "FP32", (-1, 3, 16, 16)),)},
        {"inputs": (TensorSpec("pixel_values", "FP32", (-1, 4, 8, 8)),)},
        {"outputs": (TensorSpec("not_the_output", "FP32", (-1, 10)),)},
        {"outputs": (TensorSpec("logits", "FP32", (-1, 5)),)},
    ],
)
def test_service_rejects_a_card_that_contradicts_the_graph(tiny_onnx_path, override):
    card = tiny_card(**override)
    with pytest.raises(ValueError):
        ModelService(card, OnnxNumpyRuntime(tiny_onnx_path), max_batch_size=4)


def test_card_requires_inputs_and_outputs():
    with pytest.raises(ValueError):
        ModelCard.from_dict({"name": "m", "version": "1", "inputs": [], "outputs": []})


# --------------------------------------------------------------------------- #
# version checking
# --------------------------------------------------------------------------- #


def test_check_version(tiny_service):
    tiny_service.check_version("tiny", None)
    tiny_service.check_version("tiny", "1")
    with pytest.raises(NotFound):
        tiny_service.check_version("other", None)
    with pytest.raises(NotFound):
        tiny_service.check_version("tiny", "2")


# --------------------------------------------------------------------------- #
# lower level entry point used by gRPC
# --------------------------------------------------------------------------- #


def test_infer_from_arrays(tiny_service):
    arr = _zeros((2, 3, 8, 8))
    out = tiny_service.infer_from_arrays([("pixel_values", [2, 3, 8, 8], "FP32", arr)])
    assert out["logits"].shape == (2, 10)


@pytest.mark.parametrize(
    ("tensors", "message"),
    [
        ([("pixel_values", [1, 3, 8, 8], "FP64", _zeros((1, 3, 8, 8)))], "datatype"),
        ([("pixel_values", [1, 3, 9, 9], "FP32", _zeros((1, 3, 9, 9)))], "dimension 2"),
        ([("pixel_values", [1, 3, 8, 8], "FP32", _zeros(10))], "elements"),
        ([("nope", [1, 3, 8, 8], "FP32", _zeros((1, 3, 8, 8)))], "unknown input"),
        ([], "missing required input"),
        (
            [
                ("pixel_values", [1, 3, 8, 8], "FP32", _zeros((1, 3, 8, 8))),
                ("pixel_values", [1, 3, 8, 8], "FP32", _zeros((1, 3, 8, 8))),
            ],
            "more than once",
        ),
    ],
)
def test_infer_from_arrays_rejects_bad_tensors(tiny_service, tensors, message):
    with pytest.raises(OIPError, match=message) as info:
        tiny_service.infer_from_arrays(tensors)
    assert info.value.status_code == 400


def test_infer_from_arrays_requested_outputs(tiny_service):
    arr = _zeros((1, 3, 8, 8))
    out = tiny_service.infer_from_arrays([("pixel_values", [1, 3, 8, 8], "FP32", arr)], ["logits"])
    assert list(out) == ["logits"]
    with pytest.raises(BadRequest, match="unknown output"):
        tiny_service.infer_from_arrays([("pixel_values", [1, 3, 8, 8], "FP32", arr)], ["other"])


# --------------------------------------------------------------------------- #
# non-finite outputs are never returned
# --------------------------------------------------------------------------- #


def _overflow_model(path) -> str:
    """identity x2 -> output that becomes Inf for |x| > ~1.7e38."""
    graph = helper.make_graph(
        [helper.make_node("Mul", ["x", "scale"], ["y"])],
        "overflow",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 2])],
        [numpy_helper.from_array(np.array(3.0e38, dtype=np.float32), "scale")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, str(path))
    return str(path)


def test_non_finite_outputs_are_replaced_with_zero(tmp_path):
    path = _overflow_model(tmp_path / "overflow.onnx")
    card = ModelCard(
        name="overflow",
        version="1",
        platform="onnx_onnxv1",
        inputs=(TensorSpec("x", "FP32", (-1, 2)),),
        outputs=(TensorSpec("y", "FP32", (-1, 2)),),
    )
    service = ModelService(card, OnnxNumpyRuntime(path), max_batch_size=4)
    result = service.infer({"inputs": [{"name": "x", "datatype": "FP32", "shape": [1, 2], "data": [2.0, 1.0]}]})
    data = result["outputs"][0]["data"]
    assert all(np.isfinite(v) for v in data)


# --------------------------------------------------------------------------- #
# the shipped model card
# --------------------------------------------------------------------------- #


@pytest.mark.real_model
def test_shipped_model_card_matches_real_model(real_model_path):
    from app.config import Settings
    from app.main import build_service

    service = build_service(Settings.from_env())
    meta = service.metadata()
    assert meta["name"] == "resnet18"
    assert meta["platform"] == "onnx_onnxv1"
    assert meta["inputs"] == [{"name": "pixel_values", "datatype": "FP32", "shape": [-1, 3, 224, 224]}]
    assert meta["outputs"] == [{"name": "logits", "datatype": "FP32", "shape": [-1, 1000]}]
