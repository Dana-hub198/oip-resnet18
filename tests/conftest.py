"""Shared pytest fixtures.

Most tests run against a tiny synthetic ONNX network (a couple of Conv / Pool
/ Gemm layers, ~2 KB, built on the fly) so the suite takes seconds and needs no
downloads.  Tests marked ``real_model`` additionally exercise the actual
ResNet-18 file at ``models/model.onnx`` when it is present (the CI pipeline
downloads it before running pytest; see scripts/download_model.sh).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.engine import OnnxNumpyRuntime  # noqa: E402
from app.main import create_app  # noqa: E402
from app.model_service import ModelCard, ModelService  # noqa: E402
from app.tensors import TensorSpec  # noqa: E402

TINY_INPUT = "pixel_values"
TINY_OUTPUT = "logits"
TINY_IN_SHAPE = (-1, 3, 8, 8)
TINY_OUT_SHAPE = (-1, 10)
TINY_MAX_BATCH = 4


# --------------------------------------------------------------------------- #
# synthetic model
# --------------------------------------------------------------------------- #


def build_tiny_onnx(path: Path) -> str:
    """Build a small ONNX classifier with a residual connection.

    ``pixel_values [batch,3,8,8] -> Conv -> Relu -> MaxPool -> Conv -> Add(pool)
    -> Relu -> GlobalAveragePool -> Flatten -> Gemm -> logits [batch,10]``
    """
    rng = np.random.default_rng(42)

    def init(name: str, shape: list[int]) -> onnx.TensorProto:
        return numpy_helper.from_array((rng.standard_normal(shape) * 0.4).astype(np.float32), name)

    nodes = [
        helper.make_node("Conv", ["pixel_values", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Conv", ["p1", "w2", "b2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Add", ["c2", "p1"], ["a1"]),
        helper.make_node("Relu", ["a1"], ["r2"]),
        helper.make_node("GlobalAveragePool", ["r2"], ["g1"]),
        helper.make_node("Flatten", ["g1"], ["f1"], axis=1),
        helper.make_node("Gemm", ["f1", "w3", "b3"], ["logits"], transB=1),
    ]
    initializers = [
        init("w1", [4, 3, 3, 3]),
        init("b1", [4]),
        init("w2", [4, 4, 3, 3]),
        init("b2", [4]),
        init("w3", [10, 4]),
        init("b3", [10]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny-resnet",
        [helper.make_tensor_value_info(TINY_INPUT, TensorProto.FLOAT, ["batch", 3, 8, 8])],
        [helper.make_tensor_value_info(TINY_OUTPUT, TensorProto.FLOAT, ["batch", 10])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return str(path)


@pytest.fixture(scope="session")
def tiny_onnx_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    return build_tiny_onnx(tmp_path_factory.mktemp("tiny_model") / "tiny.onnx")


@pytest.fixture(scope="session")
def tiny_card() -> ModelCard:
    return ModelCard(
        name="tiny",
        version="1",
        platform="onnx_onnxv1",
        inputs=(TensorSpec(TINY_INPUT, "FP32", TINY_IN_SHAPE),),
        outputs=(TensorSpec(TINY_OUTPUT, "FP32", TINY_OUT_SHAPE),),
    )


@pytest.fixture(scope="session")
def tiny_runtime(tiny_onnx_path: str) -> OnnxNumpyRuntime:
    return OnnxNumpyRuntime(tiny_onnx_path)


@pytest.fixture(scope="session")
def tiny_service(tiny_onnx_path: str, tiny_card: ModelCard) -> ModelService:
    return ModelService(tiny_card, OnnxNumpyRuntime(tiny_onnx_path), max_batch_size=TINY_MAX_BATCH)


# --------------------------------------------------------------------------- #
# application / HTTP client
# --------------------------------------------------------------------------- #


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "model_card_path": str(ROOT / "config" / "model_card.json"),
        "model_path": str(ROOT / "models" / "model.onnx"),
        "max_batch_size": TINY_MAX_BATCH,
        "max_body_bytes": 200_000,
        "max_concurrency": 2,
        "grpc_enabled": False,
        "grpc_port": 0,
        "http_port": 0,
        "log_level": "warning",
        "access_log": False,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


@pytest.fixture(scope="session")
def client(tiny_service: ModelService) -> TestClient:
    app = create_app(make_settings(), tiny_service)
    with TestClient(app) as test_client:
        yield test_client


def payload_for(
    service: ModelService,
    batch: int = 1,
    seed: int = 0,
    *,
    nested: bool = False,
) -> dict:
    """A valid OIP inference request for the service's (single) input tensor."""
    spec = service.card.inputs[0]
    dims = [batch if d == -1 else d for d in spec.shape]
    rng = np.random.default_rng(seed)
    arr = rng.random(dims).astype(np.float32)
    data = arr.tolist() if nested else arr.ravel().tolist()
    return {"inputs": [{"name": spec.name, "datatype": spec.datatype, "shape": dims, "data": data}]}


@pytest.fixture
def make_payload(tiny_service: ModelService):
    def _make(batch: int = 1, seed: int = 0, **kwargs: object) -> dict:
        return payload_for(tiny_service, batch, seed, **kwargs)

    return _make


# --------------------------------------------------------------------------- #
# the real model
# --------------------------------------------------------------------------- #

REAL_MODEL_PATH = ROOT / "models" / "model.onnx"


@pytest.fixture(scope="session")
def real_model_path() -> str:
    if not REAL_MODEL_PATH.is_file():
        pytest.skip("models/model.onnx is missing - run scripts/download_model.sh first")
    return str(REAL_MODEL_PATH)
