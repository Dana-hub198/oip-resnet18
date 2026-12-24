"""Tests for the gRPC transport (``app/grpc_server.py``)."""

from __future__ import annotations

import asyncio
import contextlib

import grpc
import numpy as np
import pytest

from app.grpc_server import start_grpc_server
from app.protos import open_inference_grpc_pb2 as pb
from app.protos import open_inference_grpc_pb2_grpc as rpc

MODEL = "tiny"
TENSOR = "pixel_values"
_MAX_MSG = 8 * 1024 * 1024


@contextlib.asynccontextmanager
async def stub_for(service):
    server, port = await start_grpc_server(service, 0)
    channel = grpc.aio.insecure_channel(
        f"127.0.0.1:{port}",
        options=[
            ("grpc.max_send_message_length", _MAX_MSG),
            ("grpc.max_receive_message_length", _MAX_MSG),
        ],
    )
    try:
        yield rpc.GRPCInferenceServiceStub(channel)
    finally:
        await channel.close()
        await server.stop(0)


def run(coro):
    return asyncio.run(coro)


def arrays(batch: int = 1, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((batch, 3, 8, 8)).astype(np.float32)


def raw_infer(stub, arr: np.ndarray, **kwargs):
    request = pb.ModelInferRequest(model_name=MODEL, **kwargs)
    request.inputs.add(name=TENSOR, datatype="FP32", shape=list(arr.shape))
    request.raw_input_contents.append(arr.astype("<f4").tobytes())
    return stub.ModelInfer(request)


async def expect_rpc_error(coro, code: grpc.StatusCode) -> str:
    with pytest.raises(grpc.aio.AioRpcError) as info:
        await coro
    assert info.value.code() == code, info.value.details()
    return info.value.details()


# --------------------------------------------------------------------------- #
# health and metadata
# --------------------------------------------------------------------------- #


def test_grpc_health(tiny_service):
    async def scenario():
        async with stub_for(tiny_service) as stub:
            assert (await stub.ServerLive(pb.ServerLiveRequest())).live is True
            assert (await stub.ServerReady(pb.ServerReadyRequest())).ready is True

    run(scenario())


def test_grpc_server_metadata(tiny_service):
    async def scenario():
        async with stub_for(tiny_service) as stub:
            response = await stub.ServerMetadata(pb.ServerMetadataRequest())
            assert response.name and response.version
            assert list(response.extensions)

    run(scenario())


def test_grpc_model_ready(tiny_service):
    async def scenario():
        async with stub_for(tiny_service) as stub:
            assert (await stub.ModelReady(pb.ModelReadyRequest(name=MODEL))).ready is True
            assert (await stub.ModelReady(pb.ModelReadyRequest(name=MODEL, version="1"))).ready is True
            assert (await stub.ModelReady(pb.ModelReadyRequest(name="nope"))).ready is False
            assert (await stub.ModelReady(pb.ModelReadyRequest(name=MODEL, version="9"))).ready is False

    run(scenario())


def test_grpc_model_metadata(tiny_service):
    async def scenario():
        async with stub_for(tiny_service) as stub:
            response = await stub.ModelMetadata(pb.ModelMetadataRequest(name=MODEL))
            assert response.name == MODEL
            assert list(response.versions) == ["1"]
            assert response.platform == "onnx_onnxv1"
            assert [(t.name, t.datatype, list(t.shape)) for t in response.inputs] == [(TENSOR, "FP32", [-1, 3, 8, 8])]
            assert [(t.name, t.datatype, list(t.shape)) for t in response.outputs] == [("logits", "FP32", [-1, 10])]

    run(scenario())


def test_grpc_model_metadata_errors(tiny_service):
    async def scenario():
        async with stub_for(tiny_service) as stub:
            details = await expect_rpc_error(
                stub.ModelMetadata(pb.ModelMetadataRequest(name="nope")), grpc.StatusCode.NOT_FOUND
            )
            assert "not found" in details
            await expect_rpc_error(
                stub.ModelMetadata(pb.ModelMetadataRequest(name=MODEL, version="9")), grpc.StatusCode.NOT_FOUND
            )

    run(scenario())


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #


def test_grpc_infer_raw(tiny_service):
    async def scenario():
        async with stub_for(tiny_service) as stub:
            arr = arrays(2, seed=1)
            response = await raw_infer(stub, arr, id="abc")
            assert response.model_name == MODEL
            assert response.model_version == "1"
            assert response.id == "abc"
            assert len(response.outputs) == 1
            output = response.outputs[0]
            assert output.name == "logits"
            assert output.datatype == "FP32"
            assert list(output.shape) == [2, 10]
            assert len(response.raw_output_contents) == 1
            values = np.frombuffer(response.raw_output_contents[0], dtype="<f4")
            assert values.shape == (20,)
            assert np.isfinite(values).all()

    run(scenario())


def test_grpc_infer_typed_contents(tiny_service):
    async def scenario():
        async with stub_for(tiny_service) as stub:
            arr = arrays(1, seed=2)
            request = pb.ModelInferRequest(model_name=MODEL)
            tensor = request.inputs.add(name=TENSOR, datatype="FP32", shape=[1, 3, 8, 8])
            tensor.contents.fp32_contents.extend(arr.ravel().tolist())
            typed = await stub.ModelInfer(request)
            raw = await raw_infer(stub, arr)
            assert typed.raw_output_contents == raw.raw_output_contents

    run(scenario())


def test_grpc_infer_matches_rest(tiny_service):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.conftest import make_settings, payload_for

    arr = arrays(1, seed=3)
    with TestClient(create_app(make_settings(), tiny_service)) as client:
        rest = client.post(f"/v2/models/{MODEL}/infer", json=payload_for(tiny_service, seed=3)).json()
    rest_values = np.asarray(rest["outputs"][0]["data"], dtype=np.float32)

    async def scenario():
        async with stub_for(tiny_service) as stub:
            response = await raw_infer(stub, arr)
            return np.frombuffer(response.raw_output_contents[0], dtype="<f4")

    np.testing.assert_allclose(run(scenario()), rest_values, rtol=1e-6, atol=1e-6)


def test_grpc_infer_requested_outputs(tiny_service):
    async def scenario():
        async with stub_for(tiny_service) as stub:
            request = pb.ModelInferRequest(model_name=MODEL)
            request.inputs.add(name=TENSOR, datatype="FP32", shape=[1, 3, 8, 8])
            request.raw_input_contents.append(arrays(1).tobytes())
            request.outputs.add(name="logits")
            response = await stub.ModelInfer(request)
            assert [o.name for o in response.outputs] == ["logits"]

            request.outputs.add(name="unknown")
            await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.INVALID_ARGUMENT)

    run(scenario())


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #


def test_grpc_infer_error_cases(tiny_service):
    async def scenario():
        async with stub_for(tiny_service) as stub:
            await expect_rpc_error(stub.ModelInfer(pb.ModelInferRequest(model_name="nope")), grpc.StatusCode.NOT_FOUND)
            request = pb.ModelInferRequest(model_name=MODEL, model_version="9")
            await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.NOT_FOUND)

            # no inputs at all
            await expect_rpc_error(
                stub.ModelInfer(pb.ModelInferRequest(model_name=MODEL)), grpc.StatusCode.INVALID_ARGUMENT
            )

            # missing raw content
            request = pb.ModelInferRequest(model_name=MODEL)
            request.inputs.add(name=TENSOR, datatype="FP32", shape=[1, 3, 8, 8])
            details = await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.INVALID_ARGUMENT)
            assert "768 elements" in details or "0" in details

            # wrong datatype
            request = pb.ModelInferRequest(model_name=MODEL)
            request.inputs.add(name=TENSOR, datatype="INT64", shape=[1, 3, 8, 8])
            await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.INVALID_ARGUMENT)

            # wrong shape rank
            request = pb.ModelInferRequest(model_name=MODEL)
            request.inputs.add(name=TENSOR, datatype="FP32", shape=[3, 8, 8])
            request.raw_input_contents.append(arrays(1).tobytes())
            await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.INVALID_ARGUMENT)

            # wrong spatial size
            request = pb.ModelInferRequest(model_name=MODEL)
            request.inputs.add(name=TENSOR, datatype="FP32", shape=[1, 3, 9, 9])
            request.raw_input_contents.append(np.zeros((1, 3, 9, 9), dtype=np.float32).tobytes())
            await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.INVALID_ARGUMENT)

            # batch over the limit
            request = pb.ModelInferRequest(model_name=MODEL)
            request.inputs.add(name=TENSOR, datatype="FP32", shape=[5, 3, 8, 8])
            request.raw_input_contents.append(np.zeros((5, 3, 8, 8), dtype=np.float32).tobytes())
            await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.INVALID_ARGUMENT)

            # truncated raw content
            request = pb.ModelInferRequest(model_name=MODEL)
            request.inputs.add(name=TENSOR, datatype="FP32", shape=[1, 3, 8, 8])
            request.raw_input_contents.append(arrays(1).tobytes()[:-3])
            details = await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.INVALID_ARGUMENT)
            assert "multiple" in details

            # unknown input tensor
            request = pb.ModelInferRequest(model_name=MODEL)
            request.inputs.add(name="other", datatype="FP32", shape=[1, 3, 8, 8])
            request.raw_input_contents.append(arrays(1).tobytes())
            await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.INVALID_ARGUMENT)

            # more raw buffers than inputs
            request = pb.ModelInferRequest(model_name=MODEL)
            request.inputs.add(name=TENSOR, datatype="FP32", shape=[1, 3, 8, 8])
            request.raw_input_contents.append(arrays(1).tobytes())
            request.raw_input_contents.append(arrays(1).tobytes())
            details = await expect_rpc_error(stub.ModelInfer(request), grpc.StatusCode.INVALID_ARGUMENT)
            assert "raw_input_contents" in details

    run(scenario())
