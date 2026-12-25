"""gRPC transport implementing the OIP ``inference.GRPCInferenceService``.

The proto file is the official one from the Open Inference Protocol
repository (``specification/protocol/open_inference_grpc.proto``) and the
generated stubs live in ``app/protos``.

Supported RPCs: ``ServerLive``, ``ServerReady``, ``ServerMetadata``,
``ModelReady``, ``ModelMetadata`` and ``ModelInfer`` (raw or typed tensor
contents).  These are all the RPCs defined by the OIP proto.
"""

from __future__ import annotations

import asyncio
import logging

import grpc
import numpy as np

from . import __version__
from .errors import BadRequest, OIPError
from .limits import LoopSemaphores
from .main import EXTENSIONS
from .model_service import ModelService
from .protos import open_inference_grpc_pb2 as pb
from .protos import open_inference_grpc_pb2_grpc as pb_grpc
from .tensors import OIP_TO_NUMPY, datatype_to_dtype

logger = logging.getLogger("oip.grpc")

__all__ = ["InferenceServicer", "start_grpc_server"]

_CONTENT_FIELDS = (
    "fp32_contents",
    "fp64_contents",
    "int64_contents",
    "int_contents",
    "uint_contents",
    "uint64_contents",
    "bool_contents",
    "bytes_contents",
)


def _status_for(exc: OIPError) -> grpc.StatusCode:
    if exc.status_code == 404:
        return grpc.StatusCode.NOT_FOUND
    if exc.status_code == 413:
        return grpc.StatusCode.RESOURCE_EXHAUSTED
    if exc.status_code == 503:
        return grpc.StatusCode.UNAVAILABLE
    return grpc.StatusCode.INVALID_ARGUMENT


def _contents_to_array(contents: pb.InferTensorContents, dtype: np.dtype) -> np.ndarray:
    """Decode the typed repeated fields of ``InferTensorContents``."""
    for field in _CONTENT_FIELDS:
        values = getattr(contents, field)
        if len(values):
            if field == "bytes_contents":
                return np.asarray(values, dtype=object)
            return np.asarray(values, dtype=dtype)
    return np.empty(0, dtype=dtype)


class InferenceServicer(pb_grpc.GRPCInferenceServiceServicer):
    def __init__(
        self,
        service: ModelService,
        server_name: str = "oip-resnet18",
        limiter: LoopSemaphores | None = None,
        server_version: str = __version__,
    ) -> None:
        self._service = service
        self._server_name = server_name
        self._server_version = server_version
        self._limiter = limiter

    # -- health / metadata ------------------------------------------------ #

    async def ServerLive(self, request, context) -> pb.ServerLiveResponse:
        return pb.ServerLiveResponse(live=True)

    async def ServerReady(self, request, context) -> pb.ServerReadyResponse:
        # False while the model is not loaded yet (ServiceHolder.loaded).
        return pb.ServerReadyResponse(ready=getattr(self._service, "loaded", True))

    async def ModelReady(self, request, context) -> pb.ModelReadyResponse:
        try:
            card = self._service.card
        except OIPError:
            return pb.ModelReadyResponse(ready=False)
        ready = request.name == card.name and (not request.version or request.version == card.version)
        return pb.ModelReadyResponse(ready=ready)

    async def ServerMetadata(self, request, context) -> pb.ServerMetadataResponse:
        return pb.ServerMetadataResponse(
            name=self._server_name, version=self._server_version, extensions=list(EXTENSIONS)
        )

    async def ModelMetadata(self, request, context) -> pb.ModelMetadataResponse:
        try:
            self._service.check_version(request.name, request.version or None)
        except OIPError as exc:
            await context.abort(_status_for(exc), exc.message)
            raise  # pragma: no cover - context.abort never returns
        meta = self._service.metadata()

        def tensor(item: dict) -> pb.ModelMetadataResponse.TensorMetadata:
            return pb.ModelMetadataResponse.TensorMetadata(
                name=item["name"], datatype=item["datatype"], shape=list(item["shape"])
            )

        return pb.ModelMetadataResponse(
            name=meta["name"],
            versions=list(meta["versions"]),
            platform=meta["platform"],
            inputs=[tensor(t) for t in meta["inputs"]],
            outputs=[tensor(t) for t in meta["outputs"]],
        )

    # -- inference --------------------------------------------------------- #

    def _decode_inputs(self, request: pb.ModelInferRequest) -> list[tuple[str, list[int], str, np.ndarray]]:
        raw = list(request.raw_input_contents)
        if raw and len(raw) != len(request.inputs):
            raise BadRequest(
                f"raw_input_contents has {len(raw)} entries but the request carries {len(request.inputs)} inputs"
            )
        tensors: list[tuple[str, list[int], str, np.ndarray]] = []
        for index, item in enumerate(request.inputs):
            dtype = datatype_to_dtype(item.datatype)
            if raw:
                buf = raw[index]
                if len(buf) % dtype.itemsize != 0:
                    raise BadRequest(
                        f"input tensor {item.name!r}: raw content of {len(buf)} bytes is not a multiple of "
                        f"{dtype.itemsize} bytes ({dtype.name})"
                    )
                array = np.frombuffer(buf, dtype=dtype.newbyteorder("<"))
            else:
                array = _contents_to_array(item.contents, dtype)
            tensors.append((item.name, [int(d) for d in item.shape], item.datatype, array))
        return tensors

    async def ModelInfer(self, request: pb.ModelInferRequest, context) -> pb.ModelInferResponse:
        service = self._service
        try:
            service.check_version(request.model_name, request.model_version or None)
            tensors = self._decode_inputs(request)
            requested = [output.name for output in request.outputs] or None
            if self._limiter is not None:
                async with self._limiter.get():
                    outputs = await asyncio.to_thread(service.infer_from_arrays, tensors, requested)
            else:
                outputs = await asyncio.to_thread(service.infer_from_arrays, tensors, requested)
        except OIPError as exc:
            await context.abort(_status_for(exc), exc.message)
            raise  # pragma: no cover - context.abort never returns
        except Exception:  # pragma: no cover - defensive
            logger.exception("unhandled error in ModelInfer")
            await context.abort(grpc.StatusCode.INTERNAL, "internal server error")
            raise

        response = pb.ModelInferResponse(
            model_name=service.card.name, model_version=service.card.version, id=request.id
        )
        specs = {spec.name: spec for spec in service.card.outputs}
        for name, array in outputs.items():
            spec = specs[name]
            response.outputs.add(name=name, datatype=spec.datatype, shape=[int(d) for d in array.shape])
            dtype = OIP_TO_NUMPY[spec.datatype]
            response.raw_output_contents.append(
                np.ascontiguousarray(array, dtype=dtype).astype(dtype.newbyteorder("<"), copy=False).tobytes()
            )
        return response


async def start_grpc_server(
    service: ModelService,
    port: int = 5001,
    *,
    server_name: str = "oip-resnet18",
    server_version: str = __version__,
    limiter: LoopSemaphores | None = None,
    max_message_bytes: int = 32 * 1024 * 1024,
) -> tuple[grpc.aio.Server, int]:
    """Create and start the gRPC server.  Returns ``(server, bound_port)``.

    ``port=0`` asks the OS for an ephemeral port (used by the tests).
    """
    server = grpc.aio.server(
        options=[
            ("grpc.so_reuseport", 1),
            ("grpc.max_receive_message_length", max_message_bytes),
            ("grpc.max_send_message_length", max_message_bytes),
        ]
    )
    servicer = InferenceServicer(service, server_name, limiter, server_version)
    pb_grpc.add_GRPCInferenceServiceServicer_to_server(servicer, server)
    bound = server.add_insecure_port(f"0.0.0.0:{port}")
    if bound == 0:
        raise RuntimeError(f"could not bind the gRPC server to port {port}")
    await server.start()
    logger.info("gRPC inference service started on port %d", bound)
    return server, bound
