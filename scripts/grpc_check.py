#!/usr/bin/env python3
"""Minimal gRPC client for the OIP inference service (needs only ``grpcio``).

It uses the stubs generated from ``proto/open_inference_grpc.proto`` rather
than a grpcio-tools build step, so it runs in CI jobs that only installed the
runtime dependency.  Also handy as a reference client:

    python scripts/grpc_check.py --host 127.0.0.1:5001 --model resnet18 --batch 2
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import sys
from pathlib import Path

import grpc

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.protos import open_inference_grpc_pb2 as pb  # noqa: E402
from app.protos import open_inference_grpc_pb2_grpc as rpc  # noqa: E402

FLOAT_TYPES = {"FP16", "FP32", "FP64", "BF16"}


def resolve_shape(shape: list[int], batch: int) -> list[int]:
    return [(batch if axis == 0 else 1) if dim == -1 else dim for axis, dim in enumerate(shape)]


def raw_tensor(shape: list[int], datatype: str, seed: int = 0) -> bytes:
    """Little-endian FP32 bytes, the layout required by the spec for FP32."""
    if datatype != "FP32":
        raise SystemExit(f"this helper only generates FP32 tensors, metadata declares {datatype}")
    rng = random.Random(seed)
    values = [rng.uniform(-1.0, 1.0) for _ in range(math.prod(shape))]
    return struct.pack(f"<{len(values)}f", *values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1:5001")
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    with grpc.insecure_channel(args.host, options=[("grpc.max_send_message_length", 64 << 20)]) as channel:
        stub = rpc.GRPCInferenceServiceStub(channel)

        live = stub.ServerLive(pb.ServerLiveRequest(), timeout=args.timeout)
        ready = stub.ServerReady(pb.ServerReadyRequest(), timeout=args.timeout)
        assert live.live and ready.ready, f"server not ready: live={live.live} ready={ready.ready}"

        meta = stub.ModelMetadata(pb.ModelMetadataRequest(name=args.model), timeout=args.timeout)
        print(f"model {meta.name} versions={list(meta.versions)} platform={meta.platform}")
        assert stub.ModelReady(pb.ModelReadyRequest(name=args.model), timeout=args.timeout).ready

        request = pb.ModelInferRequest(model_name=args.model, id="grpc-check")
        expected_batch = args.batch
        for spec in meta.inputs:
            shape = resolve_shape(list(spec.shape), args.batch)
            expected_batch = shape[0]
            request.inputs.add(name=spec.name, datatype=spec.datatype, shape=shape)
            request.raw_input_contents.append(raw_tensor(shape, spec.datatype))
        request.outputs.add(name=meta.outputs[0].name)

        response = stub.ModelInfer(request, timeout=args.timeout)
        assert response.model_name == args.model, response.model_name
        assert response.id == "grpc-check", response.id
        assert len(response.outputs) == 1 and len(response.raw_output_contents) == 1
        out = response.outputs[0]
        assert list(out.shape)[0] == expected_batch, out.shape
        count = math.prod(out.shape)
        assert len(response.raw_output_contents[0]) == count * 4, "wrong payload size"

        # error path: unknown model must be NOT_FOUND
        try:
            stub.ModelMetadata(pb.ModelMetadataRequest(name="no-such-model"), timeout=args.timeout)
            raise AssertionError("unknown model did not fail")
        except grpc.RpcError as exc:
            assert exc.code() == grpc.StatusCode.NOT_FOUND, exc.code()

        print(
            f"OK: gRPC infer batch={expected_batch} -> shape {list(out.shape)}, {count} floats; errors map to NOT_FOUND"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except grpc.RpcError as exc:  # pragma: no cover - CLI
        print(f"gRPC CHECK FAILED: {exc.code()} {exc.details()}", file=sys.stderr)
        sys.exit(1)
    except AssertionError as exc:  # pragma: no cover - CLI
        print(f"gRPC CHECK FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
