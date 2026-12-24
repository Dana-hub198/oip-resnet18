"""Tensor decoding / validation helpers for the Open Inference Protocol (OIP).

Everything that touches untrusted request data lives here.  The functions are
deliberately strict but never raise anything except :class:`OIPError`, so the
HTTP and gRPC layers can turn *any* malformed request into a clean 4xx /
``INVALID_ARGUMENT`` instead of a 500.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import OIPError

__all__ = [
    "TensorSpec",
    "OIP_TO_NUMPY",
    "datatype_to_dtype",
    "validate_shape",
    "json_data_to_array",
    "decode_json_tensor",
    "decode_buffer",
    "finalize_array",
]

# OIP data type -> NumPy dtype (see "Tensor Data Types" in the OIP spec).
OIP_TO_NUMPY: dict[str, np.dtype] = {
    "BOOL": np.dtype(np.bool_),
    "UINT8": np.dtype(np.uint8),
    "UINT16": np.dtype(np.uint16),
    "UINT32": np.dtype(np.uint32),
    "UINT64": np.dtype(np.uint64),
    "INT8": np.dtype(np.int8),
    "INT16": np.dtype(np.int16),
    "INT32": np.dtype(np.int32),
    "INT64": np.dtype(np.int64),
    "FP16": np.dtype(np.float16),
    "FP32": np.dtype(np.float32),
    "FP64": np.dtype(np.float64),
    "BYTES": np.dtype(object),
}


@dataclass(frozen=True)
class TensorSpec:
    """Declared signature of a model input or output tensor."""

    name: str
    datatype: str
    shape: tuple[int, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "datatype": self.datatype, "shape": list(self.shape)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TensorSpec:
        if not isinstance(raw, Mapping):
            raise ValueError("tensor specification must be a JSON object")
        name = raw.get("name")
        datatype = raw.get("datatype")
        shape = raw.get("shape")
        if not isinstance(name, str) or not name:
            raise ValueError("tensor specification needs a non-empty 'name'")
        if datatype not in OIP_TO_NUMPY:
            raise ValueError(f"tensor {name!r} has an unsupported datatype {datatype!r}")
        if not isinstance(shape, (list, tuple)) or not all(
            isinstance(d, int) and not isinstance(d, bool) for d in shape
        ):
            raise ValueError(f"tensor {name!r} has an invalid 'shape' {shape!r}")
        for dim in shape:
            if dim == 0 or dim < -1:
                raise ValueError(f"tensor {name!r} has an invalid dimension {dim!r}")
        return cls(name=name, datatype=str(datatype), shape=tuple(int(d) for d in shape))


def datatype_to_dtype(datatype: Any) -> np.dtype:
    if not isinstance(datatype, str) or datatype not in OIP_TO_NUMPY:
        raise OIPError(f"unsupported datatype {datatype!r}; supported: {sorted(OIP_TO_NUMPY)}")
    if datatype == "BYTES":
        raise OIPError("datatype 'BYTES' is not supported by this model")
    return OIP_TO_NUMPY[datatype]


def validate_shape(
    spec: TensorSpec,
    shape: Any,
    *,
    max_batch_size: int | None,
    tensor_name: str | None = None,
) -> tuple[int, ...]:
    """Validate a request shape against the declared model signature.

    Dimensions declared as ``-1`` in the model signature are free; every other
    dimension must match exactly.  The first axis is treated as the batch
    dimension when it is declared dynamic, and is bounded by
    ``max_batch_size`` so that a single request cannot exhaust memory.
    """
    label = f"input tensor {tensor_name or spec.name!r}"
    if not isinstance(shape, (list, tuple)):
        raise OIPError(f"{label}: 'shape' must be an array of integers, got {type(shape).__name__}")
    if len(shape) != len(spec.shape):
        raise OIPError(
            f"{label}: expected a tensor of rank {len(spec.shape)} with shape {list(spec.shape)}, got shape {list(shape)!r}"
        )
    dims: list[int] = []
    for axis, (got, expected) in enumerate(zip(shape, spec.shape, strict=True)):
        if isinstance(got, bool) or not isinstance(got, (int, np.integer)):
            raise OIPError(f"{label}: shape dimension {axis} must be an integer, got {got!r}")
        got = int(got)
        if got < 1:
            raise OIPError(f"{label}: shape dimension {axis} must be >= 1, got {got}")
        if expected != -1 and got != expected:
            raise OIPError(
                f"{label}: shape dimension {axis} must be {expected} (declared shape {list(spec.shape)}), got {got}"
            )
        dims.append(got)
    if max_batch_size is not None and spec.shape and spec.shape[0] == -1 and dims[0] > max_batch_size:
        raise OIPError(f"{label}: batch size {dims[0]} exceeds the maximum allowed batch size of {max_batch_size}")
    return tuple(dims)


def json_data_to_array(data: Any, dtype: np.dtype, *, label: str = "'data'") -> np.ndarray:
    """Convert the ``data`` member of an OIP request into a flat NumPy array."""
    if isinstance(data, np.ndarray):
        arr = data
    elif isinstance(data, (list, tuple, int, float, bool)):
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                arr = np.asarray(data, dtype=dtype)
        except (TypeError, ValueError, OverflowError) as exc:
            raise OIPError(f"{label} cannot be interpreted as {dtype.name}: {exc}") from None
    else:
        raise OIPError(f"{label} must be a JSON array of numbers, got {type(data).__name__}")
    if arr.dtype == object:
        raise OIPError(f"{label} contains values that cannot be interpreted as {dtype.name}")
    if arr.dtype != dtype:
        try:
            arr = arr.astype(dtype, copy=False)
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            raise OIPError(f"{label} cannot be cast to {dtype.name}: {exc}") from None
    return np.ascontiguousarray(arr).ravel()


def finalize_array(
    spec: TensorSpec,
    dims: Sequence[int],
    arr: np.ndarray,
    *,
    tensor_name: str | None = None,
) -> np.ndarray:
    """Check element count / finiteness and return a properly shaped array."""
    label = f"input tensor {tensor_name or spec.name!r}"
    expected = math.prod(dims)
    if arr.size != expected:
        raise OIPError(f"{label}: shape {list(dims)} requires {expected} elements, got {arr.size}")
    if arr.dtype != OIP_TO_NUMPY[spec.datatype]:
        raise OIPError(f"{label}: datatype {spec.datatype} was declared but the payload has dtype {arr.dtype.name}")
    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
        raise OIPError(f"{label}: 'data' contains non-finite values (NaN or Infinity)")
    if spec.datatype == "BOOL":
        pass
    return arr.reshape(tuple(dims))


def decode_json_tensor(spec: TensorSpec, item: Mapping[str, Any], *, max_batch_size: int | None) -> np.ndarray:
    """Decode one entry of ``request["inputs"]``."""
    name = item.get("name")
    label = f"input tensor {name!r}"
    datatype = item.get("datatype")
    if datatype != spec.datatype:
        raise OIPError(
            f"{label}: datatype must be {spec.datatype!r} (as declared in the model metadata), got {datatype!r}"
        )
    dtype = datatype_to_dtype(datatype)
    dims = validate_shape(spec, item.get("shape"), max_batch_size=max_batch_size, tensor_name=str(name))
    if "data" not in item or item["data"] is None:
        raise OIPError(f"{label}: missing 'data' member")
    arr = json_data_to_array(item["data"], dtype, label=f"{label}: 'data'")
    return finalize_array(spec, dims, arr, tensor_name=str(name))


def decode_buffer(
    spec: TensorSpec,
    shape: Any,
    datatype: Any,
    raw: bytes | bytearray | memoryview,
    *,
    max_batch_size: int | None,
) -> np.ndarray:
    """Decode a tensor that arrived as raw little-endian bytes (gRPC path)."""
    if datatype != spec.datatype:
        raise OIPError(
            f"input tensor {spec.name!r}: datatype must be {spec.datatype!r} (as declared in the model metadata), got {datatype!r}"
        )
    dtype = datatype_to_dtype(datatype)
    dims = validate_shape(
        spec, list(shape) if not isinstance(shape, (list, tuple)) else shape, max_batch_size=max_batch_size
    )
    if len(raw) % dtype.itemsize != 0:
        raise OIPError(
            f"input tensor {spec.name!r}: raw content of {len(raw)} bytes is not a multiple of {dtype.itemsize} bytes ({dtype.name})"
        )
    arr = np.frombuffer(raw, dtype=dtype.newbyteorder("<"))
    return finalize_array(spec, dims, arr, tensor_name=spec.name)
