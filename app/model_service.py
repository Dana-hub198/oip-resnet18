"""Model card + inference service on top of the NumPy ONNX runtime."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .engine import GraphError, OnnxNumpyRuntime
from .errors import BadRequest, NotFound, NotReady, OIPError
from .tensors import (
    OIP_TO_NUMPY,
    TensorSpec,
    decode_json_tensor,
    finalize_array,
    validate_shape,
)

logger = logging.getLogger(__name__)

__all__ = ["ModelCard", "ModelService", "ServiceHolder"]


@dataclass(frozen=True)
class ModelCard:
    """Everything the server advertises about the served model."""

    name: str
    version: str
    platform: str
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    description: str = ""
    source: Mapping[str, Any] | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ModelCard:
        if not isinstance(raw, Mapping):
            raise ValueError("model card must be a JSON object")
        name = raw.get("name")
        version = raw.get("version")
        platform = raw.get("platform", "onnx_onnxv1")
        if not isinstance(name, str) or not name:
            raise ValueError("model card needs a non-empty 'name'")
        if not isinstance(version, str) or not version:
            raise ValueError("model card needs a non-empty 'version'")
        inputs = tuple(TensorSpec.from_dict(x) for x in raw.get("inputs", []))
        outputs = tuple(TensorSpec.from_dict(x) for x in raw.get("outputs", []))
        if not inputs or not outputs:
            raise ValueError("model card needs at least one input and one output tensor")
        return cls(
            name=name,
            version=str(version),
            platform=str(platform),
            inputs=inputs,
            outputs=outputs,
            description=str(raw.get("description", "")),
            source=raw.get("source"),
        )


class ModelService:
    """Thread-safe wrapper around :class:`OnnxNumpyRuntime`.

    ``infer()`` is synchronous and CPU bound; the HTTP/gRPC layers call it from
    a worker thread.
    """

    def __init__(
        self,
        card: ModelCard,
        runtime: OnnxNumpyRuntime,
        *,
        max_batch_size: int = 32,
        max_input_bytes: int | None = None,
    ) -> None:
        self.card = card
        self.runtime = runtime
        self.max_batch_size = int(max_batch_size)
        # Upper bound for a single decoded input tensor (defence in depth: the
        # shapes are already validated against the card).
        if max_input_bytes is None:
            max_elems = 1
            for spec in card.inputs:
                dims = [self.max_batch_size if d == -1 else d for d in spec.shape]
                max_elems = max(max_elems, math.prod(dims))
            max_input_bytes = max_elems * 4
        self.max_input_bytes = int(max_input_bytes)
        self._lock = threading.Lock()
        self._validate_card_against_graph()
        self._self_test()

    # ------------------------------------------------------------------ #
    # construction helpers
    # ------------------------------------------------------------------ #

    def _validate_card_against_graph(self) -> None:
        sig = self.runtime.signature
        graph_inputs = {t["name"]: t for t in sig["inputs"]}
        graph_outputs = {t["name"]: t for t in sig["outputs"]}
        for spec in self.card.inputs:
            graph = graph_inputs.get(spec.name)
            if graph is None:
                raise ValueError(
                    f"model card input {spec.name!r} is not an input of the ONNX graph {sorted(graph_inputs)}"
                )
            if graph["datatype"] != spec.datatype:
                raise ValueError(
                    f"model card declares {spec.datatype!r} for input {spec.name!r} but the graph says {graph['datatype']!r}"
                )
            self._check_rank(spec, graph, "input")
        for spec in self.card.outputs:
            graph = graph_outputs.get(spec.name)
            if graph is None:
                raise ValueError(
                    f"model card output {spec.name!r} is not an output of the ONNX graph {sorted(graph_outputs)}"
                )
            if graph["datatype"] != spec.datatype:
                raise ValueError(
                    f"model card declares {spec.datatype!r} for output {spec.name!r} but the graph says {graph['datatype']!r}"
                )
            self._check_rank(spec, graph, "output")

    @staticmethod
    def _check_rank(spec: TensorSpec, graph: Mapping[str, Any], kind: str) -> None:
        if len(spec.shape) != len(graph["shape"]):
            raise ValueError(
                f"model card declares rank {len(spec.shape)} for {kind} {spec.name!r}, graph has rank {len(graph['shape'])}"
            )
        for declared, actual in zip(spec.shape, graph["shape"], strict=True):
            if actual != -1 and declared != actual:
                raise ValueError(
                    f"model card declares shape {list(spec.shape)} for {kind} {spec.name!r}, graph has {graph['shape']}"
                )

    def _self_test(self) -> None:
        """Run one dummy inference so that /ready never reports a broken model."""
        feeds = {}
        for spec in self.card.inputs:
            dims = [1 if d == -1 else d for d in spec.shape]
            feeds[spec.name] = np.zeros(dims, dtype=OIP_TO_NUMPY[spec.datatype])
        result = self.runtime.run(feeds)
        for spec in self.card.outputs:
            arr = result[spec.name]
            if arr.ndim != len(spec.shape):
                raise ValueError(f"self-test: output {spec.name!r} has rank {arr.ndim}, card declares {spec.shape}")
            for declared, actual in zip(spec.shape, arr.shape, strict=True):
                if declared != -1 and declared != actual:
                    raise ValueError(
                        f"self-test: output {spec.name!r} has shape {list(arr.shape)}, card declares {list(spec.shape)}"
                    )

    # ------------------------------------------------------------------ #
    # metadata
    # ------------------------------------------------------------------ #

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.card.name,
            "versions": [self.card.version],
            "platform": self.card.platform,
            "inputs": [s.as_dict() for s in self.card.inputs],
            "outputs": [s.as_dict() for s in self.card.outputs],
        }

    def model_list_entry(self) -> dict[str, Any]:
        return {
            "name": self.card.name,
            "versions": [self.card.version],
            "platform": self.card.platform,
            "ready": True,
        }

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #

    def check_version(self, name: str, version: str | None) -> None:
        if name != self.card.name:
            raise NotFound(f"model {name!r} not found; the server serves {self.card.name!r}")
        if version is not None and str(version) != self.card.version:
            raise NotFound(f"model {name!r} has no version {version!r}; available versions: [{self.card.version!r}]")

    def infer(self, payload: Any) -> dict[str, Any]:
        """Run inference for a decoded JSON request body (OIP schema)."""
        if not isinstance(payload, Mapping):
            raise BadRequest("request body must be a JSON object")
        raw_inputs = payload.get("inputs")
        if raw_inputs is None:
            raise BadRequest("request body must contain an 'inputs' array")
        if not isinstance(raw_inputs, list) or not raw_inputs:
            raise BadRequest("'inputs' must be a non-empty array of input tensors")

        specs = {spec.name: spec for spec in self.card.inputs}
        feeds: dict[str, np.ndarray] = {}
        for item in raw_inputs:
            if not isinstance(item, Mapping):
                raise BadRequest("every element of 'inputs' must be a JSON object")
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise BadRequest("every input tensor needs a non-empty string 'name'")
            spec = specs.get(name)
            if spec is None:
                raise BadRequest(f"unknown input tensor {name!r}; this model expects {sorted(specs)}")
            if name in feeds:
                raise BadRequest(f"input tensor {name!r} is specified more than once")
            feeds[name] = decode_json_tensor(spec, item, max_batch_size=self.max_batch_size)

        missing = [name for name in specs if name not in feeds]
        if missing:
            raise BadRequest(f"missing required input tensor(s): {missing}")

        requested = self._requested_outputs(payload.get("outputs"))
        outputs = self._run(feeds, requested)
        return self._build_response(payload.get("id"), outputs)

    def infer_from_features(
        self,
        feature_id: str,
        datatype: str,
        shape: Sequence[int],
        values: Sequence[float],
        payload: Any,
    ) -> dict[str, Any]:
        """Run inference on a feature vector loaded from the feature store.

        The request body carries ``parameters.feature_id`` instead of
        ``inputs``; the vector comes from PostgreSQL (table ``features``) and
        is fed to the model's (single) input tensor.  Only the fields ``id``,
        ``outputs`` and ``parameters`` of the body are used.
        """
        if not isinstance(payload, Mapping):
            raise BadRequest("request body must be a JSON object")
        specs = list(self.card.inputs)
        if len(specs) != 1:
            raise BadRequest("feature-store inference needs a model with exactly one input tensor")
        spec = specs[0]
        if datatype != spec.datatype:
            raise BadRequest(
                f"feature {feature_id!r}: datatype must be {spec.datatype!r}, the feature store row has {datatype!r}"
            )
        dims = validate_shape(spec, list(shape), max_batch_size=self.max_batch_size, tensor_name=spec.name)
        arr = np.asarray(values, dtype=OIP_TO_NUMPY[spec.datatype]).ravel()
        feeds = {spec.name: finalize_array(spec, dims, arr, tensor_name=spec.name)}
        requested = self._requested_outputs(payload.get("outputs"))
        outputs = self._run(feeds, requested)
        response = self._build_response(payload.get("id"), outputs)
        parameters = payload.get("parameters")
        echoed = {str(k): v for k, v in parameters.items()} if isinstance(parameters, Mapping) else {}
        echoed["feature_source"] = "postgres"
        echoed["feature_id"] = feature_id
        response["parameters"] = echoed
        return response

    def _build_response(self, request_id: Any, outputs: Mapping[str, np.ndarray]) -> dict[str, Any]:
        response: dict[str, Any] = {
            "model_name": self.card.name,
            "model_version": self.card.version,
        }
        if request_id is not None:
            response["id"] = str(request_id)
        response["outputs"] = [
            {
                "name": name,
                "datatype": spec.datatype,
                "shape": [int(d) for d in outputs[name].shape],
                # Flattened, row-major, exactly prod(shape) elements - the
                # "linear order" form described by the specification.
                "data": outputs[name].ravel().tolist(),
            }
            for name, spec in ((s.name, s) for s in self.card.outputs)
            if name in outputs
        ]
        return response

    def _requested_outputs(self, raw_outputs: Any) -> list[str]:
        declared = {spec.name: spec for spec in self.card.outputs}
        if raw_outputs is None:
            return list(declared)
        if not isinstance(raw_outputs, list):
            raise BadRequest("'outputs' must be an array of output tensor descriptors")
        if not raw_outputs:
            return list(declared)
        requested: list[str] = []
        for item in raw_outputs:
            if not isinstance(item, Mapping):
                raise BadRequest("every element of 'outputs' must be a JSON object")
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise BadRequest("every requested output needs a non-empty string 'name'")
            if name not in declared:
                raise BadRequest(f"unknown output tensor {name!r}; this model produces {sorted(declared)}")
            if name not in requested:
                requested.append(name)
        return requested

    def _run(self, feeds: Mapping[str, np.ndarray], requested: Sequence[str]) -> dict[str, np.ndarray]:
        try:
            # Extreme (but valid) FP32 inputs can overflow; that is not an error,
            # and the warnings would only spam the log under fuzzing.
            with np.errstate(all="ignore"):
                raw = self.runtime.run(feeds, output_names=requested)
        except GraphError as exc:
            # Only reachable if a request passes validation but breaks a graph
            # invariant (e.g. a dynamic spatial size the network cannot take).
            raise BadRequest(str(exc)) from None
        except MemoryError:  # pragma: no cover - defensive
            raise OIPError("the request is too large to process", status_code=413) from None
        result: dict[str, np.ndarray] = {}
        for name in requested:
            arr = np.asarray(raw[name])
            if not np.isfinite(arr).all():  # never emit NaN/Inf: it is not valid JSON
                arr = np.nan_to_num(arr, copy=True, posinf=0.0, neginf=0.0)
            result[name] = arr
        return result

    # ------------------------------------------------------------------ #
    # helpers for the gRPC layer
    # ------------------------------------------------------------------ #

    def infer_from_arrays(
        self,
        tensors: Sequence[tuple[str, Sequence[int], str, np.ndarray]],
        requested_outputs: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Lower-level entry point: already decoded ``(name, shape, datatype, array)`` tuples."""
        specs = {spec.name: spec for spec in self.card.inputs}
        feeds: dict[str, np.ndarray] = {}
        for name, shape, datatype, arr in tensors:
            spec = specs.get(name)
            if spec is None:
                raise BadRequest(f"unknown input tensor {name!r}; this model expects {sorted(specs)}")
            if name in feeds:
                raise BadRequest(f"input tensor {name!r} is specified more than once")
            if datatype != spec.datatype:
                raise BadRequest(
                    f"input tensor {name!r}: datatype must be {spec.datatype!r} (as declared in the model metadata), got {datatype!r}"
                )
            dims = validate_shape(spec, list(shape), max_batch_size=self.max_batch_size, tensor_name=name)
            feeds[name] = finalize_array(spec, dims, np.ascontiguousarray(arr).ravel(), tensor_name=name)
        missing = [name for name in specs if name not in feeds]
        if missing:
            raise BadRequest(f"missing required input tensor(s): {missing}")
        requested = self._requested_outputs(
            [{"name": name} for name in requested_outputs] if requested_outputs else None
        )
        return self._run(feeds, requested)


class ServiceHolder:
    """Holds the :class:`ModelService` and loads it lazily.

    On Kubernetes the model file arrives on a PersistentVolume *after* the pod
    has started (a Job downloads it), so the server has to come up before the
    file exists: liveness answers immediately, readiness stays false until the
    model is loaded, and then flips to true without a restart.

    The holder exposes the same interface as :class:`ModelService`; every
    delegated call raises :class:`NotReady` (HTTP 503) while the model is not
    loaded yet.
    """

    def __init__(
        self,
        loader: Callable[[], ModelService] | None = None,
        *,
        service: ModelService | None = None,
        retry_interval: float = 1.0,
    ) -> None:
        if (loader is None) == (service is None):
            raise TypeError("ServiceHolder needs exactly one of loader= or service=")
        self._loader = loader
        self._service: ModelService | None = service
        self._retry_interval = retry_interval
        self._error: str | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ------------------------------------------------------------------ #
    # loading
    # ------------------------------------------------------------------ #

    def load(self) -> None:
        """First load attempt.  A missing model file starts the retry thread;
        any other failure (corrupt model, bad card) is raised immediately."""
        if self._loader is None:
            return
        try:
            self._service = self._loader()
        except FileNotFoundError as exc:
            self._error = str(exc)
            logger.info("model is not available yet (%s); waiting with retries", exc)
            self._thread = threading.Thread(target=self._watch, name="model-loader", daemon=True)
            self._thread.start()

    def _watch(self) -> None:
        while not self._stop.wait(self._retry_interval):
            try:
                self._service = self._loader()
            except FileNotFoundError as exc:
                self._error = str(exc)
                continue
            except Exception as exc:  # a file that is still being written / corrupt
                logger.exception("could not load the model; will retry")
                self._error = str(exc)
                continue
            logger.info("model loaded: %s", self._service.card.name)
            return

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #

    @property
    def loaded(self) -> bool:
        return self._service is not None

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def service(self) -> ModelService:
        if self._service is None:
            raise NotReady(f"model is not loaded yet: {self._error or 'waiting for the model file'}")
        return self._service

    # ------------------------------------------------------------------ #
    # ModelService interface (delegation)
    # ------------------------------------------------------------------ #

    @property
    def card(self) -> ModelCard:
        return self.service.card

    def metadata(self) -> dict[str, Any]:
        return self.service.metadata()

    def model_list_entry(self) -> dict[str, Any]:
        return self.service.model_list_entry()

    def check_version(self, name: str, version: str | None) -> None:
        self.service.check_version(name, version)

    def infer(self, payload: Any) -> dict[str, Any]:
        return self.service.infer(payload)

    def infer_from_features(
        self,
        feature_id: str,
        datatype: str,
        shape: Sequence[int],
        values: Sequence[float],
        payload: Any,
    ) -> dict[str, Any]:
        return self.service.infer_from_features(feature_id, datatype, shape, values, payload)

    def infer_from_arrays(
        self,
        tensors: Sequence[tuple[str, Sequence[int], str, np.ndarray]],
        requested_outputs: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        return self.service.infer_from_arrays(tensors, requested_outputs)
