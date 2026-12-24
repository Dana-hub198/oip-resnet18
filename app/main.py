"""HTTP layer: a FastAPI application implementing the OIP REST API.

Implemented routes (``/v2`` is the canonical prefix of the specification,
``/v1`` mirrors it for clients that still use the older KServe path):

============================================  =========================================
``GET  /v2``                                  server metadata
``GET  /v2/health/live``                      server liveness probe
``GET  /v2/health/ready``                     server readiness probe
``GET  /v2/models``                           list of served models (discovery)
``GET  /v2/models/{m}``                       model metadata (input signature)
``GET  /v2/models/{m}/versions/{v}``          model metadata, explicit version
``GET  /v2/models/{m}/ready``                 model readiness probe
``POST /v2/models/{m}/infer``                 inference
``POST /v2/models/{m}/versions/{v}/infer``    inference, explicit version
``POST /v2/models/{m}:predict``               KServe-style alias of ``infer``
============================================  =========================================
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .config import Settings
from .engine import OnnxNumpyRuntime
from .errors import OIPError
from .limits import LoopSemaphores
from .model_service import ModelCard, ModelService

logger = logging.getLogger("oip.server")

#: Free-form extension identifiers advertised by ``GET /v2`` (the spec does not
#: define any standard ones yet, so these simply describe what the server does).
EXTENSIONS = ["model_repository", "model_repository(1)", "server", "health", "inference"]

__all__ = ["create_app", "build_service"]


def build_service(settings: Settings) -> ModelService:
    """Load the model card and the ONNX graph, and return a ready service."""
    with open(settings.model_card_path, encoding="utf-8") as fh:
        card = ModelCard.from_dict(json.load(fh))
    runtime = OnnxNumpyRuntime(settings.model_path)
    return ModelService(card, runtime, max_batch_size=settings.max_batch_size)


async def _read_body(request: Request, limit: int) -> bytes:
    """Read the request body, refusing anything larger than ``limit`` bytes."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length)
        except ValueError:
            raise OIPError("invalid Content-Length header") from None
        if declared > limit:
            raise OIPError(f"request body is too large: {declared} bytes exceeds the {limit}-byte limit", 413)
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise OIPError(f"request body is too large: more than {limit} bytes", 413)
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_json(body: bytes) -> Any:
    if not body.strip():
        raise OIPError("request body is empty; expected a JSON object")
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise OIPError(f"request body is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})") from None
    except (UnicodeDecodeError, RecursionError, ValueError) as exc:
        raise OIPError(f"request body is not valid JSON: {exc}") from None


def _run_json_request(service: ModelService, body: bytes) -> dict[str, Any]:
    payload = _parse_json(body)
    return service.infer(payload)


class BodyLimitMiddleware:
    """Buffer and size-limit request bodies before routing.

    Pure ASGI (no BaseHTTPMiddleware task overhead).  For every request that can
    carry a body this reads the payload up front and replays it to the
    application, which gives three properties the specification and ordinary
    clients care about:

    * a body over ``max_body_bytes`` is refused with 413 *before* JSON parsing
      (a declared Content-Length is checked without reading anything at all);
    * routes that reject a request early - unknown model (404), unknown route,
      wrong method (405) - still consume the body, so the connection is left in
      a clean state and a client that is still sending does not get a reset;
    * validation and routing see exactly the same bytes, whatever the transfer
      encoding (Content-Length or chunked).
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def _reject(self, send: Send, message: str) -> None:
        payload = json.dumps({"error": message}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode()),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        limit = self.max_body_bytes
        for name, value in scope.get("headers") or []:
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    break
                if declared > limit:
                    await self._reject(
                        send, f"request body is too large: {declared} bytes exceeds the {limit}-byte limit"
                    )
                    return
                break

        chunks: list[bytes] = []
        total = 0
        while True:
            message: Message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body") or b""
            total += len(chunk)
            if total > limit:
                await self._reject(send, f"request body is too large: more than {limit} bytes")
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break

        body = b"".join(chunks)
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay, send)


def create_app(settings: Settings | None = None, service: ModelService | None = None) -> FastAPI:
    """Application factory.  The model is loaded eagerly so that the very first
    health check already succeeds."""
    settings = settings or Settings.from_env()
    # Worker processes (uvicorn --workers) do not run __main__, so make sure
    # this process has a root log handler configured.
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if service is None:
        service = build_service(settings)
    semaphores = LoopSemaphores(settings.max_concurrency)
    grpc_state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if settings.grpc_enabled:
            try:
                from .grpc_server import start_grpc_server

                server, port = await start_grpc_server(
                    service,
                    settings.grpc_port,
                    server_name=settings.server_name,
                    limiter=semaphores,
                    max_message_bytes=max(settings.max_body_bytes, 32 * 1024 * 1024),
                )
                grpc_state["server"] = server
                logger.info("gRPC inference service listening on 0.0.0.0:%s", port)
            except Exception:  # pragma: no cover - gRPC is optional
                logger.exception("could not start the gRPC server; continuing with HTTP only")
        try:
            yield
        finally:
            server = grpc_state.pop("server", None)
            if server is not None:
                await server.stop(grace=1.0)

    app = FastAPI(
        title="oip-resnet18",
        description="ResNet-18 image classifier served over the Open Inference Protocol (OIP v2).",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(BodyLimitMiddleware, max_body_bytes=settings.max_body_bytes)
    app.state.settings = settings
    app.state.service = service

    # ------------------------------------------------------------------ #
    # error handling: every failure is the OIP error object {"error": ...}
    # ------------------------------------------------------------------ #

    @app.exception_handler(OIPError)
    async def _handle_oip_error(_: Request, exc: OIPError) -> JSONResponse:
        return JSONResponse({"error": exc.message}, status_code=exc.status_code)

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail, ensure_ascii=False)
        return JSONResponse({"error": detail}, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": f"invalid request: {exc.errors()}"}, status_code=400)

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
        logger.exception("unhandled error while serving %s %s", request.method, request.url.path)
        return JSONResponse({"error": "internal server error"}, status_code=500)

    # ------------------------------------------------------------------ #
    # discovery
    # ------------------------------------------------------------------ #

    @app.get("/", include_in_schema=False)
    async def index() -> dict[str, Any]:
        endpoints = [
            "GET /v2",
            "GET /v2/health/live",
            "GET /v2/health/ready",
            "GET /v2/models",
            "GET /v2/models/{model_name}",
            "GET /v2/models/{model_name}/versions/{version}",
            "GET /v2/models/{model_name}/ready",
            "POST /v2/models/{model_name}/infer",
            "POST /v2/models/{model_name}/versions/{version}/infer",
            "POST /v2/models/{model_name}:predict",
        ]
        if settings.grpc_enabled:
            endpoints.append(f"gRPC inference.GRPCInferenceService on port {settings.grpc_port}")
        return {
            "name": settings.server_name,
            "version": __version__,
            "protocol": "Open Inference Protocol (OIP) v2",
            "specification": "https://github.com/kserve/open-inference-protocol",
            "model": service.card.name,
            "model_version": service.card.version,
            "endpoints": endpoints,
        }

    # ------------------------------------------------------------------ #
    # server metadata / health
    # ------------------------------------------------------------------ #

    @app.get("/v2", tags=["server"])
    @app.get("/v2/", include_in_schema=False)
    @app.get("/v1", include_in_schema=False)
    @app.get("/v1/", include_in_schema=False)
    async def server_metadata() -> dict[str, Any]:
        return {"name": settings.server_name, "version": __version__, "extensions": EXTENSIONS}

    @app.get("/v2/health/live", tags=["health"])
    @app.get("/v1/health/live", include_in_schema=False)
    @app.get("/livez", include_in_schema=False)
    @app.get("/healthz", include_in_schema=False)
    async def server_live() -> dict[str, bool]:
        return {"live": True}

    @app.get("/v2/health/ready", tags=["health"])
    @app.get("/v1/health/ready", include_in_schema=False)
    @app.get("/readyz", include_in_schema=False)
    async def server_ready() -> JSONResponse:
        # The specification's "ready" payload uses the field name "live" (a
        # known typo); both keys are returned so either expectation holds.
        return JSONResponse({"live": True, "ready": True})

    # ------------------------------------------------------------------ #
    # models: discovery, metadata, readiness
    # ------------------------------------------------------------------ #

    @app.get("/v2/models", tags=["models"])
    @app.get("/v1/models", include_in_schema=False)
    async def list_models() -> dict[str, Any]:
        return {"models": [service.model_list_entry()]}

    @app.get("/v2/models/{model_name}", tags=["models"])
    @app.get("/v2/models/{model_name}/versions/{version}", tags=["models"])
    @app.get("/v1/models/{model_name}", include_in_schema=False)
    @app.get("/v1/models/{model_name}/versions/{version}", include_in_schema=False)
    async def model_metadata(model_name: str, version: str | None = None) -> dict[str, Any]:
        service.check_version(model_name, version)
        return service.metadata()

    @app.get("/v2/models/{model_name}/ready", tags=["models"])
    @app.get("/v2/models/{model_name}/versions/{version}/ready", tags=["models"])
    @app.get("/v1/models/{model_name}/ready", include_in_schema=False)
    @app.get("/v1/models/{model_name}/versions/{version}/ready", include_in_schema=False)
    async def model_ready(model_name: str, version: str | None = None) -> dict[str, Any]:
        service.check_version(model_name, version)
        return {"name": service.card.name, "ready": True}

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #

    @app.post("/v2/models/{model_name}/infer", tags=["inference"])
    @app.post("/v2/models/{model_name}/versions/{version}/infer", tags=["inference"])
    @app.post("/v2/models/{model_name}:predict", tags=["inference"])
    @app.post("/v2/models/{model_name}/versions/{version}:predict", tags=["inference"])
    @app.post("/v1/models/{model_name}/infer", include_in_schema=False)
    @app.post("/v1/models/{model_name}/versions/{version}/infer", include_in_schema=False)
    @app.post("/v1/models/{model_name}:predict", include_in_schema=False)
    @app.post("/v1/models/{model_name}/versions/{version}:predict", include_in_schema=False)
    async def infer(model_name: str, request: Request, version: str | None = None) -> JSONResponse:
        service.check_version(model_name, version)
        body = await _read_body(request, settings.max_body_bytes)
        # JSON parsing is CPU-bound as well (a batch-1 request is ~1-3 MB of
        # text), so it runs in the worker thread together with the inference —
        # the event loop stays free for health checks and other requests.
        async with semaphores.get():
            result = await run_in_threadpool(_run_json_request, service, body)
        return JSONResponse(result)

    return app
