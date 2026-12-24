"""``python -m app`` entry point.

Runs the FastAPI application with uvicorn.  The gRPC service is started from
the application's lifespan hook (see ``app/main.py``), so one process serves
both transports:

    HTTP  :8080  (OIP REST, plus /docs and /openapi.json)
    gRPC  :5001  (inference.GRPCInferenceService, set GRPC_ENABLED=0 to disable)
"""

from __future__ import annotations

import logging

import uvicorn

from .config import Settings


def main() -> None:
    settings = Settings.from_env()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # ``create_app`` is passed as a factory string so that uvicorn can run one
    # process per core (WEB_CONCURRENCY).  Every worker serves both HTTP and
    # gRPC; the gRPC port is shared via SO_REUSEPORT.
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host="0.0.0.0",
        port=settings.http_port,
        workers=settings.workers,
        log_level=settings.log_level.lower(),
        access_log=settings.access_log,
        server_header=False,
        proxy_headers=False,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
