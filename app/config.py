"""Runtime configuration (environment variables with sensible defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Settings"]

_REPO_ROOT = Path(__file__).resolve().parent.parent

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"environment variable {name} must be an integer, got {raw!r}") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"environment variable {name} must be >= {minimum}, got {value}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ValueError(f"environment variable {name} must be a boolean, got {raw!r}")


def _default_model_path() -> str:
    candidates = [Path("/models/model.onnx"), _REPO_ROOT / "models" / "model.onnx"]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return str(candidates[0])


@dataclass(frozen=True)
class Settings:
    """All tunables of the server.  Everything can be set through env vars."""

    model_card_path: str
    model_path: str
    max_batch_size: int
    max_body_bytes: int
    max_concurrency: int
    grpc_enabled: bool
    grpc_port: int
    http_port: int
    log_level: str
    workers: int = 1
    access_log: bool = True
    server_name: str = "oip-resnet18"
    server_version: str = "1.0.0"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            model_card_path=_env_str("MODEL_CARD", str(_REPO_ROOT / "config" / "model_card.json")),
            model_path=_env_str("MODEL_PATH", _default_model_path()),
            max_batch_size=_env_int("MAX_BATCH_SIZE", 32, minimum=1),
            max_body_bytes=_env_int("MAX_BODY_BYTES", 32 * 1024 * 1024, minimum=1024),
            max_concurrency=_env_int("MAX_CONCURRENCY", 2, minimum=1),
            grpc_enabled=_env_bool("GRPC_ENABLED", True),
            grpc_port=_env_int("GRPC_PORT", 5001, minimum=0),
            http_port=_env_int("HTTP_PORT", 8080, minimum=0),
            log_level=_env_str("LOG_LEVEL", "info"),
            # One HTTP/gRPC worker process per core, capped at 4.  Each worker
            # loads its own copy of the (45 MB) model, so 4 workers cost well
            # under 1 GB of RAM in total.
            workers=_env_int("WEB_CONCURRENCY", min(4, os.cpu_count() or 1), minimum=1),
            access_log=_env_bool("ACCESS_LOG", False),
        )
