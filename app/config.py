"""Runtime configuration (environment variables with sensible defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import __version__

__all__ = ["Settings"]

_REPO_ROOT = Path(__file__).resolve().parent.parent

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_optional(name: str) -> str | None:
    """Like :func:`_env_str`, but ``None`` when the variable is not set."""
    value = os.environ.get(name)
    return value if value not in (None, "") else None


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


def _cgroup_cpu_limit() -> float | None:
    """CPU limit set by the container runtime (``docker --cpus``), if any.

    ``os.cpu_count()`` ignores cgroup quotas: on a 16-core host a container
    limited to one CPU still sees 16, and the server would start 4 worker
    processes - each loading its own copy of the model - on a single core.
    """
    try:  # cgroup v2: "200000 100000" (quota period) or "max 100000"
        with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as fh:
            quota, period = fh.read().split()[:2]
        if quota != "max":
            return int(quota) / int(period)
        return None
    except (OSError, ValueError):
        pass
    try:  # cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="ascii") as fh:
            quota = int(fh.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="ascii") as fh:
            period = int(fh.read())
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def _cgroup_memory_limit() -> int | None:
    """Memory limit set by the container runtime (``docker --memory``), in bytes."""
    try:  # cgroup v2
        with open("/sys/fs/cgroup/memory.max", encoding="ascii") as fh:
            value = fh.read().strip()
        if value != "max":
            return int(value)
        return None
    except (OSError, ValueError):
        pass
    try:  # cgroup v1: reports a huge number (unlimited) when no limit is set
        with open("/sys/fs/cgroup/memory/memory.limit_in_bytes", encoding="ascii") as fh:
            value = int(fh.read().strip())
        if 0 < value < (1 << 60):
            return value
    except (OSError, ValueError):
        pass
    return None


# Resident memory of one worker process with the model loaded, measured with
# WEB_CONCURRENCY=4: ~185 MB per worker.  Used only to keep the default worker
# count inside a container memory limit.
_WORKER_RSS_BYTES = 256 * 1024 * 1024


def _default_workers() -> int:
    """One worker per usable core, capped at 4, and never more than the
    container's memory limit can hold.

    Respects the cgroup CPU quota and the CPU affinity mask when the platform
    provides them.  Each worker loads its own copy of the model (~185 MB RSS),
    so a container limited to e.g. 512 MB gets a single worker instead of four.
    """
    limit = _cgroup_cpu_limit()
    if limit is not None:
        available = int(limit)
    else:
        try:
            available = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            available = os.cpu_count() or 1
    workers = max(1, min(4, available))

    memory = _cgroup_memory_limit()
    if memory is not None:
        workers = max(1, min(workers, int(memory * 0.75 // _WORKER_RSS_BYTES)))
    return workers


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
    server_version: str = __version__
    # Overrides of the model card (MODEL_NAME / MODEL_VERSION).  ``None`` keeps
    # whatever the card says.  MODEL_NAME is what the server advertises in the
    # model metadata and expects in ``/v2/models/<name>`` URLs.
    model_name: str | None = None
    model_version: str | None = None
    # Feature store (PostgreSQL) used by the optional ``parameters.feature_id``
    # inference path.  Credentials come from the Secret ``inference-db``.
    db_host: str = ""
    db_port: int = 5432
    db_name: str = ""
    db_user: str = ""
    db_password: str = ""
    db_table: str = "features"
    db_connect_timeout: int = 3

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
            # One HTTP/gRPC worker process per usable core (cgroup quota and
            # CPU affinity are respected), capped at 4.  Each worker loads its
            # own copy of the (45 MB) model, so 4 workers cost well under 1 GB
            # of RAM in total; a container limited to one CPU gets one worker.
            workers=_env_int("WEB_CONCURRENCY", _default_workers(), minimum=1),
            access_log=_env_bool("ACCESS_LOG", False),
            server_name=_env_str("SERVER_NAME", "oip-resnet18"),
            server_version=_env_str("SERVER_VERSION", __version__),
            model_name=_env_optional("MODEL_NAME"),
            model_version=_env_optional("MODEL_VERSION"),
            db_host=_env_str("DB_HOST", ""),
            db_port=_env_int("DB_PORT", 5432, minimum=1),
            db_name=_env_str("DB_NAME", _env_str("POSTGRES_DB", "")),
            db_user=_env_str("DB_USER", _env_str("POSTGRES_USER", "")),
            db_password=_env_str("DB_PASSWORD", _env_str("POSTGRES_PASSWORD", "")),
            db_table=_env_str("DB_TABLE", "features"),
            db_connect_timeout=_env_int("DB_CONNECT_TIMEOUT", 3, minimum=1),
        )
