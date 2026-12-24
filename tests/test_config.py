"""Container-aware defaults in ``app.config``.

``os.cpu_count()`` reports the host's cores even inside a container limited to
one CPU, and each uvicorn worker loads its own copy of the model (~185 MB
RSS).  The default worker count therefore follows the cgroup CPU quota, the
CPU affinity mask and the cgroup memory limit.
"""

from __future__ import annotations

import pytest

from app import config as cfg
from app.config import Settings

# The real readers, captured before the autouse fixture below replaces them.
_REAL_CPU_LIMIT = cfg._cgroup_cpu_limit
_REAL_MEMORY_LIMIT = cfg._cgroup_memory_limit


@pytest.fixture(autouse=True)
def no_cgroup_limits(monkeypatch):
    """Pretend the tests run outside a limited container by default."""
    monkeypatch.setattr(cfg, "_cgroup_cpu_limit", lambda: None)
    monkeypatch.setattr(cfg, "_cgroup_memory_limit", lambda: None)


@pytest.fixture
def real_cgroup_readers(monkeypatch):
    """Undo ``no_cgroup_limits`` for the tests of the readers themselves."""
    monkeypatch.setattr(cfg, "_cgroup_cpu_limit", _REAL_CPU_LIMIT)
    monkeypatch.setattr(cfg, "_cgroup_memory_limit", _REAL_MEMORY_LIMIT)


# --------------------------------------------------------------------------- #
# worker count
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("cpus", "memory_gb", "expected"),
    [
        (1.0, None, 1),
        (2.5, None, 2),
        (64.0, None, 4),
        (32.0, 0.5, 1),  # 512 MB cannot hold four ~185 MB workers
        (32.0, 1.0, 3),
        (8.0, 8.0, 4),
        (2.0, 0.25, 1),
    ],
)
def test_default_workers_respects_container_limits(monkeypatch, cpus, memory_gb, expected):
    monkeypatch.setattr(cfg, "_cgroup_cpu_limit", lambda: cpus)
    monkeypatch.setattr(cfg, "_cgroup_memory_limit", lambda: None if memory_gb is None else int(memory_gb * 2**30))
    assert cfg._default_workers() == expected


def test_default_workers_uses_cpu_affinity_without_quota(monkeypatch):
    monkeypatch.setattr(cfg.os, "sched_getaffinity", lambda pid: {0, 1, 2})
    assert cfg._default_workers() == 3
    monkeypatch.setattr(cfg.os, "sched_getaffinity", lambda pid: {0})
    assert cfg._default_workers() == 1


def test_default_workers_without_any_limits(monkeypatch):
    monkeypatch.setattr(cfg.os, "sched_getaffinity", lambda pid: set(range(64)))
    assert cfg._default_workers() == 4


# --------------------------------------------------------------------------- #
# reading the cgroup files
# --------------------------------------------------------------------------- #


def _fake_open(monkeypatch, files: dict[str, str]):
    import builtins

    real_open = builtins.open

    def only_fake(path, *args, **kwargs):
        if str(path) in files:
            import io

            return io.StringIO(files[str(path)])
        if str(path).startswith("/sys/fs/cgroup/"):
            raise FileNotFoundError(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", only_fake)


def test_cgroup_cpu_limit_reads_cpu_max(monkeypatch, real_cgroup_readers):
    _fake_open(monkeypatch, {"/sys/fs/cgroup/cpu.max": "200000 100000\n"})
    assert cfg._cgroup_cpu_limit() == 2.0
    _fake_open(monkeypatch, {"/sys/fs/cgroup/cpu.max": "max 100000\n"})
    assert cfg._cgroup_cpu_limit() is None


def test_cgroup_cpu_limit_falls_back_to_v1(monkeypatch, real_cgroup_readers):
    _fake_open(
        monkeypatch,
        {
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "150000\n",
            "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
        },
    )
    assert cfg._cgroup_cpu_limit() == 1.5
    _fake_open(monkeypatch, {"/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1\n"})
    assert cfg._cgroup_cpu_limit() is None


def test_cgroup_cpu_limit_without_cgroups(monkeypatch, real_cgroup_readers):
    _fake_open(monkeypatch, {})
    assert cfg._cgroup_cpu_limit() is None


def test_cgroup_memory_limit_reads_memory_max(monkeypatch, real_cgroup_readers):
    _fake_open(monkeypatch, {"/sys/fs/cgroup/memory.max": "536870912\n"})
    assert cfg._cgroup_memory_limit() == 536870912
    _fake_open(monkeypatch, {"/sys/fs/cgroup/memory.max": "max\n"})
    assert cfg._cgroup_memory_limit() is None


def test_cgroup_memory_limit_falls_back_to_v1(monkeypatch, real_cgroup_readers):
    _fake_open(monkeypatch, {"/sys/fs/cgroup/memory/memory.limit_in_bytes": "1073741824\n"})
    assert cfg._cgroup_memory_limit() == 1073741824
    # cgroup v1 reports ~2**63 when no limit is set
    _fake_open(monkeypatch, {"/sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712\n"})
    assert cfg._cgroup_memory_limit() is None


def test_cgroup_memory_limit_without_cgroups(monkeypatch, real_cgroup_readers):
    _fake_open(monkeypatch, {})
    assert cfg._cgroup_memory_limit() is None


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def test_settings_workers_use_the_container_aware_default(monkeypatch):
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.setattr(cfg, "_cgroup_cpu_limit", lambda: 1.0)
    assert Settings.from_env().workers == 1


def test_settings_workers_come_from_env(monkeypatch):
    monkeypatch.setenv("WEB_CONCURRENCY", "3")
    assert Settings.from_env().workers == 3


def test_settings_rejects_non_positive_workers(monkeypatch):
    monkeypatch.setenv("WEB_CONCURRENCY", "0")
    with pytest.raises(ValueError, match="WEB_CONCURRENCY"):
        Settings.from_env()
