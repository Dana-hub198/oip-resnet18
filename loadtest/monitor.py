#!/usr/bin/env python3
"""Sample CPU and RSS of a process tree (stdlib only).

Used by the load-test runs to record the server's resource usage:

    python loadtest/monitor.py --pid-file /tmp/server.pid --out loadtest/results/run-c4-resources.json
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

CLK_TCK = os.sysconf("SC_CLK_TCK")
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def _read_stat(pid: int) -> tuple[int, int, int, int] | None:
    """Return (utime+stime ticks, rss pages, ppid) for a pid, or None."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            data = fh.read()
    except OSError:
        return None
    # comm may contain spaces / parentheses; split after the last ')'
    rest = data[data.rfind(")") + 2 :].split()
    try:
        ppid = int(rest[1])
        utime = int(rest[11])
        stime = int(rest[12])
        rss_pages = int(rest[21])
    except (IndexError, ValueError):
        return None
    return utime + stime, rss_pages, ppid


def snapshot(root: int) -> tuple[int, int]:
    """(cpu ticks, rss pages) summed over root and all its descendants."""
    stats: dict[int, tuple[int, int, int] | None] = {}
    try:
        pids = [int(p) for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return 0, 0
    for pid in pids:
        stats[pid] = _read_stat(pid)
    tree = {root}
    changed = True
    while changed:
        changed = False
        for pid, value in stats.items():
            if value is None or pid in tree:
                continue
            if value[2] in tree:
                tree.add(pid)
                changed = True
    ticks = sum(stats[pid][0] for pid in tree if stats.get(pid))
    pages = sum(stats[pid][1] for pid in tree if stats.get(pid))
    return ticks, pages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args(argv)

    root = int(Path(args.pid_file).read_text().strip())
    stop = False

    def _stop(*_: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    samples: list[dict[str, float]] = []
    started = time.perf_counter()
    prev_ticks, _ = snapshot(root)
    prev_time = started
    while not stop:
        time.sleep(args.interval)
        now = time.perf_counter()
        ticks, pages = snapshot(root)
        dt = now - prev_time
        if dt <= 0:
            continue
        cpu = (ticks - prev_ticks) / CLK_TCK / dt * 100.0
        samples.append(
            {
                "t": round(now - started, 2),
                "cpu_percent": round(cpu, 1),
                "rss_mb": round(pages * PAGE_SIZE / (1024 * 1024), 1),
            }
        )
        prev_ticks, prev_time = ticks, now

    if samples:
        cpus = sorted(s["cpu_percent"] for s in samples)
        rss = [s["rss_mb"] for s in samples]
        summary = {
            "samples": len(samples),
            "cpu_percent_mean": round(sum(cpus) / len(cpus), 1),
            "cpu_percent_p95": cpus[min(len(cpus) - 1, int(len(cpus) * 0.95))],
            "cpu_percent_max": cpus[-1],
            "rss_mb_max": max(rss),
            "rss_mb_mean": round(sum(rss) / len(rss), 1),
            "series": samples,
        }
    else:
        summary = {"samples": 0, "series": []}

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "series"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
