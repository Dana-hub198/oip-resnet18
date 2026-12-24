#!/usr/bin/env python3
"""Async load generator for the OIP inference server.

Only ``httpx`` is required (a dev dependency) - everything else is stdlib.
The payload is built from the server's own model metadata, exactly like a
real client would: ``GET /v2/models/{model}`` -> input signature -> JSON body.

Examples
--------
    python loadtest/loadtest.py --concurrency 4 --duration 30 --name infer-c4
    python loadtest/loadtest.py --mix infer:0.9,metadata:0.1 --concurrency 4 --duration 60
    python loadtest/loadtest.py --kind invalid --concurrency 4 --duration 15

The result is printed as JSON (and optionally written with ``--output``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

# --------------------------------------------------------------------------- #
# payload construction
# --------------------------------------------------------------------------- #


def build_inference_body(
    client: httpx.Client, base_url: str, model: str, batch: int, decimals: int, seed: int
) -> tuple[bytes, dict]:
    """Ask the server for the input signature and build a matching request."""
    meta = client.get(f"{base_url}/v2/models/{model}").raise_for_status().json()
    spec = meta["inputs"][0]
    shape = [batch if d == -1 else d for d in spec["shape"]]
    elements = math.prod(shape)
    rng = random.Random(seed)
    data = [round(rng.random(), decimals) for _ in range(elements)]
    body = {
        "id": "loadtest",
        "inputs": [{"name": spec["name"], "datatype": spec["datatype"], "shape": shape, "data": data}],
    }
    encoded = json.dumps(body, separators=(",", ":")).encode()
    return encoded, {"spec": spec, "shape": shape, "elements": elements}


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


@dataclass
class Recorder:
    t0: float = field(default_factory=time.perf_counter)
    latencies: list[float] = field(default_factory=list)
    ok: int = 0
    errors: int = 0
    status: dict[str, int] = field(default_factory=dict)
    error_samples: list[str] = field(default_factory=list)
    # (second_bucket, latency) of successful requests - for the time series
    per_second: dict[int, list[float]] = field(default_factory=dict)

    def add(
        self, latency: float, status_code: int | None, error: str | None = None, *, success: bool | None = None
    ) -> None:
        """Record one request.  ``success`` defaults to "HTTP 200"; the
        'invalid' scenario expects HTTP 400 and passes its own flag."""
        bucket = int(time.perf_counter() - self.t0)
        self.status[str(status_code)] = self.status.get(str(status_code), 0) + 1
        if success is None:
            success = status_code == 200
        if success:
            self.ok += 1
            self.latencies.append(latency)
            self.per_second.setdefault(bucket, []).append(latency)
        else:
            self.errors += 1
            if error and len(self.error_samples) < 10:
                self.error_samples.append(error)

    def summary(self, name: str, concurrency: int, duration: float, extra: dict[str, Any]) -> dict[str, Any]:
        lat = sorted(self.latencies)
        total = self.ok + self.errors
        elapsed = max(time.perf_counter() - self.t0, 1e-9)
        series = []
        for bucket in sorted(self.per_second):
            values = sorted(self.per_second[bucket])
            series.append(
                {
                    "second": bucket,
                    "rps": len(values),
                    "p50_ms": round(percentile(values, 0.50) * 1000, 2),
                    "p95_ms": round(percentile(values, 0.95) * 1000, 2),
                }
            )
        return {
            "name": name,
            "concurrency": concurrency,
            "duration_s": round(elapsed, 2),
            "requests": total,
            "ok": self.ok,
            "errors": self.errors,
            "rps": round(self.ok / elapsed, 2),
            "status_codes": self.status,
            "error_samples": self.error_samples,
            "latency_ms": {
                "min": round(lat[0] * 1000, 2) if lat else None,
                "mean": round(sum(lat) / len(lat) * 1000, 2) if lat else None,
                "p50": round(percentile(lat, 0.50) * 1000, 2) if lat else None,
                "p90": round(percentile(lat, 0.90) * 1000, 2) if lat else None,
                "p95": round(percentile(lat, 0.95) * 1000, 2) if lat else None,
                "p99": round(percentile(lat, 0.99) * 1000, 2) if lat else None,
                "max": round(lat[-1] * 1000, 2) if lat else None,
            },
            "per_second": series,
            **extra,
        }


# --------------------------------------------------------------------------- #
# workers
# --------------------------------------------------------------------------- #


async def worker(
    client: httpx.AsyncClient,
    recorder: Recorder,
    stop_at: float,
    *,
    base_url: str,
    model: str,
    body: bytes | None,
    mix: list[tuple[float, str]] | None,
    kind: str,
) -> None:
    headers = {"content-type": "application/json"}
    choices = mix or [(1.0, kind)]
    weights = [w for w, _ in choices]
    kinds = [k for _, k in choices]
    while time.perf_counter() < stop_at:
        current = random.choices(kinds, weights=weights, k=1)[0]
        started = time.perf_counter()
        status: int | None = None
        error: str | None = None
        success: bool | None = None
        try:
            if current == "infer":
                response = await client.post(
                    f"{base_url}/v2/models/{model}/infer", content=body, headers=headers, timeout=120.0
                )
            elif current == "metadata":
                response = await client.get(f"{base_url}/v2/models/{model}", timeout=120.0)
            elif current == "ready":
                response = await client.get(f"{base_url}/v2/models/{model}/ready", timeout=120.0)
            elif current == "invalid":
                # A *rejected* request is the expected outcome for this kind:
                # the request is intentionally malformed, so success == HTTP 400.
                response = await client.post(
                    f"{base_url}/v2/models/{model}/infer",
                    content=b'{"inputs": [{"name": "pixel_values", "shape": [1, 3, 224, 224]}]}',
                    headers=headers,
                    timeout=120.0,
                )
                success = response.status_code == 400
            else:  # pragma: no cover - argparse restricts the values
                raise ValueError(f"unknown request kind {current!r}")
            status = response.status_code
            if success is None:
                success = status == 200
            if not success and error is None:
                error = f"{current}: HTTP {status} {response.text[:200]}"
        except Exception as exc:  # network error / timeout
            error = f"{current}: {type(exc).__name__}: {exc}"
        latency = time.perf_counter() - started
        recorder.add(latency, status, error, success=bool(success))


async def run(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.url.rstrip("/")
    mix: list[tuple[float, str]] | None = None
    if args.mix:
        mix = []
        for part in args.mix.split(","):
            kind, _, weight = part.partition(":")
            mix.append((float(weight or 1.0), kind.strip()))

    body: bytes | None = None
    payload_info: dict[str, Any] = {}
    with httpx.Client(timeout=60.0) as sync_client:
        if any(kind == "infer" for _, kind in (mix or [(1.0, args.kind)])):
            body, payload_info = build_inference_body(
                sync_client, base_url, args.model, args.batch, args.decimals, args.seed
            )
        server_meta = sync_client.get(f"{base_url}/v2").json()
        model_meta = sync_client.get(f"{base_url}/v2/models/{args.model}").json()

    recorder = Recorder()
    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency + 4)
    async with httpx.AsyncClient(limits=limits) as client:
        # warm-up: one request per concurrency slot so that sockets are open
        if body is not None:
            await asyncio.gather(
                *(
                    client.post(
                        f"{base_url}/v2/models/{args.model}/infer",
                        content=body,
                        headers={"content-type": "application/json"},
                    )
                    for _ in range(min(2, args.concurrency))
                )
            )
        recorder.t0 = time.perf_counter()
        stop_at = recorder.t0 + args.duration
        tasks = [
            asyncio.create_task(
                worker(
                    client, recorder, stop_at, base_url=base_url, model=args.model, body=body, mix=mix, kind=args.kind
                )
            )
            for _ in range(args.concurrency)
        ]
        await asyncio.gather(*tasks)

    extra = {
        "target": base_url,
        "model": args.model,
        "kind": args.mix or args.kind,
        "batch": args.batch if body else None,
        "request_bytes": len(body) if body else None,
        "payload_elements": payload_info.get("elements"),
        "server": server_meta.get("name"),
        "server_version": server_meta.get("version"),
        "model_metadata": model_meta,
    }
    return recorder.summary(args.name or f"{args.kind}-c{args.concurrency}", args.concurrency, args.duration, extra)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--kind", choices=["infer", "metadata", "ready", "invalid"], default="infer")
    parser.add_argument("--mix", default=None, help="e.g. infer:0.9,metadata:0.1")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--duration", type=float, default=15.0, help="seconds")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--decimals", type=int, default=3, help="decimal places in the generated input values")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--name", default=None)
    parser.add_argument("--output", default=None, help="write the JSON summary to this file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = asyncio.run(run(args))
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text)
    lat = result["latency_ms"]
    print(
        f"{result['name']:<28} rps={result['rps']:>7.2f} errors={result['errors']:<4} "
        f"p50={lat['p50']}ms p95={lat['p95']}ms p99={lat['p99']}ms"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
