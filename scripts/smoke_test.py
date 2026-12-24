#!/usr/bin/env python3
"""Black-box smoke test of an OIP inference server (standard library only).

It talks to a running server exactly like a third-party client would: reads the
metadata, builds a request that matches the *declared* input signature, checks
the response, and verifies that malformed requests are rejected with the OIP
error object.  Exit code 0 means the server is usable.

    python scripts/smoke_test.py --url http://127.0.0.1:8080
    python scripts/smoke_test.py --url http://127.0.0.1:8080 --model resnet18 --batch 2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import urllib.error
import urllib.request
from typing import Any

FLOAT_TYPES = {"FP16", "FP32", "FP64", "BF16"}
INT_TYPES = {"INT8", "INT16", "INT32", "INT64", "UINT8", "UINT16", "UINT32", "UINT64"}


class Failure(AssertionError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise Failure(message)


def request(
    method: str, url: str, body: Any = None, *, raw: bytes | None = None, timeout: float = 120.0
) -> tuple[int, Any]:
    """Return (status_code, decoded_json_body).  HTTP errors are not exceptions."""
    data = None
    headers = {"Accept": "application/json"}
    if raw is not None:
        data = raw
        headers["Content-Type"] = "application/json"
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310 - user-supplied URL
            payload = response.read()
            status = response.status
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        status = exc.code
    try:
        decoded = json.loads(payload) if payload else None
    except json.JSONDecodeError:
        decoded = payload.decode("utf-8", "replace")
    return status, decoded


def make_values(shape: list[int], datatype: str, seed: int = 0) -> list:
    rng = random.Random(seed)
    total = math.prod(shape)
    if datatype in FLOAT_TYPES:
        return [round(rng.uniform(-1.0, 1.0), 4) for _ in range(total)]
    if datatype in INT_TYPES:
        return [rng.randrange(0, 2) for _ in range(total)]
    if datatype == "BOOL":
        return [False] * total
    raise Failure(f"smoke test cannot generate values for datatype {datatype!r}")


def resolve_shape(spec: dict, batch: int) -> list[int]:
    shape = []
    for axis, dim in enumerate(spec["shape"]):
        if dim == -1:
            shape.append(batch if axis == 0 else 1)
        else:
            shape.append(dim)
    return shape


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default=None, help="model name (default: the first one the server lists)")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")
    checks = 0

    def ok(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        check(condition, message)

    # --- server metadata & health ------------------------------------------ #
    status, meta = request("GET", f"{base}/v2", timeout=args.timeout)
    ok(status == 200, f"GET /v2 -> {status}")
    ok(isinstance(meta, dict) and isinstance(meta.get("name"), str), "server metadata has no 'name'")
    ok(isinstance(meta.get("version"), str), "server metadata has no 'version'")
    ok(isinstance(meta.get("extensions"), list), "server metadata has no 'extensions'")

    status, live = request("GET", f"{base}/v2/health/live", timeout=args.timeout)
    ok(status == 200 and live.get("live") is True, f"GET /v2/health/live -> {status} {live}")
    status, ready = request("GET", f"{base}/v2/health/ready", timeout=args.timeout)
    ok(status == 200 and ready.get("live") is True, f"GET /v2/health/ready -> {status} {ready}")

    # --- model list & metadata --------------------------------------------- #
    status, listing = request("GET", f"{base}/v2/models", timeout=args.timeout)
    ok(status == 200, f"GET /v2/models -> {status}")
    models = listing.get("models") if isinstance(listing, dict) else None
    ok(isinstance(models, list) and models, f"GET /v2/models returned no models: {listing}")
    model = args.model or models[0]["name"]
    ok(any(m.get("name") == model for m in models), f"model {model!r} is not listed in /v2/models")

    status, metadata = request("GET", f"{base}/v2/models/{model}", timeout=args.timeout)
    ok(status == 200, f"GET /v2/models/{model} -> {status} {metadata}")
    for key in ("name", "platform", "inputs", "outputs"):
        ok(key in metadata, f"model metadata has no {key!r}")
    ok(metadata["name"] == model, "metadata.name mismatch")
    ok(isinstance(metadata["inputs"], list) and metadata["inputs"], "metadata.inputs is empty")
    ok(isinstance(metadata["outputs"], list) and metadata["outputs"], "metadata.outputs is empty")
    for tensor in [*metadata["inputs"], *metadata["outputs"]]:
        ok(isinstance(tensor.get("name"), str) and tensor["name"], f"tensor without a name: {tensor}")
        ok(isinstance(tensor.get("datatype"), str), f"tensor {tensor['name']} has no datatype")
        ok(isinstance(tensor.get("shape"), list), f"tensor {tensor['name']} has no shape")
        ok(all(isinstance(d, int) and (d == -1 or d > 0) for d in tensor["shape"]), f"bad shape {tensor['shape']}")

    status, model_ready = request("GET", f"{base}/v2/models/{model}/ready", timeout=args.timeout)
    ok(status == 200 and model_ready.get("ready") is True, f"GET ready -> {status} {model_ready}")

    # --- inference --------------------------------------------------------- #
    inputs = []
    for spec in metadata["inputs"]:
        shape = resolve_shape(spec, args.batch)
        inputs.append(
            {
                "name": spec["name"],
                "datatype": spec["datatype"],
                "shape": shape,
                "data": make_values(shape, spec["datatype"]),
            }
        )
    payload = {"id": "smoke-test", "inputs": inputs}

    status, response = request("POST", f"{base}/v2/models/{model}/infer", payload, timeout=args.timeout)
    ok(status == 200, f"POST /infer -> {status}: {str(response)[:300]}")
    ok(response.get("model_name") == model, "response.model_name mismatch")
    ok(response.get("id") == "smoke-test", "response.id was not echoed")
    outputs = response.get("outputs")
    ok(isinstance(outputs, list) and len(outputs) == len(metadata["outputs"]), "unexpected number of outputs")
    by_name = {o["name"]: o for o in outputs}
    for spec in metadata["outputs"]:
        out = by_name.get(spec["name"])
        ok(out is not None, f"output {spec['name']!r} is missing from the response")
        ok(out["datatype"] == spec["datatype"], f"output {spec['name']} datatype mismatch")
        ok(len(out["shape"]) == len(spec["shape"]), f"output {spec['name']} rank mismatch")
        for axis, (got, declared) in enumerate(zip(out["shape"], spec["shape"], strict=True)):
            ok(declared == -1 or got == declared, f"output {spec['name']} axis {axis}: {got} != {declared}")
        ok(out["shape"][0] == args.batch, f"output {spec['name']} batch {out['shape'][0]} != {args.batch}")
        ok(
            len(out["data"]) == math.prod(out["shape"]),
            f"output {spec['name']} has {len(out['data'])} values for shape {out['shape']}",
        )
        ok(all(isinstance(v, (int, float)) for v in out["data"]), f"output {spec['name']} has non-numeric data")

    # determinism: the same request must produce the same answer
    status2, again = request("POST", f"{base}/v2/models/{model}/infer", payload, timeout=args.timeout)
    ok(status2 == 200 and again["outputs"] == outputs, "the same request produced a different result")

    # requested outputs subset
    subset_payload = dict(payload, outputs=[{"name": metadata["outputs"][0]["name"]}])
    status, subset = request("POST", f"{base}/v2/models/{model}/infer", subset_payload, timeout=args.timeout)
    ok(
        status == 200 and [o["name"] for o in subset["outputs"]] == [metadata["outputs"][0]["name"]],
        "outputs subset broken",
    )

    # --- error contract ---------------------------------------------------- #
    bad = {
        "inputs": [
            {
                "name": metadata["inputs"][0]["name"],
                "datatype": "INT64" if metadata["inputs"][0]["datatype"] != "INT64" else "FP32",
                "shape": resolve_shape(metadata["inputs"][0], 1),
                "data": [1],
            }
        ]
    }
    status, error = request("POST", f"{base}/v2/models/{model}/infer", bad, timeout=args.timeout)
    ok(
        status == 400 and isinstance(error, dict) and isinstance(error.get("error"), str),
        f"bad datatype -> {status} {error}",
    )

    status, error = request("POST", f"{base}/v2/models/{model}/infer", raw=b"", timeout=args.timeout)
    ok(status == 400 and isinstance(error, dict) and "error" in error, f"empty body -> {status} {error}")

    status, error = request("POST", f"{base}/v2/models/{model}/infer", raw=b"{not json", timeout=args.timeout)
    ok(status == 400 and isinstance(error, dict) and "error" in error, f"broken JSON -> {status} {error}")

    status, error = request("POST", f"{base}/v2/models/{model}/infer", {"inputs": []}, timeout=args.timeout)
    ok(status == 400 and isinstance(error, dict) and "error" in error, f"empty inputs -> {status} {error}")

    status, error = request("GET", f"{base}/v2/models/no-such-model", timeout=args.timeout)
    ok(status == 404 and isinstance(error, dict) and "error" in error, f"unknown model -> {status} {error}")

    status, error = request("POST", f"{base}/v2/models/no-such-model/infer", payload, timeout=args.timeout)
    ok(status == 404 and isinstance(error, dict) and "error" in error, f"infer unknown model -> {status} {error}")

    print(
        f"OK: {checks} checks passed against {base} "
        f"(server {meta['name']} {meta['version']}, model {model!r}, batch {args.batch})"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Failure as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
