#!/usr/bin/env python3
"""Download the ONNX model into the build context and verify its checksum.

Pure standard library, so it runs both on a bare runner and inside the Docker
build stage (which has no pip packages installed yet).

    python scripts/fetch_model.py --out models/model.onnx

Environment:
    HF_ENDPOINT       override the Hugging Face endpoint (e.g. a mirror)
    MODEL_REPO / MODEL_REVISION / MODEL_FILE / MODEL_SHA256   override the defaults
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULTS = {
    "repo": "onnx-community/resnet-18-ONNX",
    "revision": "5b2b88278d2ab543fabb5b55218caf8682ffc91c",
    "file": "onnx/model.onnx",
    "sha256": "5d931fd0ec2c626c3b1256563ab7482b374bad0dd6be586d5344a70bc303e08e",
}

CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, *, retries: int = 4, timeout: float = 60.0) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "oip-resnet18-fetch/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https URL
                total = int(response.headers.get("Content-Length") or 0)
                done = 0
                with partial.open("wb") as out:
                    while True:
                        chunk = response.read(CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        if total and (done % (8 * CHUNK) < CHUNK):
                            print(f"  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", flush=True)
            partial.replace(destination)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:  # network problems
            last_error = exc
            print(f"attempt {attempt}/{retries} failed: {exc}", file=sys.stderr, flush=True)
            if attempt < retries:
                time.sleep(2**attempt)
    raise SystemExit(f"could not download {url}: {last_error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="models/model.onnx")
    parser.add_argument("--repo", default=os.environ.get("MODEL_REPO", DEFAULTS["repo"]))
    parser.add_argument("--revision", default=os.environ.get("MODEL_REVISION", DEFAULTS["revision"]))
    parser.add_argument("--file", default=os.environ.get("MODEL_FILE", DEFAULTS["file"]))
    parser.add_argument("--sha256", default=os.environ.get("MODEL_SHA256", DEFAULTS["sha256"]))
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument("--force", action="store_true", help="re-download even if a valid file is present")
    args = parser.parse_args(argv)

    destination = Path(args.out)
    if destination.is_file() and not args.force:
        digest = sha256_of(destination)
        if digest == args.sha256:
            print(f"{destination} is already present and verified ({digest})")
            return 0
        print(f"{destination} has the wrong checksum ({digest}); re-downloading")

    url = f"{args.endpoint.rstrip('/')}/{args.repo}/resolve/{args.revision}/{args.file}"
    print(f"downloading {url}")
    download(url, destination)

    digest = sha256_of(destination)
    if digest != args.sha256:
        destination.unlink(missing_ok=True)
        raise SystemExit(f"checksum mismatch: expected {args.sha256}, got {digest}")
    print(f"saved {destination} ({destination.stat().st_size} bytes, sha256 {digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
