# Changelog

## 1.0.0

Initial release.

* Images are built for **linux/amd64 and linux/arm64** (QEMU in the publish workflow):
  an amd64-only image runs under emulation on Apple Silicon and inference times out.
* Default worker count (`WEB_CONCURRENCY`) respects the container's cgroup CPU quota,
  CPU affinity and memory limit (`_default_workers()` in `app/config.py`): a container
  limited to one CPU or to a small memory limit starts one worker instead of four.

* OIP v2 REST API on FastAPI/uvicorn (`/v2`, `/v1` aliases, `:predict` aliases, `/docs`,
  `/openapi.json`): server metadata, live/ready probes, model list/metadata/ready, inference.
* OIP gRPC service (`inference.GRPCInferenceService`, all six RPCs) sharing the process and
  the model with REST; raw and typed tensor contents; port shared by workers via `SO_REUSEPORT`.
* ResNet-18 (ImageNet-1k) executed by a NumPy ONNX graph executor
  (`app/engine.py`): Conv, BatchNormalization, Relu, Add, MaxPool, GlobalAveragePool,
  Flatten, Gemm and related operators; no onnxruntime, no PyTorch.
* Strict request validation against the model card: tensor names, datatype, rank, fixed
  dimensions, element count, finite values, batch limit, body-size limit, unknown outputs;
  every failure is `{"error": ...}` with 400/404/405/413.
* Concurrency: `WEB_CONCURRENCY` worker processes, `MAX_CONCURRENCY` inference slots per
  worker, pure-ASGI body-limit middleware that reads the payload before routing (413 before
  JSON parsing, clean connection state for 404/405 responses), graceful shutdown.
* Multi-stage Docker image (`python:3.12-slim`), model downloaded and SHA-256 verified during
  the build, non-root uid 10001, `HEALTHCHECK`, no compiler or build tools in the runtime stage.
* Tests: 180 pytest tests — engine vs. the ONNX reference interpreter (including the real
  ResNet-18), REST and gRPC contracts, validation, seeded fuzzing, model/service unit tests.
* Tooling: `scripts/fetch_model.py` (download + checksum), `scripts/smoke_test.py` (black-box
  REST contract, stdlib only), `scripts/grpc_check.py` (gRPC client check),
  `loadtest/loadtest.py` (async load generator), `loadtest/monitor.py` (CPU/RSS sampler),
  `loadtest/make_report.py` (report + charts).
* Docs: `README.md`, `docs/OIP.md` (API contract), `docs/LOADTEST.md` (load-test report
  with charts).
* CI: `.github/workflows/ci.yml` (ruff, pytest on Python 3.11/3.12/3.13 with coverage gate,
  live server smoke test over REST and gRPC, Docker build + in-container smoke test);
  `.github/workflows/loadtest.yml` (manual, 4-CPU container, full load-test matrix,
  artefacts).
