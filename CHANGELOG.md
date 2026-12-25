# Changelog

## 2.0.0 — HW2: Kubernetes

* Images are built for **linux/amd64 and linux/arm64** (QEMU in the publish workflow):
  an amd64-only image runs under emulation on Apple Silicon and inference times out.
* Default worker count (`WEB_CONCURRENCY`) respects the cgroup CPU quota and the CPU
  affinity mask (`_default_workers()` in `app/config.py`): a container limited to one
  CPU starts one worker instead of four.

* `k8s/` — manifests for Kubernetes: Deployment `inference` (2 replicas, pinned image,
  CPU/RAM requests and limits, readiness/liveness probes, read-only model volume),
  ClusterIP Service `inference`, ConfigMap `inference-config`, PVC `inference-data`,
  Job `model-download`, Secret `inference-db`, HPA `inference` (CPU, 2..3 replicas),
  PostgreSQL `inference-db` with the seeded `features` table (Job `inference-db-init`),
  examples and `check.yaml`.
* `MODEL_NAME`, `MODEL_VERSION`, `SERVER_NAME`, `SERVER_VERSION` environment variables
  (ConfigMap in Kubernetes): overrides of the model card and of the server metadata.
* Lazy model loading (`ServiceHolder`): the server starts without `MODEL_PATH`,
  answers liveness 200 and readiness 503, loads the model in the background as soon
  as the file appears on the volume — a replica becomes Ready right after the model
  is downloaded; a model file that never appears is reported in `/v2/health/ready`.
* Feature store inference (optional): a request with `parameters.feature_id` gets
  its input tensor from PostgreSQL (`app/feature_store.py`, `psycopg`); the response
  echoes `parameters.feature_id` and `parameters.feature_source`.
* Two image versions: `APP_VERSION` / `MODEL_VERSION` build arguments (publish workflow
  pushes `:1.0.0` → model version "1" and `:2.0.0` → model version "2"; `:latest` = 2.0.0).
* Docs: `docs/K8S.md`; tests: `tests/test_k8s_features.py`, `tests/test_k8s_manifests.py`.

## 1.0.0

Initial release.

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
