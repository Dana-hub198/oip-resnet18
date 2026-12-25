# oip-resnet18

ResNet-18 (ImageNet-1k) served over the **Open Inference Protocol (OIP) v2** — REST and gRPC —
with an inference engine written in pure NumPy (no onnxruntime, no PyTorch, no Pillow).

* One container: HTTP `:8080` and gRPC `:5001`, non-root, read-only model baked in;
  published for `linux/amd64` and `linux/arm64` (runs natively on Apple Silicon).
* Small dependency set (`fastapi`, `uvicorn`, `grpcio`, `protobuf`, `onnx`, `numpy` and their few
  transitive dependencies); no compiler toolchain, no CUDA, no onnxruntime.
* Every malformed request gets the OIP error object `{"error": "..."}` and an HTTP 4xx —
  never a 5xx, never a traceback (see the fuzzing tests and the load-test report).
* Deterministic, bit-for-bit reproducible results: the same request returns the same logits.

| | |
|---|---|
| Model | ResNet-18, ImageNet-1k (1000 classes), ONNX opset 13, 46.8 MB, exported by [onnx-community/resnet-18-ONNX](https://huggingface.co/onnx-community/resnet-18-ONNX) |
| Input | `pixel_values`, `FP32`, `[-1, 3, 224, 224]` — a pre-processed NCHW tensor (see [Preprocessing](#preprocessing)) |
| Output | `logits`, `FP32`, `[-1, 1000]` — raw scores (apply softmax for probabilities) |
| Model card | [`config/model_card.json`](config/model_card.json) (name, version, platform, signature, source, SHA-256) |
| Protocol | OIP v2 REST (`/v2/...`, `/v1/...` aliases) and gRPC `inference.GRPCInferenceService` |
| Tests | 180 pytest tests (engine vs. ONNX reference interpreter, REST/gRPC contract, validation, fuzzing), ~85 % coverage |
| Load test | [`docs/LOADTEST.md`](docs/LOADTEST.md) — up to ~12 RPS on 2 vCPUs, 0 errors, stable p95 over a 60 s run |

---

## Kubernetes (HW2)

`k8s/` deploys the service the Kubernetes way — see [`docs/K8S.md`](docs/K8S.md) for the
full walk-through (criteria, checks, upgrade/rollback, HPA, feature DB):

```bash
kubectl create namespace hw2
kubectl apply -n hw2 -f k8s/
kubectl -n hw2 get pods,hpa,pvc,jobs
```

| Object | Name | What it is |
|---|---|---|
| Deployment | `inference` | 2 replicas of `ghcr.io/dana-hub198/oip-resnet18:1.0.0`, 250m/512Mi → 1 CPU/1Gi, readiness `/v2/health/ready`, liveness `/v2/health/live` |
| Service | `inference` | ClusterIP, `:8080` REST (http), `:5001` gRPC (grpc) |
| ConfigMap | `inference-config` | `MODEL_NAME`, `MODEL_PATH` and the other settings |
| PVC + Job | `inference-data`, `model-download` | the model file on a volume, mounted read-only at `/data` |
| Secret | `inference-db` | temporary credentials of the test feature DB |
| HPA | `inference` | CPU 60 %, 2..3 replicas |
| Deployment/Service/Job | `inference-db`, `inference-db-init` | PostgreSQL with the seeded `features` table |

Extras: two image versions `:1.0.0` / `:2.0.0` (metadata differs: model version "1" vs "2",
server 1.0.0 vs 2.0.0) for `kubectl set image` / `kubectl rollout undo`; CPU HPA 2→3→2;
inference from the feature store — a request with `parameters.feature_id`
(`examples/db-inference-request.json`) is served from PostgreSQL, and changing the
row (`examples/db-change-features.sql`) changes the answer.

## Quick start

### Docker (recommended)

```bash
docker build -t oip-resnet18 .
docker run --rm -p 8080:8080 -p 5001:5001 oip-resnet18
```

The model is downloaded and SHA-256 verified **during the build** (no network at runtime).
To check that the server is up:

```bash
curl -s http://127.0.0.1:8080/v2/health/ready
curl -s http://127.0.0.1:8080/v2/models/resnet18
```

### From source

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_model.py --out models/model.onnx   # 46.8 MB, checksum verified
python -m app
```

`python -m app` listens on `0.0.0.0:8080` (HTTP) and `0.0.0.0:5001` (gRPC), with
`min(4, cpu_count)` worker processes by default.

### First inference

```bash
# build a request from the model signature (a 0.89 MB JSON body: 3 x 224 x 224 floats)
python - <<'EOF'
import json, urllib.request
base = "http://127.0.0.1:8080"
meta = json.load(urllib.request.urlopen(f"{base}/v2/models/resnet18"))
spec = meta["inputs"][0]
n = 1
for d in spec["shape"]:
    n *= 1 if d == -1 else d
body = {"id": "req-1", "inputs": [{"name": spec["name"], "datatype": spec["datatype"],
        "shape": [1, 3, 224, 224], "data": [0.0] * n}]}
req = urllib.request.Request(f"{base}/v2/models/resnet18/infer", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
out = json.load(urllib.request.urlopen(req))
print(out["model_name"], out["model_version"], out["outputs"][0]["name"], out["outputs"][0]["shape"])
print("top-5 class ids:", sorted(range(1000), key=lambda i: -out["outputs"][0]["data"][i])[:5])
EOF
```

Or run the black-box smoke test, which does all of the above plus the error contract:

```bash
python scripts/smoke_test.py --url http://127.0.0.1:8080 --model resnet18 --batch 2
# OK: 46 checks passed against http://127.0.0.1:8080 (server oip-resnet18 1.0.0, model 'resnet18', batch 2)
```

### gRPC

```bash
python scripts/grpc_check.py --host 127.0.0.1:5001 --model resnet18 --batch 2
# model resnet18 versions=['1'] platform=onnx_onnxv1
# OK: gRPC infer batch=2 -> shape [2, 1000], 2000 floats; errors map to NOT_FOUND
```

---

## API

Full contract, with examples in `curl`, Python and gRPC: [`docs/OIP.md`](docs/OIP.md).
Interactive docs: `GET /docs` (Swagger UI) and `GET /openapi.json`.

### REST endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/v2` (also `/v2/`, `/v1`, `/v1/`) | server metadata: `name`, `version`, `extensions` |
| `GET` | `/v2/health/live` | liveness `{"live": true}` |
| `GET` | `/v2/health/ready` | readiness `{"live": true, "ready": true}` |
| `GET` | `/v2/models` | model list: `name`, `ready`, `versions`, `platform` |
| `GET` | `/v2/models/{model}` and `/v2/models/{model}/versions/{version}` | model metadata (`inputs`, `outputs`) |
| `GET` | `/v2/models/{model}/ready` and `.../versions/{version}/ready` | `{"name": ..., "ready": true}` |
| `POST` | `/v2/models/{model}/infer` and `/v2/models/{model}/versions/{version}/infer` | inference |
| `POST` | `/v2/models/{model}:predict` and `/v2/models/{model}/versions/{version}:predict` | aliases of `infer` |
| `GET` | `/` | human-readable index of the above |
| `GET` | `/docs`, `/openapi.json` | OpenAPI documentation |

`/v1/models/...` mirrors every model route for clients on the older KServe path.

### Inference request / response

```jsonc
// POST /v2/models/resnet18/infer
{
  "id": "req-1",                                   // optional, echoed back (string or number)
  "inputs": [{
    "name": "pixel_values",
    "datatype": "FP32",
    "shape": [1, 3, 224, 224],                     // batch is the only variable axis
    "data": [/* 150528 floats, row-major flat list; a nested list is also accepted */]
  }],
  "outputs": [{"name": "logits"}]                  // optional; omit or [] for all outputs
}
```

```jsonc
// 200 OK
{
  "model_name": "resnet18",
  "model_version": "1",
  "id": "req-1",
  "outputs": [{
    "name": "logits",
    "datatype": "FP32",
    "shape": [1, 1000],
    "data": [/* 1000 floats, row-major flat list */]
  }]
}
```

### Errors

Any failure is `{"error": "<message>"}` with an HTTP status from this table (gRPC: the
matching canonical code):

| HTTP | gRPC | When |
|---:|---|---|
| 400 | `INVALID_ARGUMENT` | malformed JSON, unknown/missing tensor, wrong datatype or shape, wrong number of elements, batch over `MAX_BATCH_SIZE`, non-finite input, unknown requested output |
| 404 | `NOT_FOUND` | unknown model name or version |
| 405 | — | wrong method for an existing route (REST only) |
| 413 | `RESOURCE_EXHAUSTED` | request body over `MAX_BODY_BYTES` |
| 500 | `INTERNAL` | only a server bug — malformed input never leads here |

### Limits and input validation

* `MAX_BATCH_SIZE` (default 32) — checked against declared `shape[0]` before any data is touched.
* `MAX_BODY_BYTES` (default 32 MiB, a 32-image FP32 batch is ~28.4 MiB) — checked by a pure-ASGI
  middleware before routing and before JSON parsing (a declared `Content-Length` is refused without
  reading the body; the body of a request that ends up 404/405 is still consumed, so a client that is
  mid-upload never sees a connection reset); the gRPC message limit matches.
* `MAX_CONCURRENCY` (default 2 per worker) — inference slots guarded by a semaphore; requests
  beyond it wait, they are not rejected.
* `datatype` must equal the model's declared type (`FP32`); `shape` must have the declared rank,
  match every fixed dimension, use the batch axis with `1 <= batch <= MAX_BATCH_SIZE`.
* `data` must contain exactly `prod(shape)` finite numbers; JSON `NaN`/`Infinity` and values
  that overflow FP32 are rejected with 400.
* Unknown extra JSON members (e.g. `parameters`) are ignored, as the specification requires.

---

## Preprocessing

The server **does not decode images**: the OIP input is the numeric tensor
`pixel_values [batch, 3, 224, 224]`. The client turns an image into that tensor the same way
the original ResNet-18 preprocessing does:

1. resize (short side to 256, then center crop) to 224 × 224 — or directly resize to 224 × 224;
2. scale pixels to `[0, 1]`;
3. normalise per channel: `(x - mean) / std` with
   `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`;
4. layout NCHW, dtype FP32.

The output `logits` is the raw 1000-way score vector; class ids match the standard ImageNet-1k
index (see the model card, `preprocessing`). The same metadata is recorded in
[`config/model_card.json`](config/model_card.json) and exposed via `GET /v2/models/resnet18`.

---

## Configuration

All settings are environment variables (see [`app/config.py`](app/config.py)).

| Variable | Default | Meaning |
|---|---|---|
| `HTTP_PORT` | `8080` | REST port |
| `GRPC_PORT` | `5001` | gRPC port (shared by all workers via `SO_REUSEPORT`) |
| `GRPC_ENABLED` | `1` | set `0` to serve REST only |
| `MODEL_PATH` | `/models/model.onnx` if present, else `models/model.onnx` | ONNX file |
| `MODEL_CARD` | `config/model_card.json` | model card (name, version, platform, signature) |
| `MAX_BATCH_SIZE` | `32` | largest accepted batch |
| `MAX_BODY_BYTES` | `33554432` (32 MiB) | largest accepted request body |
| `MAX_CONCURRENCY` | `2` | concurrent inferences per worker (the rest wait) |
| `WEB_CONCURRENCY` | `min(4, cpu_count)` | worker processes (one model copy each, ~250 MB RSS) |
| `LOG_LEVEL` | `info` | `debug` / `info` / `warning` / `error` |
| `ACCESS_LOG` | `0` | set `1` to log one line per HTTP request |
| `MODEL_REPO`, `MODEL_REVISION`, `MODEL_FILE`, `MODEL_SHA256`, `HF_ENDPOINT` | pinned to the current model | overrides for `scripts/fetch_model.py` and the Docker build args (`HF_ENDPOINT` for mirrors) |

The Docker image sets `OPENBLAS_NUM_THREADS=1` and friends: parallelism comes from worker
processes, so BLAS threads would only oversubscribe the cores.

---

## How it works

```
            HTTP :8080                                   gRPC :5001
     FastAPI / uvicorn worker                    grpc.aio.server (same process)
              │                                           │
              └──────────────► app/model_service.py ◄─────┘
                       validate against the model card
                       (name, datatype, rank, dims, batch, element count)
                                     │
                                     ▼
                        app/engine.py  OnnxNumpyRuntime
              parses the ONNX graph once, then executes it with NumPy:
              Conv (im2col + BLAS matmul, groups/dilations/pads), BatchNormalization,
              Relu / Sigmoid / Tanh / clip, Add / Mul / Sub / Div (broadcasting),
              MaxPool / AveragePool / GlobalAveragePool, Flatten / Reshape, Gemm,
              Constant, Identity …
                                     │
                                     ▼
                       outputs: flattened row-major lists,
                       non-finite values replaced by 0.0
```

* **No onnxruntime.** The graph executor is ~400 lines of NumPy in `app/engine.py`; the
  weights are loaded into NumPy arrays from the ONNX initializers. That keeps onnxruntime and
  its shared libraries (tens of megabytes, plus a second model loader) out of the image and
  makes the arithmetic easy to audit. A `Conv` is a single
  `im2col` + `matmul` per group, so the heavy work is done by the BLAS that ships with NumPy.
* **Correctness.** Every operator is checked against the reference interpreter that ships
  with the `onnx` package (`onnx.reference.ReferenceEvaluator`), and the full ResNet-18 graph
  is checked the same way on random inputs (`tests/test_engine.py`, `-m real_model`).
  Batch independence is asserted as well: one run of batch 2 equals two runs of batch 1.
* **Concurrency.** uvicorn runs `WEB_CONCURRENCY` worker processes; within a worker inference
  is CPU-bound and guarded by a semaphore of `MAX_CONCURRENCY` slots, so memory (im2col
  buffers, JSON structures) stays bounded under overload while extra requests wait in the queue.
  Each worker also serves gRPC on the same port using `SO_REUSEPORT` (binds before forking, so
  the port is only closed when the last worker exits).
* **Startup.** `create_app()` loads and validates the model (model card vs. graph signature),
  runs one dummy inference as a self-test, and only then reports ready. A broken or mismatched
  model fails fast at start-up instead of returning wrong answers.
* **Shutdown.** SIGTERM triggers uvicorn's graceful shutdown; in-flight requests finish
  (up to 10 s), the gRPC server is stopped, worker processes exit with the parent.

---

## Testing

```bash
pip install -r requirements-dev.txt
python scripts/fetch_model.py --out models/model.onnx
python -m pytest -q                          # 180 tests, ~10 s
python -m pytest -q -m "not real_model"      # fast subset, no model needed
python -m pytest -q --cov=app --cov-report=term-missing
ruff check app tests loadtest scripts && ruff format --check app tests loadtest scripts
```

| File | What it covers |
|---|---|
| `tests/test_engine.py` | Conv/MaxPool/global pooling vs. the ONNX reference interpreter (pads, strides, dilations, groups), whole tiny graph, ResNet-18 vs. reference, batch independence, unsupported ops |
| `tests/test_rest.py` | every REST route, metadata shape, inference happy path, aliases (`:predict`, `/v1/...`, versions), determinism, error contract for 404/405 |
| `tests/test_validation.py` | ~90 malformed requests: truncated/broken JSON, wrong members/types, wrong datatype/rank/dims, wrong element count, NaN/Inf/overflow, batch limits, body size, duplicate/extra inputs |
| `tests/test_fuzz.py` | seeded random mutations of valid requests + random bytes + random paths: always JSON, never 5xx, server still healthy afterwards |
| `tests/test_grpc.py` | all six RPCs, raw and typed tensor contents, gRPC result equals REST result, error codes (`NOT_FOUND`, `INVALID_ARGUMENT`) |
| `tests/test_model_service.py` | model card vs. graph consistency, version checking, non-finite output sanitising, the shipped model card matches the real model |

The tests use a tiny synthetic ONNX model (~2 KB, built on the fly) for speed; the ResNet-18
tests are marked `real_model` and run whenever `models/model.onnx` is present (CI downloads it
first).

### Load testing

[`docs/LOADTEST.md`](docs/LOADTEST.md) is a full report (method, table, charts, conclusions,
reproduction commands) built by `loadtest/make_report.py` from the raw JSON in
`loadtest/results/`. Headline numbers on a 2 vCPU / 1.9 GiB sandbox with 2 workers:

| Scenario | RPS | p50 | p95 | errors |
|---|---:|---:|---:|---:|
| infer, 1 client | 5.6 | 176 ms | 207 ms | 0 |
| infer, 2 clients | 9.9 | 198 ms | 236 ms | 0 |
| infer, 4 clients | 11.0 | 350 ms | 437 ms | 0 |
| infer, 4 clients, 60 s | 12.2 | 324 ms | 370 ms | 0 |
| mixed 80/15/5 infer/metadata/ready, 4 clients | 14.1 | 340 ms | 398 ms | 0 |
| model metadata, 4 clients | 889 | 3.6 ms | 5.9 ms | 0 |
| invalid POST /infer (expected 400), 4 clients | 904 | 4.0 ms | 6.2 ms | 0 |

The workload is dominated by the model itself: ~106 ms of NumPy inference per image on one
core (json parsing of the 0.89 MB body is ~17 ms, tensor decoding ~4 ms), so throughput scales
with CPU cores; the HTTP layer is not the bottleneck.

Tools:

```bash
python loadtest/loadtest.py --concurrency 4 --duration 20 --name infer-c4 --output loadtest/results/infer-c4.json
python loadtest/monitor.py  --pid-file /tmp/server.pid --out loadtest/results/infer-c4-resources.json
python loadtest/make_report.py
```

`loadtest.py` (httpx + asyncio): `--kind infer|metadata|ready|invalid`, `--mix infer:0.8,metadata:0.15,ready:0.05`,
`--batch N`, percentiles p50/p90/p95/p99, per-second RPS/latency, status codes, JSON output.
`monitor.py` samples CPU and RSS of the server process tree every 0.5 s (RSS does not grow over
a 60 s run: 543 MB mean, 555 MB max, 2 workers).

---

## Docker image

```bash
docker build -t oip-resnet18 .                                # model fetched + verified in a build stage
docker build --build-arg HF_ENDPOINT=https://hf-mirror.com .  # mirror, if huggingface.co is unreachable
docker run --rm -p 8080:8080 -p 5001:5001 --cpus=4 --memory=4g oip-resnet18
```

* Multi-stage: `deps` (venv with runtime packages) → `model` (download + SHA-256 check) → `runtime`.
  The runtime stage has no pip, no compiler, no downloaded caches, and does not carry the tests or load-test tools.
* `python:3.12-slim-bookworm` base; runs as uid/gid `10001`; `HEALTHCHECK` calls `/v2/health/ready`.
* Image env: `MODEL_PATH=/models/model.onnx`, `GRPC_ENABLED=1`, `MAX_CONCURRENCY=2`,
  `WEB_CONCURRENCY` unset → `min(4, cpu_count)` of the container.
* Build args: `MODEL_REPO`, `MODEL_REVISION`, `MODEL_FILE`, `MODEL_SHA256`, `HF_ENDPOINT`.

`docker compose`-style usage needs no extra configuration:

```yaml
services:
  oip-resnet18:
    build: .
    ports: ["8080:8080", "5001:5001"]
    environment:
      MAX_BATCH_SIZE: "32"
      MAX_CONCURRENCY: "4"
    # cpus: 4
    # mem_limit: 2g
```

---

## Repository layout

```
app/
  __main__.py        python -m app: uvicorn with WEB_CONCURRENCY workers
  config.py          env-var settings
  main.py            FastAPI app: REST routes, middleware (body limit, errors), lifespan (gRPC, self-test)
  model_service.py   model card + service: validation, tensor decode, batched inference, error mapping
  engine.py          NumPy ONNX executor (graph parse, operators, shape inference)
  tensors.py         datatype tables, JSON tensor decoding/shape checks
  limits.py          concurrency semaphore, body size limit
  grpc_server.py     inference.GRPCInferenceService over grpc.aio
  errors.py          OIPError / BadRequest / NotFound and their status codes
  protos/            generated gRPC stubs (committed)
proto/
  open_inference_grpc.proto   OIP gRPC contract (the specification's proto)
config/
  model_card.json    name, version, platform, signature, source, SHA-256, preprocessing
scripts/
  fetch_model.py     download + checksum verification (stdlib only)
  smoke_test.py      black-box REST contract check (stdlib only)
  grpc_check.py      gRPC client check (needs grpcio)
loadtest/
  loadtest.py        async load generator
  monitor.py         CPU/RSS sampler for the server process tree
  make_report.py     builds docs/LOADTEST.md + docs/img/*.png
  results/           raw JSON of the runs in the report
tests/               pytest suite (see Testing)
proto -> app/protos   regenerate with `make proto`
docs/
  OIP.md             API contract reference with examples
  LOADTEST.md        load-test report
Dockerfile, requirements*.txt, pyproject.toml, Makefile
.github/workflows/ci.yml        lint + tests (3.11/3.12/3.13) + smoke + docker build/run smoke
.github/workflows/loadtest.yml  manual: container on 4 CPUs, full matrix, artefacts
```

---

## Limitations and notes

* **Preprocessed input only.** No JPEG/PNG decoding in the server (the OIP signature is a float
  tensor); a client-side preprocessing step is required, as described above.
* **`onnx_onnxv1` platform** means the model file is the ONNX format; inference is executed by
  the built-in NumPy engine. Classic KServe inference-protocol "V2" clients work unchanged.
* **Supported ONNX operators** are the ones ResNet-18 needs plus their common variants:
  Conv (1-D/2-D, strides, pads, dilations, groups, bias), BatchNormalization, Relu, Sigmoid, Tanh,
  Clip, Add/Sub/Mul/Div, MaxPool, AveragePool, GlobalAveragePool, GlobalMaxPool, Flatten,
  Reshape, Gemm, MatMul, Constant, Identity. Graphs with other operators are rejected at
  start-up with a clear `GraphError`, not silently mis-executed.
* **gRPC** is unary `ModelInfer` plus the five metadata/health RPCs defined by the OIP proto;
  no streaming RPCs exist in the contract.
* **Single model, single version** per server: one container serves one model file (name and
  version come from `config/model_card.json`). Run several containers for several models.
* **Floating-point details**: arithmetic is IEEE FP32 (NumPy). Results match the ONNX reference
  interpreter within 1e-4 on ResNet-18; non-finite outputs (possible only with extreme inputs
  that are themselves rejected, or by a broken model) are replaced by `0.0` so responses are
  always valid JSON.
* **`WEB_CONCURRENCY` and memory**: each worker keeps its own ~250 MB copy of the model. On a
  16 GiB host 4 workers are comfortable; do not raise it beyond the CPU count.

## License

MIT — see [LICENSE](LICENSE). Model weights: ResNet-18 from `onnx-community/resnet-18-ONNX`
(Hugging Face), distributed under its own model licence; the SHA-256 of the pinned file is
recorded in `config/model_card.json`.
