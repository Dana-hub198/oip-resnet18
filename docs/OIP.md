# Open Inference Protocol contract of `oip-resnet18`

This is the contract that the server implements, written down so it can be checked from
outside: endpoints, payloads, status codes and limits. It follows the Open Inference Protocol
(OIP) v2 — the same shapes as the KServe/Triton V2 inference protocol — with the `resnet18`
model card as the only model.

Interactive versions of the same information: `GET /docs` (Swagger UI), `GET /openapi.json`.

## 1. Conventions

* JSON in, JSON out (`Content-Type: application/json`). The request `Content-Type`
  header is not enforced — the body is parsed as JSON regardless — but clients should send it.
* Unknown extra members in any object are ignored (`parameters`, vendor fields).
* Tensor `data` is a flat, row-major ("linear order") list of numbers with exactly
  `prod(shape)` elements. A nested list that matches `shape` is also accepted.
* Numbers are JSON numbers; `NaN`, `Infinity`, `-Infinity` are rejected.
* Every error response has exactly one member: `{"error": "<human readable message>"}`.
* The `id` member of a request, if present, is echoed in the response as a string.
  If it is absent, the response has no `id`.
* `model_version` in responses is the card version, `"1"`.

## 2. Server

### `GET /v2` (aliases: `/v2/`, `/v1`, `/v1/`)

```json
{"name": "oip-resnet18", "version": "1.0.0", "extensions": ["..."]}
```

### `GET /v2/health/live`

```json
{"live": true}
```

### `GET /v2/health/ready`

```json
{"live": true, "ready": true}
```

Ready means: model loaded, model card consistent with the graph, the start-up self-test
inference succeeded. If the model cannot be loaded the process exits at start-up instead.

### `GET /`

Human-readable index of the server (name, version, model, endpoint list).

## 3. Models

### `GET /v2/models`

```json
{
  "models": [
    {"name": "resnet18", "versions": ["1"], "platform": "onnx_onnxv1", "ready": true}
  ]
}
```

### `GET /v2/models/{model}` and `GET /v2/models/{model}/versions/{version}`

```json
{
  "name": "resnet18",
  "versions": ["1"],
  "platform": "onnx_onnxv1",
  "inputs":  [{"name": "pixel_values", "datatype": "FP32", "shape": [-1, 3, 224, 224]}],
  "outputs": [{"name": "logits",       "datatype": "FP32", "shape": [-1, 1000]}]
}
```

`-1` marks a variable dimension; only the batch axis may vary, and it must be in
`1 .. MAX_BATCH_SIZE`. Unknown model or version: `404 {"error": ...}`.

### `GET /v2/models/{model}/ready` and `/v2/models/{model}/versions/{version}/ready`

```json
{"name": "resnet18", "ready": true}
```

Unknown model or version: `404 {"error": ...}` (the error object, not a ready=false body).

### Aliases

Every model route is also available under `/v1/models/...`, and inference additionally under
`POST /v2/models/{model}:predict` and `POST /v2/models/{model}/versions/{version}:predict`.

## 4. Inference

### `POST /v2/models/{model}/infer`
### `POST /v2/models/{model}/versions/{version}/infer`
### `POST /v2/models/{model}:predict`, `POST /v2/models/{model}/versions/{version}:predict`

Request:

```jsonc
{
  "id": "req-1",                        // optional
  "inputs": [{
    "name": "pixel_values",
    "datatype": "FP32",                 // must equal the declared type
    "shape": [1, 3, 224, 224],          // rank 4; dims 1..3 must be 3, 224, 224; dim 0 is the batch
    "data": [0.1, -0.2, /* ... */]      // 150528 numbers; nested [1][3][224][224] also accepted
  }],
  "outputs": [{"name": "logits"}]       // optional; omitted or [] => all outputs
}
```

Response `200`:

```jsonc
{
  "model_name": "resnet18",
  "model_version": "1",
  "id": "req-1",                        // only if the request had "id"
  "outputs": [{
    "name": "logits",
    "datatype": "FP32",
    "shape": [1, 1000],
    "data": [/* 1000 numbers, row-major */]
  }]
}
```

With a batch of `N`: `shape` is `[N, 1000]`, `data` has `N * 1000` numbers, row-major
(image 0's 1000 logits first). Results are deterministic: the same request returns the same
numbers. Batch independence holds: `infer(batch of N)[i] == infer(batch of 1 for image i)[0]`
(up to float rounding of the BLAS kernels, < 1e-4).

### Validation order (and the message you get)

The server validates the request against the model card **before** doing any arithmetic:

1. body is a JSON object, member `inputs` is a non-empty list of objects;
2. every tensor has a string `name`, `datatype`, `shape`, `data` (a missing member is a 400);
3. the names form exactly the set of inputs declared by the card — an unknown name, a
   duplicate name, a missing declared input, or an extra tensor is a 400;
4. `datatype` equals the declared one (`FP32`);
5. `shape` is a list of integers of the declared rank; fixed dimensions match; the batch axis
   is `1 .. MAX_BATCH_SIZE` (a batch above the limit is rejected before data is decoded);
6. `data` is a list (or nested list) of exactly `prod(shape)` finite numbers representable in
   FP32 — wrong length, non-numeric values, `NaN`/`Infinity`, overflow to infinity;
7. `outputs`, if present, is a list of objects naming only outputs of the card.

Request body larger than `MAX_BODY_BYTES` → `413` before step 1 (and before routing, so an
oversized body sent to an unknown model is 413, not 404; a declared `Content-Length` is checked
without reading the payload). Wrong HTTP method → `405`. On every one of those error paths the
request body is still consumed, so the connection stays usable and a client that is still
uploading does not get a reset.

The messages name the offending tensor and the violated rule, e.g.

```json
{"error": "input tensor 'pixel_values': shape [1, 3, 224, 224] requires 150528 elements, got 150527"}
{"error": "input tensor 'pixel_values': shape dimension 2 must be 224 (declared shape [-1, 3, 224, 224]), got 256"}
{"error": "input tensor 'pixel_values': datatype must be 'FP32' (as declared in the model metadata), got 'FP64'"}
{"error": "input tensor 'pixel_values': batch size 40 exceeds the maximum allowed batch size of 32"}
{"error": "input tensor 'pixel_values': 'data' contains non-finite values (NaN or Infinity)"}
{"error": "unknown input tensor 'other'; this model expects ['pixel_values']"}
{"error": "model 'resnet18' has no version '9'; available versions: ['1']"}
{"error": "model 'nope' not found; the server serves 'resnet18'"}
{"error": "request body is not valid JSON: Expecting value (line 1, column 1)"}
```

## 5. Status codes

| HTTP | gRPC code | Meaning |
|---:|---|---|
| 200 | `OK` | success |
| 400 | `INVALID_ARGUMENT` | malformed request, validation failure |
| 404 | `NOT_FOUND` | unknown model or version, unknown route |
| 405 | — | HTTP method not allowed for an existing route (REST only; gRPC has no equivalent) |
| 413 | `RESOURCE_EXHAUSTED` | body over `MAX_BODY_BYTES` |
| 500 | `INTERNAL` | only for a server bug; never produced by malformed input, and no traceback is returned |

Unknown routes also answer with the error object: `404 {"error": "Not Found"}`, and a wrong
method with `405 {"error": "Method Not Allowed"}`.

## 6. gRPC

Service `inference.GRPCInferenceService`, defined by
[`proto/open_inference_grpc.proto`](../proto/open_inference_grpc.proto) (the OIP proto). All six
RPCs are implemented on one port shared by all workers:

| RPC | Notes |
|---|---|
| `ServerLive`, `ServerReady` | as the REST health endpoints |
| `ServerMetadata` | `name`, `version`, `extensions` |
| `ModelMetadata`, `ModelReady` | as the REST model endpoints; the request `version` is honoured; `ModelMetadata` with an unknown model or version → `NOT_FOUND`; `ModelReady` answers `ready = false` for an unknown model or version (the REST `/ready` route answers 404) |
| `ModelInfer` | inputs via `raw_input_contents` (little-endian FP32 bytes, `4 * count` bytes) or typed `contents.fp32_contents`; the response always uses `raw_output_contents` (little-endian FP32) |

`ModelInfer` maps validation failures to `INVALID_ARGUMENT` with the same messages as REST;
`NOT_FOUND` is used for an unknown model or version. `raw_input_contents` must have exactly
one entry per input tensor, or be empty when typed contents are used.

Python example: [`scripts/grpc_check.py`](../scripts/grpc_check.py) (`grpcio` only, uses the
committed stubs).

## 7. Limits and configuration defaults

| Limit | Default | Enforced |
|---|---:|---|
| Batch size | 32 | against the declared `shape[0]`, before decoding data |
| Request body | 32 MiB (33554432 bytes) | HTTP middleware, before JSON parsing; gRPC message limit |
| Concurrent inferences | 2 per worker | semaphore; additional requests wait (they are not rejected) |
| Workers | `min(4, cpu_count)` | `WEB_CONCURRENCY` |
| Fixed tensor dims | 3 × 224 × 224 | validation, step 5 |

## 8. Caching and side effects

None. The server is stateless between requests: no request is ever remembered, no files are
written, inference does not allocate GPU memory or spawn processes per request. Logs are emitted
to stdout/stderr only (no access log unless `ACCESS_LOG=1`).
