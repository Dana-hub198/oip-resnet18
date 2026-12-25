#!/usr/bin/env bash
# Example inference request against the ClusterIP Service `inference`.
#
#   kubectl port-forward svc/inference 8080:8080
#   ./examples/inference-request.sh [MODEL_NAME] [PORT]
#
# From another Pod in the namespace no port-forward is needed:
#   curl http://inference:8080/v2/health/ready
set -euo pipefail

MODEL_NAME="${1:-resnet18}"
PORT="${2:-8080}"
BASE="http://127.0.0.1:${PORT}"
HERE="$(cd "$(dirname "$0")" && pwd)"

echo "== GET ${BASE}/v2/health/ready"
curl -fsS "${BASE}/v2/health/ready"; echo

echo "== GET ${BASE}/v2/models/${MODEL_NAME} (metadata: name, versions, inputs, outputs)"
curl -fsS "${BASE}/v2/models/${MODEL_NAME}"; echo

echo "== POST ${BASE}/v2/models/${MODEL_NAME}/infer (body: examples/inference-request.json)"
curl -fsS -X POST "${BASE}/v2/models/${MODEL_NAME}/infer" \
  -H 'Content-Type: application/json' \
  --data-binary "@${HERE}/inference-request.json" \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); o=d["outputs"][0]; print("model:", d["model_name"], "version:", d["model_version"]); print("output:", o["name"], o["shape"], len(o["data"]), "floats"); print("top-5 class ids:", sorted(range(len(o["data"])), key=lambda i: -o["data"][i])[:5])'
