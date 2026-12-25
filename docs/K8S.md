# HW2 — Running oip-resnet18 in Kubernetes

The Kubernetes manifests live in [`k8s/`](../k8s), the checker configuration is
[`check.yaml`](../check.yaml) in the repository root, and the example requests
are in [`examples/`](../examples). This document explains what each manifest
does, how it maps to the grading criteria, and how to try every scenario by hand.

```
k8s/                         (only manifests: `kubectl apply -f k8s/` works as is)
  00-configmap.yaml          ConfigMap  inference-config   MODEL_NAME, MODEL_PATH, ...
  01-secret.yaml             Secret     inference-db       credentials of the test feature DB
  02-pvc.yaml                PVC        inference-data     the volume with the model file
  03-job-model-download.yaml Job        model-download     copies the model onto the PVC
  04-deployment.yaml         Deployment inference          2 replicas, probes, resources
  05-service.yaml            Service    inference          ClusterIP 8080 (http) / 5001 (grpc)
  06-hpa.yaml                HPA        inference          CPU, 2..3 replicas          [extra]
  07-feature-db.yaml         PostgreSQL inference-db + PVC inference-db-data             [extra]
  08-feature-db-sql.yaml     ConfigMap  inference-db-sql   schema.sql + seed.sql
  09-job-db-init.yaml        Job        inference-db-init  creates and seeds the table
check.yaml                   what the course checker should use (transport, port, request, extras)
examples/
  inference-request.json     example inference body (pixel_values 1x3x224x224)
  inference-request.sh       port-forward + curl wrapper for the body above
  db-inference-request.json  request served from the feature DB (parameters.feature_id)
  db-change-features.sql     changes a feature row: the same request gets a new answer
```

`check.yaml` and the examples deliberately sit **outside** `k8s/`: `kubectl apply -f k8s/`
reads every `.yaml`/`.yml`/`.json` file in the directory, and a non-manifest file there
would make it fail.

## Prerequisites

* a cluster where you are admin, with a default StorageClass (kind, k3d, minikube)
* `metrics-server` for the HPA (kind/k3d do not ship it; install it once, see below)
* the images published by the **publish** workflow (Actions → publish → Run workflow):
  `ghcr.io/dana-hub198/oip-resnet18:1.0.0` and `:2.0.0` (the package is public)

```bash
# metrics-server (needed only for the HPA)
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
# for kind / k3d only: the API server has no kubelet certificates
kubectl patch deployment metrics-server -n kube-system --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
```

## Deploy

The manifests use no fixed namespace, so they can be applied into any namespace:

```bash
kubectl create namespace hw2
kubectl apply -n hw2 -f k8s/
kubectl -n hw2 get pods,jobs,pvc,hpa -w
```

What happens, in order (the manifests are named 00..09, so `kubectl apply -f k8s/` applies them in this order):

1. ConfigMap `inference-config`, Secret `inference-db`, PVCs `inference-data` and `inference-db-data`.
2. Job `model-download` copies the model from the image to the PVC, verifies its
   SHA-256 (`5d931fd0…`) and atomically renames `model.onnx.part` → `model.onnx`.
3. Deployment `inference` starts two replicas. They come up **before** the model may be
   on the volume: `/v2/health/live` answers immediately, `/v2/health/ready` answers
   **503 `{"live": true, "ready": false}`** while `MODEL_PATH` does not exist yet; the
   server retries the load every second and flips to 200 as soon as the file is there
   (the readinessProbe then marks the pod Ready — no restart needed).
4. PostgreSQL `inference-db` starts; Job `inference-db-init` waits for it, creates
   the table `features` and seeds `img-zeros`, `img-half`, `img-gradient`.
5. HPA `inference` takes over the replica count: 2 at rest, up to 3 by CPU.

## Quick checks

```bash
kubectl -n hw2 get deploy,pod,svc,hpa,pvc,job
kubectl -n hw2 get pvc inference-data -o jsonpath='{.spec.accessModes}{"\n"}'
kubectl -n hw2 exec deploy/inference-db -- sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT id, array_length(data,1) FROM features"'

# Service by DNS from another Pod in the namespace
kubectl -n hw2 run dns-check --rm -it --restart=Never --image=curlimages/curl -- \
  curl -s http://inference:8080/v2/health/ready

# port-forward: metadata and inference
kubectl -n hw2 port-forward svc/inference 8080:8080 &
curl -s http://127.0.0.1:8080/v2/models/resnet18
./examples/inference-request.sh resnet18 8080
```

## Criteria → what to look at

| Criterion | Where it is implemented | How to check |
|---|---|---|
| 2 replicas, image version pinned, resources | `04-deployment.yaml`: `replicas: 2`, image `…:1.0.0`, requests `250m/512Mi`, limits `1/1Gi` | `kubectl get deploy inference -o jsonpath='{.spec.replicas}{"\n"}{.spec.template.spec.containers[0].image}'` |
| ClusterIP Service + inference example | `05-service.yaml` | `kubectl get svc inference`; `examples/inference-request.json` / `.sh` |
| MODEL_NAME / MODEL_PATH from ConfigMap | `00-configmap.yaml` + `configMapKeyRef` in the Deployment | change `MODEL_NAME` (e.g. to `resnet18-hw2`), `kubectl rollout restart deploy/inference`, then `curl …/v2/models/resnet18-hw2` returns `"name": "resnet18-hw2"` |
| PVC + Job downloads the model + read-only mount | `02-pvc.yaml`, `03-job-model-download.yaml`, `volumeMounts.readOnly: true` | `kubectl get job model-download`; `kubectl exec deploy/inference -- ls -l /data/model.onnx`; delete a pod → the new one is Ready without a new download |
| readinessProbe / livenessProbe | `04-deployment.yaml` (`/v2/health/ready`, `/v2/health/live`) | kill the model file → pod NotReady; delete a pod → Deployment recreates it, two ready replicas again |
| [extra] upgrade and rollback | two images: `:1.0.0` → model version `"1"`, server `1.0.0`; `:2.0.0` → `"2"` / `2.0.0` | see below |
| [extra] HPA by CPU 2..3 | `06-hpa.yaml` | see below |
| [extra] feature DB with credentials from the Secret | `01-secret.yaml`, `07..09`, `app/feature_store.py` | see below |

## Extra 1 — upgrade and rollback (metadata differ)

```bash
kubectl -n hw2 get deploy inference -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}'
curl -s http://127.0.0.1:8080/v2 | python3 -c 'import json,sys; print("server", json.load(sys.stdin)["version"])'
curl -s http://127.0.0.1:8080/v2/models/resnet18 | python3 -c 'import json,sys; print("model", json.load(sys.stdin)["versions"])'
# server 1.0.0, model ['1']

kubectl -n hw2 set image deployment/inference inference=ghcr.io/dana-hub198/oip-resnet18:2.0.0
kubectl -n hw2 rollout status deployment/inference
# now: server 2.0.0, model ['2']   (and the pods are replaced one by one: maxUnavailable 0)

kubectl -n hw2 rollout undo deployment/inference
kubectl -n hw2 rollout status deployment/inference
# back to: server 1.0.0, model ['1']
kubectl -n hw2 rollout history deployment/inference
```

The versions come from build arguments baked into the images
(`APP_VERSION` → `SERVER_VERSION` → `GET /v2`; `MODEL_VERSION` → model metadata
`versions`), see `Dockerfile` and `.github/workflows/publish.yml`.

## Extra 2 — HPA under load

```bash
kubectl -n hw2 get hpa inference -w          # TARGETS  x%/60%, REPLICAS 2 → 3 → 2
kubectl -n hw2 port-forward svc/inference 8080:8080 &

# from the repository root (needs httpx: pip install -r requirements-dev.txt)
python loadtest/loadtest.py --url http://127.0.0.1:8080 --concurrency 8 --duration 180 --name hpa-demo
# stop the load; within ~30-60 s HPA scales back to 2
```

A CPU-bounded worker (limit 1 CPU, request 250m) reaches ~400% of its request
under 8 concurrent inference clients, so the 60% target is crossed quickly and
HPA adds the third replica. `behavior.scaleDown.stabilizationWindowSeconds` is
30 s, so the return to two replicas is quick.

## Extra 3 — features from PostgreSQL

The inference API accepts a request without `inputs` but with
`parameters.feature_id`: the server reads `datatype`, `shape` and the flattened
`data` of that row from the table `features` (connection settings from the
Secret `inference-db`) and feeds the vector to the model's input tensor.
The response echoes `parameters.feature_id` and `parameters.feature_source: "postgres"`.

```bash
# 1) the example request: feature_id = img-zeros
curl -s -X POST http://127.0.0.1:8080/v2/models/resnet18/infer \
  -H 'Content-Type: application/json' --data-binary @examples/db-inference-request.json

# 2) change the features in the database (all zeros -> all 0.5)
kubectl -n hw2 exec -i deploy/inference-db -- sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
  < examples/db-change-features.sql

# 3) the same request now returns different logits (max |Δ| ≈ 0.79, top-5 order changes)
curl -s -X POST http://127.0.0.1:8080/v2/models/resnet18/infer \
  -H 'Content-Type: application/json' --data-binary @examples/db-inference-request.json
```

Unknown `feature_id` → 404 `{"error": "feature '…' is not in the feature store table 'features'"}`;
an unreachable database → 503. Without `parameters.feature_id` the server behaves
exactly as in HW1 (inputs in the request body), so the feature store is optional.

## check.yaml

`check.yaml` (repository root) tells the checker:

* `transport: http`, `port: 8080`
* `request_path` / `example_request` / `request`: `examples/inference-request.json`
* the fixed names (`deployment`, `service`, `hpa`, `configmap`, `pvc`, `job`, `secret`)
* `selected_extras: [rollback, hpa, db]` and an `extras:` section with the
  parameters of each: the two images and how to switch between them, HPA 2..3
  at 60% CPU, and the DB table/columns/feature id plus the SQL that changes
  the features and the request that reads them.

## Cleanup

```bash
kubectl delete namespace hw2
```
