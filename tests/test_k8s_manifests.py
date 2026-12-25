"""Static checks of the HW2 Kubernetes manifests (k8s/) and check.yaml.

No cluster is needed: the files are parsed as YAML and the requirements of the
task are asserted directly (fixed names, 2 replicas, pinned image, resources,
ConfigMap wiring, PVC mounted read-only, probes, HPA 2..3, the feature store).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
K8S = ROOT / "k8s"


def load_objects():
    objects = {}
    for path in sorted(K8S.glob("*.yaml")):
        if path.name == "check.yaml":
            continue
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if doc is None:
                continue
            key = (doc["kind"], doc["metadata"]["name"])
            assert key not in objects, f"duplicate {key}"
            objects[key] = doc
    return objects


@pytest.fixture(scope="module")
def objects():
    return load_objects()


@pytest.fixture(scope="module")
def deployment(objects):
    return objects[("Deployment", "inference")]


@pytest.fixture(scope="module")
def container(deployment):
    return deployment["spec"]["template"]["spec"]["containers"][0]


@pytest.fixture(scope="module")
def check():
    return yaml.safe_load((ROOT / "check.yaml").read_text(encoding="utf-8"))


def test_check_yaml_is_not_a_manifest():
    # `kubectl apply -f k8s/` must not choke on check.yaml: it lives in the repo root,
    # and k8s/ holds only Kubernetes manifests (and nothing with a .json/.yaml suffix
    # that is not a manifest).
    assert not (K8S / "check.yaml").exists()
    for path in K8S.rglob("*"):
        if path.is_file():
            assert path.suffix in {".yaml", ".yml"}
            docs = [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]
            assert docs and all("kind" in d and "apiVersion" in d for d in docs), path


def test_all_required_objects_exist(objects):
    for kind, name in [
        ("Deployment", "inference"),
        ("Service", "inference"),
        ("HorizontalPodAutoscaler", "inference"),
        ("ConfigMap", "inference-config"),
        ("PersistentVolumeClaim", "inference-data"),
        ("Job", "model-download"),
        ("Secret", "inference-db"),
    ]:
        assert (kind, name) in objects, f"{kind}/{name} is missing"


def test_every_manifest_has_labels(objects):
    for (kind, name), doc in objects.items():
        assert doc["metadata"].get("labels"), f"{kind}/{name} has no labels"


# --------------------------------------------------------------------------- #
# Deployment
# --------------------------------------------------------------------------- #


def test_deployment_has_two_replicas(deployment):
    assert deployment["spec"]["replicas"] == 2
    assert deployment["spec"]["selector"]["matchLabels"] == {"app": "inference"}
    pod_labels = deployment["spec"]["template"]["metadata"]["labels"]
    assert pod_labels["app"] == "inference"


def test_image_version_is_pinned(container):
    image = container["image"]
    assert image.startswith("ghcr.io/dana-hub198/oip-resnet18:")
    tag = image.rsplit(":", 1)[1]
    assert tag and tag != "latest", "the image must be pinned to a fixed tag, not :latest"
    assert container.get("imagePullPolicy", "IfNotPresent") != "Always"


def test_resources_requests_and_limits(container):
    resources = container["resources"]
    assert resources["requests"]["cpu"] and resources["requests"]["memory"]
    assert resources["limits"]["cpu"] and resources["limits"]["memory"]


def test_model_name_and_path_come_from_the_configmap(container):
    env = {item["name"]: item for item in container["env"]}
    for name in ("MODEL_NAME", "MODEL_PATH"):
        ref = env[name]["valueFrom"]["configMapKeyRef"]
        assert ref["name"] == "inference-config"
        assert ref["key"] == name
    # all other settings (ports, DB_HOST, ...) are injected with envFrom
    assert {"configMapRef": {"name": "inference-config"}} in container["envFrom"]


def test_db_credentials_come_from_the_secret(container):
    env = {item["name"]: item for item in container["env"]}
    for env_name, key in [
        ("DB_NAME", "POSTGRES_DB"),
        ("DB_USER", "POSTGRES_USER"),
        ("DB_PASSWORD", "POSTGRES_PASSWORD"),
    ]:
        ref = env[env_name]["valueFrom"]["secretKeyRef"]
        assert ref == {"name": "inference-db", "key": key}


def test_model_volume_is_mounted_read_only(deployment, container):
    mount = next(m for m in container["volumeMounts"] if m["mountPath"] == "/data")
    assert mount["readOnly"] is True
    volumes = deployment["spec"]["template"]["spec"]["volumes"]
    volume = next(v for v in volumes if v["name"] == mount["name"])
    claim = volume["persistentVolumeClaim"]
    assert claim["claimName"] == "inference-data"
    assert claim.get("readOnly", True) is True


def test_probes(container):
    readiness = container["readinessProbe"]["httpGet"]
    liveness = container["livenessProbe"]["httpGet"]
    assert readiness["path"] == "/v2/health/ready"
    assert liveness["path"] == "/v2/health/live"
    assert readiness["port"] == "http" and liveness["port"] == "http"
    assert container["readinessProbe"]["periodSeconds"] <= 5
    assert container["livenessProbe"]["periodSeconds"] >= 5


def test_container_is_hardened(container):
    context = container["securityContext"]
    assert context["readOnlyRootFilesystem"] is True
    assert context["allowPrivilegeEscalation"] is False
    assert context["capabilities"]["drop"] == ["ALL"]


# --------------------------------------------------------------------------- #
# other objects
# --------------------------------------------------------------------------- #


def test_service_is_clusterip(objects):
    service = objects[("Service", "inference")]
    assert service["spec"]["type"] == "ClusterIP"
    assert service["spec"]["selector"] == {"app": "inference"}
    ports = {p["name"]: (p["port"], p["targetPort"]) for p in service["spec"]["ports"]}
    assert ports["http"] == (8080, "http")
    assert ports["grpc"] == (5001, "grpc")


def test_hpa_scales_two_to_three_by_cpu(objects):
    hpa = objects[("HorizontalPodAutoscaler", "inference")]
    assert hpa["apiVersion"] == "autoscaling/v2"
    assert hpa["spec"]["scaleTargetRef"] == {"apiVersion": "apps/v1", "kind": "Deployment", "name": "inference"}
    assert (hpa["spec"]["minReplicas"], hpa["spec"]["maxReplicas"]) == (2, 3)
    metric = hpa["spec"]["metrics"][0]
    assert metric["type"] == "Resource" and metric["resource"]["name"] == "cpu"
    assert metric["resource"]["target"]["type"] == "Utilization"
    assert metric["resource"]["target"]["averageUtilization"] > 0
    assert hpa["spec"]["behavior"]["scaleDown"]["stabilizationWindowSeconds"] <= 60


def test_configmap_carries_model_name_and_path(objects):
    data = objects[("ConfigMap", "inference-config")]["data"]
    assert data["MODEL_NAME"] and data["MODEL_PATH"]
    assert data["MODEL_PATH"].startswith("/data/")


def test_model_download_job_uses_the_pvc(objects, container):
    job = objects[("Job", "model-download")]
    pod = job["spec"]["template"]["spec"]
    mount = next(m for m in pod["containers"][0]["volumeMounts"] if m["mountPath"] == "/data")
    assert "readOnly" not in mount or mount.get("readOnly") is False
    volume = next(v for v in pod["volumes"] if v["name"] == mount["name"])
    assert volume["persistentVolumeClaim"]["claimName"] == "inference-data"
    assert pod["restartPolicy"] == "Never"
    # the model is copied from the same image the Deployment runs
    assert pod["containers"][0]["image"].startswith("ghcr.io/dana-hub198/oip-resnet18:")
    args = " ".join(pod["containers"][0]["args"])
    assert "/data/model.onnx" in args and "sha256sum" in args


def test_pvc(objects):
    pvc = objects[("PersistentVolumeClaim", "inference-data")]
    assert pvc["spec"]["accessModes"] == ["ReadWriteOnce"]
    assert pvc["spec"]["resources"]["requests"]["storage"] == "1Gi"


def test_secret_keys(objects):
    data = objects[("Secret", "inference-db")]["stringData"]
    assert set(data) >= {"POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD"}
    # the same keys the model-download job's image and the DB expect
    assert data["POSTGRES_DB"] == "features"


def test_feature_db_and_seed(objects):
    db = objects[("Deployment", "inference-db")]
    postgres = db["spec"]["template"]["spec"]["containers"][0]
    assert postgres["image"].startswith("postgres:")
    assert {"secretRef": {"name": "inference-db"}} in postgres["envFrom"]
    db_service = objects[("Service", "inference-db")]
    assert db_service["spec"]["ports"][0]["port"] == 5432

    sql = objects[("ConfigMap", "inference-db-sql")]["data"]
    assert "CREATE TABLE IF NOT EXISTS features" in sql["schema.sql"]
    for column in ("datatype", "shape", "data"):
        assert column in sql["schema.sql"]
    assert "ON CONFLICT (id) DO NOTHING" in sql["seed.sql"]
    for feature_id in ("img-zeros", "img-half", "img-gradient"):
        assert feature_id in sql["seed.sql"]

    init = objects[("Job", "inference-db-init")]
    pod = init["spec"]["template"]["spec"]
    assert pod["restartPolicy"] == "Never"
    script = " ".join(pod["containers"][0]["args"])
    assert "pg_isready" in script and "schema.sql" in script and "seed.sql" in script
    volume = pod["volumes"][0]
    assert volume["configMap"]["name"] == "inference-db-sql"


# --------------------------------------------------------------------------- #
# check.yaml + example requests
# --------------------------------------------------------------------------- #


def test_check_yaml_transport_port_and_request(check):
    assert check["transport"] == "http"
    assert check["port"] == 8080
    for key in ("request_path", "example_request", "request"):
        assert check[key] == "examples/inference-request.json"
        assert (ROOT / check[key]).is_file()
    assert (ROOT / check["request_command"]).is_file()


def test_check_yaml_names(check):
    assert check["deployment"] == "inference"
    assert check["service"] == "inference"
    assert check["hpa"] == "inference"
    assert check["configmap"] == "inference-config"
    assert check["pvc"] == "inference-data"
    assert check["job"] == "model-download"
    assert check["secret"] == "inference-db"


def test_check_yaml_extras(check, container):
    extras = check["extras"]
    assert set(check["selected_extras"]) == set(extras)
    assert extras["rollback"]["enabled"] and extras["hpa"]["enabled"] and extras["db"]["enabled"]

    # the rollback pair really points at two different image versions of the deployment
    assert extras["rollback"]["image_from"] != extras["rollback"]["image_to"]
    assert container["image"] == extras["rollback"]["image_from"]
    image_base = container["image"].rsplit(":", 1)[0]
    assert extras["rollback"]["image_to"].rsplit(":", 1)[0] == image_base

    assert extras["hpa"]["min_replicas"] == 2 and extras["hpa"]["max_replicas"] == 3

    db = extras["db"]
    assert (ROOT / db["example_request"]).is_file()
    assert (ROOT / db["change_features_sql"]).is_file()


def test_example_inference_request_matches_the_model_signature():
    body = json.loads((ROOT / "examples/inference-request.json").read_text(encoding="utf-8"))
    assert body["outputs"] == [{"name": "logits"}]
    (tensor,) = body["inputs"]
    assert tensor["name"] == "pixel_values"
    assert tensor["datatype"] == "FP32"
    assert tensor["shape"] == [1, 3, 224, 224]
    assert len(tensor["data"]) == 3 * 224 * 224 == 150528
    assert all(-1.0 <= v <= 1.0 for v in tensor["data"][:100])


def test_example_db_request(check):
    body = json.loads((ROOT / check["extras"]["db"]["example_request"]).read_text(encoding="utf-8"))
    assert "inputs" not in body
    assert body["parameters"]["feature_id"] == check["extras"]["db"]["feature_id"] == "img-zeros"
    assert body["outputs"] == [{"name": "logits"}]
