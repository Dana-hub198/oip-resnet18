"""Contract tests for the OIP REST API (``app/main.py``)."""

from __future__ import annotations

import math

import pytest

MODEL = "tiny"
TENSOR = "pixel_values"


# --------------------------------------------------------------------------- #
# server metadata and health
# --------------------------------------------------------------------------- #


def test_server_metadata(client):
    response = client.get("/v2")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["name"], str) and body["name"]
    assert isinstance(body["version"], str) and body["version"]
    assert isinstance(body["extensions"], list) and all(isinstance(x, str) for x in body["extensions"])


@pytest.mark.parametrize("path", ["/v2/", "/v1", "/v1/"])
def test_server_metadata_aliases(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert set(response.json()) == {"name", "version", "extensions"}


def test_server_live(client):
    response = client.get("/v2/health/live")
    assert response.status_code == 200
    assert response.json()["live"] is True


def test_server_ready(client):
    response = client.get("/v2/health/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["live"] is True and body["ready"] is True


def test_index_lists_endpoints(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == MODEL
    assert any("/v2/models/{model_name}/infer" in e for e in body["endpoints"])


def test_openapi_schema_is_served(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/v2/models/{model_name}/infer" in paths
    assert "/v2/models/{model_name}" in paths
    assert "/v2/health/live" in paths
    assert "/v2/health/ready" in paths


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #


def test_model_list(client):
    response = client.get("/v2/models")
    assert response.status_code == 200
    models = response.json()["models"]
    assert [m["name"] for m in models] == [MODEL]
    assert models[0]["ready"] is True
    assert models[0]["versions"] == ["1"]
    assert models[0]["platform"] == "onnx_onnxv1"


def test_model_metadata_matches_contract(client):
    response = client.get(f"/v2/models/{MODEL}")
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "name": MODEL,
        "versions": ["1"],
        "platform": "onnx_onnxv1",
        "inputs": [{"name": TENSOR, "datatype": "FP32", "shape": [-1, 3, 8, 8]}],
        "outputs": [{"name": "logits", "datatype": "FP32", "shape": [-1, 10]}],
    }


def test_model_metadata_with_version(client):
    response = client.get(f"/v2/models/{MODEL}/versions/1")
    assert response.status_code == 200
    assert response.json()["name"] == MODEL


def test_model_metadata_unknown_version(client):
    response = client.get(f"/v2/models/{MODEL}/versions/999")
    assert response.status_code == 404
    assert "error" in response.json() and isinstance(response.json()["error"], str)


def test_model_metadata_unknown_model(client):
    response = client.get("/v2/models/does-not-exist")
    assert response.status_code == 404
    assert set(response.json()) == {"error"}


def test_model_ready(client):
    response = client.get(f"/v2/models/{MODEL}/ready")
    assert response.status_code == 200
    assert response.json() == {"name": MODEL, "ready": True}


def test_model_ready_with_version(client):
    assert client.get(f"/v2/models/{MODEL}/versions/1/ready").json() == {"name": MODEL, "ready": True}
    assert client.get(f"/v2/models/{MODEL}/versions/2/ready").status_code == 404


def test_model_ready_unknown_model_is_error_object(client):
    response = client.get("/v2/models/nope/ready")
    assert response.status_code == 404
    assert isinstance(response.json()["error"], str)


def test_v1_aliases(client):
    assert client.get("/v1/models").status_code == 200
    assert client.get(f"/v1/models/{MODEL}").json()["name"] == MODEL
    assert client.get(f"/v1/models/{MODEL}/ready").json()["ready"] is True


# --------------------------------------------------------------------------- #
# inference: happy path
# --------------------------------------------------------------------------- #


def test_infer_flat_data(client, make_payload):
    payload = make_payload(batch=1)
    payload["id"] = "request-1"
    response = client.post(f"/v2/models/{MODEL}/infer", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == MODEL
    assert body["model_version"] == "1"
    assert body["id"] == "request-1"
    assert len(body["outputs"]) == 1
    output = body["outputs"][0]
    assert output["name"] == "logits"
    assert output["datatype"] == "FP32"
    assert output["shape"] == [1, 10]
    assert len(output["data"]) == 10
    assert all(isinstance(v, float) for v in output["data"])


def test_infer_nested_data_equals_flat_data(client, make_payload):
    flat = client.post(f"/v2/models/{MODEL}/infer", json=make_payload(batch=2, seed=5))
    nested = client.post(f"/v2/models/{MODEL}/infer", json=make_payload(batch=2, seed=5, nested=True))
    assert flat.status_code == nested.status_code == 200
    assert flat.json()["outputs"] == nested.json()["outputs"]


def test_infer_without_id_omits_id(client, make_payload):
    body = client.post(f"/v2/models/{MODEL}/infer", json=make_payload()).json()
    assert "id" not in body


def test_infer_integer_id_is_echoed_as_string(client, make_payload):
    payload = make_payload()
    payload["id"] = 42
    body = client.post(f"/v2/models/{MODEL}/infer", json=payload).json()
    assert body["id"] == "42"


def test_infer_extra_members_are_ignored(client, make_payload):
    payload = make_payload()
    payload["parameters"] = {"content_type": "np"}
    payload["inputs"][0]["parameters"] = {"binary_data_size": 768}
    payload["unknown_member"] = {"anything": [1, 2, 3]}
    response = client.post(f"/v2/models/{MODEL}/infer", json=payload)
    assert response.status_code == 200


def test_infer_batch(client, make_payload):
    response = client.post(f"/v2/models/{MODEL}/infer", json=make_payload(batch=4))
    assert response.status_code == 200
    output = response.json()["outputs"][0]
    assert output["shape"] == [4, 10]
    assert len(output["data"]) == 40


def test_infer_requested_outputs_subset(client, make_payload):
    payload = make_payload()
    payload["outputs"] = [{"name": "logits"}]
    body = client.post(f"/v2/models/{MODEL}/infer", json=payload).json()
    assert [o["name"] for o in body["outputs"]] == ["logits"]


def test_infer_empty_outputs_list_means_all_outputs(client, make_payload):
    payload = make_payload()
    payload["outputs"] = []
    body = client.post(f"/v2/models/{MODEL}/infer", json=payload).json()
    assert [o["name"] for o in body["outputs"]] == ["logits"]


def test_infer_with_version_and_aliases(client, make_payload):
    payload = make_payload()
    for path in (
        f"/v2/models/{MODEL}/versions/1/infer",
        f"/v2/models/{MODEL}:predict",
        f"/v2/models/{MODEL}/versions/1:predict",
        f"/v1/models/{MODEL}/infer",
        f"/v1/models/{MODEL}/versions/1/infer",
        f"/v1/models/{MODEL}:predict",
    ):
        response = client.post(path, json=payload)
        assert response.status_code == 200, path
        assert response.json()["model_name"] == MODEL


def test_infer_is_deterministic(client, make_payload):
    payload = make_payload(seed=9)
    first = client.post(f"/v2/models/{MODEL}/infer", json=payload).json()
    second = client.post(f"/v2/models/{MODEL}/infer", json=payload).json()
    assert first["outputs"] == second["outputs"]


def test_infer_output_is_always_finite(client, make_payload):
    # 1e38 is a valid FP32 value, but the layer arithmetic overflows to +-Inf.
    # The server must still answer with valid JSON (Infinity is not JSON).
    payload = make_payload()
    payload["inputs"][0]["data"] = [1e38] * 192
    response = client.post(f"/v2/models/{MODEL}/infer", json=payload)
    assert response.status_code == 200
    assert all(math.isfinite(v) for v in response.json()["outputs"][0]["data"])
    assert b"Infinity" not in response.content and b"NaN" not in response.content


def test_infer_unknown_model(client, make_payload):
    response = client.post("/v2/models/nope/infer", json=make_payload())
    assert response.status_code == 404
    assert set(response.json()) == {"error"}


def test_infer_unknown_version(client, make_payload):
    response = client.post(f"/v2/models/{MODEL}/versions/7/infer", json=make_payload())
    assert response.status_code == 404


def test_unknown_route_returns_error_object(client):
    response = client.get("/v2/models/tiny/something-else")
    assert response.status_code == 404
    assert set(response.json()) == {"error"}


def test_method_not_allowed_returns_error_object(client):
    response = client.get(f"/v2/models/{MODEL}/infer")
    assert response.status_code == 405
    assert set(response.json()) == {"error"}
