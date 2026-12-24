"""Adversarial / malformed requests must produce a clean 4xx OIP error, never a 5xx.

This is the layer the fuzzer hits: every case below asserts the shared error
contract ``{"error": "<message>"}``.
"""

from __future__ import annotations

import copy
import json

import pytest

MODEL = "tiny"


def assert_error(response, status: int = 400) -> None:
    assert response.status_code == status, f"expected {status}, got {response.status_code}: {response.text[:300]}"
    body = response.json()
    assert set(body) == {"error"}, body
    assert isinstance(body["error"], str) and body["error"]


def post_raw(client, content: bytes):
    return client.post(f"/v2/models/{MODEL}/infer", content=content, headers={"content-type": "application/json"})


def mutate(make_payload, **changes):
    payload = make_payload()
    payload["inputs"][0].update(changes)
    return payload


# --------------------------------------------------------------------------- #
# body-level problems
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"   \n",
        b"not json",
        b'{"inputs": [}',
        b"[1, 2, 3]",
        b'"just a string"',
        b"null",
        b"12345",
        b"{",
        b"\xff\xfe\x00 garbage",
    ],
    ids=["empty", "whitespace", "text", "truncated", "array", "string", "null", "number", "brace", "binary"],
)
def test_malformed_bodies(client, content):
    assert_error(post_raw(client, content))


def test_missing_inputs_member(client):
    assert_error(post_raw(client, b"{}"))


@pytest.mark.parametrize("inputs", [None, "x", 5, [], {}, [None], [1], ["pixel_values"], [{}]])
def test_bad_inputs_member(client, make_payload, inputs):
    payload = make_payload()
    payload["inputs"] = inputs
    assert_error(post_raw(client, json.dumps(payload).encode()))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", None),
        ("name", ""),
        ("name", 5),
        ("name", ["pixel_values"]),
        ("name", "unknown_tensor"),
        ("name", "PIXEL_VALUES"),
    ],
)
def test_bad_input_name(client, make_payload, field, value):
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=mutate(make_payload, **{field: value})))


def test_input_name_missing(client, make_payload):
    payload = make_payload()
    del payload["inputs"][0]["name"]
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


@pytest.mark.parametrize(
    "datatype",
    ["FP64", "INT64", "fp32", "", "FLOAT32", "FP32 ", None, 4, "FP16", "BYTES", "UINT8", "BOOL"],
)
def test_bad_datatype(client, make_payload, datatype):
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=mutate(make_payload, datatype=datatype)))


def test_datatype_missing(client, make_payload):
    payload = make_payload()
    del payload["inputs"][0]["datatype"]
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


@pytest.mark.parametrize(
    "shape",
    [
        None,
        "1,3,8,8",
        192,
        {},
        [1, 3, 8],
        [1, 3, 8, 8, 1],
        [1, 4, 8, 8],
        [1, 3, 7, 8],
        [1, 3, 224, 224],
        [0, 3, 8, 8],
        [-1, 3, 8, 8],
        [1, 3, -8, 8],
        [1.0, 3, 8, 8],
        ["1", 3, 8, 8],
        [True, 3, 8, 8],
        [1, 3, 8, 1e3],
        [[1], 3, 8, 8],
        [5, 3, 8, 8],  # batch 5 > max batch size 4
    ],
)
def test_bad_shape(client, make_payload, shape):
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=mutate(make_payload, shape=shape)))


def test_shape_missing(client, make_payload):
    payload = make_payload()
    del payload["inputs"][0]["shape"]
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


# --------------------------------------------------------------------------- #
# data-level problems
# --------------------------------------------------------------------------- #


def test_data_missing(client, make_payload):
    payload = make_payload()
    del payload["inputs"][0]["data"]
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_data_null(client, make_payload):
    assert_error(
        client.post(
            f"/v2/models/{MODEL}/infer",
            json=make_payload()
            | {"inputs": [{"name": "pixel_values", "datatype": "FP32", "shape": [1, 3, 8, 8], "data": None}]},
        )
    )


def test_data_too_short(client, make_payload):
    payload = make_payload()
    payload["inputs"][0]["data"] = payload["inputs"][0]["data"][:-1]
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_data_too_long(client, make_payload):
    payload = make_payload()
    payload["inputs"][0]["data"] = payload["inputs"][0]["data"] + [0.0]
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_data_empty(client, make_payload):
    payload = make_payload()
    payload["inputs"][0]["data"] = []
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


@pytest.mark.parametrize(
    "bad_value",
    ["abc", {"a": 1}, [1, 2], ""],
)
def test_data_non_numeric(client, make_payload, bad_value):
    payload = make_payload()
    payload["inputs"][0]["data"][0] = bad_value
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_data_with_none(client, make_payload):
    payload = make_payload()
    payload["inputs"][0]["data"][0] = None
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_data_with_nan(client, make_payload):
    text = json.dumps(make_payload()).replace(str(make_payload()["inputs"][0]["data"][0]), "NaN", 1)
    assert_error(post_raw(client, text.encode()))


def test_data_with_infinity(client, make_payload):
    text = json.dumps(make_payload()).replace(str(make_payload()["inputs"][0]["data"][0]), "Infinity", 1)
    assert_error(post_raw(client, text.encode()))


def test_data_overflowing_float32(client, make_payload):
    payload = make_payload()
    payload["inputs"][0]["data"] = [1e300] * 192  # finite in JSON, +Inf in FP32
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_data_is_dict(client, make_payload):
    payload = make_payload()
    payload["inputs"][0]["data"] = {"0": 1.0}
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_data_ragged_nesting(client, make_payload):
    payload = make_payload()
    payload["inputs"][0]["data"] = [[0.0, 1.0], [2.0]]
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


# --------------------------------------------------------------------------- #
# structure-level problems
# --------------------------------------------------------------------------- #


def test_duplicate_input(client, make_payload):
    payload = make_payload()
    payload["inputs"].append(copy.deepcopy(payload["inputs"][0]))
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_extra_input_tensor(client, make_payload):
    payload = make_payload()
    payload["inputs"].append({"name": "extra", "datatype": "FP32", "shape": [1], "data": [0.0]})
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_missing_required_input(client, make_payload):
    payload = make_payload()
    payload["inputs"] = []
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


@pytest.mark.parametrize(
    "outputs",
    ["logits", 5, {"name": "logits"}, [None], [{}], [{"name": "other"}], [{"name": ""}], [{"name": 1}]],
)
def test_bad_requested_outputs(client, make_payload, outputs):
    payload = make_payload()
    payload["outputs"] = outputs
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))


def test_bad_content_type_is_still_parsed(client, make_payload):
    response = client.post(
        f"/v2/models/{MODEL}/infer", content=json.dumps(make_payload()).encode(), headers={"content-type": "text/plain"}
    )
    assert response.status_code == 200


def test_deeply_nested_json_is_rejected_cleanly(client):
    # Python's json module limits nesting depth; the server must not crash.
    depth = 5000
    body = ("[" * depth + "]" * depth).encode()
    response = post_raw(client, body)
    assert response.status_code in (400, 413)
    assert set(response.json()) == {"error"}


# --------------------------------------------------------------------------- #
# size limits
# --------------------------------------------------------------------------- #


def test_body_too_large(client, make_payload):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.conftest import make_settings

    small = TestClient(create_app(make_settings(max_body_bytes=1024), client.app.state.service))
    payload = make_payload()
    response = small.post(f"/v2/models/{MODEL}/infer", json=payload)
    assert_error(response, status=413)


def test_body_limit_applies_before_routing(client, make_payload):
    """Oversized bodies are refused with 413 even for a route that would 404.

    The limit is enforced before JSON parsing and before the model lookup, which
    also means the body of a request that fails routing is still consumed - the
    client never sees a connection reset while it is sending.
    """
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.conftest import make_settings

    small = TestClient(create_app(make_settings(max_body_bytes=1024), client.app.state.service))
    response = small.post(
        "/v2/models/nope/infer",
        content=json.dumps(make_payload()).encode(),
        headers={"content-type": "application/json"},
    )
    assert_error(response, status=413)

    # declared Content-Length is enough to reject without reading the payload
    response = small.post(
        "/v2/models/tiny/infer",
        content=b"[" + b"0," * 2000 + b"0]",
        headers={"content-type": "application/json", "content-length": "4003"},
    )
    assert_error(response, status=413)


def test_small_body_reaches_routing_for_unknown_model(client, make_payload):
    response = client.post("/v2/models/nope/infer", json=make_payload())
    assert_error(response, status=404)


def test_body_on_unknown_route_is_consumed(client):
    response = client.post("/v2/models/tiny/nope", json={"inputs": []})
    assert_error(response, status=404)


def test_wrong_method_with_body_returns_405(client):
    response = client.put("/v2/models/tiny/infer", json={"inputs": []})
    assert_error(response, status=405)


def test_batch_limit_is_enforced_without_huge_memory(client, make_payload):
    payload = make_payload(batch=1)
    payload["inputs"][0]["shape"] = [10_000, 3, 8, 8]
    payload["inputs"][0]["data"] = [0.0] * 10
    assert_error(client.post(f"/v2/models/{MODEL}/infer", json=payload))
