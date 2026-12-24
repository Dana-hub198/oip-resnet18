"""A small deterministic fuzzer: random mutations of a valid request.

The grading harness fuzzes the server based on the input signature; this test
approximates that at unit level and asserts the two invariants that matter:

* the response is always a JSON object (never an HTML traceback, never a 5xx),
* every non-2xx response is the OIP error object ``{"error": ...}``,

and that the server still answers correctly after all the abuse.
"""

from __future__ import annotations

import copy
import random

import pytest

MODEL = "tiny"
ALLOWED_STATUS = {200, 400, 404, 405, 413, 422}

JUNK_VALUES = [
    None,
    True,
    False,
    0,
    -1,
    1,
    3.5,
    10**30,
    -(10**30),
    "",
    "x" * 100,
    "FP32",
    "INT64",
    [],
    [1, 2, 3],
    [[1], [2, 3]],
    {},
    {"a": 1},
    [None],
    [{}],
    [None, None],
]


def _mutate(payload: dict, rng: random.Random) -> dict:
    payload = copy.deepcopy(payload)
    operation = rng.randrange(9)
    tensor = payload["inputs"][0]

    if operation == 0:  # replace an input tensor member with junk
        tensor[rng.choice(["name", "datatype", "shape", "data", "parameters"])] = rng.choice(JUNK_VALUES)
    elif operation == 1:  # delete an input tensor member
        tensor.pop(rng.choice(["name", "datatype", "shape", "data"]), None)
    elif operation == 2:  # corrupt one shape dimension
        index = rng.randrange(len(tensor["shape"]))
        tensor["shape"][index] = rng.choice([0, -1, 1, 3, 4, 7, 8, 9, 16, 224, 10**6, 1.5, "8", None])
    elif operation == 3:  # truncate or extend data
        data = tensor["data"]
        if rng.random() < 0.5:
            tensor["data"] = data[: rng.randrange(len(data))]
        else:
            tensor["data"] = data + [rng.choice([0.0, 1e38, -1e38, 1e-45, 123.456])] * rng.randint(1, 5)
    elif operation == 4:  # put junk into data
        index = rng.randrange(len(tensor["data"]))
        tensor["data"][index] = rng.choice(JUNK_VALUES)
    elif operation == 5:  # break top level structure
        choice = rng.randrange(4)
        if choice == 0:
            payload.pop("inputs", None)
        elif choice == 1:
            payload["inputs"] = rng.choice(JUNK_VALUES)
        elif choice == 2:
            payload["outputs"] = rng.choice(JUNK_VALUES)
        else:
            payload["parameters"] = rng.choice(JUNK_VALUES)
    elif operation == 6:  # add / duplicate inputs
        choice = rng.randrange(3)
        if choice == 0:
            payload["inputs"].append(copy.deepcopy(tensor))
        elif choice == 1:
            payload["inputs"].append({"name": "unknown", "datatype": "FP32", "shape": [1], "data": [0.0]})
        else:
            payload["inputs"].append(rng.choice(JUNK_VALUES))
    elif operation == 7:  # weird batch sizes
        batch = rng.choice([1, 2, 4, 5, 8, 64, 0, -1, 10**9])
        vec = rng.choice([3, 3.0, "3", None, True, [3]])
        tensor["shape"] = [batch, vec, 8, 8]
    else:  # junk in nested places
        tensor["data"] = rng.choice(JUNK_VALUES)

    return payload


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_mutations_never_crash_the_server(client, make_payload, seed):
    rng = random.Random(seed)
    valid = make_payload(batch=1, seed=seed)
    statuses: dict[int, int] = {}

    for _ in range(150):
        payload = _mutate(valid, rng)
        response = client.post(f"/v2/models/{MODEL}/infer", json=payload)
        statuses[response.status_code] = statuses.get(response.status_code, 0) + 1
        assert response.status_code in ALLOWED_STATUS, (response.status_code, response.text[:300], payload)
        body = response.json()
        assert isinstance(body, dict), body
        if response.status_code == 200:
            output = body["outputs"][0]
            count = 1
            for dim in output["shape"]:
                count *= dim
            assert len(output["data"]) == count
            assert all(isinstance(v, (int, float)) for v in output["data"])
        else:
            assert set(body) == {"error"}, body

    # After all that abuse the server still serves a valid request correctly.
    check = client.post(f"/v2/models/{MODEL}/infer", json=valid)
    assert check.status_code == 200
    assert check.json()["outputs"][0]["shape"] == [1, 10]


def test_random_raw_bytes_never_crash_the_server(client):
    rng = random.Random(7)
    for _ in range(60):
        size = rng.choice([0, 1, 2, 10, 100, 1000, 5000])
        content = bytes(rng.randrange(256) for _ in range(size))
        response = client.post(
            f"/v2/models/{MODEL}/infer", content=content, headers={"content-type": "application/json"}
        )
        assert response.status_code in ALLOWED_STATUS, response.status_code
        assert set(response.json()) == {"error"}

    for path in ("/v2", "/v2/models", f"/v2/models/{MODEL}", "/v2/health/live", "/v2/health/ready"):
        assert client.get(path).status_code == 200


def test_random_paths_do_not_crash(client):
    rng = random.Random(11)
    segments = [
        "v2",
        "v1",
        "models",
        "tiny",
        "nope",
        "versions",
        "1",
        "9",
        "infer",
        "ready",
        "health",
        "live",
        "%00",
        "..",
        "." * 3,
        "a" * 300,
        "model:infer",
        "model:predict",
    ]
    for _ in range(80):
        path = "/" + "/".join(rng.choice(segments) for _ in range(rng.randint(1, 6)))
        response = client.get(path)
        assert response.status_code < 500, (path, response.status_code)
        assert isinstance(response.json(), dict)
