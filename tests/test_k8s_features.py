"""Tests for the Kubernetes deployment knobs: env overrides, lazy model loading
and the feature-store inference path."""

from __future__ import annotations

import json
import shutil
import time

import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.config import Settings
from app.errors import BadRequest, NotFound, Unavailable
from app.feature_store import FeatureStore, FeatureVector
from app.main import build_service, create_app
from app.model_service import ServiceHolder

TINY_CARD = {
    "name": "tiny-card-name",
    "version": "1",
    "platform": "onnx_onnxv1",
    "inputs": [{"name": "pixel_values", "datatype": "FP32", "shape": [-1, 3, 8, 8]}],
    "outputs": [{"name": "logits", "datatype": "FP32", "shape": [-1, 10]}],
}


@pytest.fixture
def tiny_card_file(tmp_path):
    path = tmp_path / "card.json"
    path.write_text(json.dumps(TINY_CARD), encoding="utf-8")
    return str(path)


def wait_for(predicate, timeout: float = 5.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


# --------------------------------------------------------------------------- #
# environment -> Settings
# --------------------------------------------------------------------------- #


def test_settings_model_overrides_from_env(monkeypatch):
    monkeypatch.setenv("MODEL_NAME", "inference")
    monkeypatch.setenv("MODEL_PATH", "/data/model.onnx")
    monkeypatch.setenv("MODEL_VERSION", "2")
    monkeypatch.setenv("SERVER_NAME", "oip-resnet18-k8s")
    monkeypatch.setenv("SERVER_VERSION", "2.0.0")
    settings = Settings.from_env()
    assert settings.model_name == "inference"
    assert settings.model_path == "/data/model.onnx"
    assert settings.model_version == "2"
    assert settings.server_name == "oip-resnet18-k8s"
    assert settings.server_version == "2.0.0"


def test_settings_defaults_without_env(monkeypatch):
    for name in ("MODEL_NAME", "MODEL_VERSION", "SERVER_NAME", "SERVER_VERSION"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings.from_env()
    assert settings.model_name is None
    assert settings.model_version is None
    assert settings.server_name == "oip-resnet18"
    assert settings.server_version == __version__


def test_settings_db_from_env_with_postgres_fallback(monkeypatch):
    monkeypatch.setenv("DB_HOST", "inference-db")
    monkeypatch.setenv("DB_PORT", "5433")
    monkeypatch.delenv("DB_NAME", raising=False)
    monkeypatch.delenv("DB_USER", raising=False)
    monkeypatch.delenv("DB_PASSWORD", raising=False)
    monkeypatch.setenv("POSTGRES_DB", "features")
    monkeypatch.setenv("POSTGRES_USER", "inference")
    monkeypatch.setenv("POSTGRES_PASSWORD", "secret")
    monkeypatch.delenv("DB_TABLE", raising=False)
    settings = Settings.from_env()
    assert settings.db_host == "inference-db"
    assert settings.db_port == 5433
    assert settings.db_name == "features"
    assert settings.db_user == "inference"
    assert settings.db_password == "secret"
    assert settings.db_table == "features"


def test_settings_db_explicit_names_win(monkeypatch):
    monkeypatch.setenv("POSTGRES_DB", "ignored")
    monkeypatch.setenv("DB_NAME", "features_explicit")
    monkeypatch.setenv("DB_USER", "explicit")
    monkeypatch.setenv("DB_PASSWORD", "explicit-password")
    settings = Settings.from_env()
    assert (settings.db_name, settings.db_user, settings.db_password) == (
        "features_explicit",
        "explicit",
        "explicit-password",
    )


# --------------------------------------------------------------------------- #
# MODEL_NAME / MODEL_VERSION overrides and the metadata
# --------------------------------------------------------------------------- #


def test_build_service_applies_card_overrides(tiny_onnx_path, tiny_card_file):
    settings = Settings(
        model_card_path=tiny_card_file,
        model_path=tiny_onnx_path,
        max_batch_size=4,
        max_body_bytes=200_000,
        max_concurrency=2,
        grpc_enabled=False,
        grpc_port=0,
        http_port=0,
        log_level="warning",
        access_log=False,
        model_name="inference",
        model_version="2",
    )
    service = build_service(settings)
    assert service.card.name == "inference"
    assert service.card.version == "2"
    assert service.metadata()["name"] == "inference"
    assert service.metadata()["versions"] == ["2"]


def test_build_service_without_overrides_keeps_card(tiny_onnx_path, tiny_card_file):
    settings = Settings(
        model_card_path=tiny_card_file,
        model_path=tiny_onnx_path,
        max_batch_size=4,
        max_body_bytes=200_000,
        max_concurrency=2,
        grpc_enabled=False,
        grpc_port=0,
        http_port=0,
        log_level="warning",
        access_log=False,
    )
    service = build_service(settings)
    assert (service.card.name, service.card.version) == ("tiny-card-name", "1")


def test_model_name_and_path_come_from_settings(tiny_onnx_path, tiny_card_file):
    """The Kubernetes ConfigMap changes MODEL_NAME: metadata follows it."""
    settings = Settings(
        model_card_path=tiny_card_file,
        model_path=tiny_onnx_path,
        max_batch_size=4,
        max_body_bytes=200_000,
        max_concurrency=2,
        grpc_enabled=False,
        grpc_port=0,
        http_port=0,
        log_level="warning",
        access_log=False,
        model_name="inference",
        server_version="2.0.0",
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/v2/models/inference").json()["name"] == "inference"
        assert client.get("/v2/models/tiny-card-name").status_code == 404
        server = client.get("/v2").json()
        assert server["version"] == "2.0.0"


# --------------------------------------------------------------------------- #
# lazy loading: pods start before the model is on the volume
# --------------------------------------------------------------------------- #


def test_pod_starts_before_the_model_and_becomes_ready_later(tmp_path, tiny_onnx_path, tiny_card_file):
    model_file = tmp_path / "volume" / "model.onnx"
    settings = Settings(
        model_card_path=tiny_card_file,
        model_path=str(model_file),
        max_batch_size=4,
        max_body_bytes=200_000,
        max_concurrency=2,
        grpc_enabled=False,
        grpc_port=0,
        http_port=0,
        log_level="warning",
        access_log=False,
        model_name="inference",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        # liveness is green, readiness is red while the file does not exist
        assert client.get("/v2/health/live").status_code == 200
        ready = client.get("/v2/health/ready")
        assert ready.status_code == 503
        assert ready.json() == {"live": True, "ready": False}
        assert client.get("/v2/models").status_code == 503
        assert client.get("/v2/models/inference").status_code == 503
        assert app.state.holder.loaded is False
        assert "model file not found" in (app.state.holder.error or "")

        # the model-download Job fills the PersistentVolume
        model_file.parent.mkdir(parents=True)
        shutil.copyfile(tiny_onnx_path, model_file)

        assert wait_for(lambda: client.get("/v2/health/ready").status_code == 200), "never became ready"
        assert client.get("/v2/health/ready").json() == {"live": True, "ready": True}
        assert client.get("/v2/models/inference").json()["name"] == "inference"
        assert app.state.holder.loaded is True


def test_inference_returns_503_while_the_model_is_missing(tiny_card_file, tmp_path):
    settings = Settings(
        model_card_path=tiny_card_file,
        model_path=str(tmp_path / "missing.onnx"),
        max_batch_size=4,
        max_body_bytes=200_000,
        max_concurrency=2,
        grpc_enabled=False,
        grpc_port=0,
        http_port=0,
        log_level="warning",
        access_log=False,
    )
    with TestClient(create_app(settings)) as client:
        response = client.post("/v2/models/tiny-card-name/infer", json={"inputs": []})
        assert response.status_code == 503
        assert "not loaded yet" in response.json()["error"]


def test_service_holder_needs_exactly_one_source(tiny_service):
    with pytest.raises(TypeError):
        ServiceHolder()
    with pytest.raises(TypeError):
        ServiceHolder(lambda: tiny_service, service=tiny_service)
    holder = ServiceHolder(service=tiny_service)
    assert holder.loaded is True
    assert holder.card.name == "tiny"
    holder.close()
    holder.close()
    assert holder.model_list_entry()["name"] == "tiny"
    assert holder.metadata()["name"] == "tiny"
    holder.check_version("tiny", None)
    assert holder.infer_from_arrays
    assert holder.service is tiny_service


# --------------------------------------------------------------------------- #
# feature store unit tests (fake PostgreSQL connection)
# --------------------------------------------------------------------------- #


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        self.conn.sql = sql
        self.conn.params = params
        if self.conn.execute_error is not None:
            raise self.conn.execute_error

    def fetchone(self):
        return self.conn.row


class FakeConnection:
    def __init__(self, row=None, *, execute_error=None):
        self.row = row
        self.execute_error = execute_error
        self.closed = False
        self.sql = None
        self.params = None

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True


def db_settings(**overrides):
    values = {
        "model_card_path": "card.json",
        "model_path": "model.onnx",
        "max_batch_size": 4,
        "max_body_bytes": 200_000,
        "max_concurrency": 2,
        "grpc_enabled": False,
        "grpc_port": 0,
        "http_port": 0,
        "log_level": "warning",
        "access_log": False,
        "db_host": "inference-db",
        "db_name": "features",
        "db_user": "inference",
        "db_password": "pw",
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def test_feature_store_not_configured():
    store = FeatureStore(db_settings(db_host=""))
    assert store.configured is False
    with pytest.raises(Unavailable) as info:
        store.fetch("img-zeros")
    assert "not configured" in info.value.message


def test_feature_store_bad_table_name():
    with pytest.raises(ValueError):
        FeatureStore(db_settings(db_table="features; DROP TABLE users"))


@pytest.mark.parametrize("feature_id", ["", None, 7, ["x"]])
def test_feature_store_rejects_bad_feature_id(feature_id):
    store = FeatureStore(db_settings(), connect=lambda: FakeConnection())
    with pytest.raises(BadRequest):
        store.fetch(feature_id)


def test_feature_store_fetch_row():
    conn = FakeConnection(row=("FP32", [1, 3, 8, 8], [0.5] * 192))
    store = FeatureStore(db_settings(), connect=lambda: conn)
    feature = store.fetch("img-zeros")
    assert feature == FeatureVector("img-zeros", "FP32", (1, 3, 8, 8), (0.5,) * 192)
    assert conn.closed is True
    assert conn.sql.startswith("SELECT datatype, shape, data FROM features WHERE id = %s")
    assert conn.params == ("img-zeros",)


def test_feature_store_missing_row():
    conn = FakeConnection(row=None)
    store = FeatureStore(db_settings(), connect=lambda: conn)
    with pytest.raises(NotFound) as info:
        store.fetch("nope")
    assert "nope" in info.value.message
    assert conn.closed is True


def test_feature_store_connection_error():
    def boom():
        raise RuntimeError("connection refused")

    store = FeatureStore(db_settings(), connect=boom)
    with pytest.raises(Unavailable) as info:
        store.fetch("img-zeros")
    assert "unavailable" in info.value.message


def test_feature_store_query_error():
    conn = FakeConnection(execute_error=RuntimeError("relation does not exist"))
    store = FeatureStore(db_settings(), connect=lambda: conn)
    with pytest.raises(Unavailable) as info:
        store.fetch("img-zeros")
    assert "query failed" in info.value.message
    assert conn.closed is True


def test_feature_store_malformed_row():
    conn = FakeConnection(row=("FP32", None, None))
    store = FeatureStore(db_settings(), connect=lambda: conn)
    with pytest.raises(Unavailable):
        store.fetch("img-zeros")


class FakeStore:
    """Duck-typed stand-in for FeatureStore in the REST tests."""

    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = []

    def fetch(self, feature_id):
        self.calls.append(feature_id)
        if feature_id not in self.vectors:
            raise NotFound(f"feature {feature_id!r} is not in the feature store table 'features'")
        return self.vectors[feature_id]


# --------------------------------------------------------------------------- #
# REST: inference from the feature store
# --------------------------------------------------------------------------- #


def make_feature_vector(values, datatype="FP32"):
    return FeatureVector("img-1", datatype, (1, 3, 8, 8), tuple(float(v) for v in values))


def zeros():
    return [0.0] * 192


def ones():
    return [0.5] * 192


def feature_request(feature_id="img-1", **extra):
    body = {"id": "db-req-1", "parameters": {"feature_id": feature_id}, "outputs": [{"name": "logits"}]}
    body.update(extra)
    return body


def test_rest_inference_from_feature_store(tiny_service):
    store = FakeStore({"img-1": make_feature_vector(zeros()), "img-2": make_feature_vector(ones())})
    app = create_app(
        Settings(
            model_card_path="card.json",
            model_path="model.onnx",
            max_batch_size=4,
            max_body_bytes=200_000,
            max_concurrency=2,
            grpc_enabled=False,
            grpc_port=0,
            http_port=0,
            log_level="warning",
            access_log=False,
        ),
        tiny_service,
        feature_store=store,
    )
    with TestClient(app) as client:
        first = client.post("/v2/models/tiny/infer", json=feature_request("img-1"))
        assert first.status_code == 200, first.text
        body = first.json()
        assert body["model_name"] == "tiny"
        assert body["id"] == "db-req-1"
        assert body["outputs"][0]["name"] == "logits"
        assert body["outputs"][0]["shape"] == [1, 10]
        assert body["parameters"]["feature_id"] == "img-1"
        assert body["parameters"]["feature_source"] == "postgres"

        second = client.post("/v2/models/tiny/infer", json=feature_request("img-2"))
        assert second.status_code == 200
        # different features in the database -> different model answer
        assert second.json()["outputs"][0]["data"] != body["outputs"][0]["data"]
        assert store.calls == ["img-1", "img-2"]

        # the same feature gives the same answer (deterministic)
        again = client.post("/v2/models/tiny/infer", json=feature_request("img-1"))
        assert again.json()["outputs"][0]["data"] == body["outputs"][0]["data"]


def test_rest_feature_store_errors(tiny_service):
    store = FakeStore({"img-1": make_feature_vector(zeros())})
    app = create_app(
        Settings(
            model_card_path="card.json",
            model_path="model.onnx",
            max_batch_size=4,
            max_body_bytes=200_000,
            max_concurrency=2,
            grpc_enabled=False,
            grpc_port=0,
            http_port=0,
            log_level="warning",
            access_log=False,
        ),
        tiny_service,
        feature_store=store,
    )
    with TestClient(app) as client:
        missing = client.post("/v2/models/tiny/infer", json=feature_request("does-not-exist"))
        assert missing.status_code == 404
        assert "does-not-exist" in missing.json()["error"]

        # no feature_id -> the ordinary OIP path, which needs "inputs"
        plain = client.post("/v2/models/tiny/infer", json={"id": "x", "parameters": {"other": 1}})
        assert plain.status_code == 400
        assert "inputs" in plain.json()["error"]

        # wrong datatype in the database row is reported as a bad request
        bad = FakeStore({"bad": make_feature_vector(zeros(), datatype="INT32")})
        client.app.state.feature_store = bad
        response = client.post("/v2/models/tiny/infer", json=feature_request("bad"))
        assert response.status_code == 400
        assert "datatype" in response.json()["error"]

        # wrong shape is reported as a bad request as well
        wrong_shape = FeatureVector("bad", "FP32", (1, 3, 4, 4), (0.0,) * 192)
        client.app.state.feature_store = FakeStore({"bad": wrong_shape})
        response = client.post("/v2/models/tiny/infer", json=feature_request("bad"))
        assert response.status_code == 400


def test_rest_request_with_inputs_still_works_with_a_store(tiny_service, make_payload):
    store = FakeStore({})
    app = create_app(
        Settings(
            model_card_path="card.json",
            model_path="model.onnx",
            max_batch_size=4,
            max_body_bytes=200_000,
            max_concurrency=2,
            grpc_enabled=False,
            grpc_port=0,
            http_port=0,
            log_level="warning",
            access_log=False,
        ),
        tiny_service,
        feature_store=store,
    )
    with TestClient(app) as client:
        response = client.post("/v2/models/tiny/infer", json=make_payload())
        assert response.status_code == 200
        assert store.calls == []


# --------------------------------------------------------------------------- #
# gRPC: not-ready states and the overridable server version
# --------------------------------------------------------------------------- #


def test_grpc_before_the_model_is_loaded():
    import asyncio

    import grpc

    from app.grpc_server import start_grpc_server
    from app.protos import open_inference_grpc_pb2 as pb
    from app.protos import open_inference_grpc_pb2_grpc as rpc

    def missing():
        raise FileNotFoundError("model file not found")

    holder = ServiceHolder(missing, retry_interval=60.0)
    holder.load()
    assert holder.loaded is False

    async def scenario():
        server, port = await start_grpc_server(holder, 0, server_version="2.0.0")
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        stub = rpc.GRPCInferenceServiceStub(channel)
        try:
            assert (await stub.ServerLive(pb.ServerLiveRequest())).live is True
            assert (await stub.ServerReady(pb.ServerReadyRequest())).ready is False
            assert (await stub.ModelReady(pb.ModelReadyRequest(name="inference"))).ready is False
            meta = await stub.ServerMetadata(pb.ServerMetadataRequest())
            assert meta.version == "2.0.0"
            for call in (
                lambda: stub.ModelMetadata(pb.ModelMetadataRequest(name="inference")),
                lambda: stub.ModelInfer(pb.ModelInferRequest(model_name="inference")),
            ):
                with pytest.raises(grpc.aio.AioRpcError) as info:
                    await call()
                assert info.value.code() == grpc.StatusCode.UNAVAILABLE
        finally:
            await channel.close()
            await server.stop(0)
            holder.close()

    asyncio.run(scenario())


def test_grpc_metadata_version_is_configurable(tiny_service):
    import asyncio

    import grpc

    from app.grpc_server import start_grpc_server
    from app.protos import open_inference_grpc_pb2 as pb
    from app.protos import open_inference_grpc_pb2_grpc as rpc

    async def scenario():
        server, port = await start_grpc_server(tiny_service, 0, server_version="2.0.0")
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = rpc.GRPCInferenceServiceStub(channel)
            assert (await stub.ServerMetadata(pb.ServerMetadataRequest())).version == "2.0.0"
        finally:
            await channel.close()
            await server.stop(0)

    asyncio.run(scenario())


# --------------------------------------------------------------------------- #
# container-aware default worker count
# --------------------------------------------------------------------------- #


def test_default_workers_respects_cgroup_quota(monkeypatch):
    from app import config as cfg

    monkeypatch.setattr(cfg, "_cgroup_cpu_limit", lambda: 1.0)
    assert cfg._default_workers() == 1
    monkeypatch.setattr(cfg, "_cgroup_cpu_limit", lambda: 2.5)
    assert cfg._default_workers() == 2
    monkeypatch.setattr(cfg, "_cgroup_cpu_limit", lambda: 64.0)
    assert cfg._default_workers() == 4


def test_default_workers_uses_affinity_without_quota(monkeypatch):
    from app import config as cfg

    monkeypatch.setattr(cfg, "_cgroup_cpu_limit", lambda: None)
    monkeypatch.setattr(cfg.os, "sched_getaffinity", lambda pid: {0, 1, 2})
    assert cfg._default_workers() == 3
    monkeypatch.setattr(cfg.os, "sched_getaffinity", lambda pid: {0})
    assert cfg._default_workers() == 1


def test_cgroup_cpu_limit_reads_cpu_max(tmp_path, monkeypatch):
    from app import config as cfg

    fake = tmp_path / "cpu.max"
    fake.write_text("200000 100000\n")
    real_open = open

    def only_fake(path, *args, **kwargs):
        if str(path) == "/sys/fs/cgroup/cpu.max":
            return real_open(fake, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", only_fake)
    assert cfg._cgroup_cpu_limit() == 2.0
    fake.write_text("max 100000\n")
    assert cfg._cgroup_cpu_limit() is None


def test_settings_workers_come_from_env(monkeypatch):
    monkeypatch.setenv("WEB_CONCURRENCY", "3")
    assert Settings.from_env().workers == 3
