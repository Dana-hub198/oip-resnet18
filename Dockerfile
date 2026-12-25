# syntax=docker/dockerfile:1.7
#
# Multi-stage build of the OIP inference server.
#
#   deps     installs the (small) Python dependency set into a virtualenv
#   model    downloads ResNet-18 ONNX from Hugging Face and verifies its SHA-256
#   runtime  python:3.12-slim + app code + weights, runs as uid 10001
#
# Build arguments allow pinning another revision of the model or a mirror:
#   docker build --build-arg HF_ENDPOINT=https://hf-mirror.com -t oip-resnet18 .

ARG PYTHON_VERSION=3.12

# --------------------------------------------------------------------------- #
# base: shared environment
# --------------------------------------------------------------------------- #
FROM python:${PYTHON_VERSION}-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# --------------------------------------------------------------------------- #
# deps: wheels only, nothing else is kept
# --------------------------------------------------------------------------- #
FROM base AS deps

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && find /opt/venv -name "*.pyc" -delete

# --------------------------------------------------------------------------- #
# model: fetched at build time, checksum verified, baked into the image
# --------------------------------------------------------------------------- #
FROM base AS model

ARG MODEL_REPO=onnx-community/resnet-18-ONNX
ARG MODEL_REVISION=5b2b88278d2ab543fabb5b55218caf8682ffc91c
ARG MODEL_FILE=onnx/model.onnx
ARG MODEL_SHA256=5d931fd0ec2c626c3b1256563ab7482b374bad0dd6be586d5344a70bc303e08e
ARG HF_ENDPOINT=https://huggingface.co

COPY scripts/fetch_model.py /usr/local/bin/fetch_model.py
RUN python /usr/local/bin/fetch_model.py \
        --out /model/model.onnx \
        --repo "${MODEL_REPO}" \
        --revision "${MODEL_REVISION}" \
        --file "${MODEL_FILE}" \
        --sha256 "${MODEL_SHA256}" \
        --endpoint "${HF_ENDPOINT}" \
        --force

# --------------------------------------------------------------------------- #
# runtime
# --------------------------------------------------------------------------- #
FROM base AS runtime

# Two published image versions differ only in their metadata (upgrade/rollback
# exercise of HW2):
#   docker build --build-arg APP_VERSION=2.0.0 --build-arg MODEL_VERSION=2 -t oip-resnet18:2.0.0 .
# GET /v2 reports SERVER_VERSION as "version", GET /v2/models/<name> reports
# MODEL_VERSION in "versions".
ARG APP_VERSION=1.0.0
ARG MODEL_VERSION=1

LABEL org.opencontainers.image.title="oip-resnet18" \
      org.opencontainers.image.description="ResNet-18 image classifier served over the Open Inference Protocol (OIP v2), HTTP and gRPC" \
      org.opencontainers.image.version="${APP_VERSION}" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.vendor="oip-resnet18" \
      org.opencontainers.image.base.name="docker.io/library/python:${PYTHON_VERSION}-slim-bookworm"

# BLAS stays single-threaded: parallelism comes from worker processes, so
# threads never oversubscribe the cores (OpenBLAS would otherwise spawn one
# thread per core inside every worker).
ENV PATH=/opt/venv/bin:$PATH \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PYTHONPATH=/app \
    MODEL_PATH=/models/model.onnx \
    MODEL_CARD=/app/config/model_card.json \
    HTTP_PORT=8080 \
    GRPC_PORT=5001 \
    GRPC_ENABLED=1 \
    MAX_CONCURRENCY=2 \
    LOG_LEVEL=info \
    ACCESS_LOG=0 \
    SERVER_VERSION=${APP_VERSION} \
    MODEL_VERSION=${MODEL_VERSION}

# Non-root runtime user (fixed uid/gid so volume permissions are predictable).
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app

COPY --from=deps /opt/venv /opt/venv
COPY app ./app
COPY config ./config
COPY --from=model /model/model.onnx /models/model.onnx

USER 10001:10001

EXPOSE 8080 5001

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD ["/opt/venv/bin/python", "-c", "import os, sys, urllib.request; port = os.environ.get('HTTP_PORT', '8080'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{port}/v2/health/ready', timeout=2).status == 200 else 1)"]

ENTRYPOINT ["/opt/venv/bin/python", "-m", "app"]
