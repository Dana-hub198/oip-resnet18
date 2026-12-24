SHELL := /bin/bash
PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
IMAGE ?= oip-resnet18:local
PORT ?= 8080
GRPC_PORT ?= 5001

.PHONY: help venv install model fmt lint test test-fast test-real cov run run-multi smoke loadtest report docker-build docker-run docker-smoke proto clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv: ## Create a virtualenv and install runtime + dev dependencies
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q --upgrade pip
	$(BIN)/pip install -q -r requirements-dev.txt
	$(BIN)/pip install -q -e . --no-deps

install: venv ## Alias for venv

model: ## Download ResNet-18 ONNX into models/ and verify its SHA-256
	$(PY) scripts/fetch_model.py --out models/model.onnx

fmt: ## Format code with ruff
	$(BIN)/ruff format app tests loadtest scripts
	$(BIN)/ruff check --fix app tests loadtest scripts

lint: ## Lint with ruff
	$(BIN)/ruff check app tests loadtest scripts
	$(BIN)/ruff format --check app tests loadtest scripts

test: ## Run the whole test suite (real-model tests run when the model exists)
	$(BIN)/pytest -q

test-fast: ## Run the tests that do not need the real model
	$(BIN)/pytest -q -m "not real_model"

test-real: ## Run only the tests against the real ResNet-18 file
	$(BIN)/pytest -q -m real_model

cov: ## Run the tests with a coverage report
	$(BIN)/pytest -q --cov=app --cov-report=term-missing --cov-report=xml

run: ## Start the server on :8080 (HTTP) and :5001 (gRPC), single process
	$(BIN)/python -m app

run-multi: ## Start the server with one worker per core
	$(BIN)/python -m app

smoke: ## Run the black-box smoke test against a running server
	$(BIN)/python scripts/smoke_test.py --url http://127.0.0.1:$(PORT) --model resnet18

loadtest: ## Run a 20 s load test with 4 clients and save JSON to loadtest/results/
	$(BIN)/python loadtest/loadtest.py --concurrency 4 --duration 20 --name infer-c4 --output loadtest/results/infer-c4.json

report: ## Rebuild docs/LOADTEST.md and the charts from loadtest/results/
	$(BIN)/python loadtest/make_report.py

proto: ## Regenerate app/protos from proto/open_inference_grpc.proto
	$(BIN)/python -m grpc_tools.protoc -I proto --python_out=app/protos --grpc_python_out=app/protos proto/open_inference_grpc.proto
	sed -i 's/^import open_inference_grpc_pb2 as open__inference__grpc__pb2/from . import open_inference_grpc_pb2 as open__inference__grpc__pb2/' app/protos/open_inference_grpc_pb2_grpc.py

docker-build: ## Build the Docker image (downloads and verifies the model)
	docker build -t $(IMAGE) .

docker-run: ## Run the image with published ports
	docker run --rm --name oip-resnet18 -p $(PORT):8080 -p $(GRPC_PORT):5001 $(IMAGE)

docker-smoke: ## Build, start, smoke-test and remove the container
	docker build -t $(IMAGE) .
	docker run -d --rm --name oip-resnet18-smoke -p $(PORT):8080 -p $(GRPC_PORT):5001 $(IMAGE)
	trap 'docker rm -f oip-resnet18-smoke >/dev/null 2>&1 || true' EXIT; \
	for i in $$(seq 1 60); do curl -fsS http://127.0.0.1:$(PORT)/v2/health/ready >/dev/null && break; sleep 1; done; \
	$(BIN)/python scripts/smoke_test.py --url http://127.0.0.1:$(PORT) --model resnet18; \
	docker logs --tail 20 oip-resnet18-smoke

clean: ## Remove caches, build artefacts and the downloaded model
	rm -rf .pytest_cache .ruff_cache .coverage coverage.xml htmlcov build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -f models/model.onnx models/model.onnx.part loadtest/results/*.json
