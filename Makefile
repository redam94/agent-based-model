.PHONY: help sync dev dev-down lint format typecheck test test-fast clean \
        docker-build api worker frontend precommit

PY   := .venv/bin/python
PT   := .venv/bin/pytest
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy
PC   := .venv/bin/pre-commit

COMPOSE := docker compose -f infra/compose/docker-compose.dev.yml

help:
	@echo "Common targets:"
	@echo "  sync         install workspace deps into .venv"
	@echo "  dev          docker compose up (api, worker, redis, minio)"
	@echo "  dev-down     docker compose down (keep volumes)"
	@echo "  lint         ruff check"
	@echo "  format       ruff format"
	@echo "  typecheck    mypy (packages/abm, packages/contracts)"
	@echo "  test         pytest (full)"
	@echo "  test-fast    pytest -m 'not slow'"
	@echo "  precommit    pre-commit run --all-files"
	@echo "  docker-build build api + worker images"
	@echo "  clean        remove venv, caches, build artefacts"

sync:
	uv sync --all-packages

dev:
	$(COMPOSE) up --build -d
	$(COMPOSE) ps

dev-down:
	$(COMPOSE) down

docker-build:
	$(COMPOSE) build api worker

api:
	$(PY) -m uvicorn --app-dir apps/backend abm_api.main:app --reload --port 8000

worker:
	cd apps/worker && ../../$(PY) -m arq abm_worker.worker.WorkerSettings

lint:
	$(RUFF) check packages apps

format:
	$(RUFF) format packages apps
	$(RUFF) check --fix packages apps

typecheck:
	$(MYPY) packages/abm/src packages/contracts/src

test:
	$(PT) packages/abm/tests

test-fast:
	$(PT) -m "not slow" packages/abm/tests

precommit:
	$(PC) run --all-files

clean:
	rm -rf .venv .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
