# One-command targets for the popgen pipeline. `uv` manages the locked env, so
# every target runs inside the reproducible environment defined by uv.lock.
#
# The direct `uv run popgen ...` commands work identically on Windows (where GNU
# make is often absent) — see the README "Reproduce" section.

CONFIG ?= config/config.yaml
.DEFAULT_GOAL := help

.PHONY: help setup lint format typecheck test run run-fixture benchmark serve dag \
        docker-build docker-run clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Create the locked environment from uv.lock
	uv sync --frozen --extra dev

lint: ## Ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-fix lint issues and format
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Mypy on the core package
	uv run mypy

test: ## Run the test suite with coverage (fixture only, no network)
	uv run pytest --cov=popgen --cov-report=term-missing --cov-fail-under=80

run: ## Reproduce the full run from config ($(CONFIG))
	uv run popgen run --config $(CONFIG)

run-fixture: ## Run the whole pipeline on the tiny committed fixture (no network)
	uv run popgen run --config config/fixture.yaml

benchmark: ## Measure out-of-core scaling across cores and data sizes
	uv run python benchmarks/run_benchmarks.py

serve: ## Launch the FastAPI serving app
	uv run popgen serve --config $(CONFIG)

dag: ## Dry-run the Snakemake DAG (shows the job graph)
	uv run --extra orchestration snakemake -s workflow/Snakefile -n

docker-build: ## Build the Docker image
	docker build -t popgen-pipeline .

docker-run: ## Run the fixture pipeline inside the container
	docker run --rm popgen-pipeline popgen run --config config/fixture.yaml

clean: ## Remove downloaded + derived data (keeps fixtures)
	rm -rf data/raw data/processed data/artifacts data/fixture_run .snakemake \
	       .pytest_cache .mypy_cache .ruff_cache .dask-worker-space
