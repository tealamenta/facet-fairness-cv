# ============================================================================
# Makefile — FACET Fairness CV
# Run `make help` for available commands.
# ============================================================================

.PHONY: help install install-dev clean clean-all lint format type-check test test-cov \
        check pre-commit-install pre-commit-run setup train evaluate report tree

SHELL := /bin/bash
PYTHON := python3.11
VENV := .venv
VENV_BIN := $(VENV)/bin
UV := uv

# Default target
.DEFAULT_GOAL := help

help: ## Show this help message
	@echo ""
	@echo "FACET Fairness CV — Available commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'
	@echo ""

# ----------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------
install: ## Install runtime dependencies (uv)
	$(UV) sync --no-dev

install-dev: ## Install all dependencies including dev tools
	$(UV) sync --all-extras
	$(UV_BIN)/pre-commit install

setup: install-dev pre-commit-install ## Full project setup (deps + hooks)
	@echo "✅ Project ready. Activate venv: source .venv/bin/activate"

pre-commit-install: ## Install pre-commit git hooks
	$(VENV_BIN)/pre-commit install
	$(VENV_BIN)/pre-commit install --hook-type commit-msg

pre-commit-run: ## Run pre-commit on all files
	$(VENV_BIN)/pre-commit run --all-files

# ----------------------------------------------------------------------------
# Quality checks
# ----------------------------------------------------------------------------
lint: ## Run ruff linter (auto-fix)
	$(VENV_BIN)/ruff check --fix src/ tests/

format: ## Format code with black + ruff
	$(VENV_BIN)/black src/ tests/
	$(VENV_BIN)/ruff format src/ tests/

type-check: ## Run mypy static type checker
	$(VENV_BIN)/mypy src/ tests/

check: lint format type-check ## Run all quality checks

# ----------------------------------------------------------------------------
# Testing
# ----------------------------------------------------------------------------
test: ## Run pytest (fast tests only)
	$(VENV_BIN)/pytest -m "not slow" -n auto

test-cov: ## Run pytest with coverage report
	$(VENV_BIN)/pytest --cov=src/facet_fairness --cov-report=html --cov-report=term

test-all: ## Run all tests (including slow ones)
	$(VENV_BIN)/pytest

# ----------------------------------------------------------------------------
# Project tasks
# ----------------------------------------------------------------------------
train: ## Run training pipeline (Hydra config)
	$(VENV_BIN)/python -m facet_fairness.cli train

evaluate: ## Evaluate trained models
	$(VENV_BIN)/python -m facet_fairness.cli evaluate

report: ## Build LaTeX analysis report
	cd reports/latex && latexmk -pdf -interaction=nonstopmode main.tex

# ----------------------------------------------------------------------------
# Cleanup
# ----------------------------------------------------------------------------
clean: ## Remove caches and build artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov/ build/ dist/ .coverage coverage.xml

clean-all: clean ## Full cleanup (also removes venv, mlruns, outputs)
	rm -rf $(VENV) mlruns/ outputs/ multirun/ logs/*.log

tree: ## Show project structure
	@tree -L 3 -I '__pycache__|*.egg-info|.venv|mlruns|node_modules|.git|.ruff_cache|.mypy_cache' || \
		find . -type d -not -path '*/\.*' -not -path '*/__pycache__*' | sort
