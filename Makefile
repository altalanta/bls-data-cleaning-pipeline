.PHONY: help setup install test lint format clean run-pipeline run-all
.DEFAULT_GOAL := help

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

setup: ## Set up the development environment
	python -m pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e .

install: ## Install the package and dependencies
	pip install -r requirements.txt
	pip install -e .

test: ## Run tests with coverage
	pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html

lint: ## Run linting checks
	flake8 src/ tests/
	mypy src/

format: ## Format code with black and isort
	black src/ tests/
	isort src/ tests/

clean: ## Clean up generated files
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -delete
	find . -type f -name "*.pyc" -delete

run-pipeline: ## Run the full BLS JOLTS data pipeline
	python -m src.bls_data_cleaning.pipeline --table_id jolts --out data/processed/bls_clean.parquet

run-all: ## Run the complete workflow (pipeline + tests + report)
	@echo "Running complete BLS data cleaning workflow..."
	python -m src.bls_data_cleaning.pipeline --table_id jolts --out data/processed/bls_clean.parquet
	pytest tests/ -v
	@echo "✅ Complete workflow finished successfully"

validate: ## Run data validation checks
	python -m src.bls_data_cleaning.validate

report: ## Generate data quality report
	python -m src.bls_data_cleaning.report