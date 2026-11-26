.PHONY: help setup test lint train eval-robustness run-all audit dashboard slides reset-demo restore-reference

CONFIG ?= configs/baseline.yaml

help:
	@echo "Antigravity ML Lab — Available targets:"
	@echo "  make setup              Install dependencies with uv (Python 3.12)"
	@echo "  make test               Run pytest integrity, leakage, model, and evaluation suite"
	@echo "  make lint               Run ruff linter across src/, dashboard/, and tests/"
	@echo "  make train CONFIG=...   Train & evaluate a single config on validation split"
	@echo "  make eval-robustness    Evaluate all registered models under the perturbation suite"
	@echo "  make run-all            Run baseline, random forest, MLP, and augmented MLP with robustness"
	@echo "  make audit              Run programmatic research-integrity audit on experiments/registry.jsonl"
	@echo "  make dashboard          Launch the Streamlit Experiment Control Center"
	@echo "  make slides             Regenerate slides/index.html directly from demo/reference_runs/"
	@echo "  make reset-demo         Clear active runs & artifacts for a fresh live demo"
	@echo "  make restore-reference  Restore verified reference runs from demo/reference_runs/"

setup:
	uv sync

test:
	uv run pytest -v

lint:
	uv run ruff check src dashboard tests

train:
	uv run python -m src.train --config $(CONFIG) --with-robustness

eval-robustness:
	uv run python -m src.evaluate --robustness-all

run-all:
	uv run python -m src.train --config configs/baseline.yaml --with-robustness
	uv run python -m src.train --config configs/random_forest.yaml --with-robustness
	uv run python -m src.train --config configs/mlp.yaml --with-robustness
	uv run python -m src.train --config configs/augmented_mlp.yaml --with-robustness

audit:
	uv run python -m src.registry --audit

dashboard:
	uv run streamlit run dashboard/app.py

slides:
	uv run python slides/build_slides.py

reset-demo:
	@rm -f experiments/registry.jsonl
	@find experiments/runs -mindepth 1 ! -name '.gitkeep' -exec rm -rf {} +
	@find artifacts/models artifacts/figures artifacts/reports -mindepth 1 ! -name '.gitkeep' -exec rm -rf {} +
	@echo "Demo workspace reset. Active experiments and artifacts cleared."

restore-reference:
	@if [ ! -f demo/reference_runs/registry.jsonl ]; then \
		echo "Error: demo/reference_runs/registry.jsonl not found."; exit 1; \
	fi
	@cp demo/reference_runs/registry.jsonl experiments/registry.jsonl
	@if [ -d demo/reference_runs/runs ]; then cp -R demo/reference_runs/runs/. experiments/runs/; fi
	@if [ -d demo/reference_runs/artifacts/models ]; then cp -R demo/reference_runs/artifacts/models/. artifacts/models/; fi
	@if [ -d demo/reference_runs/artifacts/figures ]; then cp -R demo/reference_runs/artifacts/figures/. artifacts/figures/; fi
	@if [ -d demo/reference_runs/artifacts/reports ]; then cp -R demo/reference_runs/artifacts/reports/. artifacts/reports/; fi
	@echo "Restored verified reference runs into experiments/ and artifacts/."
