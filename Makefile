# Convenience targets. Every one of them is a thin wrapper over the CLI.
PY ?= python3
CONFIGS := configs

.PHONY: help install install-dev test lint smoke explore extract probe lastblock lora attention embed report all clean figures

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## install the package
	$(PY) -m pip install -e .

install-dev: ## install with test and lint extras
	$(PY) -m pip install -e ".[dev]"

test: ## run the offline test suite (no GPU, no dataset download)
	$(PY) -m pytest -q

lint: ## check formatting and imports
	$(PY) -m ruff check src tests

smoke: ## end-to-end smoke run on generated images
	$(PY) -m pytest -q tests/test_pipeline.py tests/test_cli.py

explore: ## dataset statistics and the class-example figure
	astrodino explore --config $(CONFIGS)/frozen_vits14.yaml

extract: ## cache frozen DINOv2 ViT-S/14 embeddings
	astrodino extract --config $(CONFIGS)/frozen_vits14.yaml

probe: ## paper section 5.2: frozen embeddings + MLP
	astrodino train --config $(CONFIGS)/frozen_vits14.yaml

lastblock: ## unfreeze the final transformer block
	astrodino train --config $(CONFIGS)/lastblock_vits14.yaml

lora: ## LoRA adapters on the final block
	astrodino train --config $(CONFIGS)/lora_vits14.yaml

attention: ## paper section 5.1: DINO ViT-S/8 attention segmentation
	astrodino attention --config $(CONFIGS)/attention_vits8.yaml

embed: ## paper figure 7: t-SNE of the embeddings + k-NN probe
	astrodino embed --config $(CONFIGS)/frozen_vits14.yaml --method tsne

report: ## aggregate every finished run into results/
	astrodino report

all: explore extract probe lastblock lora attention embed report ## the full reproduction

figures: ## rebuild the README figures from recorded metrics
	$(PY) scripts/make_result_figures.py

clean: ## remove run outputs and caches
	rm -rf runs .cache .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
