SHELL := /bin/bash
CONFIG ?= configs/smoke.yaml

export PYTHONPATH := src

.PHONY: data train eval report all clean

data:
	python -m msmarco_matryoshka.cli data --config $(CONFIG)

train:
	python -m msmarco_matryoshka.cli train --config $(CONFIG)

eval:
	python -m msmarco_matryoshka.cli eval --config $(CONFIG)

report:
	python -m msmarco_matryoshka.cli report --config $(CONFIG)

all: data train eval report

clean:
	find artifacts -mindepth 1 -maxdepth 1 -type f ! -name '.gitkeep' -delete
	find artifacts/checkpoints -mindepth 1 -delete 2>/dev/null || true
	find artifacts/logs -mindepth 1 -delete 2>/dev/null || true
	find data/processed -mindepth 1 -delete 2>/dev/null || true
