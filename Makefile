.PHONY: install install-nemo test test-contracts test-data test-finetune scan quickstart
PYTHON ?= python

install:            ## editable install of contracts + data + finetune (CPU)
	PYTHON=$(PYTHON) scripts/install.sh

install-nemo:       ## ... plus NeMo 3.0.0 (PyPI)
	PYTHON=$(PYTHON) scripts/install.sh --nemo

test: test-contracts test-data test-finetune

test-contracts:
	cd packages/contracts && $(PYTHON) -m pytest -q
test-data:
	cd packages/data && $(PYTHON) -m pytest -q
test-finetune:
	cd packages/finetune && $(PYTHON) -m pytest -q

scan:               ## both release scans
	itdb doctor --repo .
	$(PYTHON) scripts/scan_release.py
