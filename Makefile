PYTHON ?= python3.11
VENV ?= .venv
OUTPUT ?= runs
CUSTOMERS ?= 5000
SEED ?= 42
BUDGET ?= 10
PORT ?= 8765
PY := $(VENV)/bin/python
RUN = $(PY) -m customeriq --seed "$(SEED)" --budget-percent "$(BUDGET)"
ONE_THREAD = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

.PHONY: setup test reproduce smoke demo acceptance

setup:
	$(PYTHON) -c 'import sys; sys.exit("CustomerIQ requires Python 3.11") if sys.version_info[:2] != (3, 11) else None'
	$(PYTHON) -m venv "$(VENV)"
	$(PY) -m pip --disable-pip-version-check install --no-cache-dir -r requirements.lock
	$(PY) -m pip --disable-pip-version-check check

test:
	$(ONE_THREAD) $(PY) -m pytest -q

reproduce:
	$(ONE_THREAD) $(RUN) --customers "$(CUSTOMERS)" --output "$(OUTPUT)"

smoke:
	$(ONE_THREAD) $(RUN) --customers 160 --output "$(OUTPUT)/smoke"

demo: reproduce
	$(PY) -m http.server "$(PORT)" --bind 127.0.0.1 --directory "$(OUTPUT)/current"

acceptance: test
	$(ONE_THREAD) $(PY) -m customeriq.acceptance
