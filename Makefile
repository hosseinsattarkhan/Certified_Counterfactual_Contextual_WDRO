PY ?= python

.PHONY: install test verify smoke figures all
install:
	$(PY) -m pip install -r requirements.txt

verify:            ## solver-free check of the 5,658 exported dual certificates
	cd code && $(PY) verify_phase135.py

smoke:             ## tiny end-to-end run of the repeated-query benchmark (minutes -> seconds)
	cd code && $(PY) phase137.py --sizes 4 --scenarios 3 --seeds 1 --requests 2 --out /tmp/ccdro_smoke.jsonl

test:
	$(PY) -m pytest -q

figures:           ## regenerate all manuscript figures from archived results
	$(PY) code/make_figures.py . manuscript/figures

all: verify test
