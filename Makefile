PYTHON = .venv/bin/python
export PYTHONPATH = src

.PHONY: audit test smoke train eval plots all

audit:
	$(PYTHON) run_experiment.py --stage audit

test:
	$(PYTHON) -m pytest

smoke:
	$(PYTHON) run_experiment.py --stage smoke

train:
	$(PYTHON) run_experiment.py --stage train

eval:
	$(PYTHON) run_experiment.py --stage eval

plots:
	$(PYTHON) run_experiment.py --stage plots

all:
	$(PYTHON) run_experiment.py --stage all
