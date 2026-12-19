PY := .venv/bin/python

.PHONY: install test lane-emden magic-muon supernova all clean

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

lane-emden:
	$(PY) -m optimiz.experiments.lane_emden

magic-muon:
	$(PY) -m optimiz.experiments.magic_muon

supernova:
	$(PY) -m optimiz.experiments.supernova_lagrange

all: lane-emden magic-muon supernova

clean:
	rm -rf figures .pytest_cache src/*.egg-info **/__pycache__