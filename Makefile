PYTHON ?= python3

.PHONY: run gui build export

run: gui

gui: build
	argos3 -c experiments/triangle.argos

log:
	$(PYTHON) export_buzz_drift.py
	bzzc -I build -b build/main.bo -d build/main.bdb controllers/main.bzz
	argos3 -c experiments/drift_triangles.argos -z -l build/log.txt
	$(PYTHON) plot_drift.py

build: export
	bzzc -I build -b build/main.bo -d build/main.bdb controllers/main.bzz

export:
	$(PYTHON) export_buzz.py
