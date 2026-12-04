PYTHON ?= python3

.PHONY: run gui build export

run: gui

gui: build
	argos3 -c experiments/triangle.argos

triangle: build
	argos3 -c experiments/triangle.argos -z -l build/log.txt
	$(PYTHON) plot_distortion.py

build: export
	bzzc -I build -b build/main.bo -d build/main.bdb controllers/main.bzz

export:
	$(PYTHON) export_buzz.py


test_logging:
	$(PYTHON) export_buzz_drift.py
# ^ this just makes them drive in a straight line
	bzzc -I build -b build/main.bo -d build/main.bdb controllers/main.bzz
	argos3 -c experiments/triangle.argos -z -l build/log.txt
	$(PYTHON) plot_distortion.py
