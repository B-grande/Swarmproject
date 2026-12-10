PYTHON ?= python3

.PHONY: run gui build export

run: gui

gui: build
	argos3 -c experiments/triangle.argos

build: export
	bzzc -I build -b build/main.bo -d build/main.bdb controllers/main.bzz

export:
	$(PYTHON) export_buzz.py
