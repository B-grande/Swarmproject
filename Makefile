PYTHON ?= python3

.PHONY: run gui build export

run: gui

gui: build
	argos3 -c experiments/demo.argos

build: export
	bzzc -I build -b build/main.bo -d build/main.bdb controllers/main.bzz

export:
	$(PYTHON) export_buzz.py

	target-version = "py313"

	[lint]
	select = ["E4", "E7", "E9", "F"]
