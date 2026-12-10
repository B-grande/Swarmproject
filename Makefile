PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

OPEN ?= $(if $(filter Darwin,$(shell uname -s)),open,xdg-open)

.PHONY: run gui build export plot view-plot

run: gui

gui: build
	argos3 -c experiments/triangle.argos

build: export
	bzzc -I build -b build/main.bo -d build/main.bdb controllers/main.bzz

export:
	$(PYTHON) export_buzz.py

build/estimates.json: experiments/trail.json baselines.py
	mkdir -p build
	$(PYTHON) baselines.py $< > $@.tmp && mv $@.tmp $@

plot: build/estimates.json
	MPLBACKEND=Agg $(PYTHON) plot_estimates.py $<

view-plot: plot
	$(OPEN) build/localization.png
