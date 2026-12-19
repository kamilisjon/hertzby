# Every notes/<name>.tex is one document; its PDF is built into notes/build/<name>.pdf
DOCS    := $(wildcard *.tex)
DOC     ?= amd-gpu
LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build

all:
	$(LATEXMK) $(DOCS)

# rebuild one document on every save: make watch DOC=<name>; open notes/build/<name>.pdf in a viewer that reloads
watch:
	$(LATEXMK) -pvc -view=none $(DOC).tex

clean:
	rm -rf build

.PHONY: all watch clean
