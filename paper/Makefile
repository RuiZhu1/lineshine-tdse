TEX = manuscript_jphysb

.PHONY: all pdf preview clean

all: pdf

pdf: $(TEX).pdf

$(TEX).pdf: $(TEX).tex refs.bib
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex
	bibtex $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex

preview: $(TEX).pdf
	mkdir -p preview
	pdftoppm -png -r 150 $(TEX).pdf preview/page

clean:
	rm -f $(TEX).aux $(TEX).bbl $(TEX).blg $(TEX).log $(TEX).out $(TEX).toc $(TEX)Notes.bib
	rm -rf preview
