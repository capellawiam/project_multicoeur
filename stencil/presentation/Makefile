.PHONY: all clean
IMAGES = $(wildcard assets/*.png assets/*.jpg)
all: presentation.pdf
presentation.pdf: presentation.tex style.tex $(IMAGES)
	latexmk -pdf -interaction=nonstopmode -halt-on-error presentation.tex
clean:
	latexmk -c presentation.tex
