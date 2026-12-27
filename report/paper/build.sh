#!/bin/bash
# Build the final report PDF (ISMIR 2026 template). Needs pdflatex + bibtex (TeX Live basic + tikz, pgfplots, CJK).
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
bibtex main > /dev/null || true   # the official IEEEtran.bst emits harmless warnings (exit 1)
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
echo "built main.pdf: $(pdfinfo main.pdf | awk '/^Pages/{print $2}') pages"
