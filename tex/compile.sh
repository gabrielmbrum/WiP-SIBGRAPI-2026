pdflatex main.tex

bibtex main

pdflatex main.tex

pdflatex main.tex

rm *.out *.aux *.bbl *.blg *.fdb_latexmk *.fls main.log *.gz

mv main.pdf ../paper/"Evaluation of Fine-Tuning Strategies in CNN, ViT and Hybrid Architectures for Medical Image Classification.pdf"

open ../paper/"Evaluation of Fine-Tuning Strategies in CNN, ViT and Hybrid Architectures for Medical Image Classification.pdf"

