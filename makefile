

#
# maketex
#

clean:
	rm -rf *.aux  *.lot *.bbl *.blg *.log *.dvi  *.ps *.toc *.out *.snm  *.tiff *.nav rss RSS *.loa *.spl *.png *.tex __pycache__ AutogluonModels structured_data_regressor

zip: 
	zip -r -9 source_code.zip *.tex  *.png *.jpg *.jpeg *.bib cover_letter*  *.bbl  *.bst


