.PHONY: html clean notebooks

SPHINXBUILD ?= poetry run sphinx-build
SOURCEDIR = .
BUILDDIR = _build

html:
	$(SPHINXBUILD) -b html $(SOURCEDIR) $(BUILDDIR)/html

clean:
	rm -rf $(BUILDDIR)

notebooks: examples/*.ipynb
	jupyter nbconvert --to markdown --execute $^
