.RECIPEPREFIX = >
.PHONY: help docs docs-open docs-clean

VENV ?= .venv
SPHINX = $(VENV)/bin/sphinx-build

help:
> @echo "make docs       - build the engineering docs (warnings are errors)"
> @echo "make docs-open  - build and open the docs in the browser"
> @echo "make docs-clean - delete the built docs"

docs:
> $(SPHINX) -E -W --keep-going -b html docs docs/_build/html

docs-open: docs
> xdg-open docs/_build/html/index.html

docs-clean:
> rm -rf docs/_build
