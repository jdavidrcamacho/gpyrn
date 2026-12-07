.DEFAULT_GOAL := help

.PHONY: help install check-format fix-format check-lint check-type \
	check-docstring check-static fix-static run-tests run-examples \
	build-docs check-docs build-package check-package check-all clean

PYTHON_FILES := src/gpyrn tests examples

help:
	@echo "Available targets: install, check-static, fix-static, run-tests,"
	@echo "run-examples, build-docs, check-docs, check-package, check-all, clean"

install:
	poetry install --all-extras

check-format:
	poetry run ruff format --check $(PYTHON_FILES)

fix-format:
	poetry run ruff format $(PYTHON_FILES)

check-lint:
	poetry run ruff check $(PYTHON_FILES)

check-type:
	poetry run mypy src/gpyrn tests

check-docstring:
	poetry run pydocstyle --select=D100,D104 src/gpyrn

check-static: check-format check-lint check-type check-docstring

fix-static:
	poetry run ruff check --fix $(PYTHON_FILES)
	$(MAKE) fix-format

run-tests:
	poetry run pytest --cov=gpyrn --cov-report=term-missing

run-examples:
	MPLBACKEND=Agg poetry run python examples/one_dataset.py
	MPLBACKEND=Agg poetry run python examples/two_datasets.py
	MPLBACKEND=Agg poetry run python examples/two_nodes_two_datasets.py

build-docs:
	poetry run sphinx-build -b html docs docs/_build/html

check-docs:
	poetry run sphinx-build -W --keep-going -b html docs docs/_build/html

build-package:
	poetry build

check-package: build-package
	poetry run twine check dist/*

check-all: check-static run-tests check-docs check-package

clean:
	rm -rf build dist .coverage .mypy_cache .pytest_cache .ruff_cache
