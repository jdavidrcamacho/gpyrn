"""Sphinx configuration for gpyrn."""

from importlib.metadata import version as distribution_version

project = "gpyrn"
copyright = "2026, João Camacho"
author = "João Camacho"
release = distribution_version("gpyrn")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

exclude_patterns = [
    "_build",
    "README.md",
    "benchmarks.md",
    "examples/*.ipynb",
    "examples/one_dataset.md",
    "examples/several_datasets.md",
]

html_theme = "sphinx_rtd_theme"
html_logo = "_static/logo_gpyrn.png"
html_static_path = ["_static"]
html_theme_options = {"logo_only": True}

autosummary_generate = True
napoleon_google_docstring = True
napoleon_numpy_docstring = True
myst_enable_extensions = ["dollarmath"]
