# Installation

gpyrn supports Python 3.11–3.15.

## Using pip

Install the numerical inference core from PyPI:

```bash
python -m pip install gpyrn
```

Matplotlib is included by default. For MCMC and corner plots, install the
examples extra. On Python 3.15, a source build of h5py may need HDF5 development
headers (libhdf5-dev on Ubuntu).

```bash
python -m pip install "gpyrn[examples]"
```

## From source

Development uses Poetry and the canonical repository is on GitHub:

```bash
git clone git@github.com:jdavidrcamacho/gpyrn.git
cd gpyrn
poetry install --all-extras
make check-all
```

GitHub Actions checks formatting, linting, typing, tests on Python 3.11–3.15, and
the built wheel and source distribution. Report problems in the
[GitHub issue tracker](https://github.com/jdavidrcamacho/gpyrn/issues).
