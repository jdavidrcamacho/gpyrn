<a href="https://jdavidrcamacho.github.io/gpyrn/">
    <img align="left" width="150" height="150" src="docs/_static/logo_gpyrn.png" alt="gpyrn logo">
</a>

[![GitHub Actions](https://github.com/jdavidrcamacho/gpyrn/actions/workflows/install.yml/badge.svg?branch=main)](https://github.com/jdavidrcamacho/gpyrn/actions/workflows/install.yml)
[![PyPI](https://img.shields.io/pypi/v/gpyrn.svg)](https://pypi.org/project/gpyrn/)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Modelling stellar activity with Gaussian process regression networks**

`gpyrn` implements Gaussian process regression networks (GPRNs) for joint
analysis of radial-velocity and stellar-activity time series. A GPRN models
each output as an input-dependent linear combination of independent latent
Gaussian processes, allowing correlations between outputs to change with
time.

The model follows [Wilson, Knowles & Ghahramani
(2012)](https://arxiv.org/abs/1110.4411), with mean-field variational inference
based on [Nguyen & Bonilla
(2013)](https://proceedings.mlr.press/v31/nguyen13b.html). Its astronomical
application is described by [Camacho, Faria & Viana
(2023)](https://doi.org/10.1093/mnras/stac3727).

This is research software. Priors, convergence, kernel selection, units, and
predictive calibration must be validated for each scientific application.

---
## Installation

gpyrn supports Python 3.11–3.15 and uses
[Poetry](https://python-poetry.org/) for development:

```bash
poetry install
```

Matplotlib is installed by default alongside NumPy, SciPy and threadpoolctl.
Install the optional sampling and corner plot tools for the MCMC examples with

```bash
poetry install --extras examples
```

Users installing from PyPI can select the same extras with

```bash
python -m pip install "gpyrn[examples]"
```

On Python 3.15, installing the optional MCMC tools may require HDF5 development
headers to build h5py (libhdf5-dev on Ubuntu).

## Breaking changes in 3.2.0

- The periodic rational quadratic kernels are now named PeriodicRQ,
  QuasiPeriodicRQ, DoubleRQPeriodic and RQPeriodic. Use these class names
  directly. Constructor argument order is unchanged.
- Use Periodic and QuasiPeriodic for the two cosine-based duplicates.
  For the fixed-scale Paciorek covariance, use SquaredExponential with
  length scale sqrt(s / 4) and amplitude A × (2 × ℓ₁ × ℓ₂ / s)^(1/4),
  where s = ℓ₁² + ℓ₂² and A is the original amplitude.
- Older class, method and utility aliases have been removed. Use
  MeanFieldInference, NonparametricInference, GaussianProcess and their
  documented methods. Install gpyrn directly for plotting.
- Use positive periods, length scales and rational quadratic shape parameters.
  GammaExp requires 0 < gamma ≤ 2. Polynomial requires nonnegative coefficients
  and a nonnegative integer degree. Harmonic counts must be positive integers.
- The default GaussianProcess measurement errors are now a vector. Refit after
  changing parameters. The MCMC helper refuses to overwrite an existing
  gprn.h5 file. Pass backend=None for an in-memory chain.
- Recheck results from previously updated periodic kernels, eccentric orbits
  and Bayesian evidence estimators after upgrading.

---
## Quick start

```python
import numpy as np

from gpyrn import kernels
from gpyrn import means
from gpyrn.variational import MeanFieldInference

time = np.linspace(0.0, 100.0, 25)
y = 20.0 * np.sin(2.0 * np.pi * time / 31.0)
yerr = np.full_like(time, 0.5)

model = MeanFieldInference(1, time, y, yerr)
model.set_components(
    nodes=kernels.Periodic(15.0, 31.0, 0.5),
    weights=kernels.SquaredExponential(1.0, 100.0),
    means=means.Constant(0.0),
    jitters=0.5,
)

elbo, variational_mean, variational_variance, iterations = (
    model.calculate_elbo()
)
prediction, variance = model.predict_from_variational_parameters(
    tstar=np.linspace(0.0, 100.0, 500),
    mu=variational_mean,
    var=variational_variance,
)
```

Jitters and measurement uncertainties are standard deviations and are squared
inside the likelihood. Predictive output variance contains the uncertainty of
the latent nodes and weights plus one jitter term per output. 

---
## Development

The Makefile exposes the same checks used by GitHub Actions:

```bash
make fix-static       # safe lint fixes and formatting
make check-static     # formatting, lint, typing, and module docstrings
make run-tests        # tests with coverage
make run-examples     # deterministic headless examples
make check-docs       # build the documentation with warnings as errors
make check-package    # validate wheel and source distribution
make check-all        # static, test, documentation, and package validation
```

Generated example figures are stored under the ignored `examples/output/`
directory. The MCMC example is excluded from the short example target because
it is intentionally expensive.

---
## Citation

```bibtex
@article{camacho2023gpyrn,
    author = {Camacho, J. D. and Faria, J. P. and Viana, P. T. P.},
    title = {Modelling stellar activity with Gaussian process regression networks},
    journal = {Monthly Notices of the Royal Astronomical Society},
    volume = {519},
    number = {4},
    pages = {5439--5453},
    year = {2023},
    doi = {10.1093/mnras/stac3727},
}
```

Bug reports and contributions belong in the
[GitHub project](https://github.com/jdavidrcamacho/gpyrn).

---
## License

Copyright 2026 João Camacho. Licensed under the [MIT License](LICENSE).

---
## AI disclaimer

This project uses AI-assisted development tools. AI agents have operated
autonomously on multi-step tasks, while a human reviewed their output and
diffs, resolved conflicts, and approved merges. Final decisions and
responsibility remain with the human maintainers.

For a release predating AI-assisted development, use gpyrn 2.5.0 or earlier.