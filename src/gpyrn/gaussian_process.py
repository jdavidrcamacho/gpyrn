"""Gaussian-process helper used for component predictions."""

from copy import deepcopy

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import kernels


def _observations(time, args):
    """Validate shared times and paired measurement/error vectors."""
    time = np.asarray(time, dtype=float)
    if not len(args) or len(args) % 2:
        raise ValueError(
            "Number of observed data arrays should be even: y1, y1error, ..."
        )
    if time.ndim != 1 or not time.size or not np.isfinite(time).all():
        raise ValueError("Expected finite nonempty one-dimensional times")
    if any(np.shape(a) != time.shape for a in args):
        raise ValueError("Output arrays should all have the same dimensions as time")
    data = np.asarray(args, dtype=float)
    if not np.isfinite(data).all() or np.any(data[1::2] < 0):
        raise ValueError("Expected finite measurements and non-negative errors")
    return time, data[::2], data[1::2]


def training_covariance(kernel, time, nugget=1e-6):
    """Use the same regularized training prior for fitting and conditioning."""
    time = np.asarray(time, dtype=float)
    t1, t2 = time[:, None], time[None, :]
    matrix = kernels._evaluate(kernel, t1 - t2, t1, t2)
    matrix[np.diag_indices(time.size)] += nugget
    return matrix


class GaussianProcess:
    """Gaussian-process predictor for one latent component.

    Args:
        time: Training time coordinates.
        y: Training measurements.
        yerr: Optional measurement uncertainties.
    """

    def __init__(self, time, y, yerr=None):
        self.time = np.asarray(time, dtype=float)
        if yerr is None:
            yerr = np.full(self.time.shape, 1e-12)
        _, values, errors = _observations(self.time, (y, yerr))
        self.y, self.yerr = values[0], errors[0]
        self.yerr2 = self.yerr**2

    def _kernel_pars(self, kernel):
        """Read the current kernel parameters."""
        return kernel.get_parameters()

    def _kernel_matrix(self, kernel, time):
        """Evaluate the regularized covariance at the given times."""
        return training_covariance(kernel, time, 1.25e-12)

    def _predict_kernel_matrix(self, kernel, time):
        """Build prediction-to-training cross-covariances."""
        return kernels._cross_covariance(
            kernel, np.atleast_1d(time)[:, None], self.time[None, :]
        )

    def new_kernel(self, kernel, new_pars):
        """Create a copy of a kernel with updated parameters.

        Args:
            kernel: Original kernel.
            new_pars: New hyperparameters.

        Returns:
            Updated kernel instance.
        """
        if np.shape(new_pars) != kernel.get_parameters().shape:
            raise ValueError("Expected one value per kernel parameter")
        result = deepcopy(kernel)
        result.set_parameters(new_pars)
        return result

    def prediction(self, kernel, time, m, v):
        """Compute the conditional predictive distribution.

        Args:
            kernel: Covariance function.
            time: Prediction times.
            m: Variational mean values at the training times.
            v: Variational variance vector or full training covariance.

        Returns:
            Predictive mean and variance vectors.
        """
        time = np.atleast_1d(np.asarray(time, dtype=float))
        m, v = np.asarray(m, dtype=float), np.asarray(v, dtype=float)
        n = self.time.size
        if time.ndim != 1 or not np.isfinite(time).all():
            raise ValueError("Prediction times must be a finite vector")
        if m.shape != (n,) or v.shape not in ((n,), (n, n)):
            raise ValueError("Expected a mean vector and variances or full covariance")
        if (
            not np.isfinite(m).all()
            or not np.isfinite(v).all()
            or np.any((v if v.ndim == 1 else v.diagonal()) < 0)
        ):
            raise ValueError("Invalid variational moments")
        cov = training_covariance(kernel, self.time)
        factor = cho_factor(cov)
        alpha = cho_solve(factor, m)
        # Kstar
        Kstar = self._predict_kernel_matrix(kernel, time)
        # Kstarstar
        prior = kernels._diagonal(kernel, time) + 1.25e-12
        y_mean = Kstar @ alpha
        projected = cho_solve(factor, Kstar.T)
        correction = v[:, None] * projected if v.ndim == 1 else v @ projected
        y_var = prior + np.sum(projected * (correction - Kstar.T), axis=0)
        return y_mean, np.maximum(y_var, 0)
