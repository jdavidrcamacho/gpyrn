"""Gaussian-process helper used for component predictions."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import kernels


def training_covariance(kernel, time):
    """Use the same regularized training prior for fitting and conditioning."""
    t1, t2 = time[:, None], time[None, :]
    return kernels._evaluate(kernel, t1 - t2, t1, t2) + 1e-6 * np.eye(time.size)


class GaussianProcess:
    """Gaussian-process predictor for one latent component.

    Args:
        time: Training time coordinates.
        y: Training measurements.
        yerr: Optional measurement uncertainties.
    """

    def __init__(self, time, y, yerr=None):
        self.time = time  # time
        self.y = y  # measurements
        if yerr is None:
            self.yerr = 1e-12 * np.identity(self.time.size)
        else:
            self.yerr = np.array(yerr)  # measurements errors
        self.yerr2 = self.yerr**2

    def _kernel_pars(self, kernel):
        """Returns a kernel parameters"""
        return kernel.pars

    def _kernel_matrix(self, kernel, time):
        """Returns a cov matrix when evaluating a given kernel at inputs time"""
        t1 = time[:, None]
        t2 = time[None, :]
        r = t1 - t2
        if getattr(kernel, "requires_absolute_times", False):
            K = kernel(r, t1, t2)
        else:
            K = kernel(r)
        K = K + 1.25e-12 * np.eye(time.size)
        return K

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
        # if we are working with the sum of kernels
        if isinstance(kernel, kernels.Sum):
            k1_params = []
            for i, j in enumerate(kernel.k1.pars):
                k1_params.append(new_pars[i])
            k2_params = []
            for i, j in enumerate(kernel.k2.pars):
                k2_params.append(new_pars[len(kernel.k1.pars) + i])
            new_k1 = type(kernel.k1)(*k1_params)
            new_k2 = type(kernel.k2)(*k2_params)
            return new_k1 + new_k2
        # if we are working with the product of kernels
        elif isinstance(kernel, kernels.Multiplication):
            k1_params = []
            for i, _ in enumerate(kernel.k1.pars):
                k1_params.append(new_pars[i])
            k2_params = []
            for j, _ in enumerate(kernel.k2.pars):
                k2_params.append(new_pars[len(kernel.k1.pars) + j])
            new_k = type(kernel.k1)(*k1_params) * type(kernel.k2)(*k2_params)
            return new_k
        # if we are working with a "single" kernel
        else:
            new_k = type(kernel)(*new_pars)
            return new_k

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
        cov = training_covariance(kernel, self.time)
        factor = cho_factor(cov)
        alpha = cho_solve(factor, m)
        # Kstar
        Kstar = self._predict_kernel_matrix(kernel, time)
        # Kstarstar
        Kstarstar = self._kernel_matrix(kernel, time)
        y_mean = Kstar @ alpha
        projected = cho_solve(factor, Kstar.T)
        v = np.asarray(v)
        correction = v[:, None] * projected if v.ndim == 1 else v @ projected
        y_var = np.diag(Kstarstar) + np.sum(projected * (correction - Kstar.T), axis=0)
        return y_mean, y_var


GP = GaussianProcess
