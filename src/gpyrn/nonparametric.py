"""Experimental nonparametric variational inference for GPRNs."""

import numpy as np
from scipy.linalg import LinAlgError, cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from scipy.stats import multivariate_normal

from . import gaussian_process, kernels, means as mean_functions


class NonparametricInference:
    """Experimental nonparametric variational inference for GPRNs.

    Args:
        num_nodes: Number of latent node functions.
        time: Time coordinates.
        k: Number of isotropic Gaussian mixture components.
        *args: Observed data arrays in the order
            ``data1, data1error, data2, data2error, ...``.
    """

    def __init__(self, num_nodes, time, k, *args):
        if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (num_nodes, k)):
            raise ValueError("Provide positive integer component and node counts")
        self.num_nodes = self.q = num_nodes
        self.k = k
        self.args = args
        self.time, self.y, self.yerr = gaussian_process._observations(time, args)
        self.p, self.N = self.y.shape
        self.qp = self.q * self.p
        self.d = self.N * self.q * (self.p + 1)
        self.tt = np.tile(self.time, self.p)
        self.ystd = self.y.std(axis=1, keepdims=True)
        self.yerr2 = self.yerr**2

    def _mean(self, means, time=None):
        """Evaluate output mean functions.

        Args:
            means: Mean functions for each output.
            time: Times at which to evaluate the means.

        Returns:
            Concatenated mean-function values.
        """
        return mean_functions._output_means(means, self.p, self.time, time)

    def _kernel_matrix(self, kernel, time=None):
        """Build a covariance matrix from a kernel and input times.

        Args:
            kernel: Covariance function.
            time: Input times.

        Returns:
            Kernel covariance matrix.
        """
        return gaussian_process.training_covariance(
            kernel, self.time if time is None else time
        )

    def _predict_kernel_matrix(self, kernel, time):
        """Build the cross-covariance matrix used for prediction.

        Args:
            kernel: Covariance function.
            time: Prediction times.

        Returns:
            Cross-covariance matrix.
        """
        return kernels._cross_covariance(
            kernel, np.atleast_1d(time)[:, None], self.time[None, :]
        )

    def _u_to_fhatW(self, u):
        """Split a flattened latent vector into node and weight blocks.

        Args:
            u: Flattened latent vector.

        Returns:
            Node and weight arrays.
        """
        f = u[: self.q * self.N].reshape((1, self.q, self.N))
        w = u[self.q * self.N :].reshape((self.p, self.q, self.N))
        return f, w

    def _cholesky_with_nugget(self, matrix, maximum=10):
        """Compute a Cholesky factor, increasing diagonal jitter if needed.

        Args:
            matrix: Matrix to decompose.
            maximum: Maximum number of jitter increases.

        Returns:
            The Cholesky factor and the final nugget.
        """
        nugget = 0.0
        for attempt in range(maximum + 1):
            try:
                adjusted = (
                    matrix if not attempt else matrix + nugget * np.eye(matrix.shape[0])
                )
                return cholesky(adjusted, lower=True), nugget
            except LinAlgError:
                nugget = 10.0 ** (attempt - 15)
        raise LinAlgError("Not positive definite, even with nugget.")

    def sample_from_kernel(self, latentFunc, time=None):
        """Draw one sample from a latent kernel.

        Args:
            latentFunc: Covariance function to sample from.
            time: Time coordinates. Uses the training times when omitted.

        Returns:
            A sample from the Gaussian process prior.
        """
        # print(latentFunc)
        if time is None:
            time = self.time
        mean = np.zeros_like(time)
        K = self._kernel_matrix(latentFunc, time)
        normal = multivariate_normal(mean, K, allow_singular=True).rvs()
        return np.atleast_1d(normal)

    def calculate_elbo(self, nodes, weights, meanf, jitters, iterations=10000):
        """Fit equally weighted isotropic components by joint L-BFGS optimization.

        Returns the lower bound, means (k, d) and component variances (k, 1).
        The entropy contribution is the Gaussian overlap bound.
        """
        mu = np.random.rand(self.k, self.d)
        return self.update_mu_and_var(
            nodes,
            weights,
            meanf,
            jitters,
            mu,
            np.ones((self.k, 1)),
            iterations=iterations,
        )

    def _prepare(self, nodes, weights, means, jitters):
        """Factor fixed GP priors once per fit, in latent-vector order."""
        if (
            len(nodes) != self.q
            or len(weights) != self.qp
            or len(means) != self.p
            or len(jitters) != self.p
        ):
            raise ValueError("Component counts must match the model")
        y = self.y - self._mean(means).reshape(self.p, self.N)
        jitters = np.asarray(jitters, dtype=float)
        if (
            jitters.shape != (self.p,)
            or np.any(jitters < 0)
            or not np.isfinite(jitters).all()
        ):
            raise ValueError("Expected one finite non-negative jitter per output")
        noise = self.yerr2 + jitters[:, None] ** 2
        if np.any(noise <= 0):
            raise ValueError("Each observation needs positive total noise variance")
        ordered = list(nodes) + [
            weights[j * self.p + i] for i in range(self.p) for j in range(self.q)
        ]
        factors = [
            cholesky(self._kernel_matrix(kernel), lower=True) for kernel in ordered
        ]
        log_norm = -0.5 * self.d * np.log(2 * np.pi) - sum(
            np.log(L.diagonal()).sum() for L in factors
        )
        # tr(K^-1) = ||L^-1||_F^2
        trace = sum(
            np.sum(solve_triangular(L, np.eye(self.N), lower=True) ** 2)
            for L in factors
        )
        return y, noise, factors, log_norm, trace

    def _entropy(self, mu, var, *, gradient=False):
        """Lower bound on mixture entropy, including normalization."""
        v = np.asarray(var).reshape(self.k)
        distance = cdist(mu, mu, "sqeuclidean")
        scale = v[:, None] + v[None, :]
        overlaps = -0.5 * (self.d * np.log(2 * np.pi * scale) + distance / scale)
        total = logsumexp(overlaps, axis=1)
        bound = np.log(self.k) - total.mean()
        if not gradient:
            return bound
        prob = np.exp(overlaps - total[:, None])
        pairs = (prob + prob.T) / (self.k * scale)
        dm = pairs.sum(axis=1)[:, None] * mu - pairs @ mu
        dv = 0.5 * np.sum(pairs * (self.d - distance / scale), axis=1)
        return bound, dm, dv

    def _likelihood(self, y, noise, mu, var):
        """Expected log likelihood per component and its derivatives."""
        blocks = mu.reshape(self.k, self.p + 1, self.q, self.N)
        f, w = blocks[:, :1], blocks[:, 1:]
        v = var[:, None, None]
        residual = y - np.sum(w * f, axis=2)
        squares = np.sum(f**2 + w**2, axis=2)
        uncertainty = v * squares + self.q * v**2
        ll = -0.5 * np.sum(
            np.log(2 * np.pi * noise) + (residual**2 + uncertainty) / noise, axis=(1, 2)
        )
        r = residual[:, :, None, :]
        d = noise[:, None, :]
        df = np.sum((r * w - v[:, :, None, :] * f) / d, axis=1, keepdims=True)
        dw = (r * f - v[:, :, None, :] * w) / d
        dv = -0.5 * np.sum((squares + 2 * self.q * v) / noise, axis=(1, 2))
        return ll, np.concatenate((df, dw), axis=1).reshape(mu.shape), dv

    def _bound(self, mu, var, prepared):
        """Return the scalar bound and derivatives w.r.t. means and variances."""
        y, noise, factors, log_norm, trace = prepared
        mu = np.asarray(mu).reshape(self.k, self.d)
        var = np.asarray(var).reshape(self.k)
        if np.any(var <= 0):
            raise ValueError("Component variances must be positive")
        ll, dm, dv = self._likelihood(y, noise, mu, var)
        blocks = mu.reshape(self.k, -1, self.N)
        precision_mu = np.stack(
            [cho_solve((L, True), blocks[:, i].T).T for i, L in enumerate(factors)],
            axis=1,
        ).reshape(mu.shape)
        prior = log_norm - 0.5 * (np.sum(mu * precision_mu, axis=1) + var * trace)
        entropy, hm, hv = self._entropy(mu, var, gradient=True)
        return (
            np.mean(ll + prior) + entropy,
            (dm - precision_mu) / self.k + hm,
            (dv - 0.5 * trace) / self.k + hv,
        )

    def _calculate_elbo_terms(self, nodes, weights, meanf, jitters, mu, var):
        """Evaluate the mixture bound for supplied means and variances."""
        return self._bound(mu, var, self._prepare(nodes, weights, meanf, jitters))[0]

    def update_mu_and_var(
        self, nodes, weights, meanf, jitters, mu, var, iterations=200
    ):
        """Optimize a flat vector of means and log variances."""
        if (
            np.size(mu) != self.k * self.d
            or np.size(var) != self.k
            or not np.isfinite(mu).all()
        ):
            raise ValueError("Invalid mixture parameters")
        if iterations < 1 or np.any(np.asarray(var) <= 0) or not np.isfinite(var).all():
            raise ValueError("Iterations and variances must be positive")
        prepared = self._prepare(nodes, weights, meanf, jitters)

        def unpack(x):
            return x[: -self.k].reshape(self.k, self.d), np.exp(x[-self.k :])

        def objective(x):
            m, v = unpack(x)
            bound, dm, dv = self._bound(m, v, prepared)
            return -bound, -np.r_[dm.ravel(), dv * v]

        initial = np.r_[np.ravel(mu), np.log(np.ravel(var))]
        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": iterations},
        )
        if not np.isfinite(result.fun) or (not result.success and result.status != 1):
            raise RuntimeError(f"Mixture optimization failed: {result.message}")
        m, v = unpack(result.x)
        return -result.fun, m, v[:, None]
