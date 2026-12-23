"""Mean-field variational inference for Gaussian process regression networks."""

from contextlib import nullcontext
from fnmatch import fnmatchcase
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.stats import multivariate_normal
from threadpoolctl import threadpool_limits

from . import gaussian_process, kernels
from . import means as mean_functions
from .utils import Array, _array_input


class MeanFieldInference:
    """Mean-field variational inference for GPRNs.

    See Nguyen & Bonilla (2013) for the underlying approximation.

    Args:
        q: Number of latent node functions.
        time: Time coordinates.
        *args: Observed data arrays in the order
            ``y1, y1error, y2, y2error, ...``.
    """

    def __init__(self, q: int, time: Array, *args):
        if not isinstance(q, (int, np.integer)) or q < 1:
            raise ValueError("Expected a positive integer number of nodes")
        self.q = q
        self.time, self.y, self.yerr = gaussian_process._observations(time, args)
        self.p, self.N = self.y.shape
        self.qp = self.q * self.p
        self.d = self.N * self.q * (self.p + 1)
        self.tt = np.tile(self.time, self.p)
        self.yerr2 = self.yerr**2

        self._components_set = False
        self._frozen_mask = np.array([])
        self._mu, self._var = None, None
        self.variational_covariance = None
        self.update_muvar_after = 50
        self.elbo_max_iter = 5000

    def set_components(self, nodes, weights, means, jitters):
        """
        Set the different GPRN components: nodes, weights, means, and jitters

        Args:
            nodes: `CovarianceFunction` or list of `CovarianceFunction`
                The q GPRN nodes. The number should match what was provided when
                creating this `MeanFieldInference`
            weights: `CovarianceFunction` or list of `CovarianceFunction`
                The q x p GPRN weights. The number should match the number of
                nodes times the number of datasets
            means: `MeanFunction` or list of `MeanFunction`
                The p GPRN mean functions
            jitters: float or list
                The p jitter values
        """
        if isinstance(nodes, kernels.CovarianceFunction):
            nodes = [nodes]
        # check number
        if len(nodes) != self.q:
            msg = "Wrong number of nodes provided, "
            msg += f"expected {self.q} got {len(nodes)}"
            raise ValueError(msg)

        if isinstance(weights, kernels.CovarianceFunction):
            weights = [weights]
        # check number
        if len(weights) != self.qp:
            msg = "Wrong number of weights provided, "
            msg += f"expected {self.qp} got {len(weights)}"
            raise ValueError(msg)

        if means is None:
            means = [None] * self.p
        if isinstance(means, mean_functions.MeanFunction) or np.isscalar(means):
            means = [means]
        if len(means) != self.p:
            msg = "Wrong number of means provided, "
            msg += f"expected {self.p} got {len(means)}"
            raise ValueError(msg)

        jitters = self._check_jitters(jitters)
        old_names = tuple(self.parameters_dict) if self._components_set else ()
        self.nodes = nodes
        self.weights = weights
        self.means = [
            mean_functions.Constant(0 if mean is None else mean)
            if mean is None or np.isscalar(mean)
            else mean
            for mean in means
        ]
        self.jitters = jitters.copy()
        self._mu = self._var = self.variational_covariance = None
        self._components_set = True
        if tuple(self.parameters_dict) != old_names:
            self._frozen_mask = np.zeros(self.n_parameters, dtype=bool)

    def _check_jitters(self, jitters):
        """Return one finite non-negative jitter per output."""
        values = np.atleast_1d(np.asarray(jitters, dtype=float))
        if values.shape != (self.p,):
            raise ValueError(
                f"Wrong number of jitters provided, expected {self.p} got {values.size}"
            )
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("jitters must be finite and non-negative")
        return values

    def get_parameters(
        self, nodes=None, weights=None, means=None, jitters=None, include_frozen=False
    ):
        """
        Get the values of all the GPRN parameters
        """
        nodes, weights, means, jitters = self._get_components(
            nodes, weights, means, jitters
        )
        parts = [
            c.get_parameters() for c in chain(nodes, weights, means) if c is not None
        ]
        parameters = np.concatenate([*parts, jitters])
        if (
            include_frozen
            or not self._components_set
            or parameters.size != self._frozen_mask.size
        ):
            return parameters
        return parameters[~self.frozen_mask]

    @_array_input
    def set_parameters(self, parameters: Array):
        """
        Set values for all the GPRN parameters
        """
        msg = "GPRN components not set, use set_components"
        assert self._components_set, msg
        all_parameters = self.get_parameters(include_frozen=True)
        free = ~self.frozen_mask
        if parameters.shape == all_parameters.shape:
            parameters = parameters[free]
        if parameters.shape != (free.sum(),):
            raise ValueError(
                f"Wrong number of parameters provided: got {parameters.size}, expected {free.sum()} free or {free.size} total"
            )
        all_parameters[free] = parameters
        if not np.isfinite(all_parameters).all():
            raise ValueError("Parameters must be finite")
        jitters = self._check_jitters(all_parameters[-self.p :])
        # Validate all kernels before changing any model state.
        offset = 0
        for kernel in chain(self.nodes, self.weights):
            end = offset + kernel.pars.size
            kernel._validate(all_parameters[offset:end])
            offset = end
        remaining = all_parameters
        for component in chain(self.nodes, self.weights, self.means):
            remaining = component.set_parameters(remaining)
        self.jitters = jitters.copy()
        self._mu = self._var = self.variational_covariance = None

    @property
    def n_parameters(self):
        """Total number of parameters"""
        msg = "GPRN components not set, use set_components"
        assert self._components_set, msg
        n = 0
        it = [self.nodes, self.weights, self.means]
        for component in chain.from_iterable(it):
            n += component.pars.size
        n += self.jitters.size
        return n

    @property
    def parameters_dict(self):
        """Dictionary with parameters names and values"""
        msg = "GPRN components not set, use set_components"
        assert self._components_set, msg

        p = {}
        for i, node in enumerate(self.nodes, start=1):
            for par, val in zip(node._param_names, node.get_parameters()):
                p[f"node{i}.{par}"] = val
        for i, weight in enumerate(self.weights, start=1):
            for par, val in zip(weight._param_names, weight.get_parameters()):
                p[f"weight{i}.{par}"] = val
        for i, mean in enumerate(self.means, start=1):
            for par, val in zip(mean._param_names, mean.get_parameters()):
                p[f"mean{i}.{par}"] = val
        for i, jit in enumerate(self.jitters, start=1):
            p[f"jitter{i}"] = jit
        return p

    def freeze_parameter(self, index=None, name=None):
        """
        Freeze (do not fit for) a given parameter, by index or name.

        Args:
            index: int, array
                Index (or indices) of the parameters to freeze
            name: str
                Name of the parameter to freeze. Including a "*" in `name`
                matches multiple parameter names. For example,
                name='node1*' will freeze all parameters of the first node.
        """
        self._set_frozen(index, name, True)

    def _set_frozen(self, index, name, value):
        """Apply an index or a wildcard pattern to the parameter mask."""
        if (index is None) == (name is None):
            raise ValueError("Provide either index or name")
        if name is not None:
            index = [
                i
                for i, key in enumerate(self.parameters_dict)
                if fnmatchcase(key, name)
            ]
            if not index:
                raise ValueError(f'Name "{name}" not found in parameters_dict')
        self.frozen_mask[index] = value

    def freeze_all_parameters(self):
        """Freeze (do not fit for) all parameters"""
        self._frozen_mask = np.ones(self._frozen_mask.size, dtype=bool)

    def thaw_parameter(self, index=None, name=None):
        """
        Thaw (free) a given parameter, by index or name.

        Args:
            index: int, array
                Index (or indices) of the parameters to thaw
            name: str
                Name of the parameter to thaw. Including a "*" in `name`
                matches multiple parameter names. For example,
                name='node1*' will thaw all parameters of the first node.
        """
        self._set_frozen(index, name, False)

    def thaw_all_parameters(self):
        """Thaw (free) all parameters"""
        self._frozen_mask = np.zeros(self._frozen_mask.size, dtype=bool)

    @property
    def frozen_mask(self):
        """Boolean mask for the frozen parameters"""
        msg = "GPRN components not set, use set_components"
        assert self._components_set, msg
        if self._frozen_mask.size == 0:
            self._frozen_mask = np.full(self.n_parameters, False, dtype=bool)
        return self._frozen_mask

    @frozen_mask.setter
    def frozen_mask(self, mask):
        msg = "Do not set frozen_mask, use thaw_parameter/freeze_parameter"
        raise NotImplementedError(msg)

    def _mean(self, means, time=None):
        """
        Returns the values of the mean functions

        Args:
            means: List of `MeanFunction` instances.
            time : array, optional

        Returns:
            m: array
                Mean function evaluated at `time` or `self.time`
        """
        return mean_functions._output_means(means, self.p, self.time, time)

    def _kernel_matrix(self, kernel, time=None):
        """Evaluate a kernel on input times.

        Args:
            kernel: Covariance function.
            time: Input times.

        Returns:
            Covariance matrix with a small diagonal nugget.
        """
        return gaussian_process.training_covariance(
            kernel, self.time if time is None else time
        )

    def _tiny_nugget_kernel_matrix(self, kernel, time=None):
        """Evaluate a kernel with the smallest prediction-time nugget.

        Args:
            kernel: Covariance function.
            time: Input times.

        Returns:
            Covariance matrix with a tiny diagonal nugget.
        """
        return gaussian_process.training_covariance(
            kernel, self.time if time is None else time, 1.25e-12
        )

    def _predict_kernel_matrix(self, kernel, time):
        """Build a training-to-prediction cross-covariance matrix.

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
        """Split concatenated latent values into node and weight arrays.

        Args:
            u: Flattened latent values.

        Returns:
            Node and weight arrays.
        """
        f = u[: self.q * self.N].reshape((1, self.q, self.N))
        w = u[self.q * self.N :].reshape((self.p, self.q, self.N))
        return f, w

    def _initMuVar(self, nodes, weights, jitter):
        # Kernel lists are node-major, latent weight arrays are output-major.
        def amplitude(kernel):
            return np.sqrt(np.mean(kernels._diagonal(kernel, self.time)))

        nodes_amp = np.array([amplitude(n) for n in nodes])
        weights_amp = np.array([amplitude(w) for w in weights]).reshape(self.q, self.p)
        ratio = (
            np.maximum(np.abs(nodes_amp[:, None]), 1e-12)
            / np.maximum(np.abs(weights_amp), 1e-12)
        ).T[:, :, None]
        data = self.y[:, None, :] / self.q
        f = np.mean(np.sign(data) * np.sqrt(np.abs(data) * ratio), axis=0)
        w = np.sqrt(np.abs(data) / ratio)
        mu = np.concatenate((f[None], w))
        var = np.broadcast_to(np.r_[np.mean(jitter), jitter][:, None, None], mu.shape)
        return mu.ravel(), var.ravel().copy()

    def _randomMuVar(self):
        mu = np.random.randn(self.d, 1)
        var = np.random.rand(self.d, 1)
        return mu, var

    def _sample_from_kernel(self, kernel, time=None):
        """Draw a random sample from a kernel prior.

        Args:
            kernel: Covariance function.
            time: Times at which to draw the sample.

        Returns:
            A sample from the corresponding Gaussian process prior.
        """
        if time is None:
            time = self.time
        mean = np.zeros_like(time)
        K = self._tiny_nugget_kernel_matrix(kernel, time)
        normal = multivariate_normal(mean, K, allow_singular=True).rvs()
        return np.atleast_1d(normal)

    def sample(self, time=None):
        """Draw node and weight priors at the requested or training times."""
        if time is not None:
            time = np.atleast_1d(time)
        nodes, weights, _, _ = self._get_components()
        node_samples = np.array(
            [self._sample_from_kernel(node, time) for node in nodes]
        )
        weight_samples = np.array(
            [self._sample_from_kernel(weight, time) for weight in weights]
        )
        return node_samples, weight_samples

    def _get_components(self, nodes=None, weights=None, means=None, jitters=None):
        # if nothing was given, componentes must be already set
        if not self._components_set and any(
            x is None for x in (nodes, weights, jitters)
        ):
            raise ValueError("GPRN components not set, use set_components")
        nodes = self.nodes if nodes is None else nodes
        weights = self.weights if weights is None else weights
        if means is None:
            means = self.means if self._components_set else [None] * self.p
        jitters = self.jitters if jitters is None else jitters
        if isinstance(nodes, kernels.CovarianceFunction):
            nodes = [nodes]
        if isinstance(weights, kernels.CovarianceFunction):
            weights = [weights]
        if isinstance(means, mean_functions.MeanFunction) or np.isscalar(means):
            means = [means]
        if (len(nodes), len(weights), len(means)) != (self.q, self.qp, self.p):
            raise ValueError("Component counts must match the model")
        means = [mean_functions.Constant(m) if np.isscalar(m) else m for m in means]
        return nodes, weights, means, self._check_jitters(jitters)

    @property
    def ELBO(self):
        """The evidence lower bound for the GPRN"""
        return self.calculate_elbo()[0]

    def calculate_elbo(
        self,
        nodes=None,
        weights=None,
        means=None,
        jitters=None,
        max_iter=None,
        mu=None,
        var=None,
    ):
        """
        Calculate the evidence lower bound.

        For up to 256 training times, BLAS runs single-threaded during
        the fit. This temporary limit affects all threads in the process.

        Args:
            nodes: list of `CovarianceFunction` instances, optional
                Kernel(s) for the node(s)
            weights: list of `CovarianceFunction` instances, optional
                Kernel(s) for the weight(s)
            means: list of `MeanFunction` instances, optional
                Mean functions
            jitters: list of floats, optional
                Jitter terms
            max_iter: int, default self.elbo_max_iter
                Maximum number of iterations allowed in ELBO calculation
            mu: array or str, optional
                Variational means or 'init', 'random', or 'previous'
            var: array or str, optional
                Variational variances or 'init', 'random', or 'previous'

        Returns:
            ELBO: float
                Value of the ELBO after the final sweep
            mu: array
                Optimized variational means
            var: array
                Diagonals of the fitted blocks in variational_covariance.
            iteration: int
                Number of completed coordinate sweeps.
        """
        # deal with inputs or get attributes
        nodes, weights, means, jitters = self._get_components(
            nodes, weights, means, jitters
        )

        # initial variational parameters
        if (mu is None) != (var is None):
            raise ValueError("Provide both mu and var")
        if mu is None:
            mu = var = "init"

        if isinstance(mu, str) or isinstance(var, str):
            if not isinstance(mu, str) or not isinstance(var, str) or mu != var:
                raise ValueError("Provide two arrays or matching initialization modes")
            if mu == "previous" and self._mu is not None:
                mu, var = self._mu, self._var
            elif mu == "random":
                mu, var = self._randomMuVar()
            elif mu in ("init", "previous"):
                mu, var = self._initMuVar(nodes, weights, jitters)
            else:
                raise ValueError(f"Unknown initialization mode: {mu}")
        else:
            mu, var = np.asarray(mu, dtype=float), np.asarray(var, dtype=float)
            if mu.size != self.d or var.size != self.d:
                raise ValueError(f"mu and var must each have {self.d} values")
            if (
                not np.isfinite(mu).all()
                or not np.isfinite(var).all()
                or np.any(var < 0)
            ):
                raise ValueError("Expected finite means and non-negative variances")

        if max_iter is None:
            max_iter = self.elbo_max_iter

        # Thread coordination dominates the small dense solves in each sweep.
        limit = (
            threadpool_limits(limits=1, user_api="blas")
            if self.N <= 256
            else nullcontext()
        )
        with limit:
            j2 = np.array(jitters) ** 2
            Kf = np.array([self._kernel_matrix(i, self.time) for i in nodes])
            Kw = np.array([self._kernel_matrix(j, self.time) for j in weights])
            Lf = np.linalg.cholesky(Kf)
            Lw = np.linalg.cholesky(Kw)
            y = self.y - self._mean(means).reshape(self.p, self.N)

            if max_iter < 1:
                raise ValueError("max_iter must be positive")
            if np.any(j2[:, None] + self.yerr2 <= 0):
                raise ValueError("Each observation needs positive total noise variance")
            history = []
            for iteration in range(1, max_iter + 1):
                elbo, mu, var, sigma_f, sigma_w = self._calculate_elbo_terms(
                    Kf, Kw, Lf, Lw, y, j2, mu, var
                )
                history.append(elbo)
                if iteration > 3 and np.std(history[-3:]) < 1e-3 * max(
                    1.0, abs(np.mean(history[-3:]))
                ):
                    break

        self._mu, self._var = mu.copy(), var.copy()
        self.variational_covariance = np.concatenate(
            (sigma_f[None], sigma_w.swapaxes(0, 1))
        )
        return elbo, mu, var, iteration

    def _calculate_elbo_terms(self, Kf, Kw, Lf, Lw, y, jitt2, mu, var):
        """
        Evidence lower bound terms used by calculate_elbo().

        Args:
            Kf: array
                Covariance matrices of the node functions
            Kw: array
                Covariance matrices of the weight function
            Lf: array
                Lower matrix calculated with Cholesky of Kf
            Lw: array
                Lower matrix calculated with Cholesky of Kw
            y: array
                Measurements - means
            jitt2: array
                Squared jitter terms
            mu: array
                Variational means
            var: array
                Variational variances

        Returns:
            ELBO: float
                Evidence lower bound
            new_mu: array
                New variational means
            new_var: array
                New variational variances
        """
        # to separate the variational parameters between the nodes and weights
        muF, muW = self._u_to_fhatW(mu.flatten())
        varF, varW = self._u_to_fhatW(var.flatten())
        sigmaF, muF, sigmaW, muW = self._updateSigMu(
            Kf, Kw, Lf, Lw, y, jitt2, muF, varF, muW, varW
        )

        # new mean and var for the nodes
        muF = muF.reshape(1, self.q, self.N)
        varF = np.diagonal(sigmaF, axis1=-2, axis2=-1)[None]
        varW = np.diagonal(sigmaW, axis1=-2, axis2=-1).swapaxes(0, 1)

        new_mu = np.concatenate((muF, muW))
        new_var = np.concatenate((varF, varW))

        # Entropy
        Ent = self._entropy(sigmaF, sigmaW)
        # Expected log prior
        LogP = self._expectedLogPrior(Kf, Kw, Lf, Lw, sigmaF, muF, sigmaW, muW)
        # Expected log-likelihood
        LogL = self._expectedLogLike(y, jitt2, sigmaF, muF, sigmaW, muW)
        # Evidence Lower Bound
        ELBO = LogL + LogP + Ent
        return ELBO, new_mu, new_var, sigmaF, sigmaW

    def _updateSigMu(self, Kf, Kw, Lf, Lw, y, jitt2, muF, varF, muW, varW):
        """
        Efficient closed-form updates for variational parameters. This
        corresponds to eqs. 17–20 of Nguyen & Bonilla (2013)

        Args:
            Kf: array
                Covariance matrices of the node functions
            Kw: array
                Covariance matrices of the weight function
            y: array
                Measurements - means
            jitt2: array
                Squared jitter terms
            muF: array
                Initial variational mean of each node
            varF: array
                Initial variational variance of each node
            muW: array
                Initial variational mean of each weight
            varW: array
                Initial variational variance of each weight

        Returns:
            sigma_f: array
                Updated variational covariance of each node
            mu_f: array
                Updated variational mean of each node
            sigma_w: array
                Updated variational covariance of each weight
            mu_w: array
                Updated variational mean of each weight
        """

        # (K^-1 + D)^-1 = L (I + L.T D L)^-1 L.T, including zero D.
        def covariance(L, precision):
            A = np.eye(self.N) + L.T @ (precision[:, None] * L)
            B = solve_triangular(np.linalg.cholesky(A), L.T, lower=True)
            return B.T @ B

        Lw = Lw.reshape(self.q, self.p, self.N, self.N)
        mu_f = muF.reshape(self.q, self.N).copy()
        mu_w = muW.copy()
        sigma_f = np.empty_like(Lf)
        sigma_w = np.empty_like(Lw)
        variance = jitt2[:, None] + self.yerr2
        residual = y - np.sum(mu_w * mu_f, axis=1)
        # Each coordinate sees all earlier updates in the same sweep.
        for j in range(self.q):
            w = mu_w[:, j]
            residual += w * mu_f[j]
            precision = np.sum((w**2 + varW[:, j]) / variance, axis=0)
            sigma_f[j] = covariance(Lf[j], precision)
            mu_f[j] = sigma_f[j] @ np.sum(residual * w / variance, axis=0)
            residual -= w * mu_f[j]

        for j in range(self.q):
            f = mu_f[j]
            residual += mu_w[:, j] * f
            second_moment = f**2 + np.diag(sigma_f[j])
            for i in range(self.p):
                sigma_w[j, i] = covariance(Lw[j, i], second_moment / variance[i])
                mu_w[i, j] = sigma_w[j, i] @ (residual[i] * f / variance[i])
            residual -= mu_w[:, j] * f
        return sigma_f, mu_f, sigma_w, mu_w

    def _expectedLogLike(self, y, jitt2, sigma_f, mu_f, sigma_w, mu_w):
        """
        Calculates the expected log-likelihood in mean-field inference,
        corresponds to eq.14 in Nguyen & Bonilla (2013)

        Args:
            y: array
                Measurements - means
            jitt2: array
                Squared jitter terms
            sigma_f: array
                Variational covariance for each node
            mu_f: array
                Variational mean for each node
            sigma_w: array
                Variational covariance for each weight
            mu_w: array
                Variational mean for each weight

        Returns:
            logl: float
                Expected log-likelihood
        """
        variance = jitt2[:, None] + self.yerr2
        vf = np.diagonal(sigma_f, axis1=-2, axis2=-1)
        vw = np.diagonal(sigma_w, axis1=-2, axis2=-1).swapaxes(0, 1)
        residual = y - (mu_w * mu_f).sum(axis=1)
        uncertainty = (vf * mu_w**2 + vw * (vf + mu_f**2)).sum(axis=1)
        return -0.5 * np.sum(
            np.log(2 * np.pi * variance) + (residual**2 + uncertainty) / variance
        )

    def _expectedLogPrior(self, Kf, Kw, Lf, Lw, sigma_f, mu_f, sigma_w, mu_w):
        """
        Calculates the expection of the log prior wrt q(f,w) in mean-field
        inference, corresponds to eq.15 in Nguyen & Bonilla (2013)

        Args:
            Kf: array
                Covariance matrices of the node functions
            Kw: array
                Covariance matrices of the weight function
            sigma_f: array
                Variational covariance for each node
            mu_f: array
                Variational mean for each node
            sigma_w: array
                Variational covariance for each weight
            mu_w: array
                Variational mean for each weight

        Returns:
            logp: float
                Expected log prior value
        """

        def factor_prior(L, mean, covariance):
            quadratic = mean @ cho_solve((L, True), mean)
            trace = np.trace(cho_solve((L, True), covariance))
            return -np.log(np.diag(L)).sum() - 0.5 * (quadratic + trace)

        Lw = Lw.reshape(self.q, self.p, self.N, self.N)
        logp = -0.5 * self.d * np.log(2 * np.pi)
        for j in range(self.q):
            logp += factor_prior(Lf[j], mu_f[0, j], sigma_f[j])
            for i in range(self.p):
                logp += factor_prior(Lw[j, i], mu_w[i, j], sigma_w[j, i])
        return logp

    def _entropy(self, sigma_f, sigma_w):
        """
        Calculates the entropy in mean-field inference, corresponds to eq.16
        in Nguyen & Bonilla (2013)

        Args:
            sigma_f: array
                Variational covariance for each node
            sigma_w: array
                Variational covariance for each weight

        Returns:
            entropy: float
                Final entropy value
        """
        entropy = 0.0
        for j in range(self.q):
            L1 = np.linalg.cholesky(sigma_f[j])
            entropy += np.sum(np.log(np.diag(L1)))
            for i in range(self.p):
                L2 = np.linalg.cholesky(sigma_w[j, i])
                entropy += np.sum(np.log(np.diag(L2)))
        const = 0.5 * self.q * (self.p + 1) * self.N * (1 + np.log(2 * np.pi))
        return entropy + const

    def negative_elbo(self, parameters, max_iter=None):
        """Return the negative ELBO for given values of the parameters"""
        msg = "GPRN components not set, use set_components"
        assert self._components_set, msg
        try:
            self.set_parameters(parameters)
        except ValueError:
            if np.size(parameters) not in (
                self.n_parameters,
                (~self.frozen_mask).sum(),
            ):
                raise
            return np.inf
        # A proposal must have the same objective regardless of sampler history.
        if np.any(self.yerr2 + self.jitters[:, None] ** 2 <= 0):
            return np.inf
        return -self.calculate_elbo(max_iter=max_iter)[0]

    def _select_parameters(self, variables):
        """Use the same free parameters in optimization and sampling."""
        if isinstance(variables, str) and variables.startswith("-"):
            self.thaw_all_parameters()
            self.freeze_parameter(name=variables[1:])
        elif variables is not None:
            if isinstance(variables, str):
                variables = [variables]
            if not isinstance(variables, list):
                raise ValueError("vars should be a string or list")
            self.freeze_all_parameters()
            for name in variables:
                self.thaw_parameter(name=name)
        if self.frozen_mask.all():
            raise ValueError("Select at least one free parameter")

    def optimize(self, vars=None, **kwargs):  # pragma: no cover
        """
        Optimize (maximize) the ELBO. If provided, `vars` controls the
        parameters which are free during the optimization.

        Args:
            vars : str or list, optional
                If provided, this defines the parameters included in the
                optimization process. Options are
                    vars = 'parameter_name'
                        optimize *only* parameter_name, all others are fixed
                    vars = '-parameter_name'
                        optimize all parameters *except* parameter_name
                    vars = [list of parameter_names]
                        optimize parameter_names and hold the others fixed
            **kwargs : dict
                Keyword arguments passed directly to scipy.optimize.minimize
        """
        self._select_parameters(vars)

        kwargs.setdefault("method", "Nelder-Mead")
        res = minimize(self.negative_elbo, self.get_parameters(), **kwargs)
        self.negative_elbo(res.x)
        return res

    def mcmc(self, priors, p0=None, vars=None, niter=500, **kwargs):  # pragma: no cover
        """
        Sample the posterior distribution for the GPRN parameters. If provided,
        `vars` controls the parameters which are free in the MCMC.

        Args:
            priors: dict
                Dictionary with prior distributions for all (free) parameters
            p0: array, optional
                Initial values for the parameters. If not provided, a random
                sample from the corresponding prior will be used.
            vars : str or list, optional
                If provided, this defines the parameters included in the
                sampling process. Options are
                    vars = 'parameter_name'
                        sample *only* parameter_name, all others are fixed
                    vars = '-parameter_name'
                        sample all parameters *except* parameter_name
                    vars = [list of parameter_names]
                        sample parameter_names and hold the others fixed
            niter: int
                Number of MCMC iterations
            **kwargs: Options for emcee.EnsembleSampler.
                Use backend=None for in-memory sampling. By default a fresh
                gprn.h5 file is created. Existing files are never reset.
        """
        from emcee import EnsembleSampler, backends

        msg = "GPRN components not set, use set_components"
        assert self._components_set, msg

        self._select_parameters(vars)

        all_parameter_names = np.array(list(self.parameters_dict.keys()))
        free_parameter_names = all_parameter_names[~self.frozen_mask]

        def prior_rvs():
            rvs = []
            for name in free_parameter_names:
                rvs.append(priors[name].rvs())
            return np.array(rvs)

        def logprior(parameters):
            _logprior = 0.0
            for par, name in zip(parameters, free_parameter_names):
                _logprior += priors[name].logpdf(par)
            return _logprior

        def logposterior(parameters):
            _logprior = logprior(parameters)
            if not np.isfinite(_logprior):
                return -np.inf, -np.inf
            elbo = -self.negative_elbo(parameters, max_iter=100)
            return _logprior + elbo, elbo

        ndim = len(free_parameter_names)
        nwalkers = 2 * ndim

        print(f"Setting up sampler (parameters: {ndim}, walkers: {nwalkers})")

        if p0 is None:
            p0 = []
            for i in range(nwalkers - len(p0)):
                p0.append(prior_rvs())
            p0 = np.array(p0)
        else:
            sigma = []
            for name in free_parameter_names:
                try:
                    sigma.append(priors[name].std())
                except TypeError:
                    sigma.append(priors[name].std)

            p0 = np.random.normal(p0, np.asarray(sigma) / 10, size=(nwalkers, ndim))
            for i, p in enumerate(p0):
                if np.isneginf(logprior(p)):
                    p0[i] = prior_rvs()

        print("initial values for parameters are set")
        if "backend" not in kwargs:
            filename = Path("gprn.h5")
            if filename.exists():
                raise FileExistsError(
                    "gprn.h5 exists. Provide a new backend or backend=None."
                )
            kwargs["backend"] = backends.HDFBackend(str(filename))
        sampler = EnsembleSampler(nwalkers, ndim, logposterior, **kwargs)

        old_tau = np.inf

        for sample in sampler.sample(p0, iterations=niter, progress=True):
            if sampler.iteration % 10 == 0:
                print(sample.log_prob.max())
            # Check convergence every ten steps.
            if sampler.iteration % 10:
                continue

            # Compute the autocorrelation time so far
            # Using tol=0 means that we'll always get an estimate even
            # if it isn't trustworthy
            tau = sampler.get_autocorr_time(tol=0)
            if not np.all(np.isfinite(tau) & (tau > 0)):
                continue

            # Check convergence
            converged = np.all(tau * 100 < sampler.iteration)
            converged &= np.all(np.abs(old_tau - tau) / tau < 0.01)
            if converged:
                print("MCMC converged!")
                break
            old_tau = tau

        return sampler

    def predict_from_variational_parameters(
        self,
        nodes=None,
        weights=None,
        means=None,
        jitters=None,
        tstar=None,
        mu=None,
        var=None,
        separate=False,
    ):
        """Predict outputs from variational node and weight parameters.

        Args:
            nodes: Node kernels. Uses the configured nodes when omitted.
            weights: Weight kernels. Uses the configured weights when omitted.
            means: Mean functions. Uses the configured means when omitted.
            jitters: Jitter terms. Uses configured jitters when omitted.
            tstar: Times at which to predict. Uses training times when omitted.
            mu: Variational means. Uses the last stored values when omitted.
            var: Diagonal variances or full covariance blocks of shape
                (p+1, q, N, N). Matching fitted arrays reuse the latest
                full covariance. Other diagonal inputs assume independence.
            separate: Whether to also return node and weight predictions.

        Returns:
            Predictive means and variances. When ``separate`` is true, also
            returns separate node and weight predictions.
        """
        nodes, weights, means, jitters = self._get_components(
            nodes, weights, means, jitters
        )
        tstar = (
            self.time
            if tstar is None
            else np.atleast_1d(np.asarray(tstar, dtype=float))
        )
        if (mu is None) != (var is None):
            raise ValueError("Provide both mu and var")

        if mu is None and var is None:
            if self._mu is None and self._var is None:
                mu, var = self._initMuVar(nodes, weights, jitters)
            else:
                mu, var = self._mu, self._var

        mu, var = np.asarray(mu), np.asarray(var)
        muF, muW = self._u_to_fhatW(mu.ravel())
        if (
            self.variational_covariance is not None
            and np.array_equal(mu, self._mu)
            and np.array_equal(var, self._var)
        ):
            var = self.variational_covariance
        if var.shape == (self.p + 1, self.q, self.N, self.N):
            varF, varW = var[:1], var[1:]
        else:
            varF, varW = self._u_to_fhatW(var.flatten())
        meanVal = self._mean(means, tstar).reshape(self.p, -1)
        gpObj = gaussian_process.GaussianProcess(self.time, self.y[0], self.yerr[0])
        weights = np.array(weights).reshape(self.q, self.p)
        jitt2 = np.array(jitters) ** 2
        nPred, nVar = [], []
        wPred, wVar = [], []
        for q in range(self.q):
            n, nv = gpObj.prediction(
                nodes[q],
                tstar,
                muF[:, q, :].reshape(self.N),
                varF[0, q],
            )
            nPred.append(n)
            nVar.append(nv)
            for p in range(self.p):
                w, wv = gpObj.prediction(
                    weights[q, p],
                    tstar,
                    muW[p, q, :].reshape(self.N),
                    varW[p, q],
                )
                wPred.append(w)
                wVar.append(wv)
        nPred, nVar = np.array(nPred), np.array(nVar)

        wPredd = np.array(wPred).reshape(self.q, self.p, tstar.size)
        wVarr = np.array(wVar).reshape(self.q, self.p, tstar.size)
        predictives = np.zeros((tstar.size, self.p))
        predictivesVar = np.zeros((tstar.size, self.p))
        for p in range(self.p):
            predictives[:, p] += meanVal[p]
            for q in range(self.q):
                predictives[:, p] += nPred[q] * wPredd[q, p]
                predictivesVar[:, p] += wPredd[q, p] * wPredd[q, p] * nVar[q] + wVarr[
                    q, p
                ] * (nVar[q] + nPred[q] * nPred[q])
            predictivesVar[:, p] += jitt2[p]
        wPred, wVar = np.array(wPred), np.array(wVar)

        if separate:
            predictives = np.array(predictives)
            sepPredictives = np.array([nPred, wPred], dtype=object)
            return predictives, predictivesVar, sepPredictives
        return predictives, predictivesVar

    def predict(self, tstar=None, nn=1000):
        """
        Get the GPRN prediction

        Args:
            tstar: array, optional
                Times at which to get prediction. If not provided, uses a
                linspace around `self.time`
            nn: int, default 1000
                Number of points in prediction, if `tstar` is not provided
        """
        if tstar is None:
            mi, ma = self.time.min(), self.time.max()
            tptp = np.ptp(self.time)
            tstar = np.linspace(mi - 0.2 * tptp, ma + 0.2 * tptp, nn)
        tstar = np.atleast_1d(np.asarray(tstar, dtype=float))
        aa, vv, bb = self.predict_from_variational_parameters(
            tstar=tstar, separate=True
        )
        ss = np.sqrt(vv)
        return tstar, aa, ss, bb

    def plot_prediction(self, *args, **kwargs):  # pragma: no cover
        """Plot observations, predictions, residuals, nodes, and weights."""
        from .plotting import plot_prediction

        return plot_prediction(self, *args, **kwargs)

    def plot_structure(self):  # pragma: no cover
        """Plot a graphical model structure (not currently implemented)."""
        raise NotImplementedError("GPRN structure plotting is not implemented")
