"""Numerical references independent of the inference update equations."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from gpyrn import kernels, means
from gpyrn.nonparametric import NonparametricInference
from gpyrn.variational import MeanFieldInference


def problem(p, q):
    t = np.array([0.0, 0.6, 1.7])
    rng = np.random.default_rng(42)
    data = []
    for _ in range(p):
        data.extend([rng.normal(size=t.size), rng.uniform(0.2, 0.7, t.size)])
    priors = [
        kernels.SquaredExponential(1 + i / 5, 0.5 + i / 10) for i in range((p + 1) * q)
    ]
    components = (
        priors[:q],
        priors[q:],
        [means.Constant(0.2)] * p,
        np.arange(1, p + 1) * 0.1,
    )
    return t, data, components


def expected_joint(model, components, mu, cov):
    """Integrate each Gaussian prior and each observation separately."""
    nodes, weights, offsets, jitter = components
    value = 0.0
    t = model.time
    for i in range(model.p + 1):
        for j in range(model.q):
            kernel = nodes[j] if i == 0 else weights[j * model.p + i - 1]
            K = kernel(t[:, None] - t) + 1e-6 * np.eye(t.size)
            value += multivariate_normal.logpdf(mu[i, j], cov=K)
            value -= 0.5 * np.trace(np.linalg.solve(K, cov[i, j]))
    for i in range(model.p):
        for n in range(model.N):
            y = model.y[i, n] - offsets[i](t)[n]
            noise = model.yerr2[i, n] + jitter[i] ** 2
            f, w = mu[0, :, n], mu[i + 1, :, n]
            vf, vw = cov[0, :, n, n], cov[i + 1, :, n, n]
            variance = (f**2 + vf) @ (w**2 + vw) - (f**2) @ (w**2)
            value -= 0.5 * (
                np.log(2 * np.pi * noise) + ((y - f @ w) ** 2 + variance) / noise
            )
    return value


@pytest.mark.parametrize("p,q", [(1, 1), (1, 2), (2, 1), (2, 2), (3, 2)])
def test_mean_field_bound_and_coordinate_ascent(p, q):
    t, data, components = problem(p, q)
    model = MeanFieldInference(q, t, *data)
    model.set_components(*components)
    mu = var = "init"
    last = -np.inf
    for _ in range(6):
        bound, mu, var, _ = model.calculate_elbo(max_iter=1, mu=mu, var=var)
        cov = model.variational_covariance
        np.testing.assert_allclose(var, np.diagonal(cov, axis1=-2, axis2=-1))
        entropy = sum(
            multivariate_normal.entropy(cov=C) for C in cov.reshape(-1, t.size, t.size)
        )
        assert bound == pytest.approx(
            expected_joint(model, components, mu, cov) + entropy, abs=1e-8
        )
        assert bound >= last - 1e-9
        last = bound


def test_full_covariance_prediction_and_reload():
    t, data, components = problem(1, 1)
    model = MeanFieldInference(1, t, *data)
    model.set_components(*components)
    _, mu, var, _ = model.calculate_elbo(max_iter=3)
    cov = model.variational_covariance
    grid = np.array([0.35, 1.3])
    moments = []
    for i, kernel in enumerate([model.nodes[0], model.weights[0]]):
        K = kernel(t[:, None] - t) + 1e-6 * np.eye(t.size)
        B = np.linalg.solve(K, kernel(t[:, None] - grid))
        C = kernel(grid[:, None] - grid) + B.T @ (cov[i, 0] - K) @ B
        moments.append((B.T @ mu[i, 0], np.diag(C)))
    (f, vf), (w, vw) = moments
    expected = (f**2 + vf) * (w**2 + vw) - (f * w) ** 2 + model.jitters[0] ** 2
    _, actual = model.predict_from_variational_parameters(tstar=grid, mu=mu, var=var)
    np.testing.assert_allclose(actual[:, 0], expected)
    fresh = MeanFieldInference(1, t, *data)
    fresh.set_components(*components)
    _, restored = fresh.predict_from_variational_parameters(tstar=grid, mu=mu, var=cov)
    np.testing.assert_allclose(restored, actual)
    _, diagonal = fresh.predict_from_variational_parameters(tstar=grid, mu=mu, var=var)
    assert not np.allclose(diagonal, actual)


@pytest.mark.parametrize("p,q,k", [(1, 1, 1), (2, 1, 2), (1, 2, 2), (2, 2, 3)])
def test_mixture_bound_and_optimization(p, q, k):
    t, data, components = problem(p, q)
    model = NonparametricInference(q, t, k, *data)
    mu = np.random.default_rng(3).normal(scale=0.2, size=(k, model.d))
    var = np.linspace(0.15, 0.55, k)
    expected = 0.0
    for m, v in zip(mu, var):
        cov = np.broadcast_to(v * np.eye(t.size), (p + 1, q, t.size, t.size))
        joint = expected_joint(model, components, m.reshape(p + 1, q, t.size), cov)
        overlaps = [
            multivariate_normal.pdf(m, mean=b, cov=(v + s) * np.eye(model.d))
            for b, s in zip(mu, var)
        ]
        expected += (joint - np.log(np.mean(overlaps))) / k
    assert model._calculate_elbo_terms(*components, mu, var[:, None]) == pytest.approx(
        expected, abs=1e-8
    )
    bound, m, v = model.update_mu_and_var(*components, mu, var[:, None], iterations=10)
    assert bound > expected
    assert bound == pytest.approx(model._calculate_elbo_terms(*components, m, v))
    assert m.shape == mu.shape and v.shape == (k, 1) and np.all(v > 0)
    assert np.isfinite(model.calculate_elbo(*components, iterations=2)[0])


def test_mixture_gradient_against_central_differences():
    t, data, components = problem(2, 2)
    model = NonparametricInference(2, t, 2, *data)
    prepared = model._prepare(*components)
    x = np.r_[np.random.default_rng(8).normal(scale=0.1, size=model.d * 2), 0.2, 0.35]

    def evaluate(z):
        return model._bound(z[:-2], z[-2:], prepared)

    _, dm, dv = evaluate(x)
    h = 1e-5
    numeric = [
        (evaluate(x + step)[0] - evaluate(x - step)[0]) / (2 * h)
        for step in np.eye(x.size) * h
    ]
    np.testing.assert_allclose(np.r_[dm.ravel(), dv], numeric, atol=1e-7)


def test_isotropic_single_component_entropy_gap():
    t, data, components = problem(2, 2)
    model = MeanFieldInference(2, t, *data)
    mixture = NonparametricInference(2, t, 1, *data)
    nodes, weights, offsets, jitter = components
    mu = np.random.default_rng(42).normal(size=(1, model.d))
    v = 0.37
    f, w = model._u_to_fhatW(mu.ravel())
    F = np.broadcast_to(v * np.eye(t.size), (model.q, t.size, t.size))
    W = np.broadcast_to(F[:, None], (model.q, model.p, t.size, t.size))
    Kf = np.array([model._kernel_matrix(k, t) for k in nodes])
    Kw = np.array([model._kernel_matrix(k, t) for k in weights])
    prior = model._expectedLogPrior(
        Kf, Kw, np.linalg.cholesky(Kf), np.linalg.cholesky(Kw), F, f, W, w
    )
    y = model.y - model._mean(offsets).reshape(model.y.shape)
    like = model._expectedLogLike(y, jitter**2, F, f, W, w)
    exact = prior + like + model._entropy(F, W)
    bound = mixture._calculate_elbo_terms(*components, mu, np.array([[v]]))
    assert exact - bound == pytest.approx(0.5 * model.d * (1 - np.log(2)))


def test_mixture_likelihood_matches_monte_carlo():
    t, data, components = problem(2, 2)
    model = NonparametricInference(2, t, 2, *data)
    rng = np.random.default_rng(723)
    mu = rng.normal(size=(2, model.d))
    var = np.array([0.15, 0.42])
    y, noise, *_ = model._prepare(*components)
    like, _, _ = model._likelihood(y, noise, mu, var)
    for k in range(2):
        draws = rng.normal(mu[k], np.sqrt(var[k]), size=(30000, model.d))
        blocks = draws.reshape(-1, model.p + 1, model.q, t.size)
        residual = y - np.sum(blocks[:, :1] * blocks[:, 1:], axis=2)
        samples = -0.5 * np.sum(
            np.log(2 * np.pi * noise) + residual**2 / noise, axis=(1, 2)
        )
        assert abs(like[k] - samples.mean()) < 5 * samples.std() / np.sqrt(samples.size)
