"""Regression checks for inference, predictions, orbits and plotting."""

import numpy as np
import pytest
from scipy.stats import uniform
from gpyrn import MeanFieldInference, kernels, means, utils
from gpyrn.nonparametric import NonparametricInference


def model(outputs=1):
    time = np.arange(4.0)
    fit = MeanFieldInference(1, time, *([np.sin(time), np.full(4, 0.3)] * outputs))
    fit.set_components(
        kernels.PeriodicRQ(1, 1, 3, 1),
        [kernels.SquaredExponential(1, 1) for _ in range(outputs)],
        [means.Linear(1, 0.2) for _ in range(outputs)],
        np.full(outputs, 0.1),
    )
    return fit


def test_parameters_are_atomic_and_proposals_independent():
    fit = model()
    fit.freeze_parameter(index=0)
    full = fit.get_parameters(include_frozen=True)
    full[0] = 4
    fit.set_parameters(full)
    assert full[0] == 4 and fit.nodes[0].pars[0] == 1
    original = fit.get_parameters()
    old = fit.negative_elbo(original, max_iter=1)
    for index in (-1, 4):
        bad = original.copy()
        bad[0] = 0.5
        bad[index] = -1
        with pytest.raises(ValueError):
            fit.set_parameters(bad)
        np.testing.assert_array_equal(fit.get_parameters(), original)
        assert np.isinf(fit.negative_elbo(bad))
    fit.set_parameters(original * 1.1)
    assert fit.variational_covariance is None
    fit.calculate_elbo(max_iter=2)
    assert fit.negative_elbo(original, max_iter=1) == pytest.approx(old)
    with pytest.raises(ValueError):
        fit.calculate_elbo(mu=np.zeros(fit.d))
    with pytest.raises(ValueError):
        fit.predict_from_variational_parameters(jitters=-0.1)


def test_composed_names_and_frozen_parameters():
    fit = model()
    fit.set_components(
        kernels.Constant(0.2) + kernels.Constant(0.3),
        fit.weights,
        means.Constant(3) * means.Constant(4),
        0.2,
    )
    assert len(fit.parameters_dict) == fit.n_parameters
    fit.freeze_parameter(name="node1.right.c")
    fit.set_parameters(fit.get_parameters() * 2)
    assert fit.parameters_dict["node1.right.c"] == 0.3
    assert fit.parameters_dict["node1.left.c"] == 0.4
    assert fit._kernel_matrix(fit.nodes[0]).shape == (4, 4)


def test_mcmc_preserves_existing_chain(tmp_path, monkeypatch):
    pytest.importorskip("emcee")
    monkeypatch.chdir(tmp_path)
    chain = tmp_path / "gprn.h5"
    chain.write_bytes(b"existing chain")
    fit = model()
    priors = {"jitter1": uniform(0.1, 0.2)}
    with pytest.raises(FileExistsError):
        fit.mcmc(priors, vars="jitter1", niter=1)
    assert chain.read_bytes() == b"existing chain"
    sampler = fit.mcmc(priors, vars="jitter1", niter=1, backend=None)
    assert sampler.get_chain().shape == (1, 2, 1)


def test_instrument_bins_and_integer_times():
    m = means.MultiConstant([1.5, 0.25], [1, 1, 2, 2], [0, 2, 8, 10])
    np.testing.assert_allclose(m.time_bins(), [0, 5])
    np.testing.assert_allclose(m([-2, 5, 8, 11]), [1.75, 0.25, 0.25, 0.25])
    np.testing.assert_allclose(m([0, 2, 8, 10]), [1.75, 1.75, 0.25, 0.25])


@pytest.mark.parametrize("ecc", [0, 0.7, 0.999])
def test_orbit_from_known_eccentric_anomalies(ecc):
    E = np.array([-2.0, -0.05, 0, 0.4, 1.9])
    times = (E - ecc * np.sin(E)) / (2 * np.pi)
    _, rv = utils.keplerian(P=1, K=1, e=ecc, w=0, t=times)
    np.testing.assert_allclose(
        rv, ecc + (np.cos(E) - ecc) / (1 - ecc * np.cos(E)), atol=1e-10
    )


def test_invalid_inputs():
    with pytest.raises(ValueError):
        utils.phase_fold([1, 2], [1], None, 2)
    with pytest.raises(ValueError):
        utils.keplerian(t=[0], e=1)
    with pytest.raises(ValueError):
        utils.multivariate_normal_logpdf([0], [[1]], method="typo")
    with pytest.raises(np.linalg.LinAlgError):
        utils.multivariate_normal_logpdf([1, 2], -np.eye(2), method="solve")
    with pytest.raises(ValueError):
        MeanFieldInference(1, [0], [0], [-1])
    with pytest.raises(ValueError):
        NonparametricInference(1, [0], 1, [np.nan], [0.2])


def test_mixture_single_observation():
    fit = NonparametricInference(1, [0], 1, [0.1], [0.2])
    assert fit.sample_from_kernel(kernels.Constant(1)).shape == (1,)
    assert fit._cholesky_with_nugget(np.eye(1))[1] == 0
    assert fit._cholesky_with_nugget(np.zeros((1, 1)))[1] > 0
    with pytest.raises(ValueError):
        fit._prepare([kernels.Constant(1)], [kernels.Constant(1)], [None], [-1])


@pytest.mark.parametrize("outputs", [1, 2, 4])
def test_prediction_plot_uses_training_center(outputs):
    import matplotlib.pyplot as plt

    fit = model(outputs)
    fit.calculate_elbo(max_iter=2)
    fig, axes = fit.plot_prediction(tstar=[0.0, 1.0, 2.0], title="Prediction")
    try:
        fig.canvas.draw()
        assert len(axes) == 3 * outputs + 1
        np.testing.assert_allclose(fig.axes[-1].lines[0].get_ydata(), [-1.3, -0.3, 0.7])
    finally:
        plt.close(fig)


def test_parameter_selection_and_optimization():
    fit = model()
    fit._select_parameters("-weight*.ell")
    assert fit.frozen_mask.sum() == 1
    fit._select_parameters(["node1.P", "jitter1"])
    assert fit.get_parameters().size == 2
    fit.elbo_max_iter = 2
    result = fit.optimize(vars="jitter1", options={"maxiter": 2})
    np.testing.assert_array_equal(fit.get_parameters(), result.x)
    assert fit.variational_covariance is not None
    with pytest.raises(ValueError):
        fit.freeze_parameter(index=1, name="jitter1")


def test_anderson_label():
    result, label = utils.anderson_darling_test(np.linspace(-1, 1, 25))
    assert np.isfinite(result.statistic)
    assert label.startswith("A-D: p")
