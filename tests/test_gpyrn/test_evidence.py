"""Known-answer regression checks for marginal likelihoods."""

import numpy as np
import pytest
from scipy.stats import norm
from gpyrn import evidence as ev


def test_density_edges_and_marginals():
    x = np.array([0, 1, 1, 2])
    np.testing.assert_allclose(
        ev.estimate_density(x, nbins=2), [0.25, 0.75, 0.75, 0.75]
    )
    np.testing.assert_allclose(
        ev.estimate_density(x, "normal"), norm.pdf(x, x.mean(), x.std())
    )
    assert np.all(ev.estimate_density(x, "kde") > 0)
    with pytest.raises(ValueError):
        ev.estimate_density(x, "unknown")
    assert ev.make_marginal_samples(x[:, None]).shape == (4, 1)
    assert ev.logsumexp([-np.inf, -np.inf]) == -np.inf


def test_perrakis_keeps_zero_log_likelihood_and_passes_batch_arguments():
    x = np.tile([[0], [1]], (10, 1))

    def constant(rows, value):
        return np.full(len(rows), value)

    estimate, error = ev.compute_perrakis_estimate(
        x,
        constant,
        constant,
        lnlikeargs=(0,),
        lnpriorargs=(-2,),
        nbins=1,
        errorestimation=True,
    )
    assert estimate == pytest.approx(-2)
    assert error == pytest.approx(0)
    wide = np.tile(x * 100, (1, 200))
    assert ev.compute_perrakis_estimate(
        wide, lambda x: 0, lambda x: 0, nbins=1
    ) == pytest.approx(200 * np.log(100))


def test_harmonic_subsamples_rows():
    assert ev.compute_harmonic_mean(
        [], np.ones((10, 2)), lambda rows: rows[:, 0], size=4
    ) == pytest.approx(1)
    np.testing.assert_allclose(ev.run_harmonic_mean_mc(np.ones(6), 3, 4), 1)


def test_chib_uses_log_proposal_and_precomputed_posterior():
    x = np.array([[-1.0], [0.0], [1.0]])

    def zero(rows):
        assert rows.shape == (1, 1)
        return np.zeros(len(rows))

    result = ev.compute_chib_jeliazkov_estimate(
        x,
        zero,
        zero,
        x[:, 0],
        1,
        qprob=norm(),
        lnlike_post=np.zeros(3),
        lnprior_post=np.zeros(3),
    )
    assert result == pytest.approx(-np.log(norm.pdf(x).mean()))
