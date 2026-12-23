"""Covariance checks without any stabilizing diagonal regularization."""

import numpy as np
import pytest
from gpyrn import kernels as k
from gpyrn.gaussian_process import GaussianProcess, training_covariance


@pytest.mark.parametrize(
    "kernel",
    [
        k.Constant(0.5),
        k.WhiteNoise(0.1),
        k.SquaredExponential(1, 2),
        k.Periodic(1, 2, 0.8),
        k.QuasiPeriodic(1, 2, 3, 0.9),
        k.RationalQuadratic(1, 0.5, 2),
        k.RQPeriodic(1, 0.7, 2, 3, 0.9),
        k.Cosine(1, 2),
        k.Exponential(1, 2),
        k.Matern32(1, 2),
        k.Matern52(1, 2),
        k.Linear(-1),
        k.GammaExp(1, 0.7, 2),
        k.GammaExp(1, 2, 0.5),
        k.Polynomial(1, 0.5, 1, 3),
        k.Piecewise(5),
        k.PeriodicRQ(1, 0.4, 3, 0.8),
        k.QuasiPeriodicRQ(1, 0.5, 2, 3, 0.8),
        k.DoubleRQPeriodic(1, 0.2, 0.4, 2, 3, 0.8),
        k.HarmonicPeriodic(3, 1, 2, 0.5),
        k.QuasiHarmonicPeriodic(3, 1, 4, 2, 0.5),
        k.Derivative(k.SquaredExponential(1, 2)),
        k.Derivative(k.Periodic(1, 2, 0.8)),
        k.Derivative(k.QuasiPeriodic(1, 2, 3, 0.9)),
        (k.Linear(-1) + k.WhiteNoise(0.1)) * k.PeriodicRQ(1, 0.5, 2, 0.9),
    ],
    ids=repr,
)
def test_covariance_and_prediction_diagonal(kernel):
    times = np.r_[np.random.default_rng(42).normal(size=20), 0, 0, 1e-8]
    matrix = training_covariance(kernel, times, nugget=0)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    np.testing.assert_allclose(k._diagonal(kernel, times), np.diag(matrix))
    eigen = np.linalg.eigvalsh(matrix)
    assert eigen[0] >= -1e-12 * max(1, eigen[-1])


@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        (k.GammaExp, (1, 3, 1)),
        (k.GammaExp, (1, 0, 1)),
        (k.Exponential, (1, -1)),
        (k.Periodic, (1, 0, 1)),
        (k.QuasiPeriodic, (1, 2, 3, 0)),
        (k.RationalQuadratic, (1, -1, 2)),
        (k.Polynomial, (1, 1, -1, 2)),
        (k.Polynomial, (1, 1, 1, 1.5)),
        (k.Piecewise, (0,)),
        (k.HarmonicPeriodic, (1.5, 1, 2, 3)),
        (k.WhiteNoise, (np.nan,)),
        (k.DoubleRQPeriodic, (1, 0.2, 0, 2, 3, 0.8)),
    ],
)
def test_bad_parameters_rejected_on_creation_and_update(kernel, args):
    with pytest.raises(ValueError):
        kernel(*args)
    valid = kernel(*np.ones(len(args)))
    with pytest.raises(ValueError):
        valid.set_parameters(args)
    np.testing.assert_array_equal(valid.get_parameters(), np.ones(len(args)))


def test_periodic_kernels_and_nested_updates_match_product_definitions():
    r = np.arange(6)
    gp = GaussianProcess(r, r)
    base = (k.PeriodicRQ(1, 1, 1, 1) * k.Constant(1)) + k.WhiteNoise(1)
    updated = gp.new_kernel(base, [3, 0.4, 2, 0.8, 0.5, 0.1])
    periodic = k.PeriodicRQ(3, 0.4, 2, 0.8)
    np.testing.assert_allclose(updated(r), periodic(r) * 0.25)
    assert base(r)[0] == 1
    assert k.Constant(0.5)(r)[0] == 0.25
    rq = k.RationalQuadratic(1, 0.7, 3)
    np.testing.assert_allclose(
        k.DoubleRQPeriodic(3, 0.7, 0.4, 3, 2, 0.8)(r), periodic(r) * rq(r)
    )
    np.testing.assert_allclose(
        k.QuasiPeriodicRQ(3, 0.4, 3, 2, 0.8)(r),
        periodic(r) * k.SquaredExponential(1, 3)(r),
    )
    np.testing.assert_allclose(
        k.RQPeriodic(3, 0.7, 3, 2, 0.8)(r), k.Periodic(3, 2, 0.8)(r) * rq(r)
    )
