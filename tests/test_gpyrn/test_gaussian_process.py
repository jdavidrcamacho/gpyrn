import numpy as np

from gpyrn import kernels
from gpyrn.gaussian_process import GaussianProcess


def test_gaussian_process_initializes_default_and_explicit_errors():
    time = np.array([0.0, 1.0])
    y = np.array([1.0, 2.0])

    default = GaussianProcess(time, y)
    explicit = GaussianProcess(time, y, yerr=np.array([0.1, 0.2]))

    assert np.allclose(default.yerr, 1e-12 * np.eye(2))
    assert np.allclose(default.yerr2, (1e-12 * np.eye(2)) ** 2)
    assert np.allclose(explicit.yerr, [0.1, 0.2])
    assert np.allclose(explicit.yerr2, [0.01, 0.04])


def test_kernel_matrix_helpers_cover_stationary_and_nonstationary_kernels():
    time = np.array([0.2, 0.4, 0.6])
    gp = GaussianProcess(time, np.zeros_like(time))

    stationary = gp._kernel_matrix(kernels.SquaredExponential(1.0, 2.0), time)
    predictive = gp._predict_kernel_matrix(
        kernels.SquaredExponential(1.0, 2.0), np.array([0.3, 0.5])
    )
    polynomial = gp._kernel_matrix(kernels.Polynomial(1.0, 0.5, 2.0, 2), time)
    harmonic = gp._predict_kernel_matrix(
        kernels.HarmonicPeriodic(2, 1.0, 5.0, 1.5), np.array([0.3, 0.5])
    )

    assert stationary.shape == (3, 3)
    assert predictive.shape == (2, 3)
    assert polynomial.shape == (3, 3)
    assert harmonic.shape == (2, 3)


def test_new_kernel_rebuilds_single_sum_and_product_kernels():
    gp = GaussianProcess(np.array([0.0, 1.0]), np.zeros(2))

    single = gp.new_kernel(kernels.SquaredExponential(1.0, 2.0), [3.0, 4.0])
    summed = gp.new_kernel(
        kernels.SquaredExponential(1.0, 2.0) + kernels.Constant(3.0),
        [4.0, 5.0, 6.0],
    )
    product = gp.new_kernel(
        kernels.SquaredExponential(1.0, 2.0) * kernels.Constant(3.0),
        [5.0, 6.0, 7.0],
    )

    assert isinstance(single, kernels.SquaredExponential)
    assert np.allclose(single.pars, [3.0, 4.0])
    assert np.allclose(summed.k1.pars, [4.0, 5.0])
    assert np.allclose(summed.k2.pars, [6.0])
    assert np.allclose(product.k1.pars, [5.0, 6.0])
    assert isinstance(product.k2, kernels.Constant)
    assert np.allclose(product.k2.pars, [7.0])


def test_compound_kernel_parameter_update_reaches_children():
    kernel = kernels.SquaredExponential(1.0, 2.0) + kernels.Constant(3.0)
    kernel.set_parameters([4.0, 5.0, 6.0])
    assert np.allclose(kernel.k1.pars, [4.0, 5.0])
    assert np.allclose(kernel.k2.pars, [6.0])


def test_prediction_returns_training_values_for_low_noise_identity_case():
    time = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, -0.5, 0.25])
    gp = GaussianProcess(time, y)

    mean, variance = gp.prediction(
        kernels.SquaredExponential(1.0, 0.2),
        time,
        m=y,
        v=np.full_like(time, 1e-8),
    )

    assert mean.shape == time.shape
    assert variance.shape == time.shape
    assert np.allclose(mean, y, atol=1e-4)
    assert np.all(variance >= 0.0)


def test_prediction_integrates_variational_covariance():
    time = np.array([0.0, 0.7, 1.9])
    prediction_time = np.array([0.2, 1.2])
    mean = np.array([0.5, -0.2, 0.8])
    variational_variance = np.array([0.1, 0.2, 0.3])
    kernel = kernels.SquaredExponential(1.3, 0.9)
    gp = GaussianProcess(time, mean)

    predicted_mean, predicted_variance = gp.prediction(
        kernel, prediction_time, mean, variational_variance
    )

    covariance = kernel(time[:, None] - time) + 1e-6 * np.eye(time.size)
    cross = gp._predict_kernel_matrix(kernel, prediction_time)
    target = gp._kernel_matrix(kernel, prediction_time)
    projection = np.linalg.solve(covariance, cross.T)
    expected_mean = cross @ np.linalg.solve(covariance, mean)
    expected_covariance = (
        target
        - cross @ projection
        + projection.T @ np.diag(variational_variance) @ projection
    )
    assert np.allclose(predicted_mean, expected_mean)
    assert np.allclose(predicted_variance, np.diag(expected_covariance))


def test_white_noise_cross_covariance_is_independent_of_grid_size():
    time = np.arange(3.0)
    gp = GaussianProcess(time, time)
    noise = kernels.WhiteNoise(2.0)
    signal = kernels.SquaredExponential(1.0, 2.0)
    for size in (3, 4):
        grid = np.arange(size) + 10.0
        np.testing.assert_allclose(noise(grid[:, None] - time), 0)
        mean, var = gp.prediction(noise, grid, time + 1, np.full(3, 0.1))
        np.testing.assert_allclose(mean, 0)
        np.testing.assert_allclose(var, 4)
        np.testing.assert_allclose(
            gp._predict_kernel_matrix(signal + noise * signal, grid),
            gp._predict_kernel_matrix(signal, grid),
        )
