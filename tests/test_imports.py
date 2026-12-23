import importlib.metadata

import gpyrn


def test_package_exports_current_public_api():
    assert gpyrn.__version__ == importlib.metadata.version("gpyrn")
    assert gpyrn.MeanFieldInference.__module__ == "gpyrn.variational"
    assert gpyrn.Constant.__module__ == "gpyrn.means"
    assert gpyrn.SquaredExponential.__module__ == "gpyrn.kernels"


def test_current_modules_import_without_compatibility_wrappers():
    from gpyrn import (
        evidence,
        gaussian_process,
        kernels,
        means,
        plotting,
        utils,
        variational,
    )

    assert kernels.SquaredExponential
    assert means.Constant
    assert variational.MeanFieldInference
    assert gaussian_process.GaussianProcess
    assert plotting.plot_prediction
    assert utils.semi_amplitude
    assert evidence.compute_perrakis_estimate


def test_periodic_kernels_have_canonical_class_names():
    from gpyrn import kernels

    for name in ("PeriodicRQ", "QuasiPeriodicRQ", "DoubleRQPeriodic", "RQPeriodic"):
        assert getattr(kernels, name).__name__ == name


def test_public_api_has_no_renamed_exports():
    from gpyrn import (
        evidence,
        gaussian_process,
        kernels,
        means,
        nonparametric,
        utils,
        variational,
    )

    for module in (
        gpyrn,
        evidence,
        gaussian_process,
        kernels,
        means,
        nonparametric,
        utils,
        variational,
    ):
        for name, obj in vars(module).items():
            if (
                not name.startswith("_")
                and getattr(obj, "__module__", "").startswith("gpyrn")
                and hasattr(obj, "__name__")
            ):
                assert name == obj.__name__
    for cls in (variational.MeanFieldInference, nonparametric.NonparametricInference):
        for name, method in vars(cls).items():
            if callable(method):
                assert name == method.__name__
