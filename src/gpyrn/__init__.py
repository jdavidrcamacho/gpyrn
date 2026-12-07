"""Gaussian process regression networks for exoplanet detection."""

from importlib.metadata import version

__version__ = version("gpyrn")

from .kernels import QuasiPeriodic as QuasiPeriodic
from .kernels import SquaredExponential as SquaredExponential
from .means import Constant as Constant
from .means import Linear as Linear
from .variational import MeanFieldInference as MeanFieldInference

inference = MeanFieldInference
