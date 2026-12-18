"""Covariance functions used for GPRN latent nodes and adaptive weights."""

import numpy as np

from .utils import _array_input


def _evaluate(kernel, r, t1=None, t2=None):
    """Evaluate a child kernel, including kernels using absolute times."""
    if getattr(kernel, "requires_absolute_times", False):
        return kernel(r, t1, t2)
    return kernel(r)


def _cross_covariance(kernel, t1, t2):
    """Evaluate between separate observations, which share no white noise."""
    r = t1 - t2

    def cross(k):
        if isinstance(k, WhiteNoise):
            return np.zeros_like(r, dtype=float)
        if isinstance(k, Sum):
            return cross(k.k1) + cross(k.k2)
        if isinstance(k, Multiplication):
            return cross(k.k1) * cross(k.k2)
        return _evaluate(k, r, t1, t2)

    return cross(kernel)


class CovarianceFunction:
    """Base class for covariance functions used by GPRN nodes and weights."""

    def __init__(self, *args):
        self.pars = np.array(args, dtype=float)

    def __call__(self, r, t1=None, t2=None):
        raise NotImplementedError

    def _dkdxidj(self, r):
        raise NotImplementedError

    def __repr__(self):
        if hasattr(self, "_param_names"):
            pars = ", ".join([f"{p}={v}" for p, v in zip(self._param_names, self.pars)])
        else:
            pars = ", ".join(map(str, self.pars))
        return f"{self.__class__.__name__}({pars})"

    def get_parameters(self):
        return self.pars

    @_array_input
    def set_parameters(self, p):
        msg = f"too few parameters for kernel {self.__class__.__name__}"
        if len(p) < self.pars.size:
            raise ValueError(msg)
        if len(p) > self.pars.size:
            p = list(p)
            self.pars = np.array(p[: self.pars.size], dtype=float)
            for _ in range(self.pars.size):
                p.pop(0)
            return np.array(p)
        else:
            self.pars = p

    def __add__(self, b):
        return Sum(self, b)

    def __radd__(self, b):
        return self.__add__(b)

    def __mul__(self, b):
        return Multiplication(self, b)

    def __rmul__(self, b):
        return self.__mul__(b)


class _operator(CovarianceFunction):
    """To allow operations between two kernels"""

    def __init__(self, k1, k2):
        self.k1 = k1
        self.k2 = k2
        self.kerneltype = "complex"
        self.pars = np.r_[self.k1.pars, self.k2.pars]
        self.requires_absolute_times = any(
            getattr(k, "requires_absolute_times", False) for k in (k1, k2)
        )

    def get_parameters(self):
        """Return parameters from both child kernels."""
        return np.r_[self.k1.get_parameters(), self.k2.get_parameters()]

    @_array_input
    def set_parameters(self, p):
        """Update child kernels and return any unused parameter values."""
        required = self.k1.pars.size + self.k2.pars.size
        if len(p) < required:
            raise ValueError(f"too few parameters for kernel {self.__class__.__name__}")
        remainder = self.k1.set_parameters(p)
        if remainder is None:
            remainder = np.array([], dtype=float)
        remainder = self.k2.set_parameters(remainder)
        self.pars = self.get_parameters()
        return remainder


class Sum(_operator):
    """Sum of two covariance functions"""

    def __call__(self, r, t1=None, t2=None):
        return _evaluate(self.k1, r, t1, t2) + _evaluate(self.k2, r, t1, t2)

    def __repr__(self):
        return "{0} + {1}".format(self.k1, self.k2)


class Multiplication(_operator):
    """Product of two covariance functions"""

    def __call__(self, r, t1=None, t2=None):
        return _evaluate(self.k1, r, t1, t2) * _evaluate(self.k2, r, t1, t2)

    def __repr__(self):
        return "{0} * {1}".format(self.k1, self.k2)


class _unary_operator(CovarianceFunction):
    """To allow operations for one kernel"""

    def __init__(self, k):
        msg = f"kernel {k} is not twice differentiable"
        if not hasattr(k, "_twice_differentiable") or not k._twice_differentiable:
            raise ValueError(msg)

        self.k = k
        self.kerneltype = "complex_unary"
        self.pars = self.k.pars

        self._param_names = self.k._param_names
        self._tag = "d" + self.k._tag


class Derivative(_unary_operator):
    def __call__(self, r):
        return self.k._dkdxidj(r)

    def __repr__(self):
        self.k.pars = self.pars
        return "d {0}".format(self.k)

    @_array_input
    def set_parameters(self, p):
        """Update the differentiated kernel parameters."""
        remainder = self.k.set_parameters(p)
        self.pars = self.k.pars
        return remainder


class Constant(CovarianceFunction):
    """
    This kernel returns the square of its constant argument c
    $$
      K_{ij} = c^2
    $$

    Args:
        c: Constant value
    """

    _param_names = ("c",)
    _tag = "C"

    def __init__(self, c: float):
        super(Constant, self).__init__(c)

    def __call__(self, r):
        c = self.pars[0]
        return np.full_like(r, c**2)


class WhiteNoise(CovarianceFunction):
    r"""
    White noise (diagonal) kernel
    $$
      K_{ij} = w^2 \, \delta_{ij}
    $$

    Args:
        w: White noise amplitude
    """

    _param_names = ("wn",)
    _tag = "WN"

    def __init__(self, w: float):
        super(WhiteNoise, self).__init__(w)

    def __call__(self, r):
        w = self.pars[0]
        if r.ndim == 2 and r.shape[0] == r.shape[1] and np.all(r.diagonal() == 0):
            return w**2 * np.eye(r.shape[0])
        return np.zeros_like(r, dtype=float)


class SquaredExponential(CovarianceFunction):
    r"""
    Squared Exponential kernel, also known as radial basis function
    $$
      K_{ij} = \theta^2 \, \exp \left[ - \frac{(t_i - t_j)^2}{2 \ell^2} \right]
    $$

    Args:
        theta: Amplitude
        ell: Length-scale
    """

    _param_names = "theta", "ell"
    _tag = "SE"
    _twice_differentiable = True

    def __init__(self, theta: float, ell: float):
        super(SquaredExponential, self).__init__(theta, ell)

    def __call__(self, r):
        return self.pars[0] ** 2 * np.exp(-0.5 * r**2 / self.pars[1] ** 2)

    def _dkdxi(self, r):
        θ, ell = self.pars
        return θ**2 * (-r) * np.exp(-0.5 * (-r) ** 2 / ell**2) / ell**2

    def _dkdxj(self, r):
        # covariance between an observation at xi
        # and a derivative observation at xj
        θ, ell = self.pars
        return θ**2 * r * np.exp(-0.5 * r**2 / ell**2) / ell**2

    def _dkdxidj(self, r):
        term1 = self.pars[0] ** 2 / self.pars[1] ** 4
        term2 = self.pars[1] ** 2 - r**2
        return term1 * term2 * np.exp(-0.5 * r**2 / self.pars[1] ** 2)


class Periodic(CovarianceFunction):
    r"""
    Periodic kernel, also known as the exponential sine squared
    $$
      K_{ij} = \theta^2 \, \exp \left[ - \frac{2 \sin^2 \left( \frac{\pi (t_i - t_j)}{P} \right)}{\ell^2} \right]
    $$

    Args:
        theta: Amplitude
        P: Period
        ell: Lenght scale

    Note: Parameterization
        Note that the periodic kernel is sometimes parameterized differently,
        namely using $\Gamma = 2/\ell^2$.
    """

    _param_names = "theta", "P", "ell"
    _tag = "P"
    _twice_differentiable = True

    def __init__(self, theta: float, P: float, ell: float):
        super(Periodic, self).__init__(theta, P, ell)

    def __call__(self, r):
        θ, P, ell = self.pars
        return θ**2 * np.exp(-2 * np.sin(np.pi * np.abs(r) / P) ** 2 / ell**2)

    def _dkdxidj(self, r):
        θ, P, ell = self.pars
        rP = np.pi * r / P
        term1 = 4 * np.pi**2 * θ**2
        term2 = ell**2 * np.cos(2 * rP) - 4 * np.sin(rP) ** 2 * np.cos(rP) ** 2
        term3 = np.exp(-2 * np.sin(rP) ** 2 / ell**2)
        return term1 * term2 * term3 / (P**2 * ell**4)


class QuasiPeriodic(CovarianceFunction):
    r"""
    This kernel is the product between the periodic kernel and the squared
    exponential kernel, and is commonly known as the quasi-periodic kernel
    $$
      K_{ij} = \theta^2 \,
                  \exp \left[ - \frac{(t_i - t_j)^2}{2 \ell_e^2} - \frac{2 \sin^2 \left( \frac{\pi (t_i - t_j)}{P} \right)}{\ell_p^2} \right]
    $$

    Args:
        theta: Amplitude
        elle: Evolutionary length scale
        P: Kernel periodicity
        ellp: Length scale of the periodic component

    Info:
        The `QuasiPeriodic` kernel is implemented on its own for convenience,
        but it is exactly equivalent to the product of a `SquaredExponential`
        and a `Periodic` kernel with the same parameters.
    """

    _param_names = "theta", "le", "P", "lp"
    _tag = "QP"
    _twice_differentiable = True

    def __init__(self, theta: float, elle: float, P: float, ellp: float):
        super(QuasiPeriodic, self).__init__(theta, elle, P, ellp)

    def __call__(self, r):
        θ, elle, P, ellp = self.pars
        term1 = -2 * np.sin(np.pi * np.abs(r) / P) ** 2 / ellp**2
        term2 = r**2 / (2 * elle**2)
        return θ**2 * np.exp(term1 - term2)

    def _dkdxidj(self, r):
        θ, elle, P, ellp = self.pars
        phase = 2 * np.pi * r / P
        log_kernel_prime = -r / elle**2 - 2 * np.pi * np.sin(phase) / (P * ellp**2)
        minus_log_kernel_second = 1 / elle**2 + 4 * np.pi**2 * np.cos(phase) / (
            P**2 * ellp**2
        )
        return (minus_log_kernel_second - log_kernel_prime**2) * self(r)


class RationalQuadratic(CovarianceFunction):
    """
    The rational quadratic kernel
    $$
    $$

    Args:
        theta: Amplitude of the kernel
        alpha: Amplitude of large and small scale variations
        ell: Characteristic lenght scale to define the kernel "smoothness"
    """

    _param_names = "theta", "alpha", "ell"
    _tag = "RQ"

    def __init__(self, theta: float, alpha: float, ell: float):
        super(RationalQuadratic, self).__init__(theta, alpha, ell)

    def __call__(self, r):
        θ, α, ell = self.pars
        return θ**2 * (1 + 0.5 * r**2 / (α * ell**2)) ** (-α)


class RQP(CovarianceFunction):
    """
    Product between the periodic kernel and the rational quadratic kernel that
    we call RQP kernel.

    Args:
        theta: Amplitude
        alpha: Alpha of the rational quadratic kernel
        elle: Aperiodic length scale
        P: Periodic repetitions of the kernel
        ellp: Periodic length scale
    """

    _param_names = "theta", "alpha", "elle", "ellp", "P"
    _tag = "RQP"

    def __init__(self, theta: float, alpha: float, elle: float, P: float, ellp: float):
        super(RQP, self).__init__(theta, alpha, elle, P, ellp)

    def __call__(self, r):
        θ, α, ℓe, P, ℓp = self.pars
        return (
            θ**2
            * np.exp(-2 * np.sin(np.pi * np.abs(r) / P) ** 2 / ℓp**2)
            * (1 + r**2 / (2 * α * ℓe**2)) ** (-α)
        )


class Cosine(CovarianceFunction):
    """
    the cosine kernel

    Args:
        theta: Amplitude
        P: Period
    """

    _param_names = "theta", "P"
    _tag = "COS"

    def __init__(self, theta: float, P: float):
        super(Cosine, self).__init__(theta, P)

    def __call__(self, r):
        return self.pars[0] ** 2 * np.cos(2 * np.pi * np.abs(r) / self.pars[1])


class Exponential(CovarianceFunction):
    r"""
    The exponential kernel
    $$
      K_{ij} = \theta^2 \, \exp \left( - \frac{|t_i - t_j|}{\ell} \right)
    $$

    Args:
        theta: Amplitude
        ell: Characteristic lenght scale
    """

    _param_names = "theta", "ell"
    _tag = "EXP"

    def __init__(self, theta: float, ell: float):
        super(Exponential, self).__init__(theta, ell)

    def __call__(self, r):
        return self.pars[0] ** 2 * np.exp(-np.abs(r) / self.pars[1])


class Matern32(CovarianceFunction):
    """
    the Matern 3/2 kernel. This kernel arise when setting
    v=3/2 in the matern family of kernels

    Args:
        theta: Amplitude
        ell: Characteristic lenght scale
    """

    _param_names = "theta", "ell"
    _tag = "M32"

    def __init__(self, theta: float, ell: float):
        super(Matern32, self).__init__(theta, ell)

    def __call__(self, r):
        return (
            self.pars[0] ** 2
            * (1.0 + np.sqrt(3.0) * np.abs(r) / self.pars[1])
            * np.exp(-np.sqrt(3.0) * np.abs(r) / self.pars[1])
        )


class Matern52(CovarianceFunction):
    """
    the Matern 5/2 kernel. This kernel arise when setting v=5/2
    in the matern family of kernels

    Args:
        theta: Amplitude
        ell: Characteristic lenght scale
    """

    _param_names = "theta", "ell"
    _tag = "M52"

    def __init__(self, theta: float, ell: float):
        super(Matern52, self).__init__(theta, ell)

    def __call__(self, r):
        return (
            self.pars[0] ** 2
            * (
                1.0
                + (3 * np.sqrt(5) * self.pars[1] * np.abs(r) + 5 * np.abs(r) ** 2)
                / (3 * self.pars[1] ** 2)
            )
            * np.exp(-np.sqrt(5.0) * np.abs(r) / self.pars[1])
        )


class Linear(CovarianceFunction):
    """
    the Linear kernel

    Args:
        c: Constant
    """

    requires_absolute_times = True

    def __init__(self, c):
        super(Linear, self).__init__(c)
        self.tag = "LIN"
        self.c = c

    def __call__(self, r, t1, t2):
        return (t1 - self.pars[0]) * (t2 - self.pars[0])


class GammaExp(CovarianceFunction):
    """
    the gamma-exponential kernel

    Args:
        theta: Amplitude
        gamma: Shape parameter ( 0 < gamma <= 2)
        l: Lenght scale
    """

    def __init__(self, theta, gamma, l):
        super(GammaExp, self).__init__(theta, gamma, l)
        self.tag = "GammaExp"
        self.theta = theta
        self.gamma = gamma
        self.l = l

    def __call__(self, r):
        return self.pars[0] ** 2 * np.exp(-((np.abs(r) / self.pars[2]) ** self.pars[1]))


class Polynomial(CovarianceFunction):
    """
    the polynomial kernel

    Args:
        theta: Amplitude ???
        a: Real value > 0
        b: Real value >= 0
        c: Integer value
        wn: White noise amplitude
    """

    requires_absolute_times = True

    def __init__(self, theta, a, b, c):
        super(Polynomial, self).__init__(theta, a, b, c)
        self.tag = "POLY"
        self.theta = theta
        self.a = a
        self.b = b
        self.c = c

    def __call__(self, r, t1=None, t2=None):
        if t2 is None:
            t1, t2 = r, t1
        return (
            self.pars[0] ** 2 * (self.pars[1] * t1 * t2 + self.pars[2]) ** self.pars[3]
        )


class Piecewise(CovarianceFunction):
    """
    third-order piecewise polynomial kernel

    Args:
        eta: float
    """

    def __init__(self, eta):
        super(Piecewise, self).__init__(eta)
        self.eta = eta
        self.type = "unknown"

    def __call__(self, r):
        r = r / (0.5 * self.pars[0])
        piecewise = (3 * np.abs(r) + 1) * (1 - np.abs(r)) ** 3
        piecewise = np.where(np.abs(r) > 1, 0, piecewise)
        return piecewise


##### Here lies the weird kernels I've worked on
class Paciorek(CovarianceFunction):
    """
    Definition of the modified Paciorek's kernel (stationary version).

    Args:
        amplitude: float
        ell_1: float
        ell_2: float

    """

    def __init__(self, amplitude, ell_1, ell_2):
        super(Paciorek, self).__init__(amplitude, ell_1, ell_2)
        self.amplitude = amplitude
        self.ell_1 = ell_1
        self.ell_2 = ell_2
        self.params_number = 3

    def __call__(self, r):
        a = np.sqrt(2 * self.ell_1 * self.ell_2 / (self.ell_1**2 + self.ell_2**2))
        b = np.exp(-2 * r * r / (self.ell_1**2 + self.ell_2**2))
        return self.amplitude**2 * a * b


class NewPeriodic(CovarianceFunction):
    """
    Definition of a new periodic kernel derived from mapping the rational
    quadratic kernel to the 2D space u(x) = (cos x, sin x)

    Args:
        amplitude: float
        alpha2: float
        P: float
        l: float
    """

    def __init__(self, amplitude, alpha2, P, l):
        super(NewPeriodic, self).__init__(amplitude, alpha2, P, l)
        self.amplitude = amplitude
        self.alpha2 = alpha2
        self.P = P
        self.l = l
        self.params_number = 4

    def __call__(self, r):
        a = (
            1 + 2 * np.sin(np.pi * np.abs(r) / self.P) ** 2 / (self.alpha2 * self.l**2)
        ) ** (-self.alpha2)
        return self.amplitude**2 * a


class QuasiNewPeriodic(CovarianceFunction):
    """
    Definition of a new quasi-periodic kernel. Derived from mapping the rational
    quadratic kernel to the 2D space u(x) = (cos x, sin x) and multiplying it by
    a squared exponential kernel

    Args:
        amplitude: float
        alpha2: float
        ell_e: float
        P: float
        ell_p: float
    """

    def __init__(self, amplitude, alpha2, ell_e, P, ell_p):
        super(QuasiNewPeriodic, self).__init__(amplitude, alpha2, ell_e, P, ell_p)
        self.amplitude = amplitude
        self.alpha2 = alpha2
        self.ell_e = ell_e
        self.P = P
        self.ell_p = ell_p
        self.params_number = 5  # number of hyperparameters

    def __call__(self, r):
        a = (
            1
            + 2
            * np.sin(np.pi * np.abs(r) / self.P) ** 2
            / (self.alpha2 * self.ell_p**2)
        ) ** (-self.alpha2)
        b = np.exp(-0.5 * r**2 / self.ell_e**2)
        return self.amplitude**2 * a * b


class NewRQP(CovarianceFunction):
    """
    Definition of a new quasi-periodic kernel. Derived from mapping the rational
    quadratic kernel to the 2D space u(x) = (cos x, sin x) and multiplying it by
    a rational quadratic kernel

    Args:
        amplitude: float
        alpha1: float
        ell_e: float
        P: float
        ell_p: float
        alpha2: float
    """

    def __init__(self, amplitude, alpha1, alpha2, ell_e, P, ell_p):
        super(NewRQP, self).__init__(amplitude, alpha1, alpha2, ell_e, P, ell_p)
        self.amplitude = amplitude
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.ell_e = ell_e
        self.P = P
        self.ell_p = ell_p
        self.params_number = 5  # number of hyperparameters

    def __call__(self, r):
        a = (
            1
            + 2
            * np.sin(np.pi * np.abs(r) / self.P) ** 2
            / (self.alpha2 * self.ell_p**2)
        ) ** (-self.alpha2)
        b = (1 + 0.5 * r**2 / (self.alpha1 * self.ell_e**2)) ** (-self.alpha1)
        return self.amplitude**2 * a * b


class HarmonicPeriodic(CovarianceFunction):
    """
    Definition of a periodic kernel that models a periodic signal
    with a N number of harmonics. Obtained by mapping the squared exponetial
    with the Lagrange trigonometric identities

    Args:
        N: int
        amplitude: float
        P: float
        ell: float
    """

    requires_absolute_times = True
    _param_names = "N", "theta", "P", "ell"

    def __init__(self, N, amplitude, P, ell):
        super(HarmonicPeriodic, self).__init__(N, amplitude, P, ell)
        self.N = N
        self.amplitude = amplitude
        self.ell = ell
        self.P = P
        self.params_number = 4  # number of hyperparameters

    def __call__(self, r, t1=None, t2=None):
        if t2 is None:
            t1, t2 = r, t1
        N, amplitude, period, ell = self.pars
        harmonics = np.arange(1, int(round(N)) + 1, dtype=float)

        def coordinates(t):
            phase = 2 * np.pi * np.asarray(t)[..., None] * harmonics / period
            return np.cos(phase).sum(axis=-1), np.sin(phase).sum(axis=-1)

        cos1, sin1 = coordinates(t1)
        cos2, sin2 = coordinates(t2)
        distance2 = (cos1 - cos2) ** 2 + (sin1 - sin2) ** 2
        return amplitude**2 * np.exp(-0.5 * distance2 / ell**2)


class QuasiHarmonicPeriodic(CovarianceFunction):
    """
    Definition of a quasi-periodic kernel that models a periodic signals
    with a N number of harmonics. Comes from the multiplication of the
    squared exponential by the HarmonicPeriodic

    Args:
        N: int
        amplitude: float
        ell_e: float
        P: float
        ell_p: float
    """

    requires_absolute_times = True
    _param_names = "N", "theta", "le", "P", "lp"

    def __init__(self, N, amplitude, ell_e, P, ell_p):
        super(QuasiHarmonicPeriodic, self).__init__(N, amplitude, ell_e, P, ell_p)
        self.N = N
        self.amplitude = amplitude
        self.ell_e = ell_e
        self.P = P
        self.ell_p = ell_p
        self.params_number = 5  # number of hyperparameters

    def __call__(self, r, t1=None, t2=None):
        if t2 is None:
            t1, t2 = r, t1
        N, amplitude, ell_e, period, ell_p = self.pars
        periodic = HarmonicPeriodic(N, 1.0, period, ell_p)(t1, t2)
        evolution = np.exp(-0.5 * (t1 - t2) ** 2 / ell_e**2)
        return amplitude**2 * periodic * evolution


class CosPeriodic(CovarianceFunction):
    """
    Periodic kernel derived by mapping the squared exponential kernel into thw
    2D space u(t) = [cos(t + phi), sin(t + phi)]

    SPOILER ALERT: If you do the math the phi terms disappear

    Args:
        amplitude: float
        P: float
        ell_p: float
        phi: float
    """

    def __init__(self, amplitude, P, ell):
        super(CosPeriodic, self).__init__(amplitude, P, ell)
        self.amplitude = amplitude
        self.ell = ell
        self.P = P
        self.params_number = 3  # number of hyperparameters

    def __call__(self, r):
        amplitude, period, ell = self.pars
        return amplitude**2 * np.exp(
            -2 * np.sin(np.pi * np.abs(r) / period) ** 2 / ell**2
        )


class QuasiCosPeriodic(CovarianceFunction):
    """
    This kernel is the product between the cosPeriodic kernel
    and the squared exponential kernel, it is just another the quasi-periodic
    kernel.

    Args:
        amplitude: float
        ell_e: float
        ell_p: float
        P: float
    """

    def __init__(self, amplitude, ell_e, P, ell_p):
        super(QuasiCosPeriodic, self).__init__(amplitude, ell_e, P, ell_p)
        self.amplitude = amplitude
        self.ell_e = ell_e
        self.P = P
        self.ell_p = ell_p
        self.params_number = 4

    def __call__(self, r):
        amplitude, ell_e, period, ell_p = self.pars
        return amplitude**2 * np.exp(
            -2 * np.sin(np.pi * np.abs(r) / period) ** 2 / ell_p**2
            - r**2 / (2 * ell_e**2)
        )


covFunction = CovarianceFunction
