"""Deterministic mean functions for GPRN outputs."""

import numpy as np

from .utils import _array_input

__all__ = [
    "Constant",
    "MultiConstant",
    "Linear",
    "Parabola",
    "Cubic",
    "Sine",
]


def _output_means(means, outputs, training_time, time=None):
    """Evaluate means with linear terms centered on the training grid."""
    time = (
        training_time if time is None else np.atleast_1d(np.asarray(time, dtype=float))
    )

    def evaluate(mean):
        if isinstance(mean, Linear):
            return mean._centered(time, training_time.mean())
        if isinstance(mean, Sum):
            return evaluate(mean.m1) + evaluate(mean.m2)
        if isinstance(mean, Product):
            return evaluate(mean.m1) * evaluate(mean.m2)
        return mean(time)

    values = np.zeros((outputs, time.size), dtype=float)
    for i, mean in enumerate(means):
        if mean is not None:
            values[i] = evaluate(mean)
    return values.ravel()


class MeanFunction:
    """Base class for deterministic mean functions."""

    _parsize = 0

    def __init__(self, *pars):
        self.pars = np.array(pars, dtype=float)

    def __repr__(self):
        return "{0}({1})".format(
            self.__class__.__name__, ", ".join(map(str, self.pars))
        )

    def get_parameters(self):
        return self.pars

    @_array_input
    def set_parameters(self, p):
        msg = f"too few parameters for mean {self.__class__.__name__}"
        if len(p) < self.pars.size:
            raise ValueError(msg)
        n = self.pars.size
        self.pars = np.array(p[:n], dtype=float)
        return p[n:] if len(p) > n else None

    def __add__(self, b):
        return Sum(self, b)

    def __radd__(self, b):
        return self.__add__(b)

    def __mul__(self, b):
        return Product(self, b)

    def __rmul__(self, b):
        return self.__mul__(b)


class _BinaryMean(MeanFunction):
    """Common parameter handling for binary means."""

    def __init__(self, m1, m2):
        self.m1, self.m2 = m1, m2
        names = (*m1._param_names, *m2._param_names)
        if len(set(names)) == len(names):
            self._param_names = names
        else:
            self._param_names = tuple(
                f"{name}{i}"
                for i, child in enumerate((m1, m2), 1)
                for name in child._param_names
            )
        self._parsize = m1._parsize + m2._parsize
        self.pars = np.r_[self.m1.pars, self.m2.pars]

    def get_parameters(self):
        """Read current values from both components."""
        return np.r_[self.m1.get_parameters(), self.m2.get_parameters()]

    @_array_input
    def set_parameters(self, p):
        """Update both means and return unused values."""
        if len(p) < self.pars.size:
            raise ValueError(f"too few parameters for mean {self.__class__.__name__}")
        remaining = self.m2.set_parameters(self.m1.set_parameters(p))
        self.pars = self.get_parameters()
        return remaining


class Sum(_BinaryMean):
    """Sum of two mean functions."""

    def __repr__(self):
        return "{0} + {1}".format(self.m1, self.m2)

    @_array_input
    def __call__(self, t):
        return self.m1(t) + self.m2(t)


class Product(_BinaryMean):
    """Product of two mean functions."""

    def __repr__(self):
        return "{0} * {1}".format(self.m1, self.m2)

    @_array_input
    def __call__(self, t):
        return self.m1(t) * self.m2(t)


class Constant(MeanFunction):
    """
    A constant mean function

    Args:
        c: The constant value of the mean function
    """

    _param_names = ("c",)
    _parsize = 1

    def __init__(self, c: float):
        super(Constant, self).__init__(c)

    @_array_input
    def __call__(self, t):
        return np.full(t.shape, self.pars[0])


class MultiConstant(MeanFunction):
    """
    Constant mean function for multiple instruments

    Args:
        offsets: Values of the between-instrument offsets and the average
            value of the last instrument: [off_1, off_2, ..., avg_n]
            Offsets are relative to the last instrument.
        obsid: Indices of observations corresponding to each instrument. These
            should be one-based: [1, 1, ..., 2, 2, 2, ..., 3]
        time: Observed times. Should be the same size as `obsid`.
    """

    _parsize = 0

    def __init__(self, offsets: np.ndarray, obsid: np.ndarray, time: np.ndarray):
        self.obsid = np.asarray(obsid)
        self.time = np.asarray(time, dtype=float)
        if (
            not self.time.size
            or self.time.ndim != 1
            or self.obsid.shape != self.time.shape
            or not np.isfinite(self.time).all()
        ):
            raise ValueError("Provide matching instrument IDs and finite times")
        ids = np.unique(self.obsid)
        self._parsize = ids.size
        if not np.array_equal(ids, np.arange(1, ids.size + 1)):
            raise ValueError("Instrument IDs must be consecutive and one-based")
        self.ii = self.obsid.astype(int) - 1
        offsets = np.atleast_1d(offsets)
        order = np.argsort(self.time, kind="stable")
        times = self.time[order]
        labels = self.ii[order]
        changes = np.flatnonzero(np.diff(labels)) + 1
        self._boundaries = (times[changes - 1] + times[changes]) / 2
        self._labels = labels[np.r_[0, changes]]

        msg = "wrong number of parameters, "
        msg += f"expected {self._parsize} got {len(offsets)}"
        if len(offsets) != self._parsize:
            raise ValueError(msg)

        super().__init__(*offsets)
        self._param_names = [f"off{i}" for i in range(1, self._parsize)]
        self._param_names += ["mean"]

    def time_bins(self):
        """Return the first time and midpoints between instrument changes."""
        return np.r_[self.time.min(), self._boundaries]

    @_array_input
    def __call__(self, t):
        offsets, c = self.pars[:-1], self.pars[-1]
        offsets = np.pad(offsets, (0, 1))

        if np.array_equal(t, self.time):
            ii = self.ii
        else:
            ii = self._labels[np.searchsorted(self._boundaries, t, side="right")]
        return c + offsets[ii]


class Linear(MeanFunction):
    """
    A linear mean function, using the mean time as reference
      `m(t) = slope * (t - mean(t)) + intercept`

    Args:
        slope: The slope of the linear function
        intercept: The intercept, using mean(t) as reference
    """

    _param_names = ("slope", "intercept")
    _parsize = 2

    def __init__(self, slope: float, intercept: float):
        super(Linear, self).__init__(slope, intercept)

    @_array_input
    def __call__(self, t):
        return self._centered(t, t.mean())

    def _centered(self, t, tmean):
        return self.pars[0] * (t - tmean) + self.pars[1]


class Parabola(MeanFunction):
    """
    A 2nd degree polynomial mean function
      `m(t) = quad * t² + slope * t + intercept`

    Args:
        quad: The quadratic term
        slope: The linear term
        intercept: The intercept
    """

    _param_names = ("quadratic", "slope", "intercept")
    _parsize = 3

    def __init__(self, quad: float, slope: float, intercept: float):
        super(Parabola, self).__init__(quad, slope, intercept)

    @_array_input
    def __call__(self, t):
        return np.polyval(self.pars, t)


class Cubic(MeanFunction):
    """
    A 3rd degree polynomial mean function
      `m(t) = cub * t³ + quad * t² + slope * t + intercept`

    Args:
        cub: The cubic term
        quad: The quadratic term
        slope: The linear term
        intercept: The intercept
    """

    _param_names = ("cub", "quad", "slope", "intercept")
    _parsize = 4

    def __init__(self, cub: float, quad: float, slope: float, intercept: float):
        super(Cubic, self).__init__(cub, quad, slope, intercept)

    @_array_input
    def __call__(self, t):
        return np.polyval(self.pars, t)


class Sine(MeanFunction):
    """
    A sinusoidal mean function
      `m(t) = amplitude * sin(2*pi*t/P + phase)`

    Args:
        amplitude: The amplitude of the sinusoidal function
        period: The period of the sinusoidal function
        phase: The phase of the sinusoidal function
    """

    _param_names = ("amplitude", "period", "phase")
    _parsize = 3

    def __init__(self, amplitude: float, period: float, phase: float):
        super(Sine, self).__init__(amplitude, period, phase)

    @_array_input
    def __call__(self, t):
        A, P, φ = self.pars
        return A * np.sin((2 * np.pi * t / P) + φ)
