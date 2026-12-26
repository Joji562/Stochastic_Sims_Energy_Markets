"""Maximum likelihood fit with parameter transforms and standard errors."""

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import override

import numpy as np
from scipy.optimize import minimize

from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

type LogLikelihood = Callable[[FloatArray], float]

_PENALTY = 1e10
"""The value of -log-likelihood at a point where the parameters are not valid."""

_HESSIAN_STEP = 1e-4


class Transform(ABC):
    """The map from a free number u to a parameter value theta in its range."""

    __slots__ = ()

    @abstractmethod
    def from_free(self, u: float) -> float:
        """The parameter value for the free number u."""

    @abstractmethod
    def to_free(self, value: float) -> float:
        """The free number for a parameter value. A value outside the range is refused."""

    @abstractmethod
    def derivative(self, u: float) -> float:
        """d theta / d u at u."""


@dataclass(frozen=True, slots=True)
class Free(Transform):
    """theta = u, for a parameter with no range limit."""

    @override
    def from_free(self, u: float) -> float:
        return u

    @override
    def to_free(self, value: float) -> float:
        if not math.isfinite(value):
            raise InvalidParameterError(f"the value must be finite, got {value}")
        return value

    @override
    def derivative(self, u: float) -> float:
        return 1.0


@dataclass(frozen=True, slots=True)
class Positive(Transform):
    """theta = e^u, for a parameter > 0."""

    @override
    def from_free(self, u: float) -> float:
        return math.exp(u)

    @override
    def to_free(self, value: float) -> float:
        if not (math.isfinite(value) and value > 0.0):
            raise InvalidParameterError(f"the value must be finite and > 0, got {value}")
        return math.log(value)

    @override
    def derivative(self, u: float) -> float:
        return math.exp(u)


@dataclass(frozen=True, slots=True)
class PositiveWithFloor(Transform):
    """theta = floor + e^u, for a parameter > floor (for example a measurement error)."""

    floor: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.floor) and self.floor > 0.0):
            raise InvalidParameterError(f"floor must be finite and > 0, got {self.floor}")

    @override
    def from_free(self, u: float) -> float:
        return self.floor + math.exp(u)

    @override
    def to_free(self, value: float) -> float:
        if not (math.isfinite(value) and value > self.floor):
            raise InvalidParameterError(f"the value must be finite and > {self.floor}, got {value}")
        return math.log(value - self.floor)

    @override
    def derivative(self, u: float) -> float:
        return math.exp(u)


@dataclass(frozen=True, slots=True)
class Bounded(Transform):
    """theta = (low + high) / 2 + (high - low) / 2 * tanh(u), for low < theta < high."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.low < self.high):
            raise InvalidParameterError(
                f"low must be less than high, both finite, got {self.low} and {self.high}"
            )

    @override
    def from_free(self, u: float) -> float:
        return self._middle + self._half_width * math.tanh(u)

    @override
    def to_free(self, value: float) -> float:
        if not self.low < value < self.high:
            raise InvalidParameterError(
                f"the value must be strictly between {self.low} and {self.high}, got {value}"
            )
        return math.atanh((value - self._middle) / self._half_width)

    @override
    def derivative(self, u: float) -> float:
        return self._half_width * (1.0 - math.tanh(u) ** 2)

    @property
    def _middle(self) -> float:
        return 0.5 * (self.low + self.high)

    @property
    def _half_width(self) -> float:
        return 0.5 * (self.high - self.low)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FitResult:
    """The result of a maximum likelihood fit. The arrays are read-only.

    - names: the parameter names
    - values: the estimates, in the ranges of their transforms
    - log_likelihood: the log-likelihood at the estimates
    - standard_errors: the asymptotic standard errors, NaN if the Hessian is not
      positive definite
    - covariance: (k, k), the asymptotic covariance of the estimates, or NaN
    - success, message: the status of the last optimizer
    - n_evaluations: the number of calls of the log-likelihood, the Hessian included
    """

    names: tuple[str, ...]
    values: FloatArray
    log_likelihood: float
    standard_errors: FloatArray
    covariance: FloatArray
    success: bool
    message: str
    n_evaluations: int

    def __post_init__(self) -> None:
        for array in (self.values, self.standard_errors, self.covariance):
            array.setflags(write=False)

    def value(self, name: str) -> float:
        """The estimate of one parameter."""
        return float(self.values[self._index(name)])

    def standard_error(self, name: str) -> float:
        """The standard error of one parameter."""
        return float(self.standard_errors[self._index(name)])

    def _index(self, name: str) -> int:
        if name not in self.names:
            raise InvalidParameterError(f"unknown parameter {name!r}, the names are {self.names}")
        return self.names.index(name)


class _Objective:
    """-log-likelihood as a function of the free numbers, with the penalty and a count."""

    __slots__ = ("_log_likelihood", "_transforms", "n_evaluations", "n_penalties")

    def __init__(self, log_likelihood: LogLikelihood, transforms: Sequence[Transform]) -> None:
        self._log_likelihood = log_likelihood
        self._transforms = tuple(transforms)
        self.n_evaluations = 0
        self.n_penalties = 0

    def theta(self, u: FloatArray) -> FloatArray:
        return np.array([t.from_free(float(x)) for t, x in zip(self._transforms, u, strict=True)])

    def jacobian(self, u: FloatArray) -> FloatArray:
        return np.array([t.derivative(float(x)) for t, x in zip(self._transforms, u, strict=True)])

    def __call__(self, u: FloatArray) -> float:
        self.n_evaluations += 1
        try:
            value = self._log_likelihood(self.theta(u))
        except (InvalidParameterError, OverflowError):
            value = math.nan
        if not math.isfinite(value):
            self.n_penalties += 1
            return _PENALTY
        return -value


def fit_maximum_likelihood(
    log_likelihood: LogLikelihood,
    *,
    start: Sequence[float],
    transforms: Sequence[Transform],
    names: Sequence[str],
) -> FitResult:
    """Find the parameters that make `log_likelihood` a maximum.

    The optimizer is scipy.optimize.minimize with L-BFGS-B on the free numbers
    u = transform.to_free(theta). If L-BFGS-B does not report success, Nelder-Mead
    continues from its point. A call that raises InvalidParameterError or
    OverflowError, or gives a value that is not finite, counts as a very bad point.
    The standard errors come from a central-difference Hessian of -log_likelihood in
    u and the delta method.
    """
    _check_inputs(start, transforms, names)
    objective = _Objective(log_likelihood, transforms)
    u0 = np.array([t.to_free(float(v)) for t, v in zip(transforms, start, strict=True)])
    optimum = minimize(objective, u0, method="L-BFGS-B")
    if not optimum.success:
        optimum = minimize(objective, optimum.x, method="Nelder-Mead")
    u_hat = np.asarray(optimum.x, dtype=np.float64)
    minimum = float(optimum.fun)
    found = minimum < _PENALTY
    covariance = _covariance(objective, u_hat, minimum)
    message = str(optimum.message) if found else "no valid point found: " + str(optimum.message)
    return FitResult(
        names=tuple(names),
        values=objective.theta(u_hat),
        log_likelihood=-minimum,
        standard_errors=np.sqrt(np.diag(covariance)),
        covariance=covariance,
        success=bool(optimum.success) and found,
        message=message,
        n_evaluations=objective.n_evaluations,
    )


def _check_inputs(
    start: Sequence[float], transforms: Sequence[Transform], names: Sequence[str]
) -> None:
    if not len(start) == len(transforms) == len(names) or len(names) == 0:
        raise InvalidParameterError(
            "start, transforms and names must have the same length, at least 1"
        )
    if len(set(names)) != len(names):
        raise InvalidParameterError(f"the names must not repeat, got {tuple(names)}")


def _covariance(objective: _Objective, u_hat: FloatArray, minimum: float) -> FloatArray:
    """J H^-1 J in the parameter values.

    NaN if H is not positive definite, or if a point of the Hessian is not valid.
    """
    penalties_before = objective.n_penalties
    hessian = _hessian(objective, u_hat, minimum)
    k = u_hat.shape[0]
    try:
        if objective.n_penalties > penalties_before or not np.all(np.isfinite(hessian)):
            raise np.linalg.LinAlgError("the Hessian uses a point that is not valid")
        np.linalg.cholesky(hessian)
    except np.linalg.LinAlgError:
        return np.full((k, k), np.nan)
    jacobian = objective.jacobian(u_hat)
    return np.asarray(np.linalg.inv(hessian) * np.outer(jacobian, jacobian), dtype=np.float64)


def _hessian(objective: _Objective, u: FloatArray, f0: float) -> FloatArray:
    """The central-difference Hessian, with the step 1e-4 * max(1, |u_i|)."""
    k = u.shape[0]
    steps = _HESSIAN_STEP * np.maximum(1.0, np.abs(u))
    shifts = np.diag(steps)
    hessian = np.empty((k, k))
    for i in range(k):
        up, down = objective(u + shifts[i]), objective(u - shifts[i])
        hessian[i, i] = (up - 2.0 * f0 + down) / steps[i] ** 2
    for i, j in itertools.combinations(range(k), 2):
        corners = (
            objective(u + shifts[i] + shifts[j])
            - objective(u + shifts[i] - shifts[j])
            - objective(u - shifts[i] + shifts[j])
            + objective(u - shifts[i] - shifts[j])
        )
        hessian[i, j] = hessian[j, i] = corners / (4.0 * steps[i] * steps[j])
    return hessian
