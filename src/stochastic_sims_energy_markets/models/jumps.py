"""Compound Poisson jumps that a jump model plugs in.

A Poisson process gives the jump times, and a `JumpSizes` gives the log jump sizes J.
A model takes the jumps as a constructor argument, so the same model can use normal,
exponential or other jump sizes.
"""

import math
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np

from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

_MAX_EXPONENT = math.log(sys.float_info.max)  # about 709.78: e^x overflows above this


def _check_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise InvalidParameterError(f"{name} must be finite, got {value}")


class JumpSizes(ABC):
    """The distribution of one log jump J.

    A subclass gives the sum of independent jumps and the moments E[J], E[J^2] and
    E[e^J]. A subclass that does not override all four members cannot be created.
    A moment that is too large for a float is math.inf, not an OverflowError: the
    subclasses use x * x and not x**2, because x**2 raises OverflowError for a float.
    """

    __slots__ = ()

    @abstractmethod
    def sum_of(self, counts: FloatArray, *, rng: np.random.Generator) -> FloatArray:
        """The sum of counts[i] independent jumps for each path i, shape (n_paths,).

        `counts` has the shape (n_paths,) and holds whole numbers from 0 up as floats.
        A count of 0 gives 0.0.
        """

    @property
    @abstractmethod
    def first_moment(self) -> float:
        """E[J]."""

    @property
    @abstractmethod
    def second_moment(self) -> float:
        """E[J^2]."""

    @property
    @abstractmethod
    def exp_moment(self) -> float:
        """E[e^J], or math.inf if E[e^J] is not a finite float."""


@dataclass(frozen=True, slots=True, kw_only=True)
class NormalJumpSizes(JumpSizes):
    """Normal log jump sizes: J ~ N(mean, std^2).

    - mean: mean of J, finite, can be negative
    - std: standard deviation of J, finite, >= 0
    """

    mean: float
    std: float

    def __post_init__(self) -> None:
        _check_finite("mean", self.mean)
        _check_finite("std", self.std)
        if self.std < 0:
            raise InvalidParameterError(f"std must be >= 0, got {self.std}")

    @override
    def sum_of(self, counts: FloatArray, *, rng: np.random.Generator) -> FloatArray:
        """counts mean + std sqrt(counts) Z, with one standard normal Z for each path.

        The sum of n independent N(mean, std^2) sizes has the distribution
        N(n mean, n std^2), so one normal value for each path is sufficient.
        """
        z = rng.standard_normal(counts.shape[0])
        return counts * self.mean + self.std * np.sqrt(counts) * z

    @property
    @override
    def first_moment(self) -> float:
        return self.mean

    @property
    @override
    def second_moment(self) -> float:
        return self.mean * self.mean + self.std * self.std

    @property
    @override
    def exp_moment(self) -> float:
        """e^(mean + std^2 / 2), or math.inf if the exponent is more than about 709.78."""
        exponent = self.mean + 0.5 * self.std * self.std
        if exponent > _MAX_EXPONENT:
            return math.inf
        return math.exp(exponent)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExponentialJumpSizes(JumpSizes):
    """Exponential log jump sizes with the mean `mean`, so all the jumps go up.

    - mean: mean of J, finite, > 0

    E[e^J] is finite only if mean < 1. A model that needs E[e^J] must check `exp_moment`.
    """

    mean: float

    def __post_init__(self) -> None:
        _check_finite("mean", self.mean)
        if self.mean <= 0:
            raise InvalidParameterError(f"mean must be > 0, got {self.mean}")

    @override
    def sum_of(self, counts: FloatArray, *, rng: np.random.Generator) -> FloatArray:
        """Gamma(counts, mean) for each path: the sum of counts exponential sizes.

        A count of 0 gives 0.0.
        """
        return rng.gamma(shape=counts, scale=self.mean)

    @property
    @override
    def first_moment(self) -> float:
        return self.mean

    @property
    @override
    def second_moment(self) -> float:
        return 2.0 * self.mean * self.mean

    @property
    @override
    def exp_moment(self) -> float:
        """1 / (1 - mean) if mean < 1, else math.inf."""
        if self.mean >= 1.0:
            return math.inf
        return 1.0 / (1.0 - self.mean)


@dataclass(frozen=True, slots=True, kw_only=True)
class CompoundPoissonJumps:
    """Compound Poisson jumps: Poisson jump times and pluggable jump sizes.

    - intensity: mean number of jumps per year, finite, >= 0
    - sizes: the distribution of one log jump J
    """

    intensity: float
    sizes: JumpSizes

    def __post_init__(self) -> None:
        _check_finite("intensity", self.intensity)
        if self.intensity < 0:
            raise InvalidParameterError(f"intensity must be >= 0, got {self.intensity}")

    def sum_in_step(self, *, n_paths: int, dt: float, rng: np.random.Generator) -> FloatArray:
        """The sum of the jumps in one step of length `dt` for each path, shape (n_paths,).

        The method draws all the Poisson counts first, then the sizes from `sizes`.
        """
        counts = rng.poisson(self.intensity * dt, size=n_paths).astype(np.float64)
        return self.sizes.sum_of(counts, rng=rng)
