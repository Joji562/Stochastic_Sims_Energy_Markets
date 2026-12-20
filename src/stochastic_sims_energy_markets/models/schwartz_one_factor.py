"""The Schwartz (1997) one-factor model of an energy spot price.

The log price X = ln S follows an Ornstein-Uhlenbeck process:

    dX = kappa * (alpha - X) dt + sigma dW,    alpha = mu - sigma^2 / (2 * kappa)
"""

import math
from dataclasses import dataclass
from typing import override

import numpy as np

from stochastic_sims_energy_markets.simulation import (
    FloatArray,
    InvalidParameterError,
    StochasticProcess,
)

_POSITIVE_FIELDS = ("s0", "kappa", "sigma")


@dataclass(frozen=True, slots=True, kw_only=True)
class SchwartzOneFactorParams:
    """The parameters of the Schwartz one-factor model.

    - s0: initial spot price, > 0
    - kappa: speed of mean reversion, per year, > 0
    - mu: long-term level of the log price
    - sigma: volatility, per square root of a year, > 0
    """

    s0: float
    kappa: float
    mu: float
    sigma: float

    def __post_init__(self) -> None:
        values = {"s0": self.s0, "kappa": self.kappa, "mu": self.mu, "sigma": self.sigma}
        for name, value in values.items():
            if not math.isfinite(value):
                raise InvalidParameterError(f"{name} must be finite, got {value}")
        for name in _POSITIVE_FIELDS:
            if values[name] <= 0:
                raise InvalidParameterError(f"{name} must be > 0, got {values[name]}")

    @property
    def alpha(self) -> float:
        """The long-run mean of the log price: mu - sigma^2 / (2 * kappa)."""
        return self.mu - self.sigma**2 / (2 * self.kappa)


class SchwartzOneFactor(StochasticProcess):
    """The Schwartz one-factor model. The state is the log price X, with 1 factor."""

    def __init__(self, params: SchwartzOneFactorParams) -> None:
        self._params = params

    @property
    def params(self) -> SchwartzOneFactorParams:
        """The model parameters."""
        return self._params

    @property
    @override
    def n_factors(self) -> int:
        return 1

    @property
    @override
    def has_exact_solution(self) -> bool:
        return True

    @override
    def initial_state(self) -> FloatArray:
        return np.array([math.log(self._params.s0)], dtype=np.float64)

    @override
    def drift(self, state: FloatArray, *, t: float) -> FloatArray:
        return self._params.kappa * (self._params.alpha - state)

    @override
    def diffusion(self, state: FloatArray, *, t: float) -> FloatArray:
        return np.full((state.shape[0], 1, 1), self._params.sigma, dtype=np.float64)

    @override
    def price(self, state: FloatArray) -> FloatArray:
        return np.exp(state[:, 0])

    @override
    def exact_advance(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        """Move X forward by `dt` with the exact Ornstein-Uhlenbeck transition.

        X(t+dt) = X(t) e^(-kappa dt) + alpha (1 - e^(-kappa dt))
                  + sigma sqrt((1 - e^(-2 kappa dt)) / (2 kappa)) Z
        """
        kappa = self._params.kappa
        decay = math.exp(-kappa * dt)
        one_minus_decay = -math.expm1(-kappa * dt)
        std = self._params.sigma * math.sqrt(-math.expm1(-2.0 * kappa * dt) / (2.0 * kappa))
        noise = std * rng.standard_normal(state.shape)
        return state * decay + self._params.alpha * one_minus_decay + noise

    def mean_log_price(self, t: float) -> float:
        """The mean of X(t): ln(s0) * e^(-kappa t) + alpha * (1 - e^(-kappa t))."""
        _check_time(t)
        decay = math.exp(-self._params.kappa * t)
        one_minus_decay = -math.expm1(-self._params.kappa * t)
        return math.log(self._params.s0) * decay + self._params.alpha * one_minus_decay

    def variance_log_price(self, t: float) -> float:
        """The variance of X(t): sigma^2 * (1 - e^(-2 kappa t)) / (2 kappa)."""
        _check_time(t)
        kappa = self._params.kappa
        return self._params.sigma**2 * -math.expm1(-2.0 * kappa * t) / (2.0 * kappa)


def _check_time(t: float) -> None:
    if not (math.isfinite(t) and t >= 0):
        raise InvalidParameterError(f"t must be finite and >= 0, got {t}")
