"""The Schwartz (1997) one-factor model of an energy spot price.

The log price X = ln S follows an Ornstein-Uhlenbeck process:

    dX = kappa * (alpha_star - X) dt + sigma dW
    alpha = mu - sigma^2 / (2 * kappa),    alpha_star = alpha - lambda_x / kappa

lambda_x is the market price of risk. With lambda_x = 0 the dynamics are the
real-world dynamics. With the market price of risk they are the risk-neutral
dynamics, which give futures prices.
"""

import math
from dataclasses import dataclass
from typing import override

import numpy as np

from stochastic_sims_energy_markets.models._validation import check_time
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
    - lambda_x: market price of risk of X, per year, default 0

    With lambda_x = 0 the model is the real-world model. With the market price of
    risk it is the risk-neutral model.
    """

    s0: float
    kappa: float
    mu: float
    sigma: float
    lambda_x: float = 0.0

    def __post_init__(self) -> None:
        values = {
            "s0": self.s0,
            "kappa": self.kappa,
            "mu": self.mu,
            "sigma": self.sigma,
            "lambda_x": self.lambda_x,
        }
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

    @property
    def alpha_star(self) -> float:
        """The level that X reverts to under the model dynamics: alpha - lambda_x / kappa."""
        return self.alpha - self.lambda_x / self.kappa


class SchwartzOneFactor(StochasticProcess):
    """The Schwartz one-factor model. The state is the log price X, with 1 factor.

    The model has no measure selection. It simulates the dynamics that its parameters
    give: lambda_x = 0 gives the real-world measure. To simulate the real-world measure
    with calibrated parameters, use dataclasses.replace(params, lambda_x=0.0).
    """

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
        return self._params.kappa * (self._params.alpha_star - state)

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

        X(t+dt) = X(t) e^(-kappa dt) + alpha_star (1 - e^(-kappa dt))
                  + sigma sqrt((1 - e^(-2 kappa dt)) / (2 kappa)) Z
        """
        kappa = self._params.kappa
        decay = math.exp(-kappa * dt)
        one_minus_decay = -math.expm1(-kappa * dt)
        std = self._params.sigma * math.sqrt(-math.expm1(-2.0 * kappa * dt) / (2.0 * kappa))
        noise = std * rng.standard_normal(state.shape)
        return state * decay + self._params.alpha_star * one_minus_decay + noise

    def mean_log_price(self, t: float) -> float:
        """The mean of X(t): ln(s0) * e^(-kappa t) + alpha_star * (1 - e^(-kappa t))."""
        check_time(t)
        decay = math.exp(-self._params.kappa * t)
        one_minus_decay = -math.expm1(-self._params.kappa * t)
        return math.log(self._params.s0) * decay + self._params.alpha_star * one_minus_decay

    def variance_log_price(self, t: float) -> float:
        """The variance of X(t): sigma^2 * (1 - e^(-2 kappa t)) / (2 kappa).

        It does not depend on lambda_x.
        """
        check_time(t)
        return self._log_price_variance(t)

    def futures_price(self, state: FloatArray, *, tau: float) -> FloatArray:
        """The closed-form futures price for each path, Schwartz (1997).

        ln F = e^(-kappa tau) X + (1 - e^(-kappa tau)) alpha_star
               + sigma^2 (1 - e^(-2 kappa tau)) / (4 kappa)

        `state` has the shape (n_paths, 1) and `tau` is the time to maturity in years.
        The result is the expected spot price at time tau later under the dynamics of
        the model. With the market price of risk it is the futures price.
        """
        check_time(tau, name="tau")
        p = self._params
        mean_part = -math.expm1(-p.kappa * tau) * p.alpha_star
        constant = mean_part + 0.5 * self._log_price_variance(tau)
        return np.exp(math.exp(-p.kappa * tau) * state[:, 0] + constant)

    def _log_price_variance(self, t: float) -> float:
        """The variance of X(t), with no time check."""
        kappa = self._params.kappa
        return self._params.sigma**2 * -math.expm1(-2.0 * kappa * t) / (2.0 * kappa)
