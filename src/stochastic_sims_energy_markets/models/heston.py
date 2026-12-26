"""The Heston stochastic volatility model with a mean-reverting log price.

The log price X = ln S has mean reversion, as in the Schwartz one-factor model. The
variance v follows the square-root (CIR) process of Heston (1993):

    dX = kappa_x * (alpha - X) dt + sqrt(v+) dW1
    dv = kappa_v * (theta - v+) dt + sigma_v * sqrt(v+) dW2
    dW1 * dW2 = rho dt,    v+ = max(v, 0)

The dynamics are the real-world dynamics. The model has no exact transition. With the
shared Euler step, the use of v+ in the drift and the diffusion gives the full
truncation scheme of Lord, Koekkoek and van Dijk (2010).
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

_POSITIVE_FIELDS = ("s0", "kappa_x", "kappa_v", "theta", "sigma_v")


@dataclass(frozen=True, slots=True, kw_only=True)
class HestonParams:
    """The parameters of the Heston model.

    - s0: initial spot price, > 0
    - v0: initial variance, >= 0
    - kappa_x: speed of mean reversion of the log price, per year, > 0
    - alpha: long-run mean of the log price
    - kappa_v: speed of mean reversion of the variance, per year, > 0
    - theta: long-run variance, per year, > 0
    - sigma_v: volatility of the variance (vol of vol), > 0
    - rho: correlation of the two Brownian motions, strictly between -1 and 1

    Parameters that do not meet the Feller condition are accepted. See
    `feller_condition_met`.
    """

    s0: float
    v0: float
    kappa_x: float
    alpha: float
    kappa_v: float
    theta: float
    sigma_v: float
    rho: float

    def __post_init__(self) -> None:
        values = {
            "s0": self.s0,
            "v0": self.v0,
            "kappa_x": self.kappa_x,
            "alpha": self.alpha,
            "kappa_v": self.kappa_v,
            "theta": self.theta,
            "sigma_v": self.sigma_v,
            "rho": self.rho,
        }
        for name, value in values.items():
            if not math.isfinite(value):
                raise InvalidParameterError(f"{name} must be finite, got {value}")
        for name in _POSITIVE_FIELDS:
            if values[name] <= 0:
                raise InvalidParameterError(f"{name} must be > 0, got {values[name]}")
        if self.v0 < 0:
            raise InvalidParameterError(f"v0 must be >= 0, got {self.v0}")
        if not -1.0 < self.rho < 1.0:
            raise InvalidParameterError(f"rho must be strictly between -1 and 1, got {self.rho}")

    @property
    def feller_condition_met(self) -> bool:
        """True if 2 * kappa_v * theta >= sigma_v^2. Then v cannot reach 0."""
        return 2.0 * self.kappa_v * self.theta >= self.sigma_v**2


class Heston(StochasticProcess):
    """The Heston model. The state is [X, v], with 2 factors and 2 Brownian motions.

    `drift` and `diffusion` use v+ = max(v, 0) and do not change the state, so a
    negative v from an Euler step stays in the state. The diffusion matrix is
    sqrt(v+) times the Cholesky factor [[1, 0], [rho sigma_v, sigma_v sqrt(1 - rho^2)]],
    so it holds the correlation rho. Only `Scheme.EULER` is available.
    """

    def __init__(self, params: HestonParams) -> None:
        self._params = params
        rho = params.rho
        self._unit_diffusion = np.array(
            [[1.0, 0.0], [rho * params.sigma_v, params.sigma_v * math.sqrt(1.0 - rho * rho)]],
            dtype=np.float64,
        )

    @property
    def params(self) -> HestonParams:
        """The model parameters."""
        return self._params

    @property
    @override
    def n_factors(self) -> int:
        return 2

    @override
    def initial_state(self) -> FloatArray:
        return np.array([math.log(self._params.s0), self._params.v0], dtype=np.float64)

    @override
    def drift(self, state: FloatArray, *, t: float) -> FloatArray:
        p = self._params
        drift = np.empty_like(state)
        drift[:, 0] = p.kappa_x * (p.alpha - state[:, 0])
        drift[:, 1] = p.kappa_v * (p.theta - np.maximum(state[:, 1], 0.0))
        return drift

    @override
    def diffusion(self, state: FloatArray, *, t: float) -> FloatArray:
        volatility = np.sqrt(np.maximum(state[:, 1], 0.0))
        return volatility[:, np.newaxis, np.newaxis] * self._unit_diffusion

    @override
    def price(self, state: FloatArray) -> FloatArray:
        return np.exp(state[:, 0])

    def mean_log_price(self, t: float) -> float:
        """The mean of X(t): alpha + (ln s0 - alpha) e^(-kappa_x t)."""
        check_time(t)
        p = self._params
        return p.alpha + (math.log(p.s0) - p.alpha) * math.exp(-p.kappa_x * t)

    def variance_log_price(self, t: float) -> float:
        """The variance of X(t). It does not depend on rho.

        theta (1 - e^(-2 kappa_x t)) / (2 kappa_x) + (v0 - theta) e^(-2 kappa_x t) g(t)
        g(t) = (e^(d t) - 1) / d with d = 2 kappa_x - kappa_v, and g(t) = t if d = 0
        """
        check_time(t)
        p = self._params
        two_kx = 2.0 * p.kappa_x
        stationary_part = p.theta * -math.expm1(-two_kx * t) / two_kx
        return stationary_part + (p.v0 - p.theta) * self._start_weight(t)

    def _start_weight(self, t: float) -> float:
        """e^(-2 kappa_x t) g(t) = (e^(-kappa_v t) - e^(-2 kappa_x t)) / d, with no overflow.

        Each form multiplies by the smaller of the two exponentials, so no factor is
        larger than 1. Both forms stay accurate when d is near 0.
        """
        p = self._params
        d = 2.0 * p.kappa_x - p.kappa_v
        if d > 0.0:
            return math.exp(-p.kappa_v * t) * -math.expm1(-d * t) / d
        if d < 0.0:
            return math.exp(-2.0 * p.kappa_x * t) * math.expm1(d * t) / d
        return t * math.exp(-2.0 * p.kappa_x * t)

    def mean_v(self, t: float) -> float:
        """The mean of v(t): theta + (v0 - theta) e^(-kappa_v t)."""
        check_time(t)
        p = self._params
        return p.theta + (p.v0 - p.theta) * math.exp(-p.kappa_v * t)

    def variance_v(self, t: float) -> float:
        """The variance of v(t), the known CIR result.

        v0 sigma_v^2 (e^(-kappa_v t) - e^(-2 kappa_v t)) / kappa_v
        + theta sigma_v^2 (1 - e^(-kappa_v t))^2 / (2 kappa_v)
        """
        check_time(t)
        p = self._params
        decay = math.exp(-p.kappa_v * t)
        sigma_v2 = p.sigma_v**2
        start_part = p.v0 * sigma_v2 * (decay - decay * decay) / p.kappa_v
        return start_part + p.theta * sigma_v2 * math.expm1(-p.kappa_v * t) ** 2 / (2.0 * p.kappa_v)
