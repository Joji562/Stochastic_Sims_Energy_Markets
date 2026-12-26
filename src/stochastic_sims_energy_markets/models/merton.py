"""The Merton (1976) jump-diffusion model of a spot price.

The log price X = ln S is a Brownian motion with drift plus compound Poisson jumps:

    dX = (mu - sigma^2 / 2 - jump_intensity * k) dt + sigma dW + J dN
    N: Poisson process with intensity jump_intensity
    J ~ N(jump_mean, jump_std^2),    k = E[e^J] - 1 = e^(jump_mean + jump_std^2 / 2) - 1

The term jump_intensity * k is the jump compensator. With it, E[S(t)] = s0 e^(mu t), so
mu is the expected return of the spot price. The dynamics are the real-world dynamics.
"""

import math
import sys
from dataclasses import dataclass
from typing import override

import numpy as np

from stochastic_sims_energy_markets.models._validation import check_time
from stochastic_sims_energy_markets.simulation import (
    FloatArray,
    InvalidParameterError,
    StochasticProcess,
)

_POSITIVE_FIELDS = ("s0", "sigma")
_NON_NEGATIVE_FIELDS = ("jump_intensity", "jump_std")
_MAX_EXPONENT = math.log(sys.float_info.max)  # about 709.78: e^x overflows above this


@dataclass(frozen=True, slots=True, kw_only=True)
class MertonParams:
    """The parameters of the Merton jump-diffusion model.

    - s0: initial spot price, > 0
    - mu: expected return of the spot price, per year
    - sigma: volatility of the diffusion part, per square root of a year, > 0
    - jump_intensity: mean number of jumps per year, >= 0
    - jump_mean: mean of the log jump size J, can be negative
    - jump_std: standard deviation of the log jump size J, >= 0

    jump_mean + jump_std^2 / 2 must be at most ln(largest float), about 709.78, so
    that E[e^J] is a finite float.
    """

    s0: float
    mu: float
    sigma: float
    jump_intensity: float
    jump_mean: float
    jump_std: float

    def __post_init__(self) -> None:
        values = {
            "s0": self.s0,
            "mu": self.mu,
            "sigma": self.sigma,
            "jump_intensity": self.jump_intensity,
            "jump_mean": self.jump_mean,
            "jump_std": self.jump_std,
        }
        for name, value in values.items():
            if not math.isfinite(value):
                raise InvalidParameterError(f"{name} must be finite, got {value}")
        for name in _POSITIVE_FIELDS:
            if values[name] <= 0:
                raise InvalidParameterError(f"{name} must be > 0, got {values[name]}")
        for name in _NON_NEGATIVE_FIELDS:
            if values[name] < 0:
                raise InvalidParameterError(f"{name} must be >= 0, got {values[name]}")
        exponent = self.jump_mean + 0.5 * self.jump_std**2
        if exponent > _MAX_EXPONENT:
            raise InvalidParameterError(
                f"jump_mean + jump_std^2 / 2 must be <= {_MAX_EXPONENT:.2f} so that E[e^J] "
                f"is finite, got {exponent}"
            )

    @property
    def mean_relative_jump(self) -> float:
        """k = E[e^J] - 1 = e^(jump_mean + jump_std^2 / 2) - 1."""
        return math.expm1(self.jump_mean + 0.5 * self.jump_std**2)


class Merton(StochasticProcess):
    """The Merton jump-diffusion model. The state is the log price X, with 1 factor.

    The model has jumps (`has_jumps` is True), so the shared Euler step adds
    `jump_increment`. It also has an exact transition.
    """

    def __init__(self, params: MertonParams) -> None:
        self._params = params
        jump_compensator = params.jump_intensity * params.mean_relative_jump
        self._drift = params.mu - 0.5 * params.sigma**2 - jump_compensator

    @property
    def params(self) -> MertonParams:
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

    @property
    @override
    def has_jumps(self) -> bool:
        return True

    @override
    def initial_state(self) -> FloatArray:
        return np.array([math.log(self._params.s0)], dtype=np.float64)

    @override
    def drift(self, state: FloatArray, *, t: float) -> FloatArray:
        return np.full_like(state, self._drift)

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
        """Move X forward by `dt` with the exact transition.

        X(t+dt) = X(t) + drift dt + sigma sqrt(dt) Z + (sum of the jumps in the step)

        The drift and the diffusion are constant, so this is exact for all step sizes.
        """
        z = rng.standard_normal(state.shape)
        diffusion_part = self._drift * dt + self._params.sigma * math.sqrt(dt) * z
        return state + diffusion_part + self.jump_increment(state, t=t, dt=dt, rng=rng)

    @override
    def jump_increment(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        """The sum of the jumps in (t, t + dt] for each path, shape (n_paths, 1).

        n ~ Poisson(jump_intensity dt) and Z ~ N(0, 1) for each path. The sum of n
        independent N(jump_mean, jump_std^2) sizes is n jump_mean + jump_std sqrt(n) Z.
        """
        p = self._params
        n_paths = state.shape[0]
        counts = rng.poisson(p.jump_intensity * dt, size=(n_paths, 1)).astype(np.float64)
        z = rng.standard_normal((n_paths, 1))
        return counts * p.jump_mean + p.jump_std * np.sqrt(counts) * z

    def mean_log_price(self, t: float) -> float:
        """The mean of X(t): ln s0 + (drift + jump_intensity jump_mean) t."""
        check_time(t)
        p = self._params
        return math.log(p.s0) + (self._drift + p.jump_intensity * p.jump_mean) * t

    def variance_log_price(self, t: float) -> float:
        """The variance of X(t): (sigma^2 + jump_intensity (jump_mean^2 + jump_std^2)) t."""
        check_time(t)
        p = self._params
        return (p.sigma**2 + p.jump_intensity * (p.jump_mean**2 + p.jump_std**2)) * t

    def mean_price(self, t: float) -> float:
        """The mean of S(t): s0 e^(mu t), because the drift holds the jump compensator."""
        check_time(t)
        return self._params.s0 * math.exp(self._params.mu * t)
