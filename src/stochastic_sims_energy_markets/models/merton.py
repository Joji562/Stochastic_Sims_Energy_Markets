"""The Merton (1976) jump-diffusion model of a spot price.

The log price X = ln S is a Brownian motion with drift plus compound Poisson jumps:

    dX = (mu - sigma^2 / 2 - intensity * k) dt + sigma dW + J dN
    N: Poisson process with intensity jumps.intensity
    J: log jump size with the distribution jumps.sizes,    k = E[e^J] - 1

The term intensity * k is the jump compensator. With it, E[S(t)] = s0 e^(mu t), so mu
is the expected return of the spot price. The dynamics are the real-world dynamics.
"""

import math
from dataclasses import dataclass
from typing import override

import numpy as np

from stochastic_sims_energy_markets.models._validation import check_time
from stochastic_sims_energy_markets.models.jumps import CompoundPoissonJumps
from stochastic_sims_energy_markets.simulation import (
    FloatArray,
    InvalidParameterError,
    StochasticProcess,
)

_POSITIVE_FIELDS = ("s0", "sigma")


@dataclass(frozen=True, slots=True, kw_only=True)
class MertonParams:
    """The diffusion parameters of the Merton jump-diffusion model.

    - s0: initial spot price, > 0
    - mu: expected return of the spot price, per year
    - sigma: volatility of the diffusion part, per square root of a year, > 0

    The jumps are not here: `Merton` takes them as a `CompoundPoissonJumps`.
    """

    s0: float
    mu: float
    sigma: float

    def __post_init__(self) -> None:
        values = {"s0": self.s0, "mu": self.mu, "sigma": self.sigma}
        for name, value in values.items():
            if not math.isfinite(value):
                raise InvalidParameterError(f"{name} must be finite, got {value}")
        for name in _POSITIVE_FIELDS:
            if values[name] <= 0:
                raise InvalidParameterError(f"{name} must be > 0, got {values[name]}")


class Merton(StochasticProcess):
    """The Merton jump-diffusion model. The state is the log price X, with 1 factor.

    The model has jumps (`has_jumps` is True), so the shared Euler step adds
    `jump_increment`. It also has an exact transition. The compensator needs E[e^J],
    so the constructor rejects jump sizes whose `exp_moment` is not finite.
    """

    def __init__(self, params: MertonParams, *, jumps: CompoundPoissonJumps) -> None:
        exp_moment = jumps.sizes.exp_moment
        if not math.isfinite(exp_moment):
            raise InvalidParameterError(
                "the jump sizes must have a finite E[e^J] for the Merton compensator, "
                f"got {exp_moment}"
            )
        self._params = params
        self._jumps = jumps
        jump_compensator = jumps.intensity * (exp_moment - 1.0)
        self._drift = params.mu - 0.5 * params.sigma**2 - jump_compensator

    @property
    def params(self) -> MertonParams:
        """The diffusion parameters."""
        return self._params

    @property
    def jumps(self) -> CompoundPoissonJumps:
        """The compound Poisson jumps."""
        return self._jumps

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
        """The sum of the jumps in (t, t + dt] for each path, shape (n_paths, 1)."""
        sums = self._jumps.sum_in_step(n_paths=state.shape[0], dt=dt, rng=rng)
        return sums[:, np.newaxis]

    def mean_log_price(self, t: float) -> float:
        """The mean of X(t): ln s0 + (drift + intensity E[J]) t."""
        check_time(t)
        jump_mean = self._jumps.intensity * self._jumps.sizes.first_moment
        return math.log(self._params.s0) + (self._drift + jump_mean) * t

    def variance_log_price(self, t: float) -> float:
        """The variance of X(t): (sigma^2 + intensity E[J^2]) t."""
        check_time(t)
        jump_variance = self._jumps.intensity * self._jumps.sizes.second_moment
        return (self._params.sigma**2 + jump_variance) * t

    def mean_price(self, t: float) -> float:
        """The mean of S(t): s0 e^(mu t), because the drift holds the jump compensator."""
        check_time(t)
        return self._params.s0 * math.exp(self._params.mu * t)
