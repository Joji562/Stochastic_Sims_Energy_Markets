"""The mean-reverting jump diffusion model of a spot price.

The log price X = ln S reverts to a level and has compound Poisson jumps:

    dX = kappa * (alpha - X) dt + sigma dW + J dN
    N: Poisson process with intensity jumps.intensity, J: log jump size from jumps.sizes

This is the Merton model with mean reversion. The drift has no jump compensator, because
alpha is a level and not an expected return. So each jump decays at the rate kappa, and
the long-run mean of X is alpha + intensity * E[J] / kappa. The dynamics are the
real-world dynamics. Only the shared Euler step is available: a jump inside a step
cannot decay in that step, because the jump sizes give only the sum of a step.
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

_POSITIVE_FIELDS = ("s0", "kappa", "sigma")


@dataclass(frozen=True, slots=True, kw_only=True)
class MeanRevertingJumpParams:
    """The diffusion parameters of the mean-reverting jump model.

    - s0: initial spot price, > 0
    - kappa: speed of reversion of X, per year, > 0
    - alpha: level of the diffusion part of X = ln S
    - sigma: volatility of the diffusion part, per square root of a year, > 0

    The jumps are not here: `MeanRevertingJump` takes them as a `CompoundPoissonJumps`.
    """

    s0: float
    kappa: float
    alpha: float
    sigma: float

    def __post_init__(self) -> None:
        values = {"s0": self.s0, "kappa": self.kappa, "alpha": self.alpha, "sigma": self.sigma}
        for name, value in values.items():
            if not math.isfinite(value):
                raise InvalidParameterError(f"{name} must be finite, got {value}")
        for name in _POSITIVE_FIELDS:
            if values[name] <= 0:
                raise InvalidParameterError(f"{name} must be > 0, got {values[name]}")


class MeanRevertingJump(StochasticProcess):
    """The mean-reverting jump model. The state is the log price X, with 1 factor.

    The model has jumps (`has_jumps` is True), so the shared Euler step adds
    `jump_increment`. All jump sizes are accepted, also with an infinite E[e^J],
    because the model does not use E[e^J].
    """

    def __init__(self, params: MeanRevertingJumpParams, *, jumps: CompoundPoissonJumps) -> None:
        self._params = params
        self._jumps = jumps

    @property
    def params(self) -> MeanRevertingJumpParams:
        """The diffusion parameters."""
        return self._params

    @property
    def jumps(self) -> CompoundPoissonJumps:
        """The compound Poisson jumps of the log price."""
        return self._jumps

    @property
    @override
    def n_factors(self) -> int:
        return 1

    @property
    @override
    def has_jumps(self) -> bool:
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
    def jump_increment(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        """The sum of the jumps in (t, t + dt] for each path, shape (n_paths, 1)."""
        sums = self._jumps.sum_in_step(n_paths=state.shape[0], dt=dt, rng=rng)
        return sums[:, np.newaxis]

    def mean_log_price(self, t: float) -> float:
        """The mean of X(t).

        ln(s0) e^(-kappa t) + (alpha + intensity E[J] / kappa) (1 - e^(-kappa t))
        """
        check_time(t)
        kappa = self._params.kappa
        level = self._params.alpha + self._jumps.intensity * self._jumps.sizes.first_moment / kappa
        decay = math.exp(-kappa * t)
        return math.log(self._params.s0) * decay + level * -math.expm1(-kappa * t)

    def variance_log_price(self, t: float) -> float:
        """The variance of X(t): (sigma^2 + intensity E[J^2]) (1 - e^(-2 kappa t)) / (2 kappa).

        The jumps are independent of the diffusion part, so the variances add.
        """
        check_time(t)
        two_kappa = 2.0 * self._params.kappa
        rate = self._params.sigma**2 + self._jumps.intensity * self._jumps.sizes.second_moment
        return rate * -math.expm1(-two_kappa * t) / two_kappa
