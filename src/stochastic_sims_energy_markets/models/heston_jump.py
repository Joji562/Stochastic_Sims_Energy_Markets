"""The Heston stochastic volatility model with compound Poisson jumps in the log price.

The log price X = ln S has mean reversion and a CIR variance v, as in `Heston`, and
jumps from a `CompoundPoissonJumps`:

    dX = kappa_x * (alpha - X) dt + sqrt(v+) dW1 + J dN
    dv = kappa_v * (theta - v+) dt + sigma_v * sqrt(v+) dW2
    dW1 * dW2 = rho dt,    v+ = max(v, 0)
    N: Poisson process with intensity jumps.intensity, J: log jump size from jumps.sizes

The jumps go only into X, and they are independent of W1, W2 and v. The drift has no
jump compensator, so each jump decays at the rate kappa_x, and the long-run mean of X
is alpha + intensity * E[J] / kappa_x. The dynamics are the real-world dynamics. The
model has no exact transition: only the shared Euler step (full truncation) is
available.
"""

import math
from typing import override

import numpy as np

from stochastic_sims_energy_markets.models._validation import check_time
from stochastic_sims_energy_markets.models.heston import Heston, HestonParams
from stochastic_sims_energy_markets.models.jumps import CompoundPoissonJumps
from stochastic_sims_energy_markets.simulation import FloatArray, StochasticProcess


class HestonJump(StochasticProcess):
    """The Heston model with jumps. The state is [X, v], with 2 factors and 2 Brownian motions.

    The model holds a `Heston` object for the diffusion part, so `initial_state`, `drift`,
    `diffusion` and `price` are the Heston values. `jump_increment` adds the jumps to X
    only. All jump sizes are accepted, also with an infinite E[e^J], because the model
    does not use E[e^J].
    """

    def __init__(self, params: HestonParams, *, jumps: CompoundPoissonJumps) -> None:
        self._heston = Heston(params)
        self._jumps = jumps

    @property
    def params(self) -> HestonParams:
        """The Heston parameters."""
        return self._heston.params

    @property
    def jumps(self) -> CompoundPoissonJumps:
        """The compound Poisson jumps of the log price."""
        return self._jumps

    @property
    @override
    def n_factors(self) -> int:
        return 2

    @property
    @override
    def has_jumps(self) -> bool:
        return True

    @override
    def initial_state(self) -> FloatArray:
        return self._heston.initial_state()

    @override
    def drift(self, state: FloatArray, *, t: float) -> FloatArray:
        return self._heston.drift(state, t=t)

    @override
    def diffusion(self, state: FloatArray, *, t: float) -> FloatArray:
        return self._heston.diffusion(state, t=t)

    @override
    def price(self, state: FloatArray) -> FloatArray:
        return self._heston.price(state)

    @override
    def jump_increment(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        """The jumps in (t, t + dt], shape (n_paths, 2): the sums in X and 0.0 in v."""
        increment = np.zeros_like(state)
        increment[:, 0] = self._jumps.sum_in_step(n_paths=state.shape[0], dt=dt, rng=rng)
        return increment

    def mean_log_price(self, t: float) -> float:
        """The mean of X(t): the Heston mean plus the mean of the decayed jumps.

        Heston mean + intensity E[J] (1 - e^(-kappa_x t)) / kappa_x
        """
        check_time(t)
        kappa_x = self.params.kappa_x
        jump_rate = self._jumps.intensity * self._jumps.sizes.first_moment
        jump_part = jump_rate * -math.expm1(-kappa_x * t) / kappa_x
        return self._heston.mean_log_price(t) + jump_part

    def variance_log_price(self, t: float) -> float:
        """The variance of X(t): the Heston variance plus the variance of the decayed jumps.

        Heston variance + intensity E[J^2] (1 - e^(-2 kappa_x t)) / (2 kappa_x)
        The jumps are independent of the diffusion part, so the variances add.
        """
        check_time(t)
        two_kappa_x = 2.0 * self.params.kappa_x
        jump_rate = self._jumps.intensity * self._jumps.sizes.second_moment
        jump_part = jump_rate * -math.expm1(-two_kappa_x * t) / two_kappa_x
        return self._heston.variance_log_price(t) + jump_part

    def mean_v(self, t: float) -> float:
        """The mean of v(t), the Heston value: the jumps do not change v."""
        return self._heston.mean_v(t)

    def variance_v(self, t: float) -> float:
        """The variance of v(t), the Heston value: the jumps do not change v."""
        return self._heston.variance_v(t)
