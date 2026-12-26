"""Small fake processes for the tests of the simulation engine."""

from typing import override

import numpy as np

from stochastic_sims_energy_markets.simulation.process import FloatArray, StochasticProcess


class ZeroProcess(StochasticProcess):
    """A process with zero drift and zero diffusion. It overrides no defaults."""

    def __init__(self, *, n_factors: int) -> None:
        self._n_factors = n_factors

    @property
    @override
    def n_factors(self) -> int:
        return self._n_factors

    @override
    def initial_state(self) -> FloatArray:
        return np.zeros(self._n_factors)

    @override
    def drift(self, state: FloatArray, *, t: float) -> FloatArray:
        return np.zeros_like(state)

    @override
    def diffusion(self, state: FloatArray, *, t: float) -> FloatArray:
        return np.zeros((state.shape[0], self._n_factors, self.n_brownian))

    @override
    def price(self, state: FloatArray) -> FloatArray:
        return state[:, 0].copy()


class LinearProcess(StochasticProcess):
    """A process with a constant drift vector and a constant diffusion matrix.

    `drift` has the shape (n_factors,). `diffusion` has the shape
    (n_factors, n_brownian). The same values apply to all the paths.
    """

    def __init__(self, *, x0: FloatArray, drift: FloatArray, diffusion: FloatArray) -> None:
        self._x0 = x0
        self._drift = drift
        self._diffusion = diffusion

    @property
    @override
    def n_factors(self) -> int:
        return self._x0.size

    @property
    @override
    def n_brownian(self) -> int:
        return int(self._diffusion.shape[1])

    @override
    def initial_state(self) -> FloatArray:
        return self._x0.copy()

    @override
    def drift(self, state: FloatArray, *, t: float) -> FloatArray:
        return np.broadcast_to(self._drift, state.shape).copy()

    @override
    def diffusion(self, state: FloatArray, *, t: float) -> FloatArray:
        return np.broadcast_to(self._diffusion, (state.shape[0], *self._diffusion.shape)).copy()

    @override
    def price(self, state: FloatArray) -> FloatArray:
        return state[:, 0].copy()


class SpyProcess(ZeroProcess):
    """A zero process that counts the calls of its step methods.

    `has_exact_solution` stays False, but `exact_advance` is overridden, so a
    test can find out if the engine calls it.
    """

    def __init__(self) -> None:
        super().__init__(n_factors=1)
        self.drift_calls = 0
        self.exact_calls = 0

    @override
    def drift(self, state: FloatArray, *, t: float) -> FloatArray:
        self.drift_calls += 1
        return super().drift(state, t=t)

    @override
    def exact_advance(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        self.exact_calls += 1
        return state


class ClockProcess(ZeroProcess):
    """A process with an exact step that adds `dt` and records each `t`."""

    def __init__(self) -> None:
        super().__init__(n_factors=1)
        self.times_seen: list[float] = []

    @property
    @override
    def has_exact_solution(self) -> bool:
        return True

    @override
    def exact_advance(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        self.times_seen.append(t)
        return state + dt


class JumpProcess(LinearProcess):
    """A one-factor linear process with a jump increment of 0.25 for each path.

    It records the `dt` of each call of `jump_increment`.
    """

    def __init__(self, *, drift: float) -> None:
        super().__init__(x0=np.zeros(1), drift=np.array([drift]), diffusion=np.array([[0.0]]))
        self.jump_dts: list[float] = []

    @property
    @override
    def has_jumps(self) -> bool:
        return True

    @override
    def jump_increment(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        self.jump_dts.append(dt)
        return np.full_like(state, 0.25)
