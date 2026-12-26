"""The abstract interface of a stochastic process model."""

import math
from abc import ABC, abstractmethod
from typing import final

import numpy as np
import numpy.typing as npt

from stochastic_sims_energy_markets.simulation.errors import ExactSolutionNotAvailableError

type FloatArray = npt.NDArray[np.float64]


class StochasticProcess(ABC):
    """A stochastic process model that the simulation engine can simulate.

    Array shapes:

    - state: (n_paths, n_factors)
    - initial state: (n_factors,)
    - drift: (n_paths, n_factors)
    - diffusion: (n_paths, n_factors, n_brownian)
    - price: (n_paths,)

    A model with an exact transition overrides `exact_advance` and sets
    `has_exact_solution` to True. A model with jumps overrides `jump_increment`
    and sets `has_jumps` to True.
    """

    @property
    @abstractmethod
    def n_factors(self) -> int:
        """The number of state variables."""

    @property
    def n_brownian(self) -> int:
        """The number of independent Brownian motions. The default is `n_factors`."""
        return self.n_factors

    @property
    def has_exact_solution(self) -> bool:
        """True if `exact_advance` gives the exact transition of the process."""
        return False

    @property
    def has_jumps(self) -> bool:
        """True if `jump_increment` adds jumps. A model with jumps overrides both."""
        return False

    @abstractmethod
    def initial_state(self) -> FloatArray:
        """The state at time 0, shape (n_factors,)."""

    @abstractmethod
    def drift(self, state: FloatArray, *, t: float) -> FloatArray:
        """The drift at time `t`, shape (n_paths, n_factors)."""

    @abstractmethod
    def diffusion(self, state: FloatArray, *, t: float) -> FloatArray:
        """The diffusion matrix at time `t`, shape (n_paths, n_factors, n_brownian)."""

    @abstractmethod
    def price(self, state: FloatArray) -> FloatArray:
        """The price for each path, shape (n_paths,)."""

    def exact_advance(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        """Move the state forward by `dt` with the exact transition.

        The default raises ExactSolutionNotAvailableError. A model with an
        exact transition overrides this method.
        """
        raise ExactSolutionNotAvailableError(f"{type(self).__name__} has no exact solution")

    def jump_increment(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        """The change of the state from the jumps in (t, t + dt], shape (n_paths, n_factors).

        The default returns zeros and draws no random numbers from `rng`. A model
        with jumps overrides this method and sets `has_jumps` to True.
        """
        return np.zeros_like(state)

    @final
    def euler_advance(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        """Move the state forward by `dt` with one Euler step.

        new state = state + drift * dt + diffusion @ dW, for each path, where
        dW = sqrt(dt) * Z and Z has independent standard normal values with
        the shape (n_paths, n_brownian). If `has_jumps` is True, the step also
        adds `jump_increment`, which draws its random numbers after Z. A model
        with no jumps draws only Z. Models must not override this method.
        """
        n_paths = state.shape[0]
        dw = math.sqrt(dt) * rng.standard_normal((n_paths, self.n_brownian))
        noise = (self.diffusion(state, t=t) @ dw[:, :, np.newaxis])[:, :, 0]
        advanced = state + self.drift(state, t=t) * dt + noise
        if self.has_jumps:
            advanced += self.jump_increment(state, t=t, dt=dt, rng=rng)
        return advanced
