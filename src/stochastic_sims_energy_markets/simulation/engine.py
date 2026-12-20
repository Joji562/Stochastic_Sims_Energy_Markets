"""The simulation engine: one time loop for all the stochastic process models."""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from stochastic_sims_energy_markets.simulation.errors import (
    ExactSolutionNotAvailableError,
    InvalidParameterError,
)
from stochastic_sims_energy_markets.simulation.process import FloatArray, StochasticProcess
from stochastic_sims_energy_markets.simulation.time_grid import TimeGrid


class Scheme(Enum):
    """The method that moves the state forward by one time step."""

    EXACT = "exact"
    EULER = "euler"


@dataclass(frozen=True, slots=True, eq=False)
class SimulationResult:
    """The simulated paths. All the arrays are read-only.

    - times: (n_steps + 1,), in year fractions
    - states: (n_paths, n_steps + 1, n_factors)
    - prices: (n_paths, n_steps + 1)
    """

    times: FloatArray
    states: FloatArray
    prices: FloatArray


def simulate(
    process: StochasticProcess,
    grid: TimeGrid,
    *,
    n_paths: int,
    scheme: Scheme,
    rng: np.random.Generator,
) -> SimulationResult:
    """Simulate `n_paths` paths of `process` on `grid` with `scheme`.

    The inputs are examined before the first step. Each step calculates all
    the paths together.
    """
    _check_inputs(process, n_paths=n_paths, scheme=scheme)
    step = process.exact_advance if scheme is Scheme.EXACT else process.euler_advance

    states = np.empty((n_paths, grid.n_steps + 1, process.n_factors), dtype=np.float64)
    prices = np.empty((n_paths, grid.n_steps + 1), dtype=np.float64)
    states[:, 0, :] = process.initial_state()
    prices[:, 0] = process.price(states[:, 0, :])
    steps = grid.steps
    for i in range(grid.n_steps):
        t = float(grid.times[i])
        dt = float(steps[i])
        states[:, i + 1, :] = step(states[:, i, :], t=t, dt=dt, rng=rng)
        prices[:, i + 1] = process.price(states[:, i + 1, :])

    states.setflags(write=False)
    prices.setflags(write=False)
    return SimulationResult(times=grid.times, states=states, prices=prices)


def _check_inputs(process: StochasticProcess, *, n_paths: int, scheme: Scheme) -> None:
    if n_paths < 1:
        raise InvalidParameterError(f"n_paths must be >= 1, got {n_paths}")
    if scheme is Scheme.EXACT and not process.has_exact_solution:
        raise ExactSolutionNotAvailableError(
            f"{type(process).__name__} has no exact solution: use Scheme.EULER"
        )
