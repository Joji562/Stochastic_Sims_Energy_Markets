"""Time grid of a simulation, in year fractions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from stochastic_sims_energy_markets.simulation.errors import InvalidParameterError

if TYPE_CHECKING:
    from stochastic_sims_energy_markets.simulation.process import FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class TimeGrid:
    """Simulation times in year fractions from the start of the simulation.

    The times start at exactly 0 and strictly increase. The steps can have
    different sizes. The grid keeps a read-only copy of the times.
    """

    times: FloatArray

    def __post_init__(self) -> None:
        times = np.array(self.times, dtype=np.float64)
        _validate_times(times)
        times.setflags(write=False)
        object.__setattr__(self, "times", times)

    @classmethod
    def uniform(cls, *, horizon: float, n_steps: int) -> TimeGrid:
        """Make a grid with `n_steps` equal steps from 0 to `horizon` years."""
        if not (math.isfinite(horizon) and horizon > 0):
            raise InvalidParameterError(f"horizon must be finite and > 0, got {horizon}")
        if n_steps < 1:
            raise InvalidParameterError(f"n_steps must be >= 1, got {n_steps}")
        return cls(np.linspace(0.0, horizon, n_steps + 1, dtype=np.float64))

    @property
    def n_steps(self) -> int:
        """The number of steps."""
        return self.times.size - 1

    @property
    def steps(self) -> FloatArray:
        """The time differences between consecutive times, shape (n_steps,)."""
        return np.diff(self.times)


def _validate_times(times: FloatArray) -> None:
    if times.ndim != 1:
        raise InvalidParameterError(f"times must be one-dimensional, got {times.ndim} dimensions")
    if times.size < 2:
        raise InvalidParameterError(f"times must have at least 2 values, got {times.size}")
    if not np.all(np.isfinite(times)):
        raise InvalidParameterError("times must be finite")
    if times[0] != 0.0:
        raise InvalidParameterError(f"times must start at 0, got {times[0]}")
    if not np.all(np.diff(times) > 0):
        raise InvalidParameterError("times must strictly increase")
