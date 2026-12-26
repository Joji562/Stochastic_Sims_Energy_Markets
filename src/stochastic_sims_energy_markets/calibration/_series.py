"""Shared checks of the time series that the spot calibrations get."""

import math

import numpy as np

from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError


def checked_series(values: FloatArray, *, name: str, min_length: int) -> FloatArray:
    """A float copy of `values`, after a check that it is 1-D, finite and long enough."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.shape[0] < min_length:
        raise InvalidParameterError(
            f"{name} must be 1-D with at least {min_length} values, got the shape {array.shape}"
        )
    if not bool(np.all(np.isfinite(array))):
        raise InvalidParameterError(f"{name} must have only finite values")
    return array.copy()


def check_positive(value: float, *, name: str) -> None:
    """Raise InvalidParameterError if `value` is not finite and > 0."""
    if not (math.isfinite(value) and value > 0.0):
        raise InvalidParameterError(f"{name} must be finite and > 0, got {value}")
