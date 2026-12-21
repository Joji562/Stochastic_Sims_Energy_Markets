"""Checks that more than one model uses."""

import math

from stochastic_sims_energy_markets.simulation import InvalidParameterError


def check_time(t: float) -> None:
    """Raise InvalidParameterError if `t` is not finite or is less than 0."""
    if not (math.isfinite(t) and t >= 0):
        raise InvalidParameterError(f"t must be finite and >= 0, got {t}")
