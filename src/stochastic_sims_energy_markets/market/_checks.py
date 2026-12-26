"""Shared checks of the market package."""

from stochastic_sims_energy_markets.simulation import InvalidParameterError


def check_whole_number(value: object, *, name: str, low: int, high: int | None = None) -> None:
    """Raise InvalidParameterError if `value` is not a whole number from `low` to `high`.

    A bool is not a whole number here. `high` None means no upper limit.
    """
    in_range = (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= low
        and (high is None or value <= high)
    )
    if not in_range:
        upper = "" if high is None else f" to {high}"
        raise InvalidParameterError(
            f"{name} must be a whole number from {low}{upper}, got {value!r}"
        )
