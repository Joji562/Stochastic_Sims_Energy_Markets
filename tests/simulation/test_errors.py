import pytest

from stochastic_sims_energy_markets.simulation.errors import (
    ExactSolutionNotAvailableError,
    InvalidParameterError,
    SimulationError,
)


@pytest.mark.parametrize(
    ("error", "parents"),
    [
        (SimulationError, (Exception,)),
        (InvalidParameterError, (SimulationError, ValueError)),
        (ExactSolutionNotAvailableError, (SimulationError,)),
    ],
)
def test_error_hierarchy(error: type[Exception], parents: tuple[type[Exception], ...]) -> None:
    for parent in parents:
        assert issubclass(error, parent)


def test_invalid_parameter_error_is_caught_as_value_error() -> None:
    with pytest.raises(ValueError, match="kappa"):
        raise InvalidParameterError("kappa must be positive")
