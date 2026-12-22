import pytest

from stochastic_sims_energy_markets.models._validation import check_time
from stochastic_sims_energy_markets.simulation import InvalidParameterError


@pytest.mark.parametrize("t", [-1.0, float("nan"), float("inf")])
def test_check_time_rejects_an_invalid_time(t: float) -> None:
    with pytest.raises(InvalidParameterError, match="t must be finite and >= 0"):
        check_time(t)


@pytest.mark.parametrize("t", [0.0, 1.0])
def test_check_time_accepts_a_valid_time(t: float) -> None:
    check_time(t)


def test_check_time_names_the_given_argument() -> None:
    with pytest.raises(InvalidParameterError, match=r"^tau must be finite and >= 0"):
        check_time(-1.0, name="tau")
