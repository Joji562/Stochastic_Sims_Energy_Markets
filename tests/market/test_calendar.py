import datetime as dt
from collections.abc import Callable

import numpy as np
import pytest

from stochastic_sims_energy_markets import market
from stochastic_sims_energy_markets.market.calendar import ContractCalendar, WtiCalendar
from stochastic_sims_energy_markets.simulation import InvalidParameterError


# spectra-scenario: futures-contract-calendar / Abstract calendar is refused
class _NoOverride(ContractCalendar):
    __slots__ = ()


@pytest.mark.parametrize("abstract_class", [ContractCalendar, _NoOverride])
def test_abstract_calendar_is_refused(abstract_class: Callable[[], object]) -> None:
    with pytest.raises(TypeError, match="abstract"):
        abstract_class()


# spectra-scenario: futures-contract-calendar / Known last trade dates
# spectra-scenario: futures-contract-calendar / Known last trade dates / WTI last trade dates
@pytest.mark.parametrize(
    ("year", "month", "expected"),
    [
        pytest.param(2019, 5, "2019-04-22", id="25th is a Thursday"),
        pytest.param(2019, 6, "2019-05-21", id="25th is a Saturday"),
        pytest.param(2019, 7, "2019-06-20", id="25th is a Tuesday"),
        pytest.param(2020, 1, "2019-12-20", id="holiday not known"),
        pytest.param(2024, 5, "2024-04-22", id="2024"),
    ],
)
def test_known_last_trade_dates(year: int, month: int, expected: str) -> None:
    assert WtiCalendar().last_trade_date(year, month) == dt.date.fromisoformat(expected)


def test_calendar_names_are_exported_from_the_market_package() -> None:
    assert market.ContractCalendar is ContractCalendar
    assert market.WtiCalendar is WtiCalendar


# spectra-scenario: futures-contract-calendar / Known times to maturity
# spectra-scenario: futures-contract-calendar / Known times to maturity / WTI times to maturity
@pytest.mark.parametrize(
    ("day", "contract", "expected"),
    [
        pytest.param("2019-05-15", 1, ((2019, 6), 0.016427105), id="c1 before expiry"),
        pytest.param("2019-05-15", 4, ((2019, 9), 0.265571526), id="c4"),
        pytest.param("2019-05-21", 1, ((2019, 6), 0.0), id="c1 on its last trade date"),
        pytest.param("2019-05-22", 1, ((2019, 7), 0.079397673), id="c1 after expiry"),
        pytest.param("2019-12-20", 4, ((2020, 4), 0.249144422), id="c4 across a year end"),
    ],
)
def test_known_times_to_maturity(
    day: str, contract: int, expected: tuple[tuple[int, int], float]
) -> None:
    delivery, tau = expected
    calendar = WtiCalendar()

    assert calendar.delivery_month(dt.date.fromisoformat(day), contract=contract) == delivery
    result = calendar.time_to_maturity(np.array([day], dtype="datetime64[D]"), contract=contract)
    np.testing.assert_allclose(result, [tau], rtol=0.0, atol=5e-10)


def test_time_to_maturity_of_many_dates() -> None:
    dates = np.array(["2019-05-15", "2019-05-21", "2019-05-22"], dtype="datetime64[D]")

    result = WtiCalendar().time_to_maturity(dates, contract=1)

    assert result.shape == (3,)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, [6 / 365.25, 0.0, 29 / 365.25])


# spectra-scenario: futures-contract-calendar / Invalid contract number
@pytest.mark.parametrize("contract", [0, -1, 1.5, True])
def test_invalid_contract_number(contract: int) -> None:
    calendar = WtiCalendar()
    dates = np.array(["2019-05-15"], dtype="datetime64[D]")

    with pytest.raises(InvalidParameterError, match="contract"):
        calendar.delivery_month(dt.date(2019, 5, 15), contract=contract)
    with pytest.raises(InvalidParameterError, match="contract"):
        calendar.time_to_maturity(dates, contract=contract)
