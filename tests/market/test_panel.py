import datetime as dt

import numpy as np
import pytest

from stochastic_sims_energy_markets import market
from stochastic_sims_energy_markets.market.errors import InvalidDataError
from stochastic_sims_energy_markets.market.panel import (
    DateArray,
    FuturesPanel,
    align_series,
    weekly,
)
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError


def _dates(*values: str) -> DateArray:
    return np.array(values, dtype="datetime64[D]")


def _valid_parts() -> tuple[tuple[str, ...], DateArray, FloatArray]:
    prices = np.array([[60.0, 61.0], [62.0, 63.0]])
    return ("A", "B"), _dates("2019-05-01", "2019-05-02"), prices


# spectra-scenario: futures-panel / Valid panel
def test_valid_panel() -> None:
    series, dates, prices = _valid_parts()

    panel = FuturesPanel(series=series, dates=dates, prices=prices)
    prices[0, 0] = 99.0
    dates[0] = np.datetime64("2000-01-01")

    np.testing.assert_array_equal(panel.column("B"), [61.0, 63.0])
    assert panel.prices[0, 0] == 60.0
    assert panel.dates[0] == np.datetime64("2019-05-01")
    with pytest.raises(ValueError, match="read-only"):
        panel.prices[0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        panel.dates[0] = np.datetime64("2000-01-01")


_SERIES = ("A", "B")
_DATES = ("2019-05-01", "2019-05-02")
_PRICES = [[60.0, 61.0], [62.0, 63.0]]


# spectra-scenario: futures-panel / Invalid panel
# spectra-scenario: futures-panel / Invalid panel / bad panels
@pytest.mark.parametrize(
    ("series", "dates", "prices"),
    [
        pytest.param(_SERIES, _dates("2019-05-02", "2019-05-01"), _PRICES, id="dates decreasing"),
        pytest.param(_SERIES, _dates("2019-05-01", "2019-05-01"), _PRICES, id="dates repeated"),
        pytest.param(_SERIES, _dates(*_DATES), [[60.0, np.nan], [62.0, 63.0]], id="price nan"),
        pytest.param(_SERIES, _dates(*_DATES), [[60.0, 0.0], [62.0, 63.0]], id="price 0"),
        pytest.param(_SERIES, _dates(*_DATES), np.ones((2, 3)).tolist(), id="wrong shape"),
        pytest.param(("A", "A"), _dates(*_DATES), _PRICES, id="repeated id"),
        pytest.param((), _dates(*_DATES), [[], []], id="no series"),
        pytest.param(("A", ""), _dates(*_DATES), _PRICES, id="empty id"),
        pytest.param(_SERIES, _dates(), np.ones((0, 2)).tolist(), id="no dates"),
        pytest.param(
            _SERIES, np.array(list(_DATES), dtype="datetime64[s]"), _PRICES, id="unit not day"
        ),
    ],
)
def test_invalid_panel(
    series: tuple[str, ...], dates: DateArray, prices: list[list[float]]
) -> None:
    with pytest.raises(InvalidDataError):
        FuturesPanel(series=series, dates=dates, prices=np.array(prices, dtype=np.float64))


# spectra-scenario: futures-panel / Unknown column
def test_unknown_column() -> None:
    series, dates, prices = _valid_parts()

    with pytest.raises(InvalidDataError, match="C"):
        FuturesPanel(series=series, dates=dates, prices=prices).column("C")


def _day(text: str) -> dt.date:
    return dt.date.fromisoformat(text)


# spectra-scenario: futures-panel / Incomplete and negative rows are removed
def test_incomplete_and_negative_rows_are_removed() -> None:
    panel = align_series(
        {
            "A": [
                (_day("2019-05-01"), 60.0),
                (_day("2019-05-02"), 61.0),
                (_day("2019-05-03"), 62.0),
            ],
            "B": [(_day("2019-05-03"), -1.0), (_day("2019-05-02"), 71.0)],
        }
    )

    assert panel.series == ("A", "B")
    np.testing.assert_array_equal(panel.dates, _dates("2019-05-02"))
    np.testing.assert_array_equal(panel.prices, [[61.0, 71.0]])


def test_alignment_sorts_dates_and_drops_non_finite_values() -> None:
    panel = align_series(
        {
            "A": [
                (_day("2019-05-03"), 62.0),
                (_day("2019-05-01"), 60.0),
                (_day("2019-05-02"), 1.0),
            ],
            "B": [
                (_day("2019-05-01"), 70.0),
                (_day("2019-05-03"), 72.0),
                (_day("2019-05-02"), np.inf),
            ],
        }
    )

    np.testing.assert_array_equal(panel.dates, _dates("2019-05-01", "2019-05-03"))
    np.testing.assert_array_equal(panel.prices, [[60.0, 70.0], [62.0, 72.0]])


# spectra-scenario: futures-panel / No date left
def test_no_date_left() -> None:
    with pytest.raises(InvalidDataError, match="no date"):
        align_series({"A": [(_day("2019-05-01"), 60.0)], "B": [(_day("2019-05-02"), 70.0)]})


# spectra-scenario: futures-panel / Repeated date in a series
def test_repeated_date_in_a_series() -> None:
    with pytest.raises(InvalidDataError, match="A"):
        align_series({"A": [(_day("2019-05-01"), 60.0), (_day("2019-05-01"), 61.0)]})


def _panel_on(days: list[str]) -> FuturesPanel:
    prices = np.arange(1.0, len(days) + 1.0)[:, np.newaxis]
    return FuturesPanel(series=("A",), dates=_dates(*days), prices=prices)


_MAY_WEEK = ["2019-05-13", "2019-05-14", "2019-05-15", "2019-05-16", "2019-05-17"]
_CHRISTMAS_WEEK = ["2019-12-23", "2019-12-24", "2019-12-26", "2019-12-27"]


# spectra-scenario: futures-panel / One date per week
# spectra-scenario: futures-panel / One date per week / weekly dates
@pytest.mark.parametrize(
    ("days", "weekday", "kept"),
    [
        pytest.param(_MAY_WEEK, 2, ["2019-05-15"], id="the Wednesday"),
        pytest.param(_CHRISTMAS_WEEK, 2, ["2019-12-24"], id="no Wednesday, the Tuesday"),
        pytest.param(_MAY_WEEK + _CHRISTMAS_WEEK, 4, ["2019-05-17", "2019-12-27"], id="Fridays"),
    ],
)
def test_one_date_per_week(days: list[str], weekday: int, kept: list[str]) -> None:
    panel = _panel_on(days)

    sampled = weekly(panel, weekday=weekday)

    np.testing.assert_array_equal(sampled.dates, _dates(*kept))
    expected_rows = [days.index(day) for day in kept]
    np.testing.assert_array_equal(sampled.prices, panel.prices[expected_rows])
    assert sampled.series == panel.series


# spectra-scenario: futures-panel / One date per week
# spectra-scenario: futures-panel / One date per week / weekly dates
def test_week_with_no_date_before_the_weekday_is_left_out() -> None:
    with pytest.raises(InvalidDataError, match="no date"):
        weekly(_panel_on(["2020-01-02", "2020-01-03"]))

    sampled = weekly(_panel_on([*_MAY_WEEK, "2020-01-02", "2020-01-03"]))

    np.testing.assert_array_equal(sampled.dates, _dates("2019-05-15"))


def test_weekly_default_is_wednesday() -> None:
    np.testing.assert_array_equal(weekly(_panel_on(_MAY_WEEK)).dates, _dates("2019-05-15"))


# spectra-scenario: futures-panel / Invalid weekday
@pytest.mark.parametrize("weekday", [-1, 7, 1.5, True])
def test_invalid_weekday(weekday: int) -> None:
    with pytest.raises(InvalidParameterError, match="weekday"):
        weekly(_panel_on(_MAY_WEEK), weekday=weekday)


def test_panel_names_are_exported_from_the_market_package() -> None:
    assert market.FuturesPanel is FuturesPanel
    assert market.align_series is align_series
    assert market.weekly is weekly
    assert market.InvalidDataError is InvalidDataError
