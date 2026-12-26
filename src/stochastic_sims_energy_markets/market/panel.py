"""A typed table of daily futures prices: one row per trading date, one column per series."""

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from stochastic_sims_energy_markets.market._checks import check_whole_number
from stochastic_sims_energy_markets.market.errors import InvalidDataError
from stochastic_sims_energy_markets.simulation import FloatArray

type DateArray = npt.NDArray[np.datetime64[dt.date]]

_DAY = np.dtype("datetime64[D]")
_EPOCH_WEEKDAY = 3  # 1970-01-01 is a Thursday; Monday is 0


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FuturesPanel:
    """Futures prices for each trading date and series. All the arrays are read-only.

    - series: the series ids, at least 1, not empty, not repeated
    - dates: (n_dates,), datetime64[D], at least 1 date, strictly increasing
    - prices: (n_dates, n_series), all finite and > 0
    """

    series: tuple[str, ...]
    dates: DateArray
    prices: FloatArray

    def __post_init__(self) -> None:
        _check_series(self.series)
        dates = _checked_dates(self.dates)
        prices = np.array(self.prices, dtype=np.float64)
        expected_shape = (dates.shape[0], len(self.series))
        if prices.shape != expected_shape:
            raise InvalidDataError(
                f"prices must have the shape {expected_shape}, got {prices.shape}"
            )
        if not (np.all(np.isfinite(prices)) and np.all(prices > 0.0)):
            raise InvalidDataError("all the prices must be finite and > 0")
        dates.setflags(write=False)
        prices.setflags(write=False)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "prices", prices)

    def column(self, series_id: str) -> FloatArray:
        """The prices of one series, shape (n_dates,)."""
        if series_id not in self.series:
            raise InvalidDataError(f"unknown series {series_id!r}, the series are {self.series}")
        return self.prices[:, self.series.index(series_id)]


def _check_series(series: tuple[str, ...]) -> None:
    if not series:
        raise InvalidDataError("a panel must have at least 1 series")
    if any(not series_id for series_id in series):
        raise InvalidDataError("a series id must not be empty")
    if len(set(series)) != len(series):
        raise InvalidDataError(f"the series ids must not repeat, got {series}")


def _checked_dates(dates: DateArray) -> DateArray:
    if dates.dtype != _DAY or dates.ndim != 1:
        raise InvalidDataError(f"dates must be a 1-D datetime64[D] array, got {dates.dtype}")
    if dates.shape[0] == 0:
        raise InvalidDataError("a panel must have at least 1 date")
    if np.any(np.diff(dates) <= np.timedelta64(0, "D")):
        raise InvalidDataError("the dates must be strictly increasing")
    return np.array(dates, copy=True)


def align_series(observations: Mapping[str, Sequence[tuple[dt.date, float]]]) -> FuturesPanel:
    """Make a panel from the observations of each series.

    The panel keeps only the dates on which every series has a value that is finite
    and > 0, in increasing order. The series keep the order of the mapping. For
    example, a negative price (WTI contract 1 on 2020-04-20) removes that date.
    """
    by_series = {
        series_id: _valid_values(series_id, rows) for series_id, rows in observations.items()
    }
    common = (
        set.intersection(*(set(values) for values in by_series.values())) if by_series else set()
    )
    if not common:
        raise InvalidDataError("no date has a valid price for every series")
    days = sorted(common)
    prices = [[by_series[series_id][day] for series_id in by_series] for day in days]
    return FuturesPanel(
        series=tuple(by_series),
        dates=np.array(days, dtype="datetime64[D]"),
        prices=np.array(prices, dtype=np.float64),
    )


def _valid_values(series_id: str, rows: Sequence[tuple[dt.date, float]]) -> dict[dt.date, float]:
    """The values of one series that are finite and > 0, by date."""
    values: dict[dt.date, float] = {}
    for day, value in rows:
        if day in values:
            raise InvalidDataError(f"series {series_id!r} has the date {day} more than 1 time")
        values[day] = value
    return {day: value for day, value in values.items() if math.isfinite(value) and value > 0.0}


def weekly(panel: FuturesPanel, *, weekday: int = 2) -> FuturesPanel:
    """Keep one date in each Monday-to-Sunday week.

    For each week, the kept date is the latest date whose weekday (0 = Monday) is at
    most `weekday`: the given weekday, or the previous trading day of the same week if
    the given day has no prices. A week with no such date is left out, because a later
    date of the week would look ahead.
    """
    check_whole_number(weekday, name="weekday (0 = Monday)", low=0, high=6)
    days = panel.dates.astype(np.int64) + _EPOCH_WEEKDAY
    candidates = np.flatnonzero(days % 7 <= weekday)
    if candidates.size == 0:
        raise InvalidDataError(f"no date is on or before weekday {weekday} in its week")
    weeks = days[candidates] // 7
    is_last_of_week = np.append(weeks[1:] != weeks[:-1], True)
    kept = candidates[is_last_of_week]
    return FuturesPanel(series=panel.series, dates=panel.dates[kept], prices=panel.prices[kept])
