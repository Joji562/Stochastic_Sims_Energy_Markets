"""The observations of a calibration: times, log futures prices and times to maturity."""

from dataclasses import dataclass
from typing import Self

import numpy as np

from stochastic_sims_energy_markets.market import ContractCalendar, FuturesPanel, InvalidDataError
from stochastic_sims_energy_markets.market.panel import DateArray
from stochastic_sims_energy_markets.simulation import FloatArray

_DAYS_PER_YEAR = 365.25


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CalibrationData:
    """The data of a calibration. All the arrays are read-only.

    - dates: (n,), datetime64[D]
    - times: (n,), years from the first date: starts at 0, strictly increasing
    - log_prices: (n, m), the natural log of the futures prices, finite
    - maturities: (n, m), the time to maturity of each price in years, finite and >= 0
    """

    dates: DateArray
    times: FloatArray
    log_prices: FloatArray
    maturities: FloatArray

    def __post_init__(self) -> None:
        times = np.array(self.times, dtype=np.float64)
        log_prices = np.array(self.log_prices, dtype=np.float64)
        maturities = np.array(self.maturities, dtype=np.float64)
        dates = np.array(self.dates, copy=True)
        _check_shapes(dates=dates, times=times, log_prices=log_prices, maturities=maturities)
        _check_values(times, log_prices, maturities)
        for name, array in (
            ("dates", dates),
            ("times", times),
            ("log_prices", log_prices),
            ("maturities", maturities),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @classmethod
    def from_panel(cls, panel: FuturesPanel, calendar: ContractCalendar) -> Self:
        """The data of a panel whose columns are contracts 1 to m, in this order.

        times = (date - first date) in days / 365.25, log_prices = ln(prices), and
        column j of maturities is calendar.time_to_maturity(dates, contract=j + 1).
        """
        days = (panel.dates - panel.dates[0]).astype(np.int64)
        maturities = np.column_stack(
            [
                calendar.time_to_maturity(panel.dates, contract=j + 1)
                for j in range(len(panel.series))
            ]
        )
        return cls(
            dates=panel.dates,
            times=days / _DAYS_PER_YEAR,
            log_prices=np.log(panel.prices),
            maturities=maturities,
        )

    @property
    def n_contracts(self) -> int:
        """The number of prices at each date (m)."""
        return int(self.log_prices.shape[1])


def _check_shapes(
    *, dates: DateArray, times: FloatArray, log_prices: FloatArray, maturities: FloatArray
) -> None:
    n = dates.shape[0]
    if dates.ndim != 1 or times.shape != (n,) or n == 0:
        raise InvalidDataError("dates and times must be 1-D with the same length, at least 1")
    if log_prices.ndim != 2 or log_prices.shape[0] != n or log_prices.shape[1] == 0:
        raise InvalidDataError(f"log_prices must have the shape ({n}, m) with m >= 1")
    if maturities.shape != log_prices.shape:
        raise InvalidDataError("maturities must have the same shape as log_prices")


def _check_values(times: FloatArray, log_prices: FloatArray, maturities: FloatArray) -> None:
    if times[0] != 0.0 or np.any(np.diff(times) <= 0.0):
        raise InvalidDataError("the times must start at 0 and increase strictly")
    if not np.all(np.isfinite(log_prices)):
        raise InvalidDataError("all the log prices must be finite")
    if not (np.all(np.isfinite(maturities)) and np.all(maturities >= 0.0)):
        raise InvalidDataError("all the maturities must be finite and >= 0")
