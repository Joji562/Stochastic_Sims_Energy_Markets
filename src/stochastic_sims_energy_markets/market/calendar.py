"""Futures contract calendars: the last trading day of each contract."""

import datetime as dt
from abc import ABC, abstractmethod
from typing import override

import numpy as np

from stochastic_sims_energy_markets.market._checks import check_whole_number
from stochastic_sims_energy_markets.market.panel import DateArray
from stochastic_sims_energy_markets.simulation import FloatArray

_DAYS_PER_YEAR = 365.25
_SATURDAY = 5
_ONE_DAY = dt.timedelta(days=1)


def _is_business_day(day: dt.date) -> bool:
    """True from Monday to Friday. Exchange holidays are not known."""
    return day.weekday() < _SATURDAY


def _business_days_before(day: dt.date, count: int) -> dt.date:
    """The date `count` business days before `day`."""
    result = day
    while count > 0:
        result -= _ONE_DAY
        if _is_business_day(result):
            count -= 1
    return result


def _previous_month(year: int, month: int) -> tuple[int, int]:
    return (year, month - 1) if month > 1 else (year - 1, 12)


def _add_months(year: int, month: int, count: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) + count
    return index // 12, index % 12 + 1


def _check_contract(contract: int) -> None:
    check_whole_number(contract, name="contract", low=1)


class ContractCalendar(ABC):
    """The last trading day of the futures contracts of one product.

    A subclass gives `last_trade_date` for a delivery month.
    """

    __slots__ = ()

    @abstractmethod
    def last_trade_date(self, year: int, month: int) -> dt.date:
        """The last trading day of the contract for delivery in `month` of `year`."""

    def delivery_month(self, day: dt.date, *, contract: int) -> tuple[int, int]:
        """The (year, month) of delivery of contract `contract` on `day`.

        Contract 1 is the earliest delivery month whose last trade date is on or after
        `day`, so on its last trade date a contract is still contract 1. Contract n is
        n - 1 months after contract 1.
        """
        _check_contract(contract)
        year, month = day.year, day.month
        while self.last_trade_date(year, month) < day:
            year, month = _add_months(year, month, 1)
        return _add_months(year, month, contract - 1)

    def time_to_maturity(self, dates: DateArray, *, contract: int) -> FloatArray:
        """The time to maturity of contract `contract` at each date, in years.

        The time is (last trade date - date) in days / 365.25.
        """
        _check_contract(contract)
        days = [
            (self.last_trade_date(*self.delivery_month(day, contract=contract)) - day).days
            for day in dates.astype(dt.date).tolist()
        ]
        return np.array(days, dtype=np.float64) / _DAYS_PER_YEAR


class WtiCalendar(ContractCalendar):
    """NYMEX WTI crude oil futures (CL).

    Trading stops 3 business days before the 25th of the month before the delivery
    month. If the 25th is not a business day, trading stops 4 business days before
    the 25th. Only Saturday and Sunday are non-business days here: exchange holidays
    are not known, so near a holiday a date can be 1 or 2 days later than the
    exchange date (for example 2019-12-20 for January 2020, but the exchange date was
    2019-12-19).
    """

    __slots__ = ()

    @override
    def last_trade_date(self, year: int, month: int) -> dt.date:
        before_year, before_month = _previous_month(year, month)
        the_25th = dt.date(before_year, before_month, 25)
        count = 3 if _is_business_day(the_25th) else 4
        return _business_days_before(the_25th, count)
