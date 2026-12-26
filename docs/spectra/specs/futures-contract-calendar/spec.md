# futures-contract-calendar Specification

## Purpose

The futures contract calendar gives the last trading day of each futures contract and the time to maturity of contract n at each date. The calibration needs the time to maturity, because a data source such as EIA gives only the contract number.

## Requirements

### Requirement: Contract calendar interface

The system SHALL provide `ContractCalendar`, an abstract base class in `stochastic_sims_energy_markets.market` with the abstract method `last_trade_date(year, month)`, which returns the last trading day (a `datetime.date`) of the contract with that delivery month. It SHALL provide these concrete methods:

- `delivery_month(date, *, contract)` SHALL return the `(year, month)` of contract `contract`: contract 1 is the earliest delivery month whose last trade date is on or after `date`, and contract n is n − 1 months later.
- `time_to_maturity(dates, *, contract)` SHALL return, for each date of a `datetime64[D]` array, the number of days from the date to the last trade date of the contract, divided by 365.25, as a float array.

The system SHALL raise `InvalidParameterError` if `contract` is less than 1, and `TypeError` when a caller creates `ContractCalendar` or a subclass that does not override `last_trade_date`.

#### Scenario: Abstract calendar is refused

- **WHEN** a caller creates `ContractCalendar()`
- **THEN** the system raises `TypeError`

#### Scenario: Invalid contract number

- **WHEN** `delivery_month` or `time_to_maturity` of a `WtiCalendar` is called with `contract=0`
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: 01-add-eia-futures-loader
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/external/eia.py
  - src/stochastic_sims_energy_markets/market/__init__.py
  - src/stochastic_sims_energy_markets/market/calendar.py
  - src/stochastic_sims_energy_markets/market/errors.py
  - src/stochastic_sims_energy_markets/market/panel.py
  - tests/data/eia_wti_2019_05.json
  - tests/external/__init__.py
  - tests/market/__init__.py
tests:
  - tests/external/test_eia.py
  - tests/market/test_calendar.py
  - tests/market/test_panel.py
-->

---
### Requirement: NYMEX WTI last trade date

The system SHALL provide `WtiCalendar`, a `ContractCalendar` for NYMEX WTI crude oil futures. For the delivery month M, `last_trade_date` SHALL start from the 25th of month M − 1. If that day is a business day, it SHALL return the date 3 business days before it, else the date 4 business days before it. Saturday and Sunday SHALL be the only non-business days, so a result can be 1 or 2 days later than the exchange date near a holiday.

#### Scenario: Known last trade dates

- **WHEN** `last_trade_date` of a `WtiCalendar` is called for the delivery months in the example
- **THEN** the results agree with the example

##### Example: WTI last trade dates

| Delivery month | Last trade date | Notes |
| -------------- | --------------- | ----- |
| 2019-05 | 2019-04-22 | the 25th is a Thursday |
| 2019-06 | 2019-05-21 | the 25th is a Saturday, so 4 business days |
| 2019-07 | 2019-06-20 | the 25th is a Tuesday |
| 2020-01 | 2019-12-20 | the exchange date is 2019-12-19 (holiday on 25 December) |
| 2024-05 | 2024-04-22 | the 25th is a Thursday |


<!-- @trace
source: 01-add-eia-futures-loader
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/external/eia.py
  - src/stochastic_sims_energy_markets/market/__init__.py
  - src/stochastic_sims_energy_markets/market/calendar.py
  - src/stochastic_sims_energy_markets/market/errors.py
  - src/stochastic_sims_energy_markets/market/panel.py
  - tests/data/eia_wti_2019_05.json
  - tests/external/__init__.py
  - tests/market/__init__.py
tests:
  - tests/external/test_eia.py
  - tests/market/test_calendar.py
  - tests/market/test_panel.py
-->

---
### Requirement: Time to maturity of a contract

`delivery_month` and `time_to_maturity` of a `WtiCalendar` SHALL use the WTI last trade dates. On its last trade date, a contract SHALL still be contract 1, with a time to maturity of 0.0.

#### Scenario: Known times to maturity

- **WHEN** `delivery_month` and `time_to_maturity` of a `WtiCalendar` are calculated for the dates and contracts in the example
- **THEN** the results agree with the example, the times to 9 decimal places

##### Example: WTI times to maturity

| Date | Contract | Delivery month | Time to maturity |
| ---- | -------- | -------------- | ---------------- |
| 2019-05-15 | 1 | 2019-06 | 0.016427105 |
| 2019-05-15 | 4 | 2019-09 | 0.265571526 |
| 2019-05-21 | 1 | 2019-06 | 0.000000000 |
| 2019-05-22 | 1 | 2019-07 | 0.079397673 |
| 2019-12-20 | 4 | 2020-04 | 0.249144422 |

<!-- @trace
source: 01-add-eia-futures-loader
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/external/eia.py
  - src/stochastic_sims_energy_markets/market/__init__.py
  - src/stochastic_sims_energy_markets/market/calendar.py
  - src/stochastic_sims_energy_markets/market/errors.py
  - src/stochastic_sims_energy_markets/market/panel.py
  - tests/data/eia_wti_2019_05.json
  - tests/external/__init__.py
  - tests/market/__init__.py
tests:
  - tests/external/test_eia.py
  - tests/market/test_calendar.py
  - tests/market/test_panel.py
-->