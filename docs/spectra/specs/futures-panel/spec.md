# futures-panel Specification

## Purpose

The futures panel is a typed, validated table of daily futures prices: one row for each trading date and one column for each series. It aligns the series of a data source, and it samples the dates weekly, so that a calibration can use the prices directly.

## Requirements

### Requirement: Validated futures panel

The system SHALL provide `FuturesPanel`, a frozen dataclass in `stochastic_sims_energy_markets.market` with the keyword-only fields `series` (a tuple of series ids), `dates` (a 1-D `datetime64[D]` array) and `prices` (a float array of shape `(len(dates), len(series))`). The system SHALL raise `InvalidDataError` if `series` is empty, has an empty id or has a repeated id, if `dates` is empty, does not have the unit day or is not strictly increasing, if `prices` has a different shape, or if a price is not finite or is not more than 0. The panel SHALL store read-only copies of the arrays. The method `column(series_id)` SHALL return the prices of that series, and SHALL raise `InvalidDataError` for an unknown id.

#### Scenario: Valid panel

- **WHEN** a `FuturesPanel` is created with `series=("A", "B")`, the dates 2019-05-01 and 2019-05-02 and the prices `[[60.0, 61.0], [62.0, 63.0]]`
- **THEN** the system raises no error, `column("B")` returns `[61.0, 63.0]`, a write to `dates` or `prices` raises `ValueError`, and a later change to the input arrays does not change the panel

#### Scenario: Invalid panel

- **WHEN** a `FuturesPanel` is created with data that breaks a rule
- **THEN** the system raises `InvalidDataError`

##### Example: bad panels

| Change from the valid panel | Rule |
| --------------------------- | ---- |
| dates 2019-05-02, 2019-05-01 | dates not strictly increasing |
| dates 2019-05-01, 2019-05-01 | dates not strictly increasing |
| a price of nan | price not finite |
| a price of 0.0 | price not more than 0 |
| prices of shape (2, 3) | wrong shape |
| `series=("A", "A")` | repeated id |
| `series=()` and prices of shape (2, 0) | no series |
| dates of unit second (`datetime64[s]`) | unit is not day |

#### Scenario: Unknown column

- **WHEN** `column("C")` is called on the valid panel
- **THEN** the system raises `InvalidDataError`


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
### Requirement: Alignment of series

The system SHALL provide `align_series(observations)`, where `observations` maps each series id to a sequence of `(datetime.date, float)` pairs. It SHALL return a `FuturesPanel` with the series in the order of the mapping and only the dates on which every series has a value that is finite and more than 0, in increasing order. It SHALL raise `InvalidDataError` if a series has the same date two times, or if no date is left.

#### Scenario: Incomplete and negative rows are removed

- **WHEN** `align_series` is called with A: (2019-05-01, 60.0), (2019-05-02, 61.0), (2019-05-03, 62.0) and B: (2019-05-03, -1.0), (2019-05-02, 71.0)
- **THEN** the panel has the series `("A", "B")`, the one date 2019-05-02 and the prices `[[61.0, 71.0]]`

#### Scenario: No date left

- **WHEN** `align_series` is called with A: (2019-05-01, 60.0) and B: (2019-05-02, 70.0)
- **THEN** the system raises `InvalidDataError`

#### Scenario: Repeated date in a series

- **WHEN** `align_series` is called with A: (2019-05-01, 60.0), (2019-05-01, 61.0)
- **THEN** the system raises `InvalidDataError`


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
### Requirement: Weekly sampling

The system SHALL provide `weekly(panel, *, weekday=2)`. It SHALL group the dates of the panel into Monday-to-Sunday weeks and keep, for each week, the latest date whose weekday (0 = Monday) is at most `weekday`. A week with no such date SHALL be left out. The result SHALL be a `FuturesPanel` with the same series and the rows of the kept dates. The system SHALL raise `InvalidParameterError` if `weekday` is not a whole number from 0 to 6, and `InvalidDataError` if no date is kept.

#### Scenario: One date per week

- **WHEN** `weekly` is called on a panel with the trading dates in the example
- **THEN** the kept dates agree with the example

##### Example: weekly dates

| Trading dates | weekday | Kept dates | Notes |
| ------------- | ------- | ---------- | ----- |
| 2019-05-13 to 2019-05-17 (Mon to Fri) | 2 | 2019-05-15 | the Wednesday |
| 2019-12-23, 2019-12-24, 2019-12-26, 2019-12-27 | 2 | 2019-12-24 | no Wednesday, so the Tuesday |
| 2020-01-02, 2020-01-03 (Thu, Fri) | 2 | (none, error) | no date on or before Wednesday |
| 2019-05-13 to 2019-05-17 and 2019-12-23 to 2019-12-27 without 2019-12-25 | 4 | 2019-05-17, 2019-12-27 | the Fridays |

#### Scenario: Invalid weekday

- **WHEN** `weekly` is called with `weekday` equal to -1 or 7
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