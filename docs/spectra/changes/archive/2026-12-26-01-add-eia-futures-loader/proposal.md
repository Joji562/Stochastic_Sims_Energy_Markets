## Why

The Schwartz models have closed-form futures prices, but the project has no market data to calibrate them to. This change is change 1 of 3 of the calibration plan. It adds the data part: a loader for EIA futures prices, a typed price table, a NYMEX WTI contract calendar that gives the time to maturity of each contract, and weekly sampling. Change `02-add-kalman-filter` (the Kalman filter and the likelihood) and change `03-add-calibration-fit` (the maximum likelihood fit) use these parts.

## What Changes

- Add the new package `stochastic_sims_energy_markets.market` with:
  - `FuturesPanel`, a frozen dataclass with the series ids, the trading dates and a price table of shape `(n_dates, n_series)`. It validates its data: the dates increase strictly, and all the prices are finite and more than 0. Its arrays are read-only.
  - `align_series`, which makes a `FuturesPanel` from the observations of each series. It keeps only the dates on which all the series have a price that is finite and more than 0. For example, it removes 2020-04-20, when the WTI contract 1 price was −37.63.
  - `weekly(panel, *, weekday=2)`, which keeps one date in each Monday-to-Sunday week: the given weekday, or else the latest earlier trading date of the same week.
  - `ContractCalendar`, an abstract base class (ABC) for the last trading day of a futures contract, with the shared methods `delivery_month` and `time_to_maturity`. `time_to_maturity` gives the time to maturity of contract n in years (days / 365.25).
  - `WtiCalendar`, the NYMEX WTI crude oil rule: trading stops 3 business days before the 25th of the month before the delivery month, or 4 business days if the 25th is not a business day. Only weekends are non-business days, so a date can be 1 or 2 days wrong near an exchange holiday.
  - `InvalidDataError` for data that breaks these rules.
- Add the module `stochastic_sims_energy_markets.external.eia` with:
  - `fetch_futures_panel(series, *, api_key, ...)`, which downloads daily prices from EIA API v2 with the standard library `urllib`, reads all the pages, and returns a `FuturesPanel`. A caller can give a fake page opener, so the tests need no internet.
  - `api_key_from_env()`, which reads the key from the environment variable `EIA_API_KEY`.
  - `save_panel` and `load_panel`, which write a `FuturesPanel` to a JSON file and read it back with full validation.
  - `EiaRequestError` for a failed request or an unexpected response. No error message contains the API key.

## Capabilities

### New Capabilities

- `futures-panel`: the typed price table, the alignment of series and the weekly sampling.
- `futures-contract-calendar`: the contract calendar interface, the NYMEX WTI rule and the time to maturity.
- `eia-futures-loader`: the EIA download, the API key from the environment, and the JSON file format.

### Modified Capabilities

(none)

## Impact

- New files: src/stochastic_sims_energy_markets/market/__init__.py, src/stochastic_sims_energy_markets/market/panel.py, src/stochastic_sims_energy_markets/market/calendar.py, src/stochastic_sims_energy_markets/market/errors.py
- New file: src/stochastic_sims_energy_markets/external/eia.py
- New test files: tests/market/__init__.py, tests/market/test_panel.py, tests/market/test_calendar.py, tests/external/__init__.py, tests/external/test_eia.py
- New test data: tests/data/eia_wti_2019_05.json, a saved panel of WTI contracts 1 to 4 for May 2019
- No new dependency. The models and the engine do not change.
