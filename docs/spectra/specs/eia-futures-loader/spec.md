# eia-futures-loader Specification

## Purpose

The EIA futures loader downloads daily futures prices from the EIA API v2, keeps the API key out of every error, and saves the prices to a versioned JSON file, so that a calibration can run many times from one download and the tests need no internet.

## Requirements

### Requirement: EIA futures download

The system SHALL provide `fetch_futures_panel(series, *, api_key, route="petroleum/pri/fut", opener=None)` in `stochastic_sims_energy_markets.external.eia`, and the constant `WTI_FUTURES_SERIES = ("RCLC1", "RCLC2", "RCLC3", "RCLC4")`. For each series id it SHALL request `https://api.eia.gov/v2/<route>/data/` with the query values `api_key`, `frequency=daily`, `data[0]=value`, `facets[series][]=<id>`, `sort[0][column]=period`, `sort[0][direction]=asc`, `offset` and `length=5000`. It SHALL request the next page, with `offset` 5000 more, while a page has 5000 rows. It SHALL read the rows from `response.data`, skip a row whose `value` is `null`, read `period` as a `YYYY-MM-DD` date and `value` as a number or a numeric string, and return `align_series` of the result. `opener` is a callable that returns the response body (bytes) for a URL. When it is `None`, the system SHALL use `urllib.request.urlopen` with a timeout of 60 seconds.

#### Scenario: Pages are read

- **WHEN** `fetch_futures_panel(("A", "B"), api_key="k", opener=fake)` is called, where `fake` returns 5000 rows and then 2 rows for A, and 3 rows for B
- **THEN** the opener gets 3 URLs: A with `offset=0`, A with `offset=5000` and B with `offset=0`, and each URL has `api_key=k`, `frequency=daily`, `length=5000` and the facet of its series

#### Scenario: Null values are skipped

- **WHEN** the fake response for one series has a row with `"value": null` on 2019-05-02 and rows with `"value": "61.5"` and `"value": 62` on other dates
- **THEN** the panel has no row for 2019-05-02, and the other values are 61.5 and 62.0

#### Scenario: Unexpected response is rejected

- **WHEN** the fake response for series A has no `response.data`, a `period` that is not a date, or a `value` that is not a number
- **THEN** the system raises `EiaRequestError`, and the message contains `A`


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
### Requirement: The API key stays secret

The system SHALL provide `api_key_from_env(name="EIA_API_KEY")`, which returns the value of the environment variable `name`, and raises `EiaRequestError` with the variable name if it is missing or empty. When the opener or the JSON parse raises an exception, `fetch_futures_panel` SHALL raise `EiaRequestError` with the series id, and with the status code for an HTTP error. The message SHALL NOT contain the API key, and the original exception SHALL NOT be attached (no `__cause__`, and `__suppress_context__` is `True`).

#### Scenario: Key from the environment

- **WHEN** `api_key_from_env()` is called with `EIA_API_KEY` set to `secret-1`, and again with the variable not set or set to an empty string
- **THEN** the first call returns `secret-1`, and the other calls raise `EiaRequestError` with `EIA_API_KEY` in the message

#### Scenario: Key never in errors

- **WHEN** the fake opener raises `OSError` with a message that contains the full URL, and another fake opener raises `urllib.error.HTTPError` with the code 403, with `api_key="secret-1"`
- **THEN** each call raises `EiaRequestError` whose message does not contain `secret-1`, the second message contains `403`, `__cause__` is `None` and `__suppress_context__` is `True`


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
### Requirement: Futures panel file

The system SHALL provide `save_panel(panel, path)`, which writes `{"format": "futures-panel", "version": 1, "series": [...], "dates": ["YYYY-MM-DD", ...], "prices": [[...], ...]}` as UTF-8 JSON, and `load_panel(path)`, which reads it back. `load_panel` SHALL raise `InvalidDataError` if the file is not JSON, if `format` is not `futures-panel`, if `version` is not 1, or if a value has the wrong type, and then SHALL create the `FuturesPanel`, which checks the data rules.

#### Scenario: Round trip

- **WHEN** a panel is saved with `save_panel` and read back with `load_panel`
- **THEN** the series, the dates and the prices are equal to those of the original panel

#### Scenario: Saved WTI sample loads

- **WHEN** `load_panel` reads `tests/data/eia_wti_2019_05.json`
- **THEN** the panel has the series `WTI_FUTURES_SERIES`, 23 dates from 2019-05-01 to 2019-05-31, and contract 1 prices of 63.6 on 2019-05-01 and 53.5 on 2019-05-31

#### Scenario: Bad file is rejected

- **WHEN** `load_panel` reads a file that is not JSON, a file with `"format": "other"`, a file with `"version": 2`, or a file with a price that is a string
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