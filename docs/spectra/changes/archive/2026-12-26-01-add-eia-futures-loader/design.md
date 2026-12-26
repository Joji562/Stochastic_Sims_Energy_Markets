## Context

The calibration plan has 3 changes. The user chose these points on 2026-12-26, from the decisions on the calibration explainer page:

- Data from EIA API v2, NYMEX futures contracts 1 to 4 (for WTI: the series `RCLC1` to `RCLC4`, route `petroleum/pri/fut`). The EIA futures series end on 2024-04-05 (measured in the prototype download: the last `RCLC1` date is 2024-04-05).
- scipy for the optimizer in change 03. This change needs no new dependency.
- A contract calendar that counts only weekends as non-business days.
- Weekly sampling on Wednesdays, with the day as a parameter.
- The standard library `urllib` for HTTP, a `ContractCalendar` ABC with a WTI subclass only, a saved JSON file so that the tests need no internet, and the previous trading day of the same week when Wednesday has no prices.

A scratch prototype (not in the repository) downloaded the data with `urllib`, paged with `length=5000`, and fitted both Schwartz models. It found a negative contract 1 price on 2020-04-20 (−37.63), which has no logarithm.

The project rules put all external I/O and untyped data in `stochastic_sims_energy_markets.external`: ruff bans `json` and `urllib.request` in other packages, and `Any` is allowed only there. Data must leave that package as typed objects. The prior decision "Time grid in year fractions only" (add-schwartz-one-factor-simulation) keeps calendar dates out of `TimeGrid`, because the parameters have units of years. This change keeps that decision: the calendar converts dates to year fractions, and `TimeGrid` does not change.

## Goals / Non-Goals

**Goals:**

- A typed, validated price table that the Kalman filter of change 02 can use directly.
- The time to maturity of each WTI contract at each date.
- A download from EIA that the tests can check with no internet and no key.
- A file format, so that a user downloads once and fits many times.

**Non-Goals:**

- Exchange holidays in the calendar. A later change can add a holiday list to a calendar subclass.
- Calendars for other products, for example Henry Hub natural gas. A later change adds them as `ContractCalendar` subclasses.
- EIA spot price series, other EIA routes than the futures route, and other data vendors.
- Futures data after 2024-04-05. EIA does not publish it.
- The Kalman filter, the likelihood and the fit (changes 02 and 03).
- pandas or another data frame library.

## Decisions

### Typed market data in a new market package

`FuturesPanel`, `align_series`, `weekly`, `ContractCalendar`, `WtiCalendar` and `InvalidDataError` are in the new package `stochastic_sims_energy_markets.market`. Only the EIA download and the JSON file are in `stochastic_sims_energy_markets.external.eia`.

- Reason: the project rules allow untyped data only in `external`, and the calendar and the sampling are pure logic with no I/O. Change 02 can then import the panel and the calendar with no dependency on `external`.
- Alternative: put everything in `external/eia.py`. Rejected: the calendar and the sampling do not depend on EIA, and a later data vendor would need them too.

### FuturesPanel validates its data and keeps read-only arrays

`FuturesPanel` is a frozen, slots, keyword-only dataclass with `eq=False` (it holds arrays, as `SimulationResult` does) and the fields:

- `series: tuple[str, ...]`: at least 1 id, no empty id, no repeated id.
- `dates: npt.NDArray[np.datetime64]`: 1-D, unit day (`datetime64[D]`), at least 1 date, strictly increasing.
- `prices: FloatArray`: shape `(len(dates), len(series))`, all values finite and more than 0.

`__post_init__` raises `InvalidDataError` when a rule is broken, and the message names the rule. It stores read-only copies of the arrays, so the caller cannot change the panel later. The method `column(series_id) -> FloatArray` returns the prices of one series.

- Reason: change 02 takes `ln(prices)` and needs strictly increasing dates for the time steps. A check at creation finds bad data before a long fit.

### Alignment keeps only complete and positive rows

`align_series(observations)` takes a mapping from series id to a sequence of `(datetime.date, float)` pairs. It keeps a date only if every series has a value on that date and all those values are finite and more than 0. The result has the series in the order of the mapping and the dates in increasing order. A repeated date inside one series raises `InvalidDataError`. If no date is left, it raises `InvalidDataError`.

- Reason: the filter of change 02 needs all 4 contracts on each date, and a price of 0 or less has no logarithm (2020-04-20).
- Alternative: keep missing values as NaN. Rejected: every user of the panel would then have to handle NaN.

### Weekly sampling takes the previous trading day of the same week

`weekly(panel, *, weekday=2)` groups the dates into Monday-to-Sunday weeks. For each week, it keeps the latest date whose weekday is at most `weekday` (0 = Monday). A week with no such date is left out. `weekday` must be a whole number from 0 to 6, else `InvalidParameterError`.

- Reason: the user chose the previous trading day. Then a holiday on a Wednesday does not remove the week, and the filter of change 02 uses the true date of each observation, so the steps are correct.
- A week whose first trading date is after `weekday` (for example a Thursday after a Monday-to-Wednesday closure) is left out. This is rare, and a later date of the week would be a look-ahead.

### Contract calendar as an ABC with the WTI rule

`ContractCalendar(ABC)` has the abstract method `last_trade_date(year, month) -> datetime.date` for the contract with that delivery month. It has two concrete methods:

- `delivery_month(date, *, contract) -> tuple[int, int]`: contract 1 is the earliest delivery month whose last trade date is on or after `date`. Contract n is n − 1 months later. On its last trade date, a contract is still contract 1, with a time to maturity of 0.
- `time_to_maturity(dates, *, contract) -> FloatArray`: for each date, `(last trade date of contract n − date) in days / 365.25`, so the values are year fractions.

`contract` must be at least 1, else `InvalidParameterError`.

`WtiCalendar` implements the NYMEX WTI rule: for delivery month M, start from the 25th of month M − 1. If that day is a business day, trading stops 3 business days before it, else 4 business days before it. Saturday and Sunday are the only non-business days.

- Reason: the user chose an ABC with WTI only. The day count 365.25 is the one that the prototype used, and it gives year fractions for the parameters in years.
- Measured with a scratch script against NYMEX dates: the May 2019 contract gives 2019-04-22, June 2019 gives 2019-05-21 (the 25th is a Saturday) and July 2019 gives 2019-06-20, all correct. January 2020 gives 2019-12-20, but the real date was 2019-12-19, because 25 December is a holiday. The docstring states this error of 1 or 2 days.
- The contract numbers of EIA (contract 1 is the nearest contract that has not expired) agree with this rule except near holidays.

### EIA download with urllib and a fake opener for tests

`fetch_futures_panel(series, *, api_key, route="petroleum/pri/fut", opener=None)` asks for each series the URL `https://api.eia.gov/v2/<route>/data/` with the query `frequency=daily`, `data[0]=value`, `facets[series][]=<id>`, `sort[0][column]=period`, `sort[0][direction]=asc`, `offset` and `length=5000`. It reads pages until a page has fewer than 5000 rows. It reads `response.data`, skips rows whose `value` is `null`, converts `period` (`YYYY-MM-DD`) and `value` (a number or a numeric string), and gives the result to `align_series`.

`opener` is a `Callable[[str], bytes]` that returns the body for a URL. The default uses `urllib.request.urlopen` with a timeout of 60 seconds. The constant `WTI_FUTURES_SERIES` is `("RCLC1", "RCLC2", "RCLC3", "RCLC4")`.

- Reason: the user chose `urllib`, so there is no new dependency. The opener lets the tests give saved pages, check the paging, and check that the key does not leak.
- A response with a different shape (no `response.data`, a bad date, a value that is not a number) raises `EiaRequestError` with the series id.

### The API key never appears in errors

The caller gives the key. `api_key_from_env(name="EIA_API_KEY")` returns the value of the environment variable, or raises `EiaRequestError` with the name of the variable if it is missing or empty. `fetch_futures_panel` catches every exception from the opener and from the JSON parse, and raises `EiaRequestError` with the series id and, for an HTTP error, the status code. It uses `raise ... from None`, so the original exception, whose text or URL can contain the key, is not attached.

- Reason: the URL holds the key as a query value. An error message or a chained exception would show it in logs and in test output.

### JSON file format with a version

`save_panel(panel, path)` writes `{"format": "futures-panel", "version": 1, "series": [...], "dates": ["YYYY-MM-DD", ...], "prices": [[...], ...]}` as UTF-8. `load_panel(path)` checks the format name, the version and the types of all the values, raises `InvalidDataError` if one is wrong, and then makes the `FuturesPanel`, which checks the data rules. A round trip gives equal arrays.

- Reason: the user chose a saved file. The format name and the version let a later change read old files or reject them with a clear message.

## Implementation Contract

**Behavior:**

- A user runs `fetch_futures_panel(WTI_FUTURES_SERIES, api_key=api_key_from_env())`, then `save_panel(panel, path)`. Later, `load_panel(path)` gives the same panel with no internet.
- `weekly(panel)` gives one date per week, and `WtiCalendar().time_to_maturity(weekly_panel.dates, contract=n)` gives the time to maturity of contract n in years for each of those dates.
- The tests use a fake opener and the saved file `tests/data/eia_wti_2019_05.json`, so `uv run pytest` needs no internet and no key.

**Interface:**

- `stochastic_sims_energy_markets.market` exports `FuturesPanel`, `align_series`, `weekly`, `ContractCalendar`, `WtiCalendar` and `InvalidDataError` (a subclass of `ValueError`).
- `stochastic_sims_energy_markets.external.eia` has `WTI_FUTURES_SERIES`, `fetch_futures_panel`, `api_key_from_env`, `save_panel`, `load_panel` and `EiaRequestError` (a subclass of `RuntimeError`).

**Failure modes:** `InvalidDataError` for panel data and files that break the rules; `InvalidParameterError` for a bad `weekday` or `contract`; `EiaRequestError` for a missing key, a failed request or an unexpected response, with no key in the message and no chained exception.

**Acceptance criteria:** each scenario in `specs/futures-panel/spec.md`, `specs/futures-contract-calendar/spec.md` and `specs/eia-futures-loader/spec.md` has a test with a `# spectra-scenario:` marker, no test uses the internet, and all six quality gates pass.

**In scope:** the new package `src/stochastic_sims_energy_markets/market/`, the new module `src/stochastic_sims_energy_markets/external/eia.py`, the tests in `tests/market/` and `tests/external/`, and the test data file `tests/data/eia_wti_2019_05.json`.

**Out of scope:** the models, the engine, `pyproject.toml` (no new dependency and no gate change), and the Non-Goals above.

## Risks / Trade-offs

- [The weekends-only calendar gives a last trade date that is 1 or 2 days wrong near holidays] → the user accepted this error. For contract 1, an error of 1 day is about 0.003 years (1 / 365.25), small next to the weekly step of about 0.019 years (both calculated).
- [EIA can change the response format] → the parser checks the shape and raises `EiaRequestError` with the series id, and the saved file means that a fit does not need the API.
- [The EIA contract numbers can differ from the calendar on the day after an expiry near a holiday] → the docstring states the rule. Change 02 can measure the effect on the fit.
- [The test data file is real EIA data] → EIA data is public. The file is small: 23 dates and 4 series (measured in the prototype download for May 2019).
