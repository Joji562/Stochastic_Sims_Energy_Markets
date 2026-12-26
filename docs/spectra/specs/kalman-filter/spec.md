# kalman-filter Specification

## Purpose

The Kalman filter finds the hidden factors of a linear Gaussian state-space model from futures prices, and calculates the log-likelihood of the prices for given parameters. One generic filter serves every model that implements the state-space interface.

## Requirements

### Requirement: Calibration data from a futures panel

The system SHALL provide `CalibrationData` in `stochastic_sims_energy_markets.calibration`, a frozen dataclass with the read-only fields `dates` (datetime64[D], shape (n,)), `times` (years, shape (n,)), `log_prices` (shape (n, m)) and `maturities` (years, shape (n, m)). It SHALL raise `InvalidDataError` if the shapes do not agree, if `times[0]` is not 0 or the times do not increase strictly, if a log price is not finite, or if a maturity is not finite or is less than 0. `CalibrationData.from_panel(panel, calendar)` SHALL set `times` to (date − first date) in days / 365.25, `log_prices` to the natural log of the panel prices, and column j of `maturities` to `calendar.time_to_maturity(panel.dates, contract=j + 1)`.

#### Scenario: Data from a WTI panel

- **WHEN** `CalibrationData.from_panel` is called with a panel of 2 series on 2019-05-15 and 2019-05-22 with the prices `[[60.0, 61.0], [62.0, 63.0]]`, and `WtiCalendar()`
- **THEN** `times` is `[0.0, 0.019164956]`, `log_prices[0]` is `[4.094344562, 4.110873864]`, and `maturities` is `[[0.016427105, 0.098562628], [0.079397673, 0.167008898]]`, to 9 decimal places

#### Scenario: Invalid calibration data

- **WHEN** `CalibrationData` is created with `times` `[0.5, 1.0]`, with `times` `[0.0, 0.0]`, with a maturity of −0.1, with a log price of NaN, or with `maturities` of a different shape from `log_prices`
- **THEN** the system raises `InvalidDataError`


<!-- @trace
source: 02-add-kalman-filter
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/data.py
  - src/stochastic_sims_energy_markets/calibration/kalman.py
  - src/stochastic_sims_energy_markets/calibration/schwartz.py
  - src/stochastic_sims_energy_markets/calibration/state_space.py
  - tests/calibration/__init__.py
tests:
  - tests/calibration/test_data.py
  - tests/calibration/test_kalman.py
  - tests/calibration/test_schwartz_state_space.py
-->

---
### Requirement: State-space model interface

The system SHALL provide `StateSpaceModel`, an abstract base class with the abstract properties `n_states` and `n_observations` and the abstract methods `initial_state(first_log_prices) -> GaussianState`, `transition(dt) -> LinearTransition` and `measurement(maturities) -> LinearMeasurement`. `GaussianState(mean, covariance)`, `LinearTransition(offset, matrix, covariance)` and `LinearMeasurement(offset, loading, covariance)` SHALL be frozen dataclasses with read-only arrays. They SHALL raise `InvalidParameterError` if an array is not finite or if the shapes do not agree: for k states and m observations, the mean and the offset of a transition have shape (k,), the matrix and the covariances of a state and a transition have shape (k, k), the offset of a measurement has shape (m,), its loading (m, k) and its covariance (m, m).

#### Scenario: Abstract state-space model is refused

- **WHEN** a caller creates `StateSpaceModel()`, or a subclass that does not override all the abstract members
- **THEN** the system raises `TypeError`

#### Scenario: Shapes that do not agree are refused

- **WHEN** a `GaussianState` has a mean of shape (2,) and a covariance of shape (1, 1), a `LinearTransition` has a matrix of shape (2, 2) and an offset of shape (1,), or a `LinearMeasurement` has a loading of shape (2, 1) and an offset of shape (3,)
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: 02-add-kalman-filter
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/data.py
  - src/stochastic_sims_energy_markets/calibration/kalman.py
  - src/stochastic_sims_energy_markets/calibration/schwartz.py
  - src/stochastic_sims_energy_markets/calibration/state_space.py
  - tests/calibration/__init__.py
tests:
  - tests/calibration/test_data.py
  - tests/calibration/test_kalman.py
  - tests/calibration/test_schwartz_state_space.py
-->

---
### Requirement: Kalman filter

The system SHALL provide `kalman_filter(model, data) -> FilterResult`. `FilterResult` SHALL be a frozen dataclass with `log_likelihood` (float) and the read-only arrays `filtered_means` (n, k), `filtered_covariances` (n, k, k), `innovations` (n, m) and `innovation_covariances` (n, m, m). For date 0 the prior SHALL be `model.initial_state(data.log_prices[0])`. For a date i > 0 the filter SHALL predict with `model.transition(times[i] − times[i−1])`. For each date it SHALL correct with `model.measurement(data.maturities[i])`, and add −½ (m ln 2π + ln det S + vᵀ S⁻¹ v) to the log-likelihood, where v is the innovation and S its covariance. The system SHALL raise `InvalidParameterError` if the number of contracts in `data` is not `model.n_observations`, or if a transition or a measurement has shapes that do not agree with `model.n_states` and `model.n_observations`.

#### Scenario: One filter step by hand

- **WHEN** the filter runs one date with the prior N(0, 1), the observation y = 1 and the measurement d = 0, Z = 1, H = 1
- **THEN** the innovation is 1, its covariance is 2, the filtered mean is 0.5, the filtered variance is 0.5, and the log-likelihood is −1.5155121235 to 9 decimal places

#### Scenario: Likelihood equals the joint normal density

- **WHEN** the filter runs a model with 2 states and 2 observations over 4 dates with steps of different sizes
- **THEN** the log-likelihood is equal, to a relative tolerance of 1e-10, to the log-density of all 8 observations as one multivariate normal vector, with the mean and the covariance calculated directly from the initial state, the transitions and the measurements

#### Scenario: Singular innovation covariance

- **WHEN** the filter runs a model whose prior covariance, transition covariance and measurement covariance are all 0
- **THEN** the system raises no error, the log-likelihood is −∞, and the filtered means are NaN from the first date

#### Scenario: Data and model sizes do not agree

- **WHEN** the filter runs a model with 2 observations on data with 3 contracts, or a model whose measurement loading has the wrong number of columns
- **THEN** the system raises `InvalidParameterError`

<!-- @trace
source: 02-add-kalman-filter
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/data.py
  - src/stochastic_sims_energy_markets/calibration/kalman.py
  - src/stochastic_sims_energy_markets/calibration/schwartz.py
  - src/stochastic_sims_energy_markets/calibration/state_space.py
  - tests/calibration/__init__.py
tests:
  - tests/calibration/test_data.py
  - tests/calibration/test_kalman.py
  - tests/calibration/test_schwartz_state_space.py
-->