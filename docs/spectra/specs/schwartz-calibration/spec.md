# schwartz-calibration Specification

## Purpose

The Schwartz calibration fits the Schwartz one-factor and Schwartz-Smith models to futures prices by maximum likelihood with the Kalman filter, and gives the fitted parameters, the measurement errors, the standard errors and the filtered states.

## Requirements

### Requirement: Schwartz-Smith fit

The system SHALL provide `fit_schwartz_smith(data, *, start, start_measurement_std, measurement_floor=1e-4) -> SchwartzSmithFit`. It SHALL fit the names `kappa`, `sigma_chi`, `mu_xi`, `sigma_xi`, `rho`, `lambda_chi`, `lambda_xi`, `h1` to `hm` (m = `data.n_contracts`) with the transforms `Positive`, `Positive`, `Free`, `Positive`, `Bounded(-1, 1)`, `Free`, `Free` and `PositiveWithFloor(measurement_floor)` for each h, and the log-likelihood of `kalman_filter` with `SchwartzSmithStateSpace`. `SchwartzSmithFit` SHALL have `params` (a `SchwartzSmithParams` with the fitted values and `chi0`, `xi0` equal to the filtered state at the last date), `measurement_std`, `result` (the `FitResult`) and `filtered` (the `FilterResult` of the fitted model on `data`).

#### Scenario: Simulate then fit the two-factor model

- **WHEN** 260 weekly states from 2019-01-02 are simulated with the exact scheme of the real-world Schwartz-Smith model with κ = 1.5, σ_χ = 0.3, μ_ξ = −0.01, σ_ξ = 0.15, ρ = 0.3 (seed 20261226), the log prices of WTI contracts 1 to 4 are made with λ_χ = 0.15, λ_ξ = −0.02, the `WtiCalendar` maturities and measurement errors of 0.01, and `fit_schwartz_smith` starts from κ = 1.0, σ_χ = 0.25, μ_ξ = 0.0, σ_ξ = 0.2, ρ = 0.0, λ_χ = 0.0, λ_ξ = 0.0 and h = 0.02
- **THEN** all the standard errors are finite, each estimate is within 4 of its standard errors of the true value, `params.chi0` and `params.xi0` are the last row of `filtered.filtered_means`, and `result.log_likelihood` is the log-likelihood of `kalman_filter` with the fitted model


<!-- @trace
source: 03-add-calibration-fit
updated: 2026-12-26
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/fit.py
  - src/stochastic_sims_energy_markets/calibration/schwartz_fit.py
  - uv.lock
tests:
  - tests/calibration/test_fit.py
  - tests/calibration/test_schwartz_fit.py
-->

---
### Requirement: Schwartz one-factor fit

The system SHALL provide `fit_schwartz_one_factor(data, *, start, start_measurement_std, measurement_floor=1e-4) -> SchwartzOneFactorFit`. It SHALL fit the names `kappa`, `mu`, `sigma`, `lambda_x`, `h1` to `hm` with the transforms `Positive`, `Free`, `Positive`, `Free` and `PositiveWithFloor(measurement_floor)` for each h, and the log-likelihood of `kalman_filter` with `SchwartzOneFactorStateSpace`. `SchwartzOneFactorFit` SHALL have `params` (with `s0` equal to e^X at the last date of the filter), `measurement_std`, `result` and `filtered`.

#### Scenario: Simulate then fit the one-factor model

- **WHEN** 260 weekly states from 2019-01-02 are simulated with the exact scheme of the real-world one-factor model with κ = 0.8, μ = 3.0, σ = 0.35 (seed 20261226), the log prices of WTI contracts 1 and 2 are made with λ_x = 0.05, the `WtiCalendar` maturities and measurement errors of 0.01, and `fit_schwartz_one_factor` starts from κ = 0.5, μ = 2.5, σ = 0.3, λ_x = 0.0 and h = 0.02
- **THEN** all the standard errors are finite, each estimate is within 4 of its standard errors of the true value, each fitted h is at least 1e-4, and `params.s0` is e^X of the last filtered state


<!-- @trace
source: 03-add-calibration-fit
updated: 2026-12-26
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/fit.py
  - src/stochastic_sims_energy_markets/calibration/schwartz_fit.py
  - uv.lock
tests:
  - tests/calibration/test_fit.py
  - tests/calibration/test_schwartz_fit.py
-->

---
### Requirement: Start values of the Schwartz fits

Both fits SHALL raise `InvalidParameterError` if `start_measurement_std` does not have `data.n_contracts` values, or if a value is not more than `measurement_floor`.

#### Scenario: Invalid start measurement errors

- **WHEN** `fit_schwartz_smith` is called on data with 4 contracts with `start_measurement_std` (0.01,), or with (0.01, 0.01, 0.01, 1e-5) and the floor 1e-4
- **THEN** the system raises `InvalidParameterError`

<!-- @trace
source: 03-add-calibration-fit
updated: 2026-12-26
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/fit.py
  - src/stochastic_sims_energy_markets/calibration/schwartz_fit.py
  - uv.lock
tests:
  - tests/calibration/test_fit.py
  - tests/calibration/test_schwartz_fit.py
-->