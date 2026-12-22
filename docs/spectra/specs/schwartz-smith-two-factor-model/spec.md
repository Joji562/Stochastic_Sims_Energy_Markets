# schwartz-smith-two-factor-model Specification

## Purpose

The Schwartz-Smith two-factor model simulates an energy spot price whose log price is the sum of a short-term deviation χ and a long-term equilibrium level ξ. χ is an Ornstein-Uhlenbeck process that reverts to −λ_χ/κ (to 0 when λ_χ = 0, the real-world measure), ξ is a Brownian motion with drift, and their Brownian motions are correlated. The risk premiums λ_χ and λ_ξ change the drifts of χ and ξ; with λ_χ = λ_ξ = 0 the dynamics are the real-world dynamics, and with the market risk premiums they are the risk-neutral dynamics. Futures prices (capability `schwartz-smith-futures-pricing`) and calibration are separate capabilities.

## Requirements

### Requirement: Validated Schwartz-Smith parameters

The system SHALL provide `SchwartzSmithParams`, a frozen dataclass with the keyword-only fields `chi0`, `xi0`, `kappa`, `sigma_chi`, `mu_xi`, `sigma_xi`, `rho`, `lambda_chi` and `lambda_xi`. The fields `lambda_chi` and `lambda_xi` SHALL have the default value 0.0. The system SHALL raise `InvalidParameterError` if a field is not finite, if `kappa`, `sigma_chi` or `sigma_xi` is not more than 0, or if `rho` is not strictly between −1 and 1. `lambda_chi` and `lambda_xi` SHALL accept all finite values, negative values included. The error message SHALL contain the name of the field that is not valid.

#### Scenario: Valid parameters

- **WHEN** `SchwartzSmithParams(chi0=0.2, xi0=4.0, kappa=1.5, sigma_chi=0.3, mu_xi=0.03, sigma_xi=0.15, rho=0.3)` is created
- **THEN** the system raises no error, each field has the given value, and `lambda_chi` and `lambda_xi` are 0.0

#### Scenario: Valid parameters with risk premiums

- **WHEN** `SchwartzSmithParams` is created with the fields of the valid parameters scenario and `lambda_chi=0.1, lambda_xi=0.01` (the priced parameters), or with `lambda_chi=-0.2, lambda_xi=-0.05`
- **THEN** the system raises no error, and `lambda_chi` and `lambda_xi` have the given values

#### Scenario: Invalid parameters are rejected

- **WHEN** `SchwartzSmithParams` is created with a field that breaks a rule, and all the other fields have the values of the valid parameters scenario
- **THEN** the system raises `InvalidParameterError`, and the message contains the field name

##### Example: bad values

| Field | Value | Reason |
| ----- | ----- | ------ |
| `kappa` | 0.0 | not more than 0 |
| `sigma_chi` | -0.1 | not more than 0 |
| `sigma_xi` | 0.0 | not more than 0 |
| `rho` | 1.0 | not strictly between −1 and 1 |
| `rho` | -1.0 | not strictly between −1 and 1 |
| `chi0` | nan | not finite |
| `mu_xi` | inf | not finite |
| `lambda_chi` | nan | not finite |
| `lambda_xi` | -inf | not finite |


<!-- @trace
source: add-schwartz-smith-futures-pricing
updated: 2026-12-22
code:
  - src/stochastic_sims_energy_markets/models/schwartz_smith.py
tests:
  - tests/models/test_schwartz_smith.py
-->

---
### Requirement: Schwartz-Smith dynamics

The system SHALL provide `SchwartzSmith(params)`, a `StochasticProcess` with 2 factors and 2 Brownian motions. The state is `[χ, ξ]`. `initial_state` SHALL return `[chi0, xi0]`. `drift` SHALL return `[−kappa·χ − lambda_chi, mu_xi − lambda_xi]` for each path. `diffusion` SHALL return the lower-triangular matrix `[[sigma_chi, 0], [rho·sigma_xi, sigma_xi·√(1 − rho²)]]` for each path. `price` SHALL return `exp(χ + ξ)`. `has_exact_solution` SHALL be `True`. The model SHALL have no separate measure selection: with `lambda_chi = lambda_xi = 0` the dynamics are the real-world dynamics, and with the market risk premiums they are the risk-neutral dynamics.

#### Scenario: Model definition

- **WHEN** a `SchwartzSmith` is created with the valid parameters
- **THEN** `n_factors` is 2, `n_brownian` is 2, `initial_state()` returns `[0.2, 4.0]`, `drift` of the state `[[0.2, 4.0]]` returns `[[-0.3, 0.03]]`, `diffusion` returns `[[[0.3, 0.0], [0.045, 0.143091]]]` for one path to 6 decimal places, and `price` of the state `[[0.2, 4.0]]` returns `[66.686331]` to 6 decimal places

#### Scenario: Drift with risk premiums

- **WHEN** a `SchwartzSmith` is created with the priced parameters (`lambda_chi=0.1`, `lambda_xi=0.01`)
- **THEN** `drift` of the state `[[0.2, 4.0], [-0.4, 3.0]]` returns `[[-0.4, 0.02], [0.5, 0.02]]` to 12 decimal places, and `diffusion` returns the same matrix as with the valid parameters

#### Scenario: Diffusion gives the instantaneous covariance

- **WHEN** the diffusion matrix D of one path is multiplied by its transpose
- **THEN** D·Dᵀ equals `[[sigma_chi², rho·sigma_chi·sigma_xi], [rho·sigma_chi·sigma_xi, sigma_xi²]]`, which is `[[0.09, 0.0135], [0.0135, 0.0225]]` for the valid parameters

#### Scenario: Drift and diffusion have one row for each path

- **WHEN** `drift` and `diffusion` are called with the state `[[0.2, 4.0], [-0.4, 3.0], [0.0, 5.0]]`
- **THEN** `drift` returns `[[-0.3, 0.03], [0.6, 0.03], [0.0, 0.03]]`, and `diffusion` returns an array with the shape (3, 2, 2) with the same matrix for each path


<!-- @trace
source: add-schwartz-smith-futures-pricing
updated: 2026-12-22
code:
  - src/stochastic_sims_energy_markets/models/schwartz_smith.py
tests:
  - tests/models/test_schwartz_smith.py
-->

---
### Requirement: Closed-form moments of the Schwartz-Smith log price

`mean_log_price(t)` SHALL return `e^(−kappa·t)·chi0 − (1 − e^(−kappa·t))·lambda_chi/kappa + xi0 + (mu_xi − lambda_xi)·t`. `variance_log_price(t)` SHALL return `(1 − e^(−2·kappa·t))·sigma_chi²/(2·kappa) + sigma_xi²·t + 2·(1 − e^(−kappa·t))·rho·sigma_chi·sigma_xi/kappa`. The variance SHALL NOT depend on `lambda_chi` or `lambda_xi`. Both methods SHALL raise `InvalidParameterError` if `t` is less than 0 or not finite.

#### Scenario: Known moment values

- **WHEN** the moments are calculated for the valid parameters and for the priced parameters
- **THEN** the values agree with the table to 6 decimal places

##### Example: moments at three times

| t | mean_log_price (valid) | mean_log_price (priced) | variance_log_price (both) |
| - | ---------------------- | ----------------------- | ------------------------- |
| 0 | 4.200000 | 4.200000 | 0.000000 |
| 1 | 4.074626 | 4.012835 | 0.064990 |
| 10 | 4.300000 | 4.133333 | 0.273000 |

#### Scenario: Variance is accurate at a very small time

- **WHEN** `variance_log_price(1e-12)` is calculated for the valid parameters
- **THEN** the result agrees with `(sigma_chi² + sigma_xi² + 2·rho·sigma_chi·sigma_xi)·t`, which is `1.395e-13`, to a relative tolerance of 1e-9

#### Scenario: Invalid time is rejected

- **WHEN** `mean_log_price` or `variance_log_price` is called with `t` equal to `-1.0`, `nan` or `inf`
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: add-schwartz-smith-futures-pricing
updated: 2026-12-22
code:
  - src/stochastic_sims_energy_markets/models/schwartz_smith.py
tests:
  - tests/models/test_schwartz_smith.py
-->

---
### Requirement: Exact transition of the two factors

`SchwartzSmith.exact_advance` SHALL return `[χ·e^(−kappa·dt) − (1 − e^(−kappa·dt))·lambda_chi/kappa + ε_χ, ξ + (mu_xi − lambda_xi)·dt + ε_ξ]` for each path. `(ε_χ, ε_ξ)` SHALL have a bivariate normal distribution with mean 0, `Var(ε_χ) = sigma_chi²·(1 − e^(−2·kappa·dt))/(2·kappa)`, `Var(ε_ξ) = sigma_xi²·dt` and `Cov(ε_χ, ε_ξ) = rho·sigma_chi·sigma_xi·(1 − e^(−kappa·dt))/kappa`. The method SHALL draw its random numbers from the given generator, and the noise of different paths SHALL be independent.

#### Scenario: Exact simulation agrees with the moments

- **WHEN** `simulate` is called with `Scheme.EXACT`, 100 000 paths, a fixed seed, the valid parameters and `TimeGrid.uniform(horizon=1.0, n_steps=12)`
- **THEN** the sample mean and the sample variance of the log price χ + ξ at t = 1 agree with `mean_log_price(1.0)` and `variance_log_price(1.0)` within 4 standard errors

#### Scenario: One large exact step is correct

- **WHEN** `simulate` is called with `Scheme.EXACT`, 100 000 paths, a fixed seed, the valid parameters and `TimeGrid.uniform(horizon=1.0, n_steps=1)`
- **THEN** the sample mean and the sample variance of the log price at t = 1 agree with the closed-form moments within 4 standard errors

#### Scenario: Exact simulation with risk premiums

- **WHEN** `simulate` is called with `Scheme.EXACT`, 100 000 paths, a fixed seed, the priced parameters and `TimeGrid.uniform(horizon=1.0, n_steps=1)`
- **THEN** the sample means of χ(1) and ξ(1) agree with `-0.007165` and `4.020000` within 4 standard errors, and the sample mean and the sample variance of the log price at t = 1 agree with `mean_log_price(1.0)` (4.012835) and `variance_log_price(1.0)` (0.064990) within 4 standard errors

#### Scenario: Factor covariance after one step

- **WHEN** `simulate` is called with `Scheme.EXACT`, 100 000 paths, a fixed seed, the valid parameters and `TimeGrid.uniform(horizon=1.0, n_steps=1)`
- **THEN** the sample variance of χ(1), the sample variance of ξ(1) and the sample covariance of χ(1) and ξ(1) agree with the values in the table within 4 standard errors

##### Example: at t = 1

| Quantity | Value | Formula |
| -------- | ----- | ------- |
| Var χ(1) | 0.028506 | sigma_chi²·(1 − e^(−2·kappa))/(2·kappa) |
| Var ξ(1) | 0.022500 | sigma_xi² |
| Cov(χ(1), ξ(1)) | 0.006992 | rho·sigma_chi·sigma_xi·(1 − e^(−kappa))/kappa |


<!-- @trace
source: add-schwartz-smith-futures-pricing
updated: 2026-12-22
code:
  - src/stochastic_sims_energy_markets/models/schwartz_smith.py
tests:
  - tests/models/test_schwartz_smith.py
-->

---
### Requirement: Euler scheme for the Schwartz-Smith model

`simulate` with `Scheme.EULER` SHALL work for `SchwartzSmith` through the shared Euler step, with no model-specific Euler code.

#### Scenario: Euler with small steps agrees with the moments

- **WHEN** `simulate` is called with `Scheme.EULER`, 50 000 paths, a fixed seed, the valid parameters and `TimeGrid.uniform(horizon=1.0, n_steps=250)`
- **THEN** the sample mean and the sample variance of the log price at t = 1 agree with `mean_log_price(1.0)` and `variance_log_price(1.0)` within 4 standard errors

<!-- @trace
source: add-schwartz-smith-two-factor-model
updated: 2026-12-22
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/_validation.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/models/schwartz_smith.py
tests:
  - tests/models/test_schwartz_smith.py
  - tests/models/test_validation.py
-->