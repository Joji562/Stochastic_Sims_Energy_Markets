# schwartz-state-space Specification

## Purpose

The Schwartz state-space adapters give the Schwartz one-factor and Schwartz-Smith models in the linear Gaussian state-space form, so that the generic Kalman filter can calibrate them to futures prices. The transition follows the real-world dynamics, and the measurement is the log of the model's risk-neutral futures price plus a measurement error.

## Requirements

### Requirement: Schwartz one-factor state space

The system SHALL provide `SchwartzOneFactorStateSpace(params, *, measurement_std)`, a `StateSpaceModel` with 1 state and `len(measurement_std)` observations. With α = `params.alpha` and α* = `params.alpha_star`:

- `transition(dt)` SHALL have Φ = e^(−κ dt), c = α (1 − e^(−κ dt)) and W = σ² (1 − e^(−2κ dt)) / (2κ).
- `measurement(maturities)` SHALL have, for each τ, Z = e^(−κτ) and d = (1 − e^(−κτ)) α* + σ² (1 − e^(−2κτ)) / (4κ), and H = diag(measurement_std²).
- `initial_state(first_log_prices)` SHALL be N(α, σ² / (2κ)).

#### Scenario: One-factor parts

- **WHEN** the adapter has κ = 0.8, μ = 3.0, σ = 0.35, λ_x = 0.05 and `measurement_std` (0.01, 0.02), with dt = 7 / 365.25 and the maturities (0.25, 0.5)
- **THEN** the parts agree with the example to 9 decimal places

##### Example: one-factor values

| Part | Value |
| ---- | ----- |
| transition matrix Φ | 0.984784972 |
| transition offset c | 0.044480184 |
| transition covariance W | 0.002312077 |
| measurement loading Z for τ = 0.25 | 0.818730753 |
| measurement offset d for τ = 0.25 | 0.531220547 |
| measurement covariance H | diag(0.0001, 0.0004) |
| initial mean and variance | 2.9234375 and 0.0765625 |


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
### Requirement: Schwartz-Smith state space

The system SHALL provide `SchwartzSmithStateSpace(params, *, measurement_std)`, a `StateSpaceModel` with 2 states (χ, ξ) and `len(measurement_std)` observations:

- `transition(dt)` SHALL have Φ = diag(e^(−κ dt), 1), c = (0, μ_ξ dt), and W with Var χ = σ_χ² (1 − e^(−2κ dt)) / (2κ), Var ξ = σ_ξ² dt and Cov = ρ σ_χ σ_ξ (1 − e^(−κ dt)) / κ.
- `measurement(maturities)` SHALL have, for each τ, Z = (e^(−κτ), 1) and d = A(τ) of `SchwartzSmith.futures_price`, which uses λ_χ and λ_ξ, and H = diag(measurement_std²).
- `initial_state(first_log_prices)` SHALL have the mean (0, first_log_prices[0]) and the covariance diag(σ_χ² / (2κ), 1.0).

#### Scenario: Two-factor parts

- **WHEN** the adapter has κ = 1.5, σ_χ = 0.3, μ_ξ = −0.01, σ_ξ = 0.15, ρ = 0.3, λ_χ = 0.15, λ_ξ = −0.02 and `measurement_std` (0.01,), with dt = 7 / 365.25 and the maturity 0.25
- **THEN** the parts agree with the example to 9 decimal places

##### Example: two-factor values

| Part | Value |
| ---- | ----- |
| transition matrix Φ | diag(0.971661843, 1.0) |
| transition offset c | (0.0, −0.000191650) |
| transition covariance W | [[0.001676198, 0.000255043], [0.000255043, 0.000431211]] |
| measurement loading Z | (0.687289279, 1.0) |
| measurement offset d | −0.015229674 |
| initial mean for first log price 4.0 | (0.0, 4.0) |
| initial covariance | diag(0.03, 1.0) |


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
### Requirement: Measurement agrees with the futures price

For both adapters, d + Z x SHALL be equal to the natural log of the model's `futures_price(x, tau=τ)` for every state x and maturity τ ≥ 0, where the model is built from the same params. The adapters SHALL raise `InvalidParameterError` if `measurement_std` is empty, or if a value is not finite or is not more than 0.

#### Scenario: Measurement equals the log futures price

- **WHEN** 20 random states and the maturities (0.0, 0.1, 0.5, 2.0) are used with each adapter of the examples
- **THEN** d + Z x is equal to ln `futures_price` to a relative tolerance of 1e-12

#### Scenario: Invalid measurement errors

- **WHEN** an adapter is created with `measurement_std` equal to (), (0.0,), (−0.01,) or (nan,)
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
### Requirement: Filter on simulated prices

When the futures prices come from the model itself, the Kalman filter with a Schwartz adapter SHALL give innovations that agree with their covariances: the mean of vᵀ S⁻¹ v over the dates SHALL be within 4 standard errors (√(2m / n)) of m.

#### Scenario: Standardized innovations on simulated data

- **WHEN** 1000 weekly states are simulated with the exact scheme of the real-world Schwartz-Smith model of the example (seed 20261226), and log futures prices for the maturities (0.1, 0.2, 0.3, 0.4) are made from them with measurement errors of standard deviation 0.01
- **THEN** the mean of vᵀ S⁻¹ v is within 4 √(8 / 1000) of 4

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