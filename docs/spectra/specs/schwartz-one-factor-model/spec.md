# schwartz-one-factor-model Specification

## Purpose

The Schwartz one-factor model simulates an energy spot price whose log price follows an Ornstein-Uhlenbeck process with mean reversion. It is the first model of the package, and it has an exact transition and closed-form moments of the log price.

## Requirements

### Requirement: Validated model parameters

The system SHALL provide `SchwartzOneFactorParams`, a frozen dataclass with the keyword-only fields `s0`, `kappa`, `mu` and `sigma`. The system SHALL raise `InvalidParameterError` if a field is not finite, or if `s0`, `kappa` or `sigma` is not more than 0. The `alpha` property SHALL return `mu − sigma² / (2·kappa)`.

#### Scenario: Valid parameters

- **WHEN** `SchwartzOneFactorParams(s0=50.0, kappa=2.0, mu=4.0, sigma=0.4)` is created
- **THEN** `alpha` is 3.96

#### Scenario: Invalid parameters are rejected

- **WHEN** `SchwartzOneFactorParams` is created with a field that breaks a rule
- **THEN** the system raises `InvalidParameterError`

##### Example: invalid parameters

| Field | Value | Reason |
| ----- | ----- | ------ |
| `s0` | 0.0 | not more than 0 |
| `kappa` | -1.0 | not more than 0 |
| `sigma` | 0.0 | not more than 0 |
| `mu` | inf | not finite |
| `sigma` | nan | not finite |


<!-- @trace
source: add-schwartz-one-factor-simulation
updated: 2026-12-21
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/simulation/__init__.py
  - src/stochastic_sims_energy_markets/simulation/engine.py
  - src/stochastic_sims_energy_markets/simulation/errors.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - src/stochastic_sims_energy_markets/simulation/time_grid.py
  - tests/__init__.py
  - tests/models/__init__.py
  - tests/simulation/__init__.py
  - tests/simulation/fakes.py
  - uv.lock
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/simulation/test_engine.py
  - tests/simulation/test_errors.py
  - tests/simulation/test_process.py
  - tests/simulation/test_time_grid.py
-->

---
### Requirement: Schwartz one-factor dynamics

The system SHALL provide `SchwartzOneFactor(params)`, a `StochasticProcess` with 1 factor. The state is the log price X. `initial_state` SHALL return `[ln s0]`. `drift` SHALL return `kappa·(alpha − X)`. `diffusion` SHALL return `sigma` for each path. `price` SHALL return `exp(X)`. `has_exact_solution` SHALL be `True`.

#### Scenario: Model definition

- **WHEN** a `SchwartzOneFactor` is created with `s0=50.0`, `kappa=2.0`, `mu=4.0`, `sigma=0.4`
- **THEN** `initial_state()` returns `[ln 50]`, `drift` of the state `[[3.0]]` returns `[[1.92]]`, `diffusion` returns `[[[0.4]]]` for one path, and `price` of the state `[[ln 50]]` returns `[50.0]`


<!-- @trace
source: add-schwartz-one-factor-simulation
updated: 2026-12-21
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/simulation/__init__.py
  - src/stochastic_sims_energy_markets/simulation/engine.py
  - src/stochastic_sims_energy_markets/simulation/errors.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - src/stochastic_sims_energy_markets/simulation/time_grid.py
  - tests/__init__.py
  - tests/models/__init__.py
  - tests/simulation/__init__.py
  - tests/simulation/fakes.py
  - uv.lock
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/simulation/test_engine.py
  - tests/simulation/test_errors.py
  - tests/simulation/test_process.py
  - tests/simulation/test_time_grid.py
-->

---
### Requirement: Closed-form moments of the log price

`mean_log_price(t)` SHALL return `ln(s0)·e^(−kappa·t) + alpha·(1 − e^(−kappa·t))`. `variance_log_price(t)` SHALL return `sigma²·(1 − e^(−2·kappa·t)) / (2·kappa)`. Both methods SHALL raise `InvalidParameterError` if `t` is less than 0 or not finite.

#### Scenario: Known moment values

- **WHEN** the moments are calculated for `s0=50.0`, `kappa=2.0`, `mu=4.0`, `sigma=0.4`
- **THEN** the values agree with the table to 6 decimal places

##### Example: moments at three times

| t | mean_log_price | variance_log_price |
| - | -------------- | ------------------ |
| 0 | 3.912023 | 0.0 |
| 1 | 3.953507 | 0.039267 |
| 10 | 3.960000 | 0.040000 |

#### Scenario: Invalid time is rejected

- **WHEN** `mean_log_price` or `variance_log_price` is called with `t = -1.0`
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: add-schwartz-one-factor-simulation
updated: 2026-12-21
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/simulation/__init__.py
  - src/stochastic_sims_energy_markets/simulation/engine.py
  - src/stochastic_sims_energy_markets/simulation/errors.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - src/stochastic_sims_energy_markets/simulation/time_grid.py
  - tests/__init__.py
  - tests/models/__init__.py
  - tests/simulation/__init__.py
  - tests/simulation/fakes.py
  - uv.lock
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/simulation/test_engine.py
  - tests/simulation/test_errors.py
  - tests/simulation/test_process.py
  - tests/simulation/test_time_grid.py
-->

---
### Requirement: Exact transition

`SchwartzOneFactor.exact_advance` SHALL return `X·e^(−kappa·dt) + alpha·(1 − e^(−kappa·dt)) + sigma·√((1 − e^(−2·kappa·dt)) / (2·kappa))·Z`, where `Z` has independent standard normal values, one for each path.

#### Scenario: Exact simulation agrees with the closed-form moments

- **WHEN** `simulate` is called with `Scheme.EXACT`, 100 000 paths, a fixed seed, `s0=50.0`, `kappa=2.0`, `mu=4.0`, `sigma=0.4` and `TimeGrid.uniform(horizon=1.0, n_steps=12)`
- **THEN** the sample mean and the sample variance of the log price at t = 1 agree with `mean_log_price(1.0)` and `variance_log_price(1.0)` within 4 standard errors

#### Scenario: One large exact step is correct

- **WHEN** `simulate` is called with `Scheme.EXACT`, 100 000 paths, a fixed seed, the same parameters and `TimeGrid.uniform(horizon=1.0, n_steps=1)`
- **THEN** the sample mean and the sample variance of the log price at t = 1 agree with the closed-form moments within 4 standard errors


<!-- @trace
source: add-schwartz-one-factor-simulation
updated: 2026-12-21
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/simulation/__init__.py
  - src/stochastic_sims_energy_markets/simulation/engine.py
  - src/stochastic_sims_energy_markets/simulation/errors.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - src/stochastic_sims_energy_markets/simulation/time_grid.py
  - tests/__init__.py
  - tests/models/__init__.py
  - tests/simulation/__init__.py
  - tests/simulation/fakes.py
  - uv.lock
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/simulation/test_engine.py
  - tests/simulation/test_errors.py
  - tests/simulation/test_process.py
  - tests/simulation/test_time_grid.py
-->

---
### Requirement: Euler scheme for the Schwartz model

`simulate` with `Scheme.EULER` SHALL work for `SchwartzOneFactor` through the shared Euler step.

#### Scenario: Euler with small steps agrees with the moments

- **WHEN** `simulate` is called with `Scheme.EULER`, 50 000 paths, a fixed seed, the same parameters and `TimeGrid.uniform(horizon=1.0, n_steps=250)`
- **THEN** the sample mean and the sample variance of the log price at t = 1 agree with `mean_log_price(1.0)` and `variance_log_price(1.0)` within 4 standard errors

<!-- @trace
source: add-schwartz-one-factor-simulation
updated: 2026-12-21
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/simulation/__init__.py
  - src/stochastic_sims_energy_markets/simulation/engine.py
  - src/stochastic_sims_energy_markets/simulation/errors.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - src/stochastic_sims_energy_markets/simulation/time_grid.py
  - tests/__init__.py
  - tests/models/__init__.py
  - tests/simulation/__init__.py
  - tests/simulation/fakes.py
  - uv.lock
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/simulation/test_engine.py
  - tests/simulation/test_errors.py
  - tests/simulation/test_process.py
  - tests/simulation/test_time_grid.py
-->