# heston-stochastic-volatility-model Specification

## Purpose

The Heston stochastic volatility model simulates an energy spot price whose log price has mean reversion and whose variance follows the square-root (CIR) process of Heston (1993). It gives volatility clusters and fat tails, which a model with a constant volatility cannot give.

## Requirements

### Requirement: Validated Heston parameters

The system SHALL provide `HestonParams`, a frozen dataclass with the keyword-only fields `s0`, `v0`, `kappa_x`, `alpha`, `kappa_v`, `theta`, `sigma_v` and `rho`. The system SHALL raise `InvalidParameterError` if a field is not finite, if `s0`, `kappa_x`, `kappa_v`, `theta` or `sigma_v` is not more than 0, if `v0` is less than 0, or if `rho` is not strictly between -1 and 1. The value `v0 = 0` SHALL be accepted. The `feller_condition_met` property SHALL return `True` if `2·kappa_v·theta ≥ sigma_v²`, and `False` otherwise. The system SHALL NOT reject parameters that do not meet the Feller condition.

#### Scenario: Valid parameters

- **WHEN** `HestonParams(s0=50.0, v0=0.16, kappa_x=2.0, alpha=4.0, kappa_v=3.0, theta=0.09, sigma_v=0.5, rho=0.4)` (the base parameters) or the same parameters with `v0=0.0` or `rho=-0.4` are created
- **THEN** the system raises no error

#### Scenario: Feller condition

- **WHEN** `feller_condition_met` is read for the base parameters and for the base parameters with `sigma_v=0.8`
- **THEN** it is `True` for the base parameters (0.54 ≥ 0.25) and `False` with `sigma_v=0.8` (0.54 < 0.64), and both parameter sets are created with no error

#### Scenario: Invalid parameters

- **WHEN** `HestonParams` is created with a field that breaks a rule
- **THEN** the system raises `InvalidParameterError`

##### Example: bad fields

| Field | Value | Reason |
| ----- | ----- | ------ |
| `s0` | 0.0 | not more than 0 |
| `v0` | -0.01 | less than 0 |
| `kappa_x` | 0.0 | not more than 0 |
| `kappa_v` | -1.0 | not more than 0 |
| `theta` | 0.0 | not more than 0 |
| `sigma_v` | 0.0 | not more than 0 |
| `rho` | 1.0 | not strictly between -1 and 1 |
| `rho` | -1.0 | not strictly between -1 and 1 |
| `alpha` | nan | not finite |
| `v0` | inf | not finite |


<!-- @trace
source: add-heston-stochastic-volatility
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston.py
tests:
  - tests/models/test_heston.py
-->

---
### Requirement: Heston dynamics with full truncation

The system SHALL provide `Heston(params)`, a `StochasticProcess` with 2 factors and 2 Brownian motions. The state is `[X, v]`, where X is the log price and v is the variance. With `v+ = max(v, 0)` for each path:

- `initial_state` SHALL return `[ln s0, v0]`.
- `drift` SHALL return `[kappa_x·(alpha − X), kappa_v·(theta − v+)]`.
- `diffusion` SHALL return `√(v+)·[[1, 0], [rho·sigma_v, sigma_v·√(1 − rho²)]]` for each path.
- `price` SHALL return `exp(X)`.
- `has_exact_solution` SHALL be `False`.

The model SHALL NOT change the variance in the state: a negative v stays in the state, and only `drift` and `diffusion` use v+. With the shared Euler step, this is the full truncation scheme.

#### Scenario: Model definition

- **WHEN** a `Heston` is created with the base parameters
- **THEN** `n_factors` is 2, `n_brownian` is 2, `has_exact_solution` is `False`, `initial_state()` returns `[ln 50, 0.16]`, `drift` of the state `[[3.0, 0.04]]` returns `[[2.0, 0.15]]`, `diffusion` of the same state returns `[[[0.2, 0.0], [0.04, 0.0916515139]]]` to 9 decimal places, and `price` of the state `[[ln 50, 0.04]]` returns `[50.0]`

#### Scenario: Truncation of a negative variance

- **WHEN** `drift` and `diffusion` of a `Heston` with the base parameters are called with the state `[[4.0, -0.01]]`
- **THEN** `drift` returns `[[0.0, 0.27]]` and `diffusion` returns `[[[0.0, 0.0], [0.0, 0.0]]]`

#### Scenario: Exact scheme is refused

- **WHEN** `simulate` is called with a `Heston` and `Scheme.EXACT`
- **THEN** the system raises `ExactSolutionNotAvailableError` before the first step


<!-- @trace
source: add-heston-stochastic-volatility
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston.py
tests:
  - tests/models/test_heston.py
-->

---
### Requirement: Closed-form moments of the Heston model

With `x0 = ln s0` and `d = 2·kappa_x − kappa_v`:

- `mean_log_price(t)` SHALL return `alpha + (x0 − alpha)·e^(−kappa_x·t)`.
- `variance_log_price(t)` SHALL return `theta·(1 − e^(−2·kappa_x·t)) / (2·kappa_x) + (v0 − theta)·e^(−2·kappa_x·t)·g(t)`, where `g(t) = (e^(d·t) − 1) / d` if `d ≠ 0`, and `g(t) = t` if `d = 0`.
- `mean_v(t)` SHALL return `theta + (v0 − theta)·e^(−kappa_v·t)`.
- `variance_v(t)` SHALL return `v0·sigma_v²·(e^(−kappa_v·t) − e^(−2·kappa_v·t)) / kappa_v + theta·sigma_v²·(1 − e^(−kappa_v·t))² / (2·kappa_v)`.

These are the moments of the continuous-time model. None of them depends on `rho`. All four methods SHALL raise `InvalidParameterError` if `t` is less than 0 or not finite.

#### Scenario: Known moment values

- **WHEN** the four moments are calculated for the base parameters
- **THEN** the values agree with the table to 6 decimal places

##### Example: three times

| t | mean_log_price | variance_log_price | mean_v | variance_v |
| - | -------------- | ------------------ | ------ | ---------- |
| 0 | 3.912023 | 0.000000 | 0.160000 | 0.000000 |
| 1 | 3.988094 | 0.024291 | 0.093485 | 0.004017 |
| 10 | 4.000000 | 0.022500 | 0.090000 | 0.003750 |

#### Scenario: Equal speeds case

- **WHEN** `variance_log_price(1.0)` is calculated for the base parameters with `kappa_x=1.5`, so that `2·kappa_x = kappa_v`
- **THEN** the result is 0.031991 to 6 decimal places

#### Scenario: Invalid time is rejected

- **WHEN** `mean_log_price`, `variance_log_price`, `mean_v` or `variance_v` is called with `t = -1.0`
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: add-heston-stochastic-volatility
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston.py
tests:
  - tests/models/test_heston.py
-->

---
### Requirement: Euler simulation of the Heston model

`simulate` with `Scheme.EULER` SHALL work for `Heston` through the shared Euler step.

#### Scenario: Euler agrees with the moments

- **WHEN** `simulate` is called with `Scheme.EULER`, 50 000 paths, a fixed seed, the base parameters and `TimeGrid.uniform(horizon=1.0, n_steps=250)`
- **THEN** the sample mean and the sample variance of X and of v at t = 1 agree with `mean_log_price(1.0)`, `variance_log_price(1.0)`, `mean_v(1.0)` and `variance_v(1.0)` within 4 standard errors, where the standard error of a sample variance uses the sample fourth central moment

#### Scenario: Correlation of the increments

- **WHEN** `simulate` is called with `Scheme.EULER`, 100 000 paths, a fixed seed, the base parameters and `TimeGrid.uniform(horizon=0.001, n_steps=1)`
- **THEN** the sample correlation of the increments of X and v agrees with `rho = 0.4` within 4 standard errors, where the standard error is `(1 − rho²) / √(100 000)`

<!-- @trace
source: add-heston-stochastic-volatility
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston.py
tests:
  - tests/models/test_heston.py
-->