# merton-jump-diffusion-model Specification

## Purpose

The Merton jump-diffusion model simulates a spot price whose log price is a Brownian motion with drift plus compound Poisson jumps with normal sizes, as in Merton (1976). It gives sudden large moves and fat tails at short horizons, which a diffusion cannot give.

## Requirements

### Requirement: Validated Merton parameters

The system SHALL provide `MertonParams`, a frozen dataclass with the keyword-only fields `s0`, `mu`, `sigma`, `jump_intensity`, `jump_mean` and `jump_std`. The system SHALL raise `InvalidParameterError` if a field is not finite, if `s0` or `sigma` is not more than 0, if `jump_intensity` or `jump_std` is less than 0, or if `jump_mean + jump_std²/2` is more than `ln` of the largest float (about 709.78), so that `E[e^J]` is a finite float. The values `jump_intensity = 0` and `jump_std = 0` SHALL be accepted. The `mean_relative_jump` property SHALL return `k = e^(jump_mean + jump_std²/2) − 1`, which is `E[e^J] − 1`.

#### Scenario: Valid parameters

- **WHEN** `MertonParams(s0=50.0, mu=0.05, sigma=0.3, jump_intensity=2.0, jump_mean=0.1, jump_std=0.15)` (the base parameters) or the same parameters with `jump_intensity=0.0` or `jump_std=0.0` are created
- **THEN** the system raises no error, and `mean_relative_jump` of the base parameters is 0.117674291 to 9 decimal places

#### Scenario: Invalid parameters

- **WHEN** `MertonParams` is created with a field that breaks a rule
- **THEN** the system raises `InvalidParameterError`

##### Example: bad fields

| Field | Value | Reason |
| ----- | ----- | ------ |
| `s0` | 0.0 | not more than 0 |
| `sigma` | 0.0 | not more than 0 |
| `jump_intensity` | -1.0 | less than 0 |
| `jump_std` | -0.1 | less than 0 |
| `mu` | nan | not finite |
| `jump_mean` | inf | not finite |
| `jump_intensity` | inf | not finite |
| `jump_std` | 40.0 | `E[e^J]` is not a finite float |
| `jump_mean` | 710.0 | `E[e^J]` is not a finite float |


<!-- @trace
source: add-merton-jump-diffusion
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/merton.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - tests/simulation/fakes.py
tests:
  - tests/models/test_merton.py
  - tests/simulation/test_process.py
-->

---
### Requirement: Merton dynamics with jumps

The system SHALL provide `Merton(params)`, a `StochasticProcess` with 1 factor and 1 Brownian motion. The state is the log price X. With `k = mean_relative_jump`:

- `initial_state` SHALL return `[ln s0]`.
- `drift` SHALL return `mu − sigma²/2 − jump_intensity·k` for each path.
- `diffusion` SHALL return `sigma` for each path.
- `price` SHALL return `exp(X)`.
- `has_exact_solution` and `has_jumps` SHALL be `True`.
- `jump_increment(state, *, t, dt, rng)` SHALL return, for each path, `n·jump_mean + jump_std·√n·Z`, where `n` is a Poisson number with mean `jump_intensity·dt` and `Z` is a standard normal value. This is the sum of `n` independent normal jump sizes.

#### Scenario: Model definition

- **WHEN** a `Merton` is created with the base parameters
- **THEN** `n_factors` is 1, `n_brownian` is 1, `has_exact_solution` and `has_jumps` are `True`, `initial_state()` returns `[ln 50]`, `drift` of the state `[[3.0], [4.0]]` returns `[[-0.230348581], [-0.230348581]]` to 9 decimal places, `diffusion` returns `[[[0.3]], [[0.3]]]`, and `price` of the state `[[ln 50]]` returns `[50.0]`

#### Scenario: No jumps with zero intensity

- **WHEN** `jump_increment` of a `Merton` with the base parameters and `jump_intensity=0.0` is called for 1 000 paths with `dt = 1.0`
- **THEN** all the values are 0.0

#### Scenario: Fixed jump size with zero jump_std

- **WHEN** `jump_increment` of a `Merton` with the base parameters and `jump_std=0.0` is called for 10 000 paths with `dt = 1.0` and a fixed seed
- **THEN** each value divided by `jump_mean` (0.1) is a whole number from 0 up, and some values are not 0


<!-- @trace
source: add-merton-jump-diffusion
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/merton.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - tests/simulation/fakes.py
tests:
  - tests/models/test_merton.py
  - tests/simulation/test_process.py
-->

---
### Requirement: Closed-form moments of the Merton model

With `x0 = ln s0` and `k = mean_relative_jump`:

- `mean_log_price(t)` SHALL return `x0 + (mu − sigma²/2 − jump_intensity·k + jump_intensity·jump_mean)·t`.
- `variance_log_price(t)` SHALL return `(sigma² + jump_intensity·(jump_mean² + jump_std²))·t`.
- `mean_price(t)` SHALL return `s0·e^(mu·t)`.

All three methods SHALL raise `InvalidParameterError` if `t` is less than 0 or not finite.

#### Scenario: Known moment values

- **WHEN** the three moments are calculated for the base parameters
- **THEN** the values agree with the table to 6 decimal places

##### Example: three times

| t | mean_log_price | variance_log_price | mean_price |
| - | -------------- | ------------------ | ---------- |
| 0 | 3.912023 | 0.000000 | 50.000000 |
| 1 | 3.881674 | 0.155000 | 52.563555 |
| 10 | 3.608537 | 1.550000 | 82.436064 |

#### Scenario: Invalid time is rejected

- **WHEN** `mean_log_price`, `variance_log_price` or `mean_price` is called with `t = -1.0`
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: add-merton-jump-diffusion
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/merton.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - tests/simulation/fakes.py
tests:
  - tests/models/test_merton.py
  - tests/simulation/test_process.py
-->

---
### Requirement: Exact transition of the Merton model

`Merton.exact_advance` SHALL return `X + drift·dt + sigma·√dt·Z + jump_increment(X, t=t, dt=dt, rng=rng)`, where `Z` has independent standard normal values, one for each path. This transition is exact for all step sizes.

#### Scenario: One large exact step is correct

- **WHEN** `simulate` is called with `Scheme.EXACT`, 100 000 paths, a fixed seed, the base parameters and `TimeGrid.uniform(horizon=1.0, n_steps=1)`
- **THEN** the sample mean and the sample variance of X at t = 1, and the sample mean of the price at t = 1, agree with `mean_log_price(1.0)`, `variance_log_price(1.0)` and `mean_price(1.0)` within 4 standard errors, where the standard error of a sample variance uses the sample fourth central moment


<!-- @trace
source: add-merton-jump-diffusion
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/merton.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - tests/simulation/fakes.py
tests:
  - tests/models/test_merton.py
  - tests/simulation/test_process.py
-->

---
### Requirement: Euler simulation of the Merton model

`simulate` with `Scheme.EULER` SHALL work for `Merton` through the shared Euler step, which adds the jump increment.

#### Scenario: Euler agrees with the moments

- **WHEN** `simulate` is called with `Scheme.EULER`, 50 000 paths, a fixed seed, the base parameters and `TimeGrid.uniform(horizon=1.0, n_steps=250)`
- **THEN** the sample mean and the sample variance of X at t = 1, and the sample mean of the price at t = 1, agree with the closed-form moments within 4 standard errors, where the standard error of a sample variance uses the sample fourth central moment

<!-- @trace
source: add-merton-jump-diffusion
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/merton.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - tests/simulation/fakes.py
tests:
  - tests/models/test_merton.py
  - tests/simulation/test_process.py
-->