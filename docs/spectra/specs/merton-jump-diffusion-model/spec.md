# merton-jump-diffusion-model Specification

## Purpose

The Merton jump-diffusion model simulates a spot price whose log price is a Brownian motion with drift plus compound Poisson jumps with normal sizes, as in Merton (1976). It gives sudden large moves and fat tails at short horizons, which a diffusion cannot give.

## Requirements

### Requirement: Validated Merton parameters

The system SHALL provide `MertonParams`, a frozen dataclass with the keyword-only fields `s0`, `mu` and `sigma`. The system SHALL raise `InvalidParameterError` if a field is not finite, or if `s0` or `sigma` is not more than 0. The jump values are not in `MertonParams`: they are in the `CompoundPoissonJumps` that the caller gives to `Merton`.

#### Scenario: Valid parameters

- **WHEN** `MertonParams(s0=50.0, mu=0.05, sigma=0.3)` (the base parameters) or the same parameters with `mu=-0.1` are created
- **THEN** the system raises no error

#### Scenario: Invalid parameters

- **WHEN** `MertonParams` is created with a field that breaks a rule
- **THEN** the system raises `InvalidParameterError`, and the message contains the field name

##### Example: bad fields

| Field | Value | Reason |
| ----- | ----- | ------ |
| `s0` | 0.0 | not more than 0 |
| `sigma` | 0.0 | not more than 0 |
| `mu` | nan | not finite |
| `s0` | inf | not finite |


<!-- @trace
source: add-heston-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston_jump.py
  - src/stochastic_sims_energy_markets/models/jumps.py
  - src/stochastic_sims_energy_markets/models/merton.py
tests:
  - tests/models/test_heston_jump.py
  - tests/models/test_jumps.py
  - tests/models/test_merton.py
-->

---
### Requirement: Merton dynamics with jumps

The system SHALL provide `Merton(params, *, jumps)`, where `params` is a `MertonParams` and `jumps` is a `CompoundPoissonJumps`. It is a `StochasticProcess` with 1 factor and 1 Brownian motion. The state is the log price X:

    dX = (mu − sigma²/2 − intensity·k) dt + sigma dW + J dN,   k = E[e^J] − 1 = jumps.sizes.exp_moment − 1

The system SHALL raise `InvalidParameterError` if `jumps.sizes.exp_moment` is not finite, because the compensator needs E[e^J].

- The properties `params` and `jumps` SHALL return the constructor arguments.
- `initial_state` SHALL return `[ln s0]`.
- `drift` SHALL return `mu − sigma²/2 − intensity·k` for each path.
- `diffusion` SHALL return `sigma` for each path.
- `price` SHALL return `exp(X)`.
- `has_exact_solution` and `has_jumps` SHALL be `True`.
- `jump_increment(state, *, t, dt, rng)` SHALL return `jumps.sum_in_step(n_paths=n_paths, dt=dt, rng=rng)` as the shape `(n_paths, 1)`.

The base model of the scenarios is `Merton(MertonParams(s0=50.0, mu=0.05, sigma=0.3), jumps=CompoundPoissonJumps(intensity=2.0, sizes=NormalJumpSizes(mean=0.1, std=0.15)))`.

#### Scenario: Model definition

- **WHEN** the base model is created
- **THEN** `params` and `jumps` are the constructor arguments, `n_factors` is 1, `n_brownian` is 1, `has_exact_solution` and `has_jumps` are `True`, `initial_state()` returns `[ln 50]`, `drift` of the state `[[3.0], [4.0]]` returns `[[-0.230348581], [-0.230348581]]` to 9 decimal places, `diffusion` returns `[[[0.3]], [[0.3]]]`, and `price` of the state `[[ln 50]]` returns `[50.0]`

#### Scenario: No jumps with zero intensity

- **WHEN** `jump_increment` of the base model with `intensity=0.0` is called for 1 000 paths with `dt = 1.0`
- **THEN** all the values are 0.0

#### Scenario: Fixed jump size with zero jump_std

- **WHEN** `jump_increment` of the base model with `NormalJumpSizes(mean=0.1, std=0.0)` is called for 10 000 paths with `dt = 1.0` and a fixed seed
- **THEN** each value divided by 0.1 is a whole number from 0 up, and some values are not 0

#### Scenario: Infinite exp moment is rejected

- **WHEN** `Merton` is created with the base parameters and the jump sizes `ExponentialJumpSizes(mean=1.0)` or `NormalJumpSizes(mean=710.0, std=0.0)`
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: add-heston-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston_jump.py
  - src/stochastic_sims_energy_markets/models/jumps.py
  - src/stochastic_sims_energy_markets/models/merton.py
tests:
  - tests/models/test_heston_jump.py
  - tests/models/test_jumps.py
  - tests/models/test_merton.py
-->

---
### Requirement: Closed-form moments of the Merton model

With `x0 = ln s0`, `lam = jumps.intensity`, `k = jumps.sizes.exp_moment − 1`, `m1 = jumps.sizes.first_moment` and `m2 = jumps.sizes.second_moment`:

- `mean_log_price(t)` SHALL return `x0 + (mu − sigma²/2 − lam·k + lam·m1)·t`.
- `variance_log_price(t)` SHALL return `(sigma² + lam·m2)·t`.
- `mean_price(t)` SHALL return `s0·e^(mu·t)`.

All three methods SHALL raise `InvalidParameterError` if `t` is less than 0 or not finite.

#### Scenario: Known moment values

- **WHEN** the three moments are calculated for the base model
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
source: add-heston-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston_jump.py
  - src/stochastic_sims_energy_markets/models/jumps.py
  - src/stochastic_sims_energy_markets/models/merton.py
tests:
  - tests/models/test_heston_jump.py
  - tests/models/test_jumps.py
  - tests/models/test_merton.py
-->

---
### Requirement: Exact transition of the Merton model

`Merton.exact_advance` SHALL return `X + drift·dt + sigma·√dt·Z + jump_increment(X, t=t, dt=dt, rng=rng)`, where `Z` has independent standard normal values, one for each path. This transition is exact for all step sizes.

#### Scenario: One large exact step is correct

- **WHEN** `simulate` is called with `Scheme.EXACT`, 100 000 paths, a fixed seed, the base model and `TimeGrid.uniform(horizon=1.0, n_steps=1)`
- **THEN** the sample mean and the sample variance of X at t = 1, and the sample mean of the price at t = 1, agree with `mean_log_price(1.0)`, `variance_log_price(1.0)` and `mean_price(1.0)` within 4 standard errors, where the standard error of a sample variance uses the sample fourth central moment


<!-- @trace
source: add-heston-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston_jump.py
  - src/stochastic_sims_energy_markets/models/jumps.py
  - src/stochastic_sims_energy_markets/models/merton.py
tests:
  - tests/models/test_heston_jump.py
  - tests/models/test_jumps.py
  - tests/models/test_merton.py
-->

---
### Requirement: Euler simulation of the Merton model

`simulate` with `Scheme.EULER` SHALL work for `Merton` through the shared Euler step, which adds the jump increment.

#### Scenario: Euler agrees with the moments

- **WHEN** `simulate` is called with `Scheme.EULER`, 50 000 paths, a fixed seed, the base model and `TimeGrid.uniform(horizon=1.0, n_steps=250)`
- **THEN** the sample mean and the sample variance of X at t = 1, and the sample mean of the price at t = 1, agree with the closed-form moments within 4 standard errors, where the standard error of a sample variance uses the sample fourth central moment

<!-- @trace
source: add-heston-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston_jump.py
  - src/stochastic_sims_energy_markets/models/jumps.py
  - src/stochastic_sims_energy_markets/models/merton.py
tests:
  - tests/models/test_heston_jump.py
  - tests/models/test_jumps.py
  - tests/models/test_merton.py
-->