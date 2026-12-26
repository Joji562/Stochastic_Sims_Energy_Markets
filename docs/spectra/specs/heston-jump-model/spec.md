# heston-jump-model Specification

## Purpose

The Heston model with jumps simulates an energy spot price whose log price has mean reversion, a stochastic CIR variance and pluggable compound Poisson jumps. It gives volatility clusters and sudden price spikes that decay, which neither the Heston model nor the Merton model gives alone.

## Requirements

### Requirement: Heston jump dynamics

The system SHALL provide `HestonJump(params, *, jumps)`, where `params` is a `HestonParams` and `jumps` is a `CompoundPoissonJumps`. It is a `StochasticProcess` with 2 factors and 2 Brownian motions. The state is `[X, v]`, where X is the log price and v is the variance:

    dX = kappa_x·(alpha − X) dt + √(v+) dW1 + J dN
    dv = kappa_v·(theta − v+) dt + sigma_v·√(v+) dW2,   dW1·dW2 = rho dt,   v+ = max(v, 0)
    N is a Poisson process with intensity jumps.intensity, and J has the distribution jumps.sizes

- The properties `params` and `jumps` SHALL return the constructor arguments.
- `initial_state`, `drift`, `diffusion` and `price` SHALL return the same values as `Heston(params)` for the same state.
- `has_exact_solution` SHALL be `False`, and `has_jumps` SHALL be `True`.
- `jump_increment(state, *, t, dt, rng)` SHALL return an array with the shape `(n_paths, 2)`, with `jumps.sum_in_step(n_paths=n_paths, dt=dt, rng=rng)` in column 0 and 0.0 in column 1.

The drift SHALL NOT contain a jump compensator. `HestonJump` SHALL accept all `JumpSizes`, also with an infinite `exp_moment`.

The base model of the scenarios is `HestonJump(HestonParams(s0=50.0, v0=0.16, kappa_x=2.0, alpha=4.0, kappa_v=3.0, theta=0.09, sigma_v=0.5, rho=0.4), jumps=CompoundPoissonJumps(intensity=2.0, sizes=NormalJumpSizes(mean=0.1, std=0.15)))`.

#### Scenario: Model definition

- **WHEN** the base model is created
- **THEN** `params` and `jumps` are the constructor arguments, `n_factors` is 2, `n_brownian` is 2, `has_exact_solution` is `False`, `has_jumps` is `True`, `initial_state()` returns `[ln 50, 0.16]`, `drift` of the state `[[3.0, 0.04]]` returns `[[2.0, 0.15]]`, `diffusion` of the same state returns `[[[0.2, 0.0], [0.04, 0.0916515139]]]` to 9 decimal places, and `price` of the state `[[ln 50, 0.04]]` returns `[50.0]`

#### Scenario: Jumps only in the log price

- **WHEN** `jump_increment` of the base model with `NormalJumpSizes(mean=0.1, std=0.0)` is called for 10 000 paths with `dt = 1.0` and a fixed seed
- **THEN** all the values in column 1 are 0.0, each value in column 0 divided by 0.1 is a whole number from 0 up, and some values in column 0 are not 0

#### Scenario: No jumps with zero intensity

- **WHEN** `jump_increment` of the base model with `intensity=0.0` is called for 1 000 paths with `dt = 1.0`
- **THEN** all the values are 0.0

#### Scenario: Large exponential jumps are accepted

- **WHEN** the base model is created with `ExponentialJumpSizes(mean=1.5)`, for which `exp_moment` is `math.inf`
- **THEN** the system raises no error

#### Scenario: Exact scheme is refused

- **WHEN** `simulate` is called with the base model and `Scheme.EXACT`
- **THEN** the system raises `ExactSolutionNotAvailableError` before the first step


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
### Requirement: Closed-form moments of the Heston jump model

With `h = Heston(params)`, `lam = jumps.intensity`, `m1 = jumps.sizes.first_moment` and `m2 = jumps.sizes.second_moment`:

- `mean_log_price(t)` SHALL return `h.mean_log_price(t) + lam·m1·(1 − e^(−kappa_x·t)) / kappa_x`.
- `variance_log_price(t)` SHALL return `h.variance_log_price(t) + lam·m2·(1 − e^(−2·kappa_x·t)) / (2·kappa_x)`.
- `mean_v(t)` SHALL return `h.mean_v(t)`, and `variance_v(t)` SHALL return `h.variance_v(t)`.

All four methods SHALL raise `InvalidParameterError` if `t` is less than 0 or not finite.

#### Scenario: Known moment values

- **WHEN** the four moments are calculated for the base model
- **THEN** the values agree with the table to 6 decimal places

##### Example: three times

| t | mean_log_price | variance_log_price | mean_v | variance_v |
| - | -------------- | ------------------ | ------ | ---------- |
| 0 | 3.912023 | 0.000000 | 0.160000 | 0.000000 |
| 1 | 4.074560 | 0.040243 | 0.093485 | 0.004017 |
| 10 | 4.100000 | 0.038750 | 0.090000 | 0.003750 |

#### Scenario: Moments with exponential sizes

- **WHEN** `mean_log_price` and `variance_log_price` are calculated for the base model with `ExponentialJumpSizes(mean=0.2)`
- **THEN** the values agree with the table to 6 decimal places

##### Example: exponential sizes

| t | mean_log_price | variance_log_price |
| - | -------------- | ------------------ |
| 1 | 4.161027 | 0.063558 |
| 10 | 4.200000 | 0.062500 |

#### Scenario: Invalid time is rejected

- **WHEN** `mean_log_price`, `variance_log_price`, `mean_v` or `variance_v` is called with `t = -1.0`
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
### Requirement: Euler simulation of the Heston jump model

`simulate` with `Scheme.EULER` SHALL work for `HestonJump` through the shared Euler step, which adds `jump_increment` after the Brownian part.

#### Scenario: Euler agrees with the moments

- **WHEN** `simulate` is called with `Scheme.EULER`, 50 000 paths, a fixed seed, the base model and `TimeGrid.uniform(horizon=1.0, n_steps=250)`
- **THEN** the sample mean and the sample variance of X and of v at t = 1 agree with `mean_log_price(1.0)`, `variance_log_price(1.0)`, `mean_v(1.0)` and `variance_v(1.0)` within 4 standard errors, where the standard error of a sample variance uses the sample fourth central moment

#### Scenario: Euler with exponential jumps

- **WHEN** `simulate` is called as in "Euler agrees with the moments", but with the base model with `ExponentialJumpSizes(mean=0.2)`
- **THEN** the sample mean and the sample variance of X at t = 1 agree with `mean_log_price(1.0)` and `variance_log_price(1.0)` within 4 standard errors, with the same standard errors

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