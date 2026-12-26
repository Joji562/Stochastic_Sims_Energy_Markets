# mean-reverting-jump-model Specification

## Purpose

The mean-reverting jump model simulates an energy spot price whose log price reverts to a level and has pluggable compound Poisson jumps that decay back to that level. It is the Merton model with mean reversion, and the Heston model with jumps with a constant variance.

## Requirements

### Requirement: Mean-reverting jump parameters

The system SHALL provide `MeanRevertingJumpParams(*, s0, kappa, alpha, sigma)` in `stochastic_sims_energy_markets.models`, a frozen, slots, keyword-only dataclass. s0 is the start price, kappa the speed of reversion per year, alpha the level of the log price and sigma the volatility per square root of a year. All four values SHALL be finite, and s0, kappa and sigma SHALL be > 0. Otherwise the system SHALL raise `InvalidParameterError` with the name of the wrong field in the message.

#### Scenario: Invalid parameters

- **WHEN** the parameters get s0 = 0, or kappa = 0, or sigma = -0.1, or alpha = NaN, or kappa = infinity, with the other values s0 = 50, kappa = 2, alpha = 4, sigma = 0.3
- **THEN** each call raises `InvalidParameterError`, and the message names the wrong field


<!-- @trace
source: 01-add-mean-reverting-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_mixture.py
  - src/stochastic_sims_energy_markets/calibration/mean_reverting_jump_fit.py
  - src/stochastic_sims_energy_markets/calibration/merton_fit.py
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/mean_reverting_jump.py
tests:
  - tests/calibration/test_mean_reverting_jump_fit.py
  - tests/models/test_mean_reverting_jump.py
-->

---
### Requirement: Mean-reverting jump dynamics

The system SHALL provide `MeanRevertingJump(params, *, jumps)`, where `params` is a `MeanRevertingJumpParams` and `jumps` is a `CompoundPoissonJumps`. It is a `StochasticProcess` with 1 factor and 1 Brownian motion. The state is the log price X:

    dX = kappa·(alpha − X) dt + sigma dW + J dN
    N is a Poisson process with intensity jumps.intensity, and J has the distribution jumps.sizes

- The properties `params` and `jumps` SHALL return the constructor arguments.
- `initial_state()` SHALL return `[ln s0]`, `drift` SHALL return kappa·(alpha − X), `diffusion` SHALL return sigma with the shape `(n_paths, 1, 1)`, and `price` SHALL return e^X.
- `has_exact_solution` SHALL be `False`, and `has_jumps` SHALL be `True`.
- `jump_increment(state, *, t, dt, rng)` SHALL return `jumps.sum_in_step(n_paths=n_paths, dt=dt, rng=rng)` with the shape `(n_paths, 1)`.

The drift SHALL NOT contain a jump compensator. `MeanRevertingJump` SHALL accept all `JumpSizes`, also with an infinite `exp_moment`.

The base model of the scenarios is `MeanRevertingJump(MeanRevertingJumpParams(s0=50.0, kappa=2.0, alpha=4.0, sigma=0.3), jumps=CompoundPoissonJumps(intensity=2.0, sizes=NormalJumpSizes(mean=0.1, std=0.15)))`.

#### Scenario: Model definition

- **WHEN** the base model is created
- **THEN** `params` and `jumps` are the constructor arguments, `n_factors` is 1, `n_brownian` is 1, `has_exact_solution` is `False`, `has_jumps` is `True`, `initial_state()` returns `[ln 50]`, `drift` of the state `[[3.0]]` returns `[[2.0]]`, `diffusion` of the same state returns `[[[0.3]]]`, and `price` of the state `[[ln 50]]` returns `[50.0]`

#### Scenario: Jumps come from the jump part

- **WHEN** `jump_increment` of the base model with `NormalJumpSizes(mean=0.1, std=0.0)` is called for 10 000 paths with `dt = 1.0` and a fixed seed
- **THEN** the shape is (10 000, 1), each value divided by 0.1 is a whole number from 0 up, and some values are not 0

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
source: 01-add-mean-reverting-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_mixture.py
  - src/stochastic_sims_energy_markets/calibration/mean_reverting_jump_fit.py
  - src/stochastic_sims_energy_markets/calibration/merton_fit.py
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/mean_reverting_jump.py
tests:
  - tests/calibration/test_mean_reverting_jump_fit.py
  - tests/models/test_mean_reverting_jump.py
-->

---
### Requirement: Closed-form moments of the mean-reverting jump model

With `lam = jumps.intensity`, `m1 = jumps.sizes.first_moment` and `m2 = jumps.sizes.second_moment`:

- `mean_log_price(t)` SHALL return `ln(s0)·e^(−kappa·t) + (alpha + lam·m1/kappa)·(1 − e^(−kappa·t))`.
- `variance_log_price(t)` SHALL return `(sigma² + lam·m2)·(1 − e^(−2·kappa·t)) / (2·kappa)`.

Both methods SHALL raise `InvalidParameterError` if `t` is less than 0 or not finite.

#### Scenario: Known moment values

- **WHEN** the two moments are calculated for the base model
- **THEN** the values agree with the table to 6 decimal places

##### Example: three times

| t | mean_log_price | variance_log_price |
| - | -------------- | ------------------ |
| 0 | 3.912023 | 0.000000 |
| 1 | 4.074560 | 0.038040 |
| 10 | 4.100000 | 0.038750 |

#### Scenario: Moments with exponential sizes

- **WHEN** the two moments are calculated for the base model with `ExponentialJumpSizes(mean=0.2)`
- **THEN** the values agree with the table to 6 decimal places

##### Example: exponential sizes

| t | mean_log_price | variance_log_price |
| - | -------------- | ------------------ |
| 1 | 4.161027 | 0.061355 |
| 10 | 4.200000 | 0.062500 |

#### Scenario: Same moments as HestonJump

- **WHEN** the moments of the base model and of `HestonJump(HestonParams(s0=50.0, v0=0.09, kappa_x=2.0, alpha=4.0, kappa_v=3.0, theta=0.09, sigma_v=1e-8, rho=0.0), jumps=...)` with the same jumps are calculated at t = 0.5, 1 and 10
- **THEN** each pair of values agrees to an absolute tolerance of 1e-12

#### Scenario: Invalid time is rejected

- **WHEN** `mean_log_price` or `variance_log_price` is called with `t = -1.0` or `t = NaN`
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: 01-add-mean-reverting-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_mixture.py
  - src/stochastic_sims_energy_markets/calibration/mean_reverting_jump_fit.py
  - src/stochastic_sims_energy_markets/calibration/merton_fit.py
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/mean_reverting_jump.py
tests:
  - tests/calibration/test_mean_reverting_jump_fit.py
  - tests/models/test_mean_reverting_jump.py
-->

---
### Requirement: Euler simulation of the mean-reverting jump model

`simulate` with `Scheme.EULER` SHALL work for `MeanRevertingJump` through the shared Euler step, which adds `jump_increment` after the Brownian part.

#### Scenario: Euler agrees with the moments

- **WHEN** `simulate` is called with `Scheme.EULER`, 50 000 paths, a fixed seed, the base model and `TimeGrid.uniform(horizon=1.0, n_steps=250)`
- **THEN** the sample mean and the sample variance of X at t = 1 agree with `mean_log_price(1.0)` and `variance_log_price(1.0)` within 4 standard errors, where the standard error of a sample variance uses the sample fourth central moment

#### Scenario: Euler with exponential jumps

- **WHEN** `simulate` is called as in "Euler agrees with the moments", but with the base model with `ExponentialJumpSizes(mean=0.2)`
- **THEN** the sample mean and the sample variance of X at t = 1 agree with `mean_log_price(1.0)` and `variance_log_price(1.0)` within 4 standard errors, with the same standard errors

<!-- @trace
source: 01-add-mean-reverting-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_mixture.py
  - src/stochastic_sims_energy_markets/calibration/mean_reverting_jump_fit.py
  - src/stochastic_sims_energy_markets/calibration/merton_fit.py
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/mean_reverting_jump.py
tests:
  - tests/calibration/test_mean_reverting_jump_fit.py
  - tests/models/test_mean_reverting_jump.py
-->