# mean-reverting-jump-calibration Specification

## Purpose

The mean-reverting jump calibration gives the log-likelihood of daily log prices under the mean-reverting jump model with normal jump sizes, and fits the model parameters and the jumps by maximum likelihood.

## Requirements

### Requirement: Mean-reverting jump log-likelihood

The system SHALL provide `mean_reverting_jump_log_likelihood(log_prices, *, params, jumps, dt, n_max=10)` in `stochastic_sims_energy_markets.calibration`. `log_prices` is a 1-D array of log spot prices with equal steps of `dt` years. The function SHALL return the sum over the steps t of ln p(x_(t+1) | x_t), with

p(x_(t+1) | x_t) = sum for n = 0 to n_max of e^(−λ dt) (λ dt)^n / n! · φ(x_(t+1); x_t e^(−κ dt) + α (1 − e^(−κ dt)) + n m, σ² (1 − e^(−2κ dt)) / (2κ) + n s²)

where κ, α, σ come from `params`, λ = `jumps.intensity`, m = `jumps.sizes.mean` and s = `jumps.sizes.std`. This is the exact Ornstein-Uhlenbeck step plus the jumps of the step without decay in that step. The sum SHALL use log-sum-exp. When λ = 0, only the term n = 0 SHALL count. The system SHALL raise `InvalidParameterError` if `jumps.sizes` is not a `NormalJumpSizes`, if `log_prices` is not 1-D with at least 2 values that are all finite, if `dt` is not finite and > 0, or if `n_max` is not a whole number ≥ 1 (a bool is refused).

#### Scenario: Mixture equals a direct sum

- **WHEN** the function gets the log prices (4.0, 4.01, 3.98, 4.05), κ = 2, α = 4, σ = 0.3, λ = 5, m = -0.02, s = 0.08, dt = 1/252 and n_max = 10
- **THEN** the result equals the sum over the 3 steps of the log of the direct sum of the 11 weighted normal densities, to a relative tolerance of 1e-12

#### Scenario: No jumps gives the AR(1) likelihood

- **WHEN** λ = 0 and the other values are as in the scenario "Mixture equals a direct sum"
- **THEN** the result equals the sum of the normal log densities with mean x_t e^(−κ dt) + α (1 − e^(−κ dt)) and variance σ² (1 − e^(−2κ dt)) / (2κ), to a relative tolerance of 1e-12

#### Scenario: Invalid likelihood inputs

- **WHEN** the sizes are `ExponentialJumpSizes(0.1)`, or the log prices have 1 value or a NaN, or the log prices are 2-D, or dt is 0, or n_max is 0, 1.5 or True
- **THEN** each call raises `InvalidParameterError`

#### Scenario: Merton likelihood does not change

- **WHEN** `merton_log_likelihood` is called with the inputs of the merton-calibration scenario "Mixture equals a direct sum"
- **THEN** the result equals the direct sum to a relative tolerance of 1e-12, as before this change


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
### Requirement: Mean-reverting jump maximum likelihood fit

The system SHALL provide `fit_mean_reverting_jump(log_prices, *, dt, start_jumps, start=None)`, with `start_jumps` a `CompoundPoissonJumps` with `NormalJumpSizes` and `start` a `MeanRevertingJumpParams` or None. It SHALL call `fit_maximum_likelihood` on `mean_reverting_jump_log_likelihood` with the names ("kappa", "alpha", "sigma", "intensity", "jump_mean", "jump_std") and the transforms Positive, Free, Positive, Positive, Free, Positive.

When `start` is None, the start values of κ, α and σ SHALL come from the least-squares regression x_(t+1) = c + φ x_t + u_t: κ = −ln(φ)/dt, α = c/(1 − φ), and σ = std(u) · √(2κ / (1 − φ²)), with std(u) computed with 2 degrees of freedom removed. If φ is not in (0, 1), the system SHALL raise `EstimationError` with "phi" in the message. When `start` is None, `log_prices` SHALL have at least 4 values; otherwise the system SHALL raise `InvalidParameterError` with "log_prices" in the message.

It SHALL return a `MeanRevertingJumpFit` (frozen, slots, keyword-only) with `params` (a `MeanRevertingJumpParams` with the fitted κ, α, σ and s0 = e^(last log price)), `jumps` (the fitted `CompoundPoissonJumps`) and `result` (the `FitResult`). `result.log_likelihood` SHALL equal `mean_reverting_jump_log_likelihood` at the fitted values. The system SHALL raise `InvalidParameterError` if `start_jumps.sizes` is not a `NormalJumpSizes`, if its std is 0, or if `start_jumps.intensity` is 0; the message SHALL name the start value that is wrong.

#### Scenario: Simulate then fit the model

- **WHEN** 10080 daily steps (dt = 1/252) of `MeanRevertingJump` with s0 = 60, κ = 3, α = ln 60, σ = 0.3, λ = 10, m = 0.05, s = 0.06 are simulated with `Scheme.EULER` and seed 20261226, and `fit_mean_reverting_jump` starts with `start=None` and λ = 5, m = 0, s = 0.1
- **THEN** `result.success` is True, every estimate is within 4 standard errors of its true value, `params.s0` equals e^(last log price), and `result.log_likelihood` equals the likelihood at the fitted values to a relative tolerance of 1e-12

#### Scenario: Fit from an explicit start

- **WHEN** `fit_mean_reverting_jump` gets the log prices of "Simulate then fit the model" and `start` with κ = 1, α = 4, σ = 0.2
- **THEN** `result.success` is True and every estimate is within 4 standard errors of its true value

#### Scenario: No reversion in the data

- **WHEN** `fit_mean_reverting_jump` gets the log prices x_(t+1) = 1.002 x_t + 0.001 z_t for t = 0 to 998, with x_0 = 1, standard normal z_t from seed 20261226, and `start=None`
- **THEN** the call raises `EstimationError` with "phi" in the message

#### Scenario: Too short for the AR(1) start

- **WHEN** `fit_mean_reverting_jump` gets the log prices (4.0, 4.1, 4.05) and `start=None`
- **THEN** the call raises `InvalidParameterError` with "log_prices" in the message

#### Scenario: Invalid start jumps

- **WHEN** `fit_mean_reverting_jump` gets start jumps with `ExponentialJumpSizes(0.1)`, or with `NormalJumpSizes(0.0, 0.0)`, or with the intensity 0
- **THEN** each call raises `InvalidParameterError`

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