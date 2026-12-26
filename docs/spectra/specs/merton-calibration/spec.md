# merton-calibration Specification

## Purpose

The Merton calibration gives the exact log-likelihood of daily log prices under the Merton jump-diffusion model with normal jump sizes, and fits the model parameters and the jumps by maximum likelihood.

## Requirements

### Requirement: Merton log-likelihood

The system SHALL provide `merton_log_likelihood(log_prices, *, params, jumps, dt, n_max=10)` in `stochastic_sims_energy_markets.calibration`. `log_prices` is a 1-D array of log spot prices with equal steps of `dt` years. The function SHALL return the sum over the log returns r = diff(log_prices) of ln p(r), with

p(r) = sum for n = 0 to n_max of e^(-λ dt) (λ dt)^n / n! · φ(r; a + n m, σ² dt + n s²)

where a = (μ − σ²/2 − λ k) dt, k = e^(m + s²/2) − 1, λ = `jumps.intensity`, m = `jumps.sizes.mean`, s = `jumps.sizes.std`, μ = `params.mu` and σ = `params.sigma`. This is the drift of `Merton.exact_advance`. The sum SHALL use log-sum-exp, so that no term underflows to 0. When λ = 0, only the term n = 0 SHALL count. The system SHALL raise `InvalidParameterError` if `jumps.sizes` is not a `NormalJumpSizes`, if `log_prices` is not 1-D with at least 2 values that are all finite, if `dt` is not finite and > 0, or if `n_max` is not a whole number ≥ 1 (a bool is refused).

#### Scenario: Mixture equals a direct sum

- **WHEN** the function gets the log prices (0.0, 0.01, -0.02, 0.05), μ = 0.1, σ = 0.3, λ = 5, m = -0.02, s = 0.08, dt = 1/252 and n_max = 10
- **THEN** the result equals the sum over the 3 returns of the log of the direct sum of the 11 weighted normal densities, to a relative tolerance of 1e-12

#### Scenario: No jumps gives the normal likelihood

- **WHEN** λ = 0 and the other values are as in the scenario "Mixture equals a direct sum"
- **THEN** the result equals the sum of the normal log densities with mean (μ − σ²/2) dt and variance σ² dt, to a relative tolerance of 1e-12

#### Scenario: Invalid likelihood inputs

- **WHEN** the sizes are `ExponentialJumpSizes(0.1)`, or the log prices have 1 value or a NaN, or the log prices are 2-D, or dt is 0, or n_max is 0, 1.5 or True
- **THEN** each call raises `InvalidParameterError`


<!-- @trace
source: 01-add-spot-calibration
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_series.py
  - src/stochastic_sims_energy_markets/calibration/heston_fit.py
  - src/stochastic_sims_energy_markets/calibration/merton_fit.py
tests:
  - tests/calibration/test_heston_fit.py
  - tests/calibration/test_merton_fit.py
-->

---
### Requirement: Merton maximum likelihood fit

The system SHALL provide `fit_merton(log_prices, *, dt, start, start_jumps)`, with `start` a `MertonParams` and `start_jumps` a `CompoundPoissonJumps` with `NormalJumpSizes`. It SHALL call `fit_maximum_likelihood` on `merton_log_likelihood` with the names ("mu", "sigma", "intensity", "jump_mean", "jump_std") and the transforms Free, Positive, Positive, Free, Positive. It SHALL return a `MertonFit` (frozen, slots, keyword-only) with `params` (a `MertonParams` with the fitted μ and σ and s0 = e^(last log price)), `jumps` (the fitted `CompoundPoissonJumps`) and `result` (the `FitResult`). `result.log_likelihood` SHALL equal `merton_log_likelihood` at the fitted values. The system SHALL raise `InvalidParameterError` if `start_jumps.sizes` is not a `NormalJumpSizes`, if its std is 0, or if `start_jumps.intensity` is 0; the message SHALL name the start value that is wrong.

#### Scenario: Simulate then fit the Merton model

- **WHEN** 10080 daily steps (dt = 1/252) of `Merton` with s0 = 60, μ = 0.05, σ = 0.3, λ = 10, m = -0.03, s = 0.06 are simulated with `Scheme.EXACT` and seed 20261226, and `fit_merton` starts from μ = 0, σ = 0.2, λ = 5, m = 0, s = 0.1
- **THEN** `result.success` is True, every estimate is within 4 standard errors of its true value, and `params.s0` equals e^(last log price)

#### Scenario: Invalid start jumps

- **WHEN** `fit_merton` gets start jumps with `ExponentialJumpSizes(0.1)`, or with `NormalJumpSizes(0.0, 0.0)`, or with the intensity 0
- **THEN** each call raises `InvalidParameterError`

<!-- @trace
source: 01-add-spot-calibration
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_series.py
  - src/stochastic_sims_energy_markets/calibration/heston_fit.py
  - src/stochastic_sims_energy_markets/calibration/merton_fit.py
tests:
  - tests/calibration/test_heston_fit.py
  - tests/calibration/test_merton_fit.py
-->