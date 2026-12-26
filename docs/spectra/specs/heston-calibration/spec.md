# heston-calibration Specification

## Purpose

The Heston calibration gives fast two-stage estimates of the Heston and HestonJump parameters from daily log prices: realized variance and regressions, with jump detection by bipower variation for HestonJump.

## Requirements

### Requirement: Two-stage Heston fit

The system SHALL provide `fit_heston_two_stage(log_prices, *, dt, window=21)` in `stochastic_sims_energy_markets.calibration`. With the log returns r = diff(log_prices), the blocks are the first ⌊len(r) / window⌋ non-overlapping groups of `window` returns, and h = window · dt. The function SHALL compute:

1. The realized variance of each block: v̂_k = (sum of r² in block k) / h.
2. The X stage: the least-squares fit of X_{k+1} = c + φ X_k, where X_k is the log price at the end of block k (X_0 is the first log price). Then κ_x = −ln(φ) / h and α = c / (1 − φ).
3. The variance stage: the least-squares fit, with no intercept, of (v̂_{k+1} − v̂_k) / √v̂_k on the regressors h / √v̂_k and −h √v̂_k. The two coefficients are κ_v θ and κ_v. σ_v is the standard deviation of the residuals (2 degrees of freedom less) divided by √h.
4. ρ: the correlation of the X residuals and the variance residuals.

It SHALL return a `HestonFit` (frozen, slots, keyword-only) with `params` (a `HestonParams` with these values, v0 = the last v̂ and s0 = e^(last log price)) and `realized_variance` (the read-only array of v̂). The system SHALL raise `EstimationError` (a subclass of `ValueError`, exported) with a message that names the cause if a block has v̂ = 0, if φ is not in (0, 1), if κ_v or θ is not > 0, or if `HestonParams` refuses the values. The X stage SHALL be checked before the variance stage. The system SHALL raise `InvalidParameterError` if `log_prices` is not 1-D and finite with at least 4 · window + 1 values, if `dt` is not finite and > 0, or if `window` is not a whole number ≥ 2 (a bool is refused).

#### Scenario: Recover the variance parameters

- **WHEN** 25200 daily steps (dt = 1/252) of `Heston` with s0 = 60, v0 = 0.12, κ_x = 0.3, α = ln 60, κ_v = 4, θ = 0.12, σ_v = 0.6, ρ = 0.2 are simulated with `Scheme.EULER` and seed 20261226, and `fit_heston_two_stage` gets the log prices
- **THEN** θ is within 15 % of 0.12, κ_v is within 25 % of 4 and σ_v is within 25 % of 0.6; `realized_variance` has 1200 values; `params.v0` is the last of them and `params.s0` is e^(last log price)

#### Scenario: Explosive log price

- **WHEN** the log prices are 1e-4 t² + 0.01 (−1)^t for t = 0 to 420
- **THEN** the call raises `EstimationError` with "phi" in the message

#### Scenario: Variance that does not revert

- **WHEN** the log prices follow x_(t+1) = 0.98 x_t + 0.005 e^(t/500) z_t for t = 0 to 2519, with x_0 = 0 and standard normal z_t from seed 20261226
- **THEN** the call raises `EstimationError` with "variance does not revert" in the message

#### Scenario: Constant price

- **WHEN** the log prices are 421 values of 4.0
- **THEN** the call raises `EstimationError` with "realized variance" in the message

#### Scenario: Invalid two-stage inputs

- **WHEN** the log prices have 84 values with window 21, or contain a NaN, or are 2-D, or dt is 0, or window is 1, 2.5 or True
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
### Requirement: Jump detection

The system SHALL provide `detect_jumps(returns, *, dt, window=21, threshold=4.0)`. For each index t ≥ window, the bipower variation is b_t = (π/2) · the mean of |r_j| |r_{j+1}| for j = t − window to t − 2. The return r_t SHALL be flagged when |r_t| > threshold · √b_t. Indexes t < window SHALL NOT be flagged. The function SHALL return a `JumpDetection` (frozen, slots, keyword-only) with `flags` (a read-only bool array with the length of `returns`) and `jumps`: a `CompoundPoissonJumps` with intensity = (number of flags) / (len(returns) · dt) and `NormalJumpSizes` with the mean and the standard deviation (1 degree of freedom less) of the flagged returns. With 0 flags the mean SHALL be 0, and with fewer than 2 flags the std SHALL be 0. The system SHALL raise `InvalidParameterError` if `returns` is not 1-D and finite with more than `window` values, if `dt` is not finite and > 0, if `window` is not a whole number ≥ 3, or if `threshold` is not finite and > 0.

#### Scenario: Injected jumps are found

- **WHEN** 5000 normal returns with std 0.02 (seed 20261226) get +0.25 added at index 1000, −0.25 at 2000, −0.3 at 3000 and +0.2 at 4000, and `detect_jumps` uses dt = 1/252, window 63 and threshold 4
- **THEN** the flags are True only at the indexes 1000, 2000, 3000 and 4000, the intensity is 4 / (5000 / 252), and the jump mean is the mean of the 4 flagged returns

#### Scenario: Calm returns have no jumps

- **WHEN** the returns alternate +0.01 and −0.01, 200 values
- **THEN** no return is flagged, the intensity is 0, and the jump mean and std are 0

#### Scenario: Invalid detection inputs

- **WHEN** the returns have 21 values with window 21, or contain an inf, or the window is 2, or the threshold is 0 or NaN, or dt is −1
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
### Requirement: Two-stage Heston fit with jumps

The system SHALL provide `fit_heston_jump_two_stage(log_prices, *, dt, window=21, threshold=4.0)`. It SHALL call `detect_jumps` on the log returns with the same `dt`, `window` and `threshold`. It SHALL do the variance stage of `fit_heston_two_stage` on the returns with each flagged return set to 0, and the X stage on the full log prices. Then α = c / (1 − φ) − λ m / κ_x, with λ and m from the detected jumps, because each jump decays at the speed κ_x. It SHALL return a `HestonJumpFit` (frozen, slots, keyword-only) with `params` (a `HestonParams`), `jumps` (the detected `CompoundPoissonJumps`), `realized_variance` (of the clean returns) and `jump_flags`. The input checks and the errors SHALL be those of `fit_heston_two_stage` and `detect_jumps`.

#### Scenario: Jumps are removed before the variance stage

- **WHEN** 25200 daily steps (dt = 1/252) of `HestonJump` with the Heston parameters of the scenario "Recover the variance parameters" and jumps λ = 2, m = −0.05, s = 0.12 are simulated with `Scheme.EULER` and seed 20261226
- **THEN** θ is within 15 % of 0.12, κ_v within 25 % of 4 and σ_v within 25 % of 0.6; the detected intensity is between 1.0 and 3.0; `jump_flags` equals the flags of `detect_jumps` on the log returns; and σ_v of `fit_heston_two_stage` on the same log prices is more than 2 times σ_v of this fit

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