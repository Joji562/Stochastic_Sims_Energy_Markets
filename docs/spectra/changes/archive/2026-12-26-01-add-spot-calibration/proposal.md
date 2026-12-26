## Why

The repo can calibrate only the two Schwartz models (change 03-add-calibration-fit). The design of that change ("Plan for the other models") says that Merton, Heston and HestonJump can use `fit_maximum_likelihood` when they have a log-likelihood or another estimator. The next change (02-add-examples-notebook) calibrates all five models to EIA data in a notebook, and that notebook must call tested library code. A scratch script on WTI daily data (10302 returns, 1983 to 2024) showed that each method below runs in less than 1 second (measured).

## What Changes

- Add `merton_log_likelihood` and `fit_merton`. The density of a log return is the exact Poisson mixture of normals. `fit_merton` uses `fit_maximum_likelihood`.
- Add `fit_heston_two_stage`: realized variance for each block of returns, a regression for the CIR variance, an AR(1) regression for the log price, and the correlation of the two residuals.
- Add `detect_jumps` (bipower variation and a threshold) and `fit_heston_jump_two_stage`. That function removes the flagged jumps before the variance stage.
- Add the result types `MertonFit`, `HestonFit`, `JumpDetection` and `HestonJumpFit`, and the error `EstimationError`.
- Export all new names from `stochastic_sims_energy_markets.calibration`.

## Non-Goals

- A particle filter maximum likelihood fit for Heston and HestonJump. This is the exact method. It is a later change.
- Standard errors for the two-stage estimators. The estimators are regressions on estimated variances, so the usual regression standard errors are not correct.
- Calibration to option prices. EIA has no option data.
- Jump sizes other than `NormalJumpSizes` in the Merton likelihood. With other sizes the mixture has no closed form.
- A bias correction for the two-stage method (σ_v too high, ρ too near 0, κ_x too high). The design records the measured bias.

## Capabilities

### New Capabilities

- `merton-calibration`: the exact Merton log-likelihood of daily log prices and its maximum likelihood fit.
- `heston-calibration`: two-stage estimators for Heston and HestonJump, and jump detection with bipower variation.

### Modified Capabilities

(none)

## Impact

- New files: src/stochastic_sims_energy_markets/calibration/merton_fit.py, src/stochastic_sims_energy_markets/calibration/heston_fit.py, src/stochastic_sims_energy_markets/calibration/_series.py (shared input checks of the time series), tests/calibration/test_merton_fit.py, tests/calibration/test_heston_fit.py.
- Changed file: src/stochastic_sims_energy_markets/calibration/__init__.py (new exports).
- No new dependency. No change to the models, the simulation engine or `fit_maximum_likelihood`.
