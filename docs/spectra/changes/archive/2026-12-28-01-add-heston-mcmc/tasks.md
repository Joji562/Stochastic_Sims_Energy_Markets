## 1. Diagnostics

- [x] 1.1 Add `effective_sample_size` in `calibration/diagnostics.py` (design decision "Diagnostics without rank normalization"), with tests first in `tests/calibration/test_diagnostics.py` for the scenarios of the requirement "Effective sample size"; verification: `uv run pytest tests/calibration/test_diagnostics.py` passes.
- [x] 1.2 [after: 1.1] Add `r_hat` in `calibration/diagnostics.py`, with tests first for the scenarios of the requirement "Gelman-Rubin R-hat"; verification: the same test file passes.

## 2. Conditional draws

- [x] 2.1 Add `draw_regression`, `NigPrior` and `draw_slope_and_noise` in the private module `calibration/_gibbs.py` (design decisions "A private module for the conjugate draws" and "σ_v and ρ through φ and ω"), with tests first in `tests/calibration/test_gibbs.py` for the scenarios "Regression draw moments" and "Slope and noise draw moments" of the requirement "Conditional draws of the Heston sampler"; verification: `uv run pytest tests/calibration/test_gibbs.py` passes.
- [x] 2.2 [after: 2.1] Add `jump_probability` in `calibration/_gibbs.py` (design decision "Jump indicators with the jump size integrated out"), with the test of the scenario "Jump probability formula" first; verification: the same test file passes.
- [x] 2.3 [after: 2.2] Add `GibbsState` and `variance_log_target` in `calibration/_gibbs.py` (design decision "A variance value at every date, also at the last date"), with the test of the scenario "Variance target matches joint density" of the requirement "Variance step of the Heston sampler" first; verification: the same test file passes.
- [x] 2.4 [after: 2.3] Add the variance step: the even and odd update with the log random-walk proposal and the burn-in adaptation (design decisions "Log random-walk proposal with an even and odd update" and "The step size adapts only in the burn-in"), with the test of the scenario "Step size adapts only in the burn-in" first; verification: the same test file passes.

## 3. Sampler

- [x] 3.1 Add `HestonPriors` and `McmcSettings` in `calibration/heston_mcmc.py` with the defaults and checks of the design decision "Default priors", with tests first in `tests/calibration/test_heston_mcmc.py` for the scenarios of the requirement "Priors and settings of the Heston sampler"; verification: `uv run pytest tests/calibration/test_heston_mcmc.py` passes.
- [x] 3.2 [after: 2.4, 3.1] Add the start state of the sampler from the two-stage fits (design decision "Start values from the two-stage fits"), with a test that the start `GibbsState` holds the two-stage values, the detected jump flags and a positive variance path of n + 1 values; verification: the same test file passes.
- [x] 3.3 [after: 3.2] Add the steps 2 to 7 of one sweep with the formulas of the requirement "Conditional draws of the Heston sampler" (design decisions "Weighted drift regressions with the other shock removed", "The price regression uses the centered log price" and "Draws without mean reversion are refused"), with tests first that a sweep keeps all values valid and that a refused regression keeps the current coefficients; verification: the same test file passes.
- [x] 3.4 [after: 3.3] Add `fit_heston_mcmc` and `HestonMcmcFit` for the requirement "Heston MCMC fit" (design decision "Gibbs sampler on the Euler model with Bernoulli jumps"), with tests first for the scenarios "Same seed gives same draws" and "Invalid MCMC inputs"; verification: the same test file passes, and the time of one sweep with 3597 simulated dates is measured and written in the completion report.
  - Measured on 2026-12-28: 100 sweeps 0.07 s and 1100 sweeps 0.74 s with 3597 simulated dates, so one sweep takes approximately 0.67 ms (the design estimate was 3 to 6 ms). 20000 sweeps on WTI: approximately 13 s.
- [x] 3.5 [after: 3.4] Add the methods `values`, `params_at` and `jumps_at` for the requirement "Draws as model parameters", with tests first for the scenarios "A draw as model parameters" and "Invalid draw access"; verification: the same test file passes.
- [x] 3.6 [after: 3.5] Add the recovery tests for the scenarios "Recover HestonJump parameters" and "Fit Heston without jumps", and export `HestonPriors`, `McmcSettings`, `HestonMcmcFit`, `fit_heston_mcmc`, `effective_sample_size` and `r_hat` from `calibration/__init__.py`; verification: the same test file passes, the run time of each recovery test is written in the completion report and is less than 10 s, and a failed quantile check or a slower run is reported to the user before any change of the scenario.
  - Measured on 2026-12-28: "Recover HestonJump parameters" 1.47 s and "Fit Heston without jumps" 0.95 s; both passed on the first run with seed 20261228. In the recovery fit the effective sample size of sigma_v was 8 of 1800 draws and its 95 % interval (0.514 to 0.685) did not contain 0.5; kappa_x (not tested) was 2.24 with the 95 % interval 1.38 to 3.12 (true 1). Reported to the user.

## 4. Gates

- [x] 4.1 [after: 1.2, 3.6] Run the six quality gates and `spxa coverage 01-add-heston-mcmc`; verification: all six gates pass and the coverage shows that each spec scenario has a test.
