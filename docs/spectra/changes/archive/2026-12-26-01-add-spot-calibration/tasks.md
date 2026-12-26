## 1. Merton calibration

- [x] 1.1 Implement `merton_log_likelihood` in `calibration/merton_fit.py` (Requirement "Merton log-likelihood": the exact Poisson mixture with a fixed number of terms n_max, as in the design decision "Merton uses the exact Poisson mixture with a fixed number of terms", with log-sum-exp and the input checks); verification: the tests for the scenarios "Mixture equals a direct sum", "No jumps gives the normal likelihood" and "Invalid likelihood inputs" in `tests/calibration/test_merton_fit.py` fail first and then pass.
- [x] 1.2 [after: 1.1] Implement `fit_merton` and `MertonFit` (Requirement "Merton maximum likelihood fit": names, transforms, s0 from the last log price); verification: the tests for "Simulate then fit the Merton model" and "Invalid start jumps" fail first and then pass, and the run time of the simulate-then-fit test is written in the completion report.

## 2. Heston and HestonJump calibration

- [x] 2.1 Implement `fit_heston_two_stage`, `HestonFit` and `EstimationError` in `calibration/heston_fit.py` (Requirement "Two-stage Heston fit": realized variance, the X stage before the variance stage, ρ from the residuals, and the error messages that name the cause); verification: the tests for "Recover the variance parameters", "Explosive log price", "Constant price" and "Invalid two-stage inputs" in `tests/calibration/test_heston_fit.py` fail first and then pass.
- [x] 2.2 [after: 2.1] Implement `detect_jumps` and `JumpDetection` (Requirement "Jump detection": bipower variation over the previous returns only, the flags and the fitted jumps); verification: the tests for "Injected jumps are found", "Calm returns have no jumps" and "Invalid detection inputs" fail first and then pass.
- [x] 2.3 [after: 2.2] Implement `fit_heston_jump_two_stage` and `HestonJumpFit` (Requirement "Two-stage Heston fit with jumps": clean returns for the variance stage, full log prices for the X stage, α corrected by λ m / κ_x); verification: the test for "Jumps are removed before the variance stage" fails first and then passes.

## 3. Exports and gates

- [x] 3.1 [after: 1.2, 2.3] Export all new names from `stochastic_sims_energy_markets.calibration` (`merton_log_likelihood`, `fit_merton`, `MertonFit`, `fit_heston_two_stage`, `HestonFit`, `detect_jumps`, `JumpDetection`, `fit_heston_jump_two_stage`, `HestonJumpFit`, `EstimationError`), then run all six quality gates; verification: a test checks that each name is in `calibration.__all__`, the six gates pass, and `git status` shows changes only in the files named in the proposal Impact.
