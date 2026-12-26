## 1. Model

- [x] 1.1 Add `MeanRevertingJumpParams` and `MeanRevertingJump` in `models/mean_reverting_jump.py` (design decisions "A standalone class, not a Heston object with a constant variance" and "Euler only"), export them from `models/__init__.py`, with tests first in `tests/models/test_mean_reverting_jump.py` for the scenarios of the requirements "Mean-reverting jump parameters" and "Mean-reverting jump dynamics"; verification: `uv run pytest tests/models/test_mean_reverting_jump.py` passes.
- [x] 1.2 [after: 1.1] Add `mean_log_price` and `variance_log_price`, with tests first for the scenarios of "Closed-form moments of the mean-reverting jump model" and "Euler simulation of the mean-reverting jump model"; verification: the same test file passes, including the HestonJump comparison.

## 2. Calibration

- [x] 2.1 Move the Poisson mixture calculation of `merton_fit.py` into `calibration/_mixture.py` (design decision "One private mixture helper for both likelihoods"), with the test of the scenario "Merton likelihood does not change" first; verification: `uv run pytest tests/calibration/test_merton_fit.py` passes before and after the move.
- [x] 2.2 [after: 1.1, 2.1] Add `mean_reverting_jump_log_likelihood` in `calibration/mean_reverting_jump_fit.py` (design decision "The likelihood uses the exact Ornstein-Uhlenbeck step plus undecayed jumps"), with tests first in `tests/calibration/test_mean_reverting_jump_fit.py` for the other scenarios of "Mean-reverting jump log-likelihood"; verification: that test file passes.
- [x] 2.3 [after: 2.2] Add `fit_mean_reverting_jump` and `MeanRevertingJumpFit` with the AR(1) start (design decision "AR(1) start values, with the error type of the Heston fit"), export the three new names from `calibration/__init__.py`, with tests first for the scenarios of "Mean-reverting jump maximum likelihood fit"; verification: that test file passes, and the run time of the simulate-then-fit test is written in the completion report.

## 3. Gates

- [x] 3.1 [after: 1.2, 2.3] Run the six quality gates and `spxa coverage 01-add-mean-reverting-jump-model`; verification: all six gates pass and coverage shows 0 missing scenarios.
