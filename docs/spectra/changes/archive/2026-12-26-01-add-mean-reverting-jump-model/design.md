## Context

The repo has five models. `Merton` has pluggable `CompoundPoissonJumps` and an exact Poisson mixture likelihood (`merton_log_likelihood`, change 01-add-spot-calibration). `SchwartzOneFactor` has the exact Ornstein-Uhlenbeck step. `HestonJump` has mean reversion with jumps that decay at κ_x and no compensator. The new model joins these parts. The user decided (2026-12-26): Euler only, the names `MeanRevertingJump` and `MeanRevertingJumpParams`, and two changes (library first, then the notebook).

Prior decisions in force that this change follows:
- add-heston-jump-model / "Mean-reverting log price with jumps in X only and no compensator": α is a level, not an expected return, so the drift has no compensator. The new model uses the same form.
- 01-add-spot-calibration / "Merton uses the exact Poisson mixture with a fixed number of terms": the new likelihood uses the same mixture with n_max = 10.
- The Non-Goal of 01-add-spot-calibration "Jump sizes other than `NormalJumpSizes` in the Merton likelihood": the same limit applies to the new likelihood.

## Goals / Non-Goals

**Goals:** a sixth model with moments and Euler simulation, and its maximum likelihood fit to daily log prices.

**Non-Goals:** see the proposal (no `Scheme.EXACT`, no futures prices, no other jump sizes in the likelihood, no spike factor).

## Decisions

### A standalone class, not a Heston object with a constant variance

`MeanRevertingJump` holds its own params, as `Merton` does. A `Heston` object needs σ_v > 0 and a second factor, and it would make the state [X, v] with a v that does not move. The relation to `HestonJump` is checked by a test (the scenario "Same moments as HestonJump").

### Euler only

The user chose this. A jump at a time u inside a step should decay by e^(−κ(Δ − u)) before the end of the step, but `JumpSizes.sum_of` gives only the sum of the jumps of a step. An "exact" step would be too large for each jump by about κΔ/2 (computed: 0.2 % at κ = 1 and 23 % at κ = 100 with daily steps), so the name EXACT would be wrong.

### The likelihood uses the exact Ornstein-Uhlenbeck step plus undecayed jumps

Given the number n of jumps in a step, the next log price is normal with mean x e^(−κΔ) + α(1 − e^(−κΔ)) + n m and variance σ²(1 − e^(−2κΔ))/(2κ) + n s². The jump-timing error is the same κΔ/2 as above; for daily oil data (κ about 1, measured in the Heston fit on WTI as κ_x = 0.84) it is negligible. The exact Ornstein-Uhlenbeck part makes the fit independent of the Euler error of the simulation.

### One private mixture helper for both likelihoods

A new private module `calibration/_mixture.py` holds `normal_mixture_log_likelihood(deviations, *, base_variance, rate, sizes, n_max)`, the check `normal_sizes(jumps, *, model)` and the start check `checked_start_sizes(start_jumps, *, model)`, which both fits use. It computes the sum of the log of the Poisson mixture of normals of the deviations (observed value minus the no-jump mean). `merton_log_likelihood` and `mean_reverting_jump_log_likelihood` both call it. The Merton tests and the scenario "Merton likelihood does not change" show that the Merton results stay the same.

### AR(1) start values, with the error type of the Heston fit

When `start` is None, a least-squares AR(1) regression gives the start κ, α and σ: the function calls the private `_price_stage` of `calibration/heston_fit.py` with a window of 1, so the regression and the φ check exist only once (a review finding). σ comes from the residual std. The AR(1) start needs at least 4 log prices (3 residuals, 2 degrees of freedom removed). If φ is not in (0, 1), the data has no mean reversion, and the function raises the `EstimationError` of `calibration.heston_fit` (the same type, so a caller catches one type). The user can give `start` to use other start values.

## Implementation Contract

**Behavior.** `MeanRevertingJump` simulates with `Scheme.EULER` and refuses `Scheme.EXACT`. Its moments are exact for all t. `fit_mean_reverting_jump` returns fitted params and jumps with standard errors.

**Interface.** In `stochastic_sims_energy_markets.models`: `MeanRevertingJumpParams`, `MeanRevertingJump`. In `stochastic_sims_energy_markets.calibration`: `mean_reverting_jump_log_likelihood`, `fit_mean_reverting_jump`, `MeanRevertingJumpFit`. The private `calibration/_mixture.py` is not exported.

**Failure modes.** Invalid parameters and inputs raise `InvalidParameterError` with the name of the wrong value. Data with no mean reversion and `start=None` raises `EstimationError`.

**Acceptance.** Each scenario of the two delta specs has a test with its marker, all existing tests pass without a change, and the six quality gates pass.

**Scope.** In scope: the new modules, the two `__init__.py` exports, and `merton_fit.py` (moved to the helper, no behavior change). Out of scope: the simulation engine, the other models, the notebook (change 02).

## Risks / Trade-offs

- [The simulate-then-fit test uses Euler data, so the fitted κ has a small bias of about κΔ/2 relative (estimated: 0.6 % at κ = 3)] → the 4-SE tolerance is much larger (the SE of κ over 40 years is estimated at about 0.4); the test run measures it.
- [The moving of the Merton code could change the Merton results] → the Merton tests and the scenario "Merton likelihood does not change" run before and after the move.
