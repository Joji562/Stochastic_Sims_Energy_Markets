## Context

Change 03-add-calibration-fit added `fit_maximum_likelihood` and the Schwartz fits. Its decision "Plan for the other models" says that each other model needs only a function from parameters to a log-likelihood, and its Non-Goals left the fits of Heston, Merton and HestonJump for a later change. This is that change, without the particle filter.

The models are in `stochastic_sims_energy_markets.models`: `MertonParams(s0, mu, sigma)` with `Merton(params, *, jumps)`, `HestonParams(s0, v0, kappa_x, alpha, kappa_v, theta, sigma_v, rho)`, `HestonJump(params, *, jumps)`, and `CompoundPoissonJumps(intensity, sizes)` with `NormalJumpSizes(mean, std)`. The Merton drift of X is μ − σ²/2 − λ k (in `Merton.__init__`). HestonJump has no compensator: the jumps decay at the speed κ_x (decision "Mean-reverting log price with jumps in X only and no compensator" of add-heston-jump-model).

Measured in a scratch script on WTI contract 1, daily, 1983 to 2024 (10302 returns): the Merton fit took 0.6 s and 248 log-likelihood calls; the two-stage Heston estimates were κ_v 1.73, θ 0.16, σ_v 1.45, ρ −0.30; jump detection flagged 67 returns (λ 1.64 per year).

## Goals / Non-Goals

**Goals:**

- A tested exact likelihood and fit for Merton.
- Fast, simple estimators for Heston and HestonJump that give valid `HestonParams` and jumps for simulation and good start values for a later exact fit.

**Non-Goals:**

- The particle filter fit, standard errors for the two-stage estimators, option data, and a bias correction (see the proposal).

## Decisions

### Merton uses the exact Poisson mixture with a fixed number of terms

The sum over n stops at n_max (default 10). With daily data and λ = 50 per year, λ dt ≈ 0.2, and the term n = 10 has a weight of about 3e-14 (estimated from the Poisson formula), so the error is negligible. A test compares the result with a direct sum. The mixture needs normal jump sizes: for other sizes the density of the sum has no closed form, so other sizes are refused.

### Two-stage estimators for Heston and HestonJump

The variance is hidden and not Gaussian, so the Kalman filter is not exact. A particle filter is exact but slow and not smooth in θ. The two-stage method (realized variance, then regressions) runs in less than 1 s (measured: 0.3 s for 25200 steps including the simulation). It has a known bias, measured over 20 simulated paths of 40 years (true κ_x 0.3, κ_v 4, θ 0.12, σ_v 0.6, ρ 0.2): θ and κ_v had no clear bias, σ_v was 14 % too high, ρ was 0.08, and κ_x was 0.44. The realized variance is a noisy measure of v: the noise goes into the residual (σ_v too high) and weakens the correlation (ρ toward 0). κ_x has the bias of a short AR(1) sample. The functions have "two_stage" in their names so that a caller sees that they are not maximum likelihood.

### Jump detection with bipower variation before the variance stage

A jump goes into the realized variance and makes σ_v too large. Measured on a simulated HestonJump path (100 years, λ = 2): σ_v was 1.69 without jump removal and 0.68 with it (true 0.6). Bipower variation uses products of adjacent absolute returns, so one jump makes only one factor large. The window is the previous returns only, so a jump does not raise its own threshold. With window 21 and threshold 4, 5000 normal returns gave 3 false flags (measured), and the detected λ was about 1.5 for a true 2, because small jumps stay under the threshold. The test of exact flags uses window 63, which gave no false flags (measured).

### Each jump in X decays, so the X stage uses the full log price

In HestonJump the jumps are part of X and decay at κ_x. The AR(1) on the full log prices therefore gives the right κ_x, and its mean is α + λ m / κ_x. The function subtracts λ m / κ_x. The variance stage uses the clean returns (flagged returns set to 0).

### One error type for estimates that are not valid

`EstimationError(ValueError)` in `calibration/heston_fit.py` says that the data gives no valid estimate (φ ≥ 1, θ ≤ 0, a block with no variance). Bad arguments still raise `InvalidParameterError`, as in the rest of the package. The whole-number check reuses `check_whole_number` from `market/_checks.py`, because `calibration` already depends on `market` (`calibration/data.py`).

## Implementation Contract

**Behavior.** A caller passes a 1-D array of daily log prices and dt (for example 1/252) and gets back parameters that the model classes accept directly: `Merton(fit.params, jumps=fit.jumps)`, `Heston(fit.params)` and `HestonJump(fit.params, jumps=fit.jumps)`.

**Interface** (all exported from `stochastic_sims_energy_markets.calibration`):

- `merton_log_likelihood(log_prices: FloatArray, *, params: MertonParams, jumps: CompoundPoissonJumps, dt: float, n_max: int = 10) -> float`
- `fit_merton(log_prices: FloatArray, *, dt: float, start: MertonParams, start_jumps: CompoundPoissonJumps) -> MertonFit`; `MertonFit(params, jumps, result)`. Names: mu, sigma, intensity, jump_mean, jump_std.
- `fit_heston_two_stage(log_prices: FloatArray, *, dt: float, window: int = 21) -> HestonFit`; `HestonFit(params, realized_variance)`.
- `detect_jumps(returns: FloatArray, *, dt: float, window: int = 21, threshold: float = 4.0) -> JumpDetection`; `JumpDetection(flags, jumps)`.
- `fit_heston_jump_two_stage(log_prices: FloatArray, *, dt: float, window: int = 21, threshold: float = 4.0) -> HestonJumpFit`; `HestonJumpFit(params, jumps, realized_variance, jump_flags)`.
- `EstimationError(ValueError)`.

All result types are frozen, slots, keyword-only dataclasses with eq=False; their arrays are read-only copies.

**Failure modes.** `InvalidParameterError` for bad arguments (list in the specs). `EstimationError` with the cause in the message for data that gives no valid estimate; the X stage is checked before the variance stage. `fit_merton` reports optimizer failure through `result.success` and `result.message`, as `fit_maximum_likelihood` does.

**Acceptance.** The tests `tests/calibration/test_merton_fit.py` and `tests/calibration/test_heston_fit.py` cover every scenario in the specs `merton-calibration` and `heston-calibration`, with markers. The six quality gates pass.

**Scope.** In scope: the two new modules, their tests and the exports. Out of scope: changes to the models, the engine, `fit.py`, the Schwartz fits, and the notebook (change 02-add-examples-notebook).

## Risks / Trade-offs

- [The two-stage estimates have a bias] → the design records the measured bias, and the notebook in change 02 shows it. A later particle filter fit can start from these estimates.
- [The Merton fit on daily data gives many small jumps (λ ≈ 50 on WTI)] → this is a property of the model, not an error: Merton has no other way to make fat tails. The notebook explains it.
- [Simulated tests can fail for an unlucky seed] → the seeds are fixed, and the tolerances come from measured spreads over several seeds (θ error at most 10 %, κ_v at most 12 %, σ_v 5 % to 18 % high, over 4 paths of 100 to 200 years).
