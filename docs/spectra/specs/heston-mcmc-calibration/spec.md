# heston-mcmc-calibration Specification

## Purpose

The Heston MCMC calibration fits `HestonJump`, or `Heston` without jumps, to daily log prices with a Bayesian Gibbs sampler (Eraker, Johannes and Polson, 2003). It estimates the hidden variance path, the jumps and the parameters together, and it returns draws from their joint posterior.

## Requirements

### Requirement: Priors and settings of the Heston sampler

The system SHALL provide two frozen, slotted, keyword-only dataclasses in `stochastic_sims_energy_markets.calibration`.

`HestonPriors` SHALL have these fields and defaults: `drift_variance = 1.0` (the prior variance of each drift coefficient), `phi_precision = 0.01`, `omega_shape = 2.0`, `omega_scale = 0.05`, `rate_alpha = 2.0`, `rate_beta = 200.0`, `jump_mean_precision = 0.1`, `jump_variance_shape = 10.0` and `jump_variance_scale = 0.025`. The system SHALL raise `InvalidParameterError` with the field name if a field is not finite and > 0.

`McmcSettings` SHALL have the fields `n_sweeps = 20000`, `burn_in = 5000` and `jumps = True`. The system SHALL raise `InvalidParameterError` if `n_sweeps` is not a whole number ≥ 2, if `burn_in` is not a whole number ≥ 1 and < `n_sweeps` (a bool is refused for both), or if `jumps` is not a bool.

#### Scenario: Default priors and settings

- **WHEN** `HestonPriors()` and `McmcSettings()` are created
- **THEN** their fields have the default values of this requirement

#### Scenario: Invalid priors or settings

- **WHEN** a `HestonPriors` gets `omega_shape = 0`, `rate_beta = -1` or `drift_variance = inf`, or a `McmcSettings` gets `n_sweeps = 1`, `burn_in = 0`, `burn_in = n_sweeps`, `n_sweeps = 2.5`, `n_sweeps = True` or `jumps = 1`
- **THEN** each call raises `InvalidParameterError`


<!-- @trace
source: 01-add-heston-mcmc
updated: 2026-12-28
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_gibbs.py
  - src/stochastic_sims_energy_markets/calibration/diagnostics.py
  - src/stochastic_sims_energy_markets/calibration/heston_mcmc.py
tests:
  - tests/calibration/test_diagnostics.py
  - tests/calibration/test_gibbs.py
  - tests/calibration/test_heston_mcmc.py
-->

---
### Requirement: Heston MCMC fit

The system SHALL provide `fit_heston_mcmc(log_prices, *, dt, rng, settings=None, priors=None)` in `stochastic_sims_energy_markets.calibration`. `settings=None` SHALL mean `McmcSettings()` and `priors=None` SHALL mean `HestonPriors()`. With X_0 … X_n the log prices, the sampler SHALL use the Euler model of one step, for t = 0 … n − 1:

- X_(t+1) − X_t = β0 + β1 X_t + √(v_t dt) ε1_t + B_t J_t
- v_(t+1) − v_t = γ0 + γ1 v_t + σ_v √(v_t dt) ε2_t, with corr(ε1_t, ε2_t) = ρ
- B_t ~ Bernoulli(λ dt), J_t ~ N(μ_J, σ_J²); with `settings.jumps = False`, B_t = 0 for all t

The hidden values are v_0 … v_n (all > 0), and, with jumps, B_t and J_t for t = 0 … n − 1. One sweep SHALL draw, in this order, from the full conditional distributions: (1) the variance path, with the Metropolis-Hastings step of the requirement "Variance step of the Heston sampler"; (2) with jumps, B_t and then J_t; (3) the price coefficients β0, β1; (4) the variance coefficients γ0, γ1; (5) φ = σ_v ρ and ω = σ_v² (1 − ρ²); (6) with jumps, λ dt; (7) with jumps, μ_J and σ_J². Steps 2 to 7 SHALL use the formulas of the requirement "Conditional draws of the Heston sampler". The parameters of a sweep SHALL be κ_x = −β1/dt, α = −β0/β1, κ_v = −γ1/dt, θ = −γ0/γ1, σ_v = √(ω + φ²), ρ = φ/σ_v, λ = (λ dt)/dt, `jump_mean` = μ_J and `jump_std` = σ_J.

The start values SHALL come from `fit_heston_jump_two_stage(log_prices, dt=dt)` with jumps, or from `fit_heston_two_stage(log_prices, dt=dt)` without jumps, with their default window and threshold. The input checks and the errors of those functions SHALL apply. The system SHALL use only `rng` for random numbers, so the same inputs and the same seed SHALL give the same result.

The function SHALL return a `HestonMcmcFit` (frozen, slots, keyword-only) with:

- `names`: ("kappa_x", "alpha", "kappa_v", "theta", "sigma_v", "rho") with jumps followed by ("intensity", "jump_mean", "jump_std")
- `draws`: a read-only array (n_sweeps − burn_in, len(names)), one row for each sweep after the burn-in
- `last_variance`: a read-only array (n_sweeps − burn_in,) of the draws of v_n
- `variance_mean`: a read-only array (n + 1,), the mean of the draws of v_t after the burn-in
- `jump_probability`: a read-only array (n,), the fraction of the sweeps after the burn-in with B_t = 1; all 0 without jumps
- `acceptance_rate`: the fraction of the accepted variance proposals in the sweeps after the burn-in
- `s0`: e^(X_n)

#### Scenario: Recover HestonJump parameters

- **WHEN** 2520 steps (dt = 1/252) of `HestonJump` with s0 = 60, v0 = 0.1, κ_x = 1, α = ln 60, κ_v = 3, θ = 0.1, σ_v = 0.5, ρ = −0.4 and jumps λ = 5, `NormalJumpSizes(mean=-0.03, std=0.06)` are simulated with `Scheme.EULER` and seed 20261228, and `fit_heston_mcmc` gets the log prices with seed 20261228 and `McmcSettings(n_sweeps=2500, burn_in=700)`
- **THEN** `draws` has the shape (1800, 9); for θ, σ_v, ρ, λ and σ_J the true value is between the 0.5 % and 99.5 % quantiles of its draws; the correlation of `variance_mean` with the simulated v path is > 0.7; and `acceptance_rate` is between 0.15 and 0.6

#### Scenario: Fit Heston without jumps

- **WHEN** 2520 steps (dt = 1/252) of `Heston` with the Heston parameters of the scenario "Recover HestonJump parameters" are simulated with seed 20261228, and `fit_heston_mcmc` gets the log prices with seed 20261228 and `McmcSettings(n_sweeps=2000, burn_in=500, jumps=False)`
- **THEN** `names` has 6 entries; `draws` has the shape (1500, 6); for θ, σ_v and ρ the true value is between the 0.5 % and 99.5 % quantiles of its draws; and all values of `jump_probability` are 0

#### Scenario: Same seed gives same draws

- **WHEN** `fit_heston_mcmc` runs two times on the same 300 simulated log prices of the scenario "Recover HestonJump parameters", with `McmcSettings(n_sweeps=50, burn_in=10)` and `numpy.random.default_rng(7)` each time, and a third time with `default_rng(8)`
- **THEN** the first two results have equal `draws`, `last_variance`, `variance_mean` and `jump_probability`, and the third `draws` is different

#### Scenario: Invalid MCMC inputs

- **WHEN** `fit_heston_mcmc` gets 84 log prices, or log prices with a NaN, or 2-D log prices, or dt = 0
- **THEN** each call raises `InvalidParameterError`


<!-- @trace
source: 01-add-heston-mcmc
updated: 2026-12-28
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_gibbs.py
  - src/stochastic_sims_energy_markets/calibration/diagnostics.py
  - src/stochastic_sims_energy_markets/calibration/heston_mcmc.py
tests:
  - tests/calibration/test_diagnostics.py
  - tests/calibration/test_gibbs.py
  - tests/calibration/test_heston_mcmc.py
-->

---
### Requirement: Variance step of the Heston sampler

The variance step SHALL update v_t for all even t together and then for all odd t together, each with the current values of the other dates. For each t, with e_t = (X_(t+1) − X_t − β0 − β1 X_t − B_t J_t)/√(v_t dt) and w_t = (v_(t+1) − v_t − γ0 − γ1 v_t)/√(v_t dt), the log target SHALL be the sum of: −½ ln v_t − ½ e_t² if t < n; −½ ln v_t − (w_t − φ e_t)²/(2ω) if t < n; and −(w_(t−1) − φ e_(t−1))²/(2ω) if t > 0. The proposal SHALL be ln v' = ln v_t + h_t z with a standard normal z. The step SHALL accept v' if ln u < (log target of v') − (log target of v_t) + ln(v'/v_t), with u uniform on (0, 1). Each h_t SHALL start at 0.5. In a burn-in sweep, h_t SHALL be multiplied by 1.02 after an accepted proposal and by 0.99 after a refused one, and kept between 0.01 and 2. After the burn-in, h_t SHALL not change.

#### Scenario: Variance target matches joint density

- **WHEN** a sampler state has 6 log prices, a positive variance path, some jump days and fixed coefficients, and v_t is changed from one positive value to another for each t from 0 to 5
- **THEN** the change of the log target of v_t equals the change of the full joint log density of the Euler model (the product over the steps of the two-dimensional normal densities of (X_(t+1) − X_t, v_(t+1) − v_t)), to an absolute tolerance of 1e-9

#### Scenario: Step size adapts only in the burn-in

- **WHEN** the variance step runs 20 times in burn-in mode and then 20 times in normal mode on the same state
- **THEN** the step sizes change during the burn-in runs, they do not change during the normal runs, and all values stay between 0.01 and 2


<!-- @trace
source: 01-add-heston-mcmc
updated: 2026-12-28
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_gibbs.py
  - src/stochastic_sims_energy_markets/calibration/diagnostics.py
  - src/stochastic_sims_energy_markets/calibration/heston_mcmc.py
tests:
  - tests/calibration/test_diagnostics.py
  - tests/calibration/test_gibbs.py
  - tests/calibration/test_heston_mcmc.py
-->

---
### Requirement: Conditional draws of the Heston sampler

The private module `calibration/_gibbs.py` SHALL provide the draws of the steps 2 to 7 of a sweep:

- `draw_regression(regressors, targets, *, noise_variance, prior_variance, rng)`: one draw from N(m, V), with V = (RᵀR/s² + I/τ²)⁻¹ and m = V Rᵀz/s², where R = `regressors` (k columns), z = `targets`, s² = `noise_variance` and τ² = `prior_variance`.
- `draw_slope_and_noise(x, y, *, prior, rng)`: one draw of (slope, noise variance) for y = slope · x + noise, with the prior slope | ω ~ N(0, ω/k0) and ω ~ IG(a0, b0) from `prior` (a `NigPrior` with `precision`, `shape` and `scale`). The draw SHALL be ω ~ IG(a0 + N/2, b0 + ½(Σy² − k_N ĝ²)) and then slope ~ N(ĝ, ω/k_N), with k_N = k0 + Σx² and ĝ = Σxy/k_N. With N = 0 values, the draw SHALL come from the prior.
- `jump_probability(residuals, return_variance, *, rate, sizes)`: for each r and q², p N(r; m, q² + s²) / (p N(r; m, q² + s²) + (1 − p) N(r; 0, q²)), with p = `rate`, m and s from the `NormalJumpSizes` `sizes`.

The sampler SHALL use them like this. Step 2: with m_t = β0 + β1 X_t + ρ √(v_t dt) w_t/σ_v, q_t² = v_t dt (1 − ρ²) and r_t = X_(t+1) − X_t − m_t, B_t is a Bernoulli draw with `jump_probability`, and J_t ~ N((μ_J/σ_J² + r_t/q_t²)/P_t, 1/P_t) with P_t = 1/σ_J² + 1/q_t² if B_t = 1, else J_t = 0. Step 3: `draw_regression` with z_t = (X_(t+1) − X_t − B_t J_t)/√(v_t dt) − ρ w_t/σ_v, the regressors 1/√(v_t dt) and (X_t − X̄)/√(v_t dt), where X̄ is the mean of X_0 … X_(n−1), and the noise variance 1 − ρ²; then β0 = (intercept) − β1 X̄. Step 4: `draw_regression` with z_t = (v_(t+1) − v_t)/√(v_t dt) − φ e_t, the regressors 1/√(v_t dt) and v_t/√(v_t dt), and the noise variance ω. In steps 3 and 4 the prior variance is `drift_variance`; a draw with β1 ≥ 0, or with γ1 ≥ 0 or γ0 ≤ 0, SHALL be made again, up to 100 draws, and after 100 refused draws the coefficients SHALL keep their current values. Step 5: `draw_slope_and_noise` with x = e_t, y = w_t and `NigPrior(phi_precision, omega_shape, omega_scale)`. Step 6: λ dt ~ Beta(`rate_alpha` + n_J, `rate_beta` + n − n_J), with n_J the number of jump days. Step 7: `draw_slope_and_noise` with x = 1 and y = J_t for the jump days, and `NigPrior(jump_mean_precision, jump_variance_shape, jump_variance_scale)`, which gives μ_J and σ_J².

#### Scenario: Regression draw moments

- **WHEN** `draw_regression` gets 50 rows of fixed regressors and targets, noise variance 0.5 and prior variance 1, and draws 20000 times with seed 20261228
- **THEN** the mean of the draws is within 0.05 posterior standard deviations of m, and each element of their covariance is within 5 % of the largest element of V

#### Scenario: Slope and noise draw moments

- **WHEN** `draw_slope_and_noise` gets 200 fixed pairs (x, y) and `NigPrior(precision=0.01, shape=2, scale=0.05)`, and draws 20000 times with seed 20261228
- **THEN** the mean of the noise draws is within 2 % of b_N/(a_N − 1), and the mean of the slope draws is within 0.05 posterior standard deviations of ĝ

#### Scenario: Jump probability formula

- **WHEN** `jump_probability` gets the residuals (−0.16, −0.03, 0.0), the return variances (0.029², 0.03², 0.02²), rate 0.01 and `NormalJumpSizes(mean=0, std=0.05)`
- **THEN** each result equals the formula of this requirement computed with `scipy.stats.norm.pdf`, to a relative tolerance of 1e-12, and the first result is > 0.99


<!-- @trace
source: 01-add-heston-mcmc
updated: 2026-12-28
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_gibbs.py
  - src/stochastic_sims_energy_markets/calibration/diagnostics.py
  - src/stochastic_sims_energy_markets/calibration/heston_mcmc.py
tests:
  - tests/calibration/test_diagnostics.py
  - tests/calibration/test_gibbs.py
  - tests/calibration/test_heston_mcmc.py
-->

---
### Requirement: Draws as model parameters

`HestonMcmcFit` SHALL provide `values(name)`, the read-only column of `draws` for one name; `params_at(index)`, a `HestonParams` with the values of the row `index`, v0 = `last_variance[index]` and s0 = `s0`; and `jumps_at(index)`, a `CompoundPoissonJumps` with the intensity of the row and `NormalJumpSizes` with its jump mean and std. The system SHALL raise `InvalidParameterError` for an unknown name, for an index outside the rows, and for `jumps_at` on a fit without jumps.

#### Scenario: A draw as model parameters

- **WHEN** a fit of the scenario "Same seed gives same draws" is used with index 5
- **THEN** `params_at(5)` has κ_x, α, κ_v, θ, σ_v and ρ of the row 5, v0 = `last_variance[5]` and s0 = `s0`; `jumps_at(5)` has the intensity, the jump mean and the jump std of the row 5; and a `HestonJump` made from them simulates without an error

#### Scenario: Invalid draw access

- **WHEN** `values("gamma")` is called, or `params_at` gets an index equal to the number of rows or −1 − the number of rows, or `jumps_at(0)` is called on a fit with `jumps=False`
- **THEN** each call raises `InvalidParameterError`

<!-- @trace
source: 01-add-heston-mcmc
updated: 2026-12-28
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_gibbs.py
  - src/stochastic_sims_energy_markets/calibration/diagnostics.py
  - src/stochastic_sims_energy_markets/calibration/heston_mcmc.py
tests:
  - tests/calibration/test_diagnostics.py
  - tests/calibration/test_gibbs.py
  - tests/calibration/test_heston_mcmc.py
-->