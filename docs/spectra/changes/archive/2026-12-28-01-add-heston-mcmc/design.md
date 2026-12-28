## Context

The fits of `Heston` and `HestonJump` are now two-stage estimators (change 01-add-spot-calibration). The decision "Two-stage estimators for Heston and HestonJump" of that change records their bias: the realized variance is a noisy measure of v, so σ_v is too high and ρ is too near 0. On WTI from 2010, σ_v is approximately 3.5. The Non-Goal "A particle filter maximum likelihood fit for Heston and HestonJump. This is the exact method. It is a later change." of 01-add-spot-calibration is a scope limit of that change. It does not refuse other methods. The decision "Plan for the other models" of 02-add-kalman-filter describes one possible path (a filter for each model type). This change uses a different path, MCMC, and does not change that plan.

On 2026-12-28 the user chose a Bayesian MCMC fit after a walkthrough on the explainer page https://claude.ai/artifact/MwrRZhJHpMUQtYnSgCVE8j. A JavaScript copy of this sampler on that page recovered all 9 parameters of a simulated `HestonJump` (2500 days, 6000 sweeps: each true value was inside its 95 % interval). The user decided: one sampler for `HestonJump` with a switch for `Heston`; keep the two-stage fits; ESS and R-hat in the library; no correction of the roll days of contract 1; two changes (this library change, then 02 for the notebook).

Constraints: NumPy and SciPy only; strict typing without `Any`; at most 5 arguments and 3 positional arguments for each function; cognitive complexity ≤ 10.

## Goals / Non-Goals

**Goals:**

- A Gibbs sampler that gives draws from the joint posterior of the `HestonJump` parameters, the variance path and the jumps, and the same without jumps for `Heston`.
- A result that a caller can use directly: posterior summaries, the variance path, the jump probability of each day and model parameters for simulation.
- Two tested chain diagnostics: effective sample size and R-hat.

**Non-Goals:**

- The notebook section with the WTI fit and the simulation from the posterior (change 02).
- A model comparison (DIC, WAIC or a particle filter likelihood).
- A correction of the returns on the roll days of contract 1.
- Hidden points between the observation dates (Eraker, 2001), which reduce the Euler error.
- Jump sizes other than `NormalJumpSizes`, jumps in the variance, and the Feller condition as a constraint.
- Several chains in parallel inside `fit_heston_mcmc`. A caller runs it several times with different seeds and uses `r_hat`.
- Changes to the two-stage fits.

## Decisions

### Gibbs sampler on the Euler model with Bernoulli jumps

The sampler uses the Euler step of one observation interval, as in Eraker, Johannes and Polson (2003). Then each conditional distribution of the parameters has a known form (normal, beta or inverse gamma), and only the variance needs a Metropolis-Hastings step. B_t is 0 or 1, so a step has at most one jump. The model uses a Poisson count, but with λ = 5 per year the probability of two jumps in one day is approximately 2 · 10⁻⁴ (computed: (λ dt)²/2 with dt = 1/252). Alternatives: a particle filter maximum likelihood fit (the likelihood is random, so the optimizer and the Hessian are difficult), the Bates (2006) approximate maximum likelihood filter (harder mathematics) and a quasi-maximum likelihood Kalman filter on ln r² (biased). The user chose MCMC.

### A variance value at every date, also at the last date

The path has v_0 … v_n, one value for each log price. v_n has no price term and only the variance step from v_(n−1). Its draws are `last_variance`, the start variance for a simulation from the posterior: the variance at the last date is hidden, so each draw of the parameters gets its own start variance from the same sweep. The prior of v_0 is flat on (0, ∞).

### Log random-walk proposal with an even and odd update

The proposal ln v' = ln v_t + h_t z keeps v' > 0, so the sampler needs no truncation of v (the simulation uses full truncation, but the fit does not need it). The term ln(v'/v_t) in the acceptance corrects for the log scale. The log target of v_t uses only v_(t−1) and v_(t+1), so all even dates are updated together and then all odd dates: two vectorized NumPy operations for each sweep, with no Python loop over the dates. Alternative: a proposal from a normal approximation of the target (more accepted proposals, but more calculation for each date); the random walk is simpler and it is the method of the papers.

### The step size adapts only in the burn-in

h_t starts at 0.5. In the burn-in, it is multiplied by 1.02 after an accepted proposal and by 0.99 after a refused one, so it settles where approximately 1/3 of the proposals are accepted (computed: 0.02 a = 0.01 (1 − a) gives a = 0.33). It stays between 0.01 and 2. After the burn-in it does not change, because a step size that depends on the history of the chain breaks the stationary distribution.

### Jump indicators with the jump size integrated out

P(B_t = 1) uses the return of the step with J_t integrated out, and J_t is then drawn from its normal conditional distribution only on the jump days. On the other days J_t = 0. Step 7 uses only the jump days: the other values of J_t have no information about μ_J and σ_J. This is a valid blocked Gibbs step: (B_t, J_t) is one block. Alternative: keep J_t on all days and draw it from the prior on the days without a jump (as in Eraker, Johannes and Polson); it gives the same posterior but mixes more slowly in μ_J and σ_J.

### σ_v and ρ through φ and ω

With φ = σ_v ρ and ω = σ_v² (1 − ρ²), the variance shock is w_t = φ e_t + √ω η_t with an independent normal η_t (Jacquier, Polson and Rossi, 2004). This is a regression with an unknown slope and noise variance, so (φ, ω) has a normal-inverse-gamma conditional distribution, and −1 < ρ < 1 is automatic. The same function `draw_slope_and_noise` with x = 1 gives (μ_J, σ_J²) in step 7.

### Weighted drift regressions with the other shock removed

Each drift step is a regression of the daily change on its level. Each row is divided by √(v_t dt), so all rows have the same noise variance (weighted least squares with the weight 1/v_t). The known shock of the other equation removes its correlated part: ρ w_t/σ_v in the price regression and φ e_t in the variance regression. This follows from the two forms p(e, w) = p(e | w) p(w) = p(w | e) p(e): w does not contain β, and e does not contain γ.

### The price regression uses the centered log price

The log price is far from 0 (in the demo data of the explainer page it is between 3.2 and 4.3), so the intercept and the slope are almost collinear. In the demo data the posterior correlation of β0 and β1 was −0.997, and −0.21 with the centered regressor (X_t − X̄). The draw is the same, but the calculation is more stable. The prior N(0, `drift_variance`) is on the centered intercept and on the slope.

### Draws without mean reversion are refused

A draw with β1 ≥ 0 has no price reversion, and a draw with γ1 ≥ 0 or γ0 ≤ 0 gives no valid κ_v or θ. The step draws again, up to 100 times, and then keeps the current coefficients. This is the conditional distribution truncated to the valid region. The limit of 100 keeps the run time bounded if the region has a very small probability.

### Default priors

| Prior | Default | Reason |
|---|---|---|
| β, γ: N(0, `drift_variance`) | 1.0 | Very weak: the coefficients are of the order of 0.01. |
| φ \| ω ~ N(0, ω/`phi_precision`), ω ~ IG(`omega_shape`, `omega_scale`) | 0.01, 2, 0.05 | Weak compared with n/2 ≈ 1800 for WTI. |
| λ dt ~ Beta(`rate_alpha`, `rate_beta`) | 2, 200 | Prior mean λ ≈ 2.5 per year with dt = 1/252 (computed). Weak compared with thousands of days. |
| μ_J \| σ_J² ~ N(0, σ_J²/`jump_mean_precision`), σ_J² ~ IG(`jump_variance_shape`, `jump_variance_scale`) | 0.1, 10, 0.025 | Informative on purpose: prior mean of σ_J² = 0.025/9, so σ_J ≈ 0.053. Without it, many small jumps and a lower variance also explain the data. |

### Start values from the two-stage fits

The parameters start at the two-stage estimates: β1 = −κ_x dt, β0 = κ_x α dt, γ1 = −κ_v dt, γ0 = κ_v θ dt, φ = σ_v ρ, ω = σ_v² (1 − ρ²). With jumps, B starts at `jump_flags`, J at the flagged returns, λ dt at intensity · dt, μ_J and σ_J² at the detected values; when they are 0, λ dt starts at the prior mean `rate_alpha`/(`rate_alpha` + `rate_beta`) and σ_J² at the prior mean `jump_variance_scale`/(`jump_variance_shape` − 1), or at the prior mode `jump_variance_scale`/(`jump_variance_shape` + 1) when `jump_variance_shape` ≤ 1 (then the prior has no mean). The variance path starts at the centered moving mean over 21 days of min(r², 9 · mean r²)/dt of the returns r, with the flagged returns set to 0, and a floor of 0.05 · mean(r²)/dt; v_n starts at the value of v_(n−1). The two-stage checks then also give the input checks: at least 4 · 21 + 1 = 85 log prices. A data set without mean reversion raises `EstimationError` in the two-stage fit, before the sampler starts.

### Diagnostics without rank normalization

`effective_sample_size` uses the initial positive sequence of Geyer (1992) with the autocorrelation from the FFT. `r_hat` is the classic Gelman-Rubin formula. Alternative: the rank-normalized split R-hat and bulk ESS of Vehtari et al. (2021), which are more robust for heavy tails; the classic forms are simpler to test by hand and sufficient for the parameters of this model. A later change can add the new forms.

### A private module for the conjugate draws

`calibration/_gibbs.py` holds `draw_regression`, `draw_slope_and_noise`, `NigPrior`, `jump_probability`, the sampler state `GibbsState` and `variance_log_target`. Each one has unit tests against known formulas. `calibration/heston_mcmc.py` holds the public API and the sweep loop. `calibration/diagnostics.py` holds the two diagnostics.

## Implementation Contract

**Behavior.** `fit_heston_mcmc` returns draws from the posterior of the `HestonJump` (or `Heston`) parameters after the burn-in, with the variance path mean, the jump probabilities and the start variances. The same inputs and seed give the same result. `effective_sample_size` and `r_hat` give the two diagnostics of the spec.

**Interface.** In `stochastic_sims_energy_markets.calibration`: `HestonPriors`, `McmcSettings`, `HestonMcmcFit`, `fit_heston_mcmc(log_prices, *, dt, rng, settings=None, priors=None)`, `effective_sample_size(draws)` and `r_hat(chains)`. `HestonMcmcFit` has the fields `names`, `draws`, `last_variance`, `variance_mean`, `jump_probability`, `acceptance_rate` and `s0`, and the methods `values(name)`, `params_at(index)` and `jumps_at(index)`. An index follows the Python rule: −rows ≤ index < rows. Not exported: everything in `calibration/_gibbs.py`.

`GibbsState` is a mutable, slotted, keyword-only dataclass with `log_prices` (n + 1), `dt`, `variance` (n + 1), `jump_days` (n, bool), `jump_sizes` (n), `beta0`, `beta1`, `gamma0`, `gamma1`, `phi`, `omega`, `rate`, `jump_mean` and `jump_variance`. `variance_log_target(state, candidate, *, indexes)` returns the log target of v_t for each t in `indexes` with v_t = `candidate`, and the current values at all other dates.

**Failure modes.** Invalid priors, settings, inputs or draw access raise `InvalidParameterError` with the name of the wrong value. Data without mean reversion raises `EstimationError` from the two-stage start. The sampler does not raise for refused draws: it keeps the current values (see the decision "Draws without mean reversion are refused").

**Acceptance.** Each scenario of the two delta specs has a test with its marker. The existing tests pass without a change. The six quality gates pass. The run time of the scenario "Recover HestonJump parameters" is measured and is less than 10 s.

**Scope.** In scope: `calibration/heston_mcmc.py`, `calibration/_gibbs.py`, `calibration/diagnostics.py`, the exports in `calibration/__init__.py` and their tests. Out of scope: the models, the simulation engine, the two-stage fits, the notebook and the README.

## Risks / Trade-offs

- [The sampler mixes slowly in σ_v, ρ and κ_v, because the variance path moves only a little in each sweep] → the default is 20000 sweeps with 5000 burn-in, and the diagnostics show if that is sufficient. The run time for WTI is estimated at 1 to 2 minutes (estimate: 3 to 6 ms for each sweep with 3597 dates; the task that adds the fit measures the time for each sweep).
- [The recovery tests are random; with a fixed seed a true value can fall outside the 0.5 % to 99.5 % range] → the range is wide (computed: for 5 parameters and independent draws, the probability that one of them is outside is approximately 5 %). If a test fails, the apply step reports it to the user and does not change the seed without approval.
- [The test with 2520 dates and 2500 sweeps can be slower than 10 s (estimate: 5 to 8 s)] → the task measures it; if it is slower, the apply step reports it and asks before changing the scenario.
- [The Euler model gives a small bias in the daily density] → for one trading day it is small; the Non-Goal of hidden points between dates records the better method.
- [Strong priors can hide a bad fit of the jump sizes] → only the σ_J prior is informative, and the design records why.
