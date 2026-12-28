## Why

The fits of `Heston` and `HestonJump` (`fit_heston_two_stage`, `fit_heston_jump_two_stage`) use the realized variance as if it were the true variance. This gives a known bias: σ_v too high, ρ too near 0. The fits also give no uncertainty. On WTI the two-stage σ_v is approximately 3.5. A Bayesian MCMC fit (Eraker, Johannes and Polson, 2003) estimates the hidden variance, the jumps and the parameters together, with their joint uncertainty. The user chose this method on 2026-12-28, after the walkthrough on the explainer page https://claude.ai/artifact/MwrRZhJHpMUQtYnSgCVE8j.

## What Changes

- Add `fit_heston_mcmc(log_prices, *, dt, rng, settings, priors)` to `stochastic_sims_energy_markets.calibration`. It is a Gibbs sampler with a Metropolis-Hastings step for the variance. It fits `HestonJump`. With `settings.jumps = False` it fits `Heston`.
- Add `HestonPriors` (the prior distributions, with defaults) and `McmcSettings` (the number of sweeps, the burn-in and the jump switch), both frozen dataclasses.
- Add `HestonMcmcFit`, the result: the parameter draws with their names, the draws of the variance at the last date, the posterior mean of the variance path, the jump probability of each day and the acceptance rate. Its methods `params_at` and `jumps_at` give one draw as `HestonParams` and `CompoundPoissonJumps`, so that a caller can simulate with it.
- Add two chain diagnostics: `effective_sample_size(draws)` and `r_hat(chains)`.
- The two-stage fits do not change. The sampler uses `fit_heston_two_stage` and `fit_heston_jump_two_stage` for its start values.

## Capabilities

### New Capabilities

- `heston-mcmc-calibration`: the Bayesian MCMC fit of `HestonJump` and `Heston` to daily log prices, its priors, settings and result.
- `mcmc-diagnostics`: the effective sample size and the Gelman-Rubin R-hat of MCMC draws.

### Modified Capabilities

(none)

## Impact

- New code: src/stochastic_sims_energy_markets/calibration/heston_mcmc.py, src/stochastic_sims_energy_markets/calibration/_gibbs.py, src/stochastic_sims_energy_markets/calibration/diagnostics.py.
- Changed code: src/stochastic_sims_energy_markets/calibration/__init__.py (new exports).
- New tests: tests/calibration/test_heston_mcmc.py, tests/calibration/test_gibbs.py, tests/calibration/test_diagnostics.py.
- No new dependency: NumPy and SciPy only.
- A later change, 02, adds the WTI fit and a simulation from the posterior to the examples notebook.
