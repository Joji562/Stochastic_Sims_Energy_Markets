## Why

The user wants a sixth model: the mean-reverting jump diffusion, which is the Merton model with mean reversion of the log price. In Merton a jump stays for ever. In this model each jump decays back to a level, as price spikes do in energy markets (most of all in power markets). The user also wants the model in the examples notebook, with a fit to the EIA data. This is change 1 of 2: it adds the model and its fit to the library. Change 2 (`02-add-mean-reverting-jump-to-notebook`) adds it to the notebook. The maths is on the explainer page https://claude.ai/artifact/75rPaAyUfLdanVTX5jsD5x.

## What Changes

- Add `MeanRevertingJumpParams(s0, kappa, alpha, sigma)` and `MeanRevertingJump(params, *, jumps)` in `stochastic_sims_energy_markets.models`. The log price X = ln S follows dX = κ(α − X) dt + σ dW + J dN, with pluggable `CompoundPoissonJumps` and no jump compensator. The model has 1 factor, `has_jumps` True and no exact transition (only `Scheme.EULER`). It has the closed-form moments `mean_log_price(t)` and `variance_log_price(t)`.
- Add `mean_reverting_jump_log_likelihood(log_prices, *, params, jumps, dt, n_max=10)` and `fit_mean_reverting_jump(log_prices, *, dt, start_jumps, start=None)` in `stochastic_sims_energy_markets.calibration`. The likelihood is a Poisson mixture of normals on the exact Ornstein-Uhlenbeck step. The fit uses `fit_maximum_likelihood`. When `start` is None, an AR(1) regression gives the start values of κ, α and σ.
- Move the Poisson mixture calculation of `merton_log_likelihood` into a private helper that both likelihoods use. The Merton results do not change.

## Non-Goals

- No `Scheme.EXACT`: a jump in a step cannot decay inside that step, because `JumpSizes` gives only the sum of the jumps of a step (user decision).
- No futures prices and no risk premium: the model is real-world only, as `Merton` and `HestonJump`.
- No jump sizes other than `NormalJumpSizes` in the likelihood, for the same reason as the Non-Goal of change 01-add-spot-calibration: with other sizes the mixture has no closed form.
- No second, fast spike factor. That is a possible later change.

## Capabilities

### New Capabilities

- `mean-reverting-jump-model`: the mean-reverting jump diffusion model, its parameters, its moments and its Euler simulation.
- `mean-reverting-jump-calibration`: the Poisson mixture log-likelihood of the model and its maximum likelihood fit.

### Modified Capabilities

(none)

## Impact

- New code: src/stochastic_sims_energy_markets/models/mean_reverting_jump.py, src/stochastic_sims_energy_markets/calibration/mean_reverting_jump_fit.py, src/stochastic_sims_energy_markets/calibration/_mixture.py
- Modified code: src/stochastic_sims_energy_markets/models/__init__.py, src/stochastic_sims_energy_markets/calibration/__init__.py, src/stochastic_sims_energy_markets/calibration/merton_fit.py (uses the new helper; no behavior change)
- New tests: tests/models/test_mean_reverting_jump.py, tests/calibration/test_mean_reverting_jump_fit.py
- No new dependencies.
