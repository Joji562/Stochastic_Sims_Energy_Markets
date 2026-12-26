## Why

The current models have continuous paths. Energy prices also have sudden large moves, for example after an outage or a cold snap, and a diffusion cannot make them. This change adds the classic Merton (1976) jump-diffusion model. It is change 2 of 2, after the Heston model (change `add-heston-stochastic-volatility`). The shared Euler step can make only continuous moves, so the engine also needs a way to add jumps.

## What Changes

- Add an optional jump hook to `StochasticProcess`: the property `has_jumps` (default `False`) and the method `jump_increment(state, *, t, dt, rng)`. The default `jump_increment` returns zeros and draws no random numbers.
- The shared Euler step `euler_advance` adds `jump_increment` when `has_jumps` is `True`. When `has_jumps` is `False`, it does not call the hook and draws no extra random numbers, so the current models give the same results for the same seed as before.
- Add `MertonParams`, a frozen dataclass with the validated parameters, and the property `mean_relative_jump`, which is `E[e^J] − 1`.
- Add `Merton`, a `StochasticProcess` with 1 factor, the log price X:

      dX = (mu − sigma²/2 − lambda·k) dt + sigma dW + J dN
      N is a Poisson process with intensity lambda, J ~ N(jump_mean, jump_std²), k = E[e^J] − 1

  With this compensator, the mean spot price is `s0·e^(mu·t)`. The model has an exact transition and works with both `Scheme.EXACT` and `Scheme.EULER`.
- Add the closed-form moments `mean_log_price(t)`, `variance_log_price(t)` and `mean_price(t)`.
- Export `Merton` and `MertonParams` from `stochastic_sims_energy_markets.models`.

## Capabilities

### New Capabilities

- `merton-jump-diffusion-model`: the parameters, the dynamics with jumps, the exact transition, the closed-form moments and the simulation of the Merton jump-diffusion model.

### Modified Capabilities

- `stochastic-simulation-engine`: the process interface gets the jump hook (`has_jumps`, `jump_increment`), and the shared Euler step adds the jump increment for a model with jumps.

## Impact

- Changed file: src/stochastic_sims_energy_markets/simulation/process.py (jump hook, Euler step)
- New file: src/stochastic_sims_energy_markets/models/merton.py
- Changed file: src/stochastic_sims_energy_markets/models/__init__.py (exports)
- Changed test files: tests/simulation/fakes.py, tests/simulation/test_process.py
- New test file: tests/models/test_merton.py
- The current models do not change, and their results for a given seed do not change. No new dependency.
