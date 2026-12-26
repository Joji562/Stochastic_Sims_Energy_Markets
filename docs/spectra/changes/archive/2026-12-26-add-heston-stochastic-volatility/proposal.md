## Why

The current models have a constant volatility. Real energy prices have periods of large moves (volatility clusters) and fat tails, and a constant volatility cannot make these patterns. This change adds a stochastic volatility model, so that simulations can show these patterns. It is change 1 of 2. Change 2 adds the Merton jump-diffusion model.

## What Changes

- Add `HestonParams`, a frozen dataclass with the validated parameters of the model.
- Add `Heston`, a `StochasticProcess` with 2 factors: the log price X and the variance v. The log price has mean reversion, as in the Schwartz one-factor model. The variance follows the square-root (CIR) process of Heston (1993):

      dX = kappa_x (alpha - X) dt + sqrt(v+) dW1
      dv = kappa_v (theta - v+) dt + sigma_v sqrt(v+) dW2
      dW1 dW2 = rho dt,    v+ = max(v, 0)

- The model works with `Scheme.EULER` through the shared Euler step. Because `drift` and `diffusion` use v+, the Euler step is the full truncation scheme. The model has no exact transition, so `Scheme.EXACT` is refused.
- Add the closed-form moments `mean_log_price(t)`, `variance_log_price(t)`, `mean_v(t)` and `variance_v(t)`, and the property `feller_condition_met`.
- Export `Heston` and `HestonParams` from `stochastic_sims_energy_markets.models`.

## Capabilities

### New Capabilities

- `heston-stochastic-volatility-model`: the parameters, the dynamics, the closed-form moments and the Euler simulation of the mean-reverting Heston stochastic volatility model.

### Modified Capabilities

(none)

## Impact

- New file: src/stochastic_sims_energy_markets/models/heston.py
- Changed file: src/stochastic_sims_energy_markets/models/__init__.py (exports)
- New test file: tests/models/test_heston.py
- No change to the simulation engine, and no new dependency.
