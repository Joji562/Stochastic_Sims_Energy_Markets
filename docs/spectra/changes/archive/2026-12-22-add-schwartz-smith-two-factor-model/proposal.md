## Why

The package has one model, the Schwartz one-factor model. In that model, all the price shocks go away with time. In energy markets, some shocks are temporary (weather, outages) and some are permanent (technology, regulation). The Schwartz-Smith (2000) two-factor model shows both types of shock. It is also the first model with two factors and correlated noise, so it is the first real test of the multi-factor design of the engine.

## What Changes

- Add the Schwartz-Smith two-factor model to the `models` package, under the real-world measure only:
  - `SchwartzSmithParams`, a frozen, keyword-only dataclass with validated parameters `chi0`, `xi0`, `kappa`, `sigma_chi`, `mu_xi`, `sigma_xi` and `rho`.
  - `SchwartzSmith`, a `StochasticProcess` with 2 factors: the short-term deviation χ (an Ornstein-Uhlenbeck process with mean 0) and the long-term level ξ (a Brownian motion with drift). The log price is χ + ξ. The Brownian motions have the correlation ρ.
  - The exact transition of the two factors over one time step, with the correct covariance of the two noise terms.
  - The closed-form mean and variance of the log price.
- Move the time check of the moment methods into a shared private helper in the `models` package, so the two models use the same check. The behavior of the one-factor model does not change.

## Non-Goals

The scope limits and the rejected approaches are in `design.md`.

## Capabilities

### New Capabilities

- `schwartz-smith-two-factor-model`: the Schwartz-Smith two-factor model under the real-world measure, its parameters, its exact transition and its closed-form moments of the log price.

### Modified Capabilities

(none)

## Impact

- New code: `src/stochastic_sims_energy_markets/models/schwartz_smith.py` and `src/stochastic_sims_energy_markets/models/_validation.py`.
- Changed code: `src/stochastic_sims_energy_markets/models/schwartz_one_factor.py` (uses the shared time check) and `src/stochastic_sims_energy_markets/models/__init__.py` (new exports).
- New tests: `tests/models/test_schwartz_smith.py`.
- No new dependencies. No change to the `simulation` package.
