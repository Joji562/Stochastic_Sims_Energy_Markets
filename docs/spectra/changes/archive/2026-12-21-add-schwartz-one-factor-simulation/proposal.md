## Why

The repository has no models yet. This change adds a shared simulation engine and the first model, the Schwartz (1997) one-factor model. All later models (Schwartz-Smith, mean reversion with jumps, seasonal models) will use the same engine.

## What Changes

- Add `numpy` as the first runtime dependency.
- Add the `simulation` package:
  - `StochasticProcess`, an abstract class. Each model defines its number of factors, initial state, drift, diffusion and price. The class gives a shared Euler step for all models. It also gives an exact step that raises an error, unless a model overrides it.
  - `TimeGrid`, a validated grid of times in year fractions. The steps can have different sizes.
  - `Scheme`, an enum with the values `EXACT` and `EULER`.
  - `simulate()`, one engine for all models. It examines the inputs before the first step. It calculates all the paths together at each time step.
  - `SimulationResult`, which holds the times, the states and the prices.
  - Error classes for the simulation.
- Add the `models` package with the Schwartz one-factor model:
  - `SchwartzOneFactorParams`, a frozen dataclass with validated parameters.
  - `SchwartzOneFactor`, with the exact transition of the log price and the closed-form mean and variance of the log price.

## Non-Goals

The scope limits and the rejected approaches are in `design.md`.

## Capabilities

### New Capabilities

- `stochastic-simulation-engine`: the abstract process interface, the time grid, the simulation schemes (exact and Euler), the `simulate` engine, the result object and the errors.
- `schwartz-one-factor-model`: the Schwartz one-factor model, its parameters, its exact transition and its closed-form moments of the log price.

### Modified Capabilities

(none)

## Impact

- Dependencies: `numpy` is added to `pyproject.toml` and `uv.lock`.
- New code: `src/stochastic_sims_energy_markets/simulation/` and `src/stochastic_sims_energy_markets/models/`.
- New tests: `tests/simulation/` and `tests/models/`.
- No existing code changes.
