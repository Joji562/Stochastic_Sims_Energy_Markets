## Why

The Schwartz-Smith model can simulate spot prices, but it cannot give the price of a futures contract. A futures price is the expected spot price at delivery under the risk-neutral measure Q, and Q needs the risk premiums λ_χ and λ_ξ. The previous change `add-schwartz-smith-two-factor-model` moved this work to a later change ("Real-world measure only"). This is that change. The closed-form futures price is also necessary for calibration to market forward curves, which comes later.

## What Changes

- Add the risk premiums `lambda_chi` and `lambda_xi` to `SchwartzSmithParams`. Each has the default value 0.0 and must be finite.
- The drift of `SchwartzSmith` becomes `[−kappa·χ − lambda_chi, mu_xi − lambda_xi]`. There is no measure switch: with λ_χ = λ_ξ = 0 the model is the real-world model, and with the market risk premiums it is the risk-neutral model.
- The exact transition and the closed-form moments of the log price include the risk premiums.
- Add `SchwartzSmith.futures_price(state, *, tau)`, the closed-form futures price of Schwartz and Smith (2000), equation 9: ln F = e^(−kappa·τ)·χ + ξ + A(τ). The result is the expected spot price at time τ later under the dynamics of the model.
- With the default values λ_χ = λ_ξ = 0, all the current results do not change. Code that creates `SchwartzSmithParams` without the new fields continues to work.

## Non-Goals

The scope limits and the rejected approaches are in `design.md`.

## Capabilities

### New Capabilities

- `schwartz-smith-futures-pricing`: the closed-form futures price F(t, T) of the Schwartz-Smith model, and its agreement with the simulated expected spot price.

### Modified Capabilities

- `schwartz-smith-two-factor-model`: the parameters get the risk premiums `lambda_chi` and `lambda_xi`, and the drift, the exact transition and the closed-form moments include them.

## Impact

- Changed code: `src/stochastic_sims_energy_markets/models/schwartz_smith.py`.
- Changed tests: `tests/models/test_schwartz_smith.py` (new tests; the existing tests keep their assertions).
- No new dependencies. No change to the `simulation` package or to the one-factor model.
