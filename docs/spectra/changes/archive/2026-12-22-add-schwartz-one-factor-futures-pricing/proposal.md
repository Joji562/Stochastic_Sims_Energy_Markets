## Why

The Schwartz one-factor model can simulate spot prices, but it cannot give the price of a futures contract. The Schwartz-Smith model got its risk premiums and its futures price in the change `add-schwartz-smith-futures-pricing`, and that change named the one-factor futures price as the next change. With this change, both models price futures in the same way. Both models are then ready for the calibration change, which comes later.

## What Changes

- Add the market price of risk `lambda_x` to `SchwartzOneFactorParams`. It has the default value 0.0 and must be finite. Negative values are valid. (`lambda` is a reserved word in Python, so the field cannot have that name.)
- Add the property `alpha_star` to `SchwartzOneFactorParams`: `alpha − lambda_x / kappa`, the level that X reverts to under the dynamics of the model.
- The drift of `SchwartzOneFactor` becomes `kappa·(alpha_star − X)`. The exact transition and `mean_log_price` use `alpha_star` in place of `alpha`. There is no measure switch: with `lambda_x = 0` the model is the real-world model, and with the market price of risk it is the risk-neutral model. This is the same rule as in the Schwartz-Smith model.
- Add `SchwartzOneFactor.futures_price(state, *, tau)`, the closed-form futures price of Schwartz (1997): ln F = e^(−kappa·τ)·X + (1 − e^(−kappa·τ))·alpha_star + sigma²·(1 − e^(−2·kappa·τ))/(4·kappa). It has the same signature as the Schwartz-Smith method.
- Give the shared time check an optional name, so that an invalid maturity in `futures_price` of both models gives an error message that names `tau`. All the other error messages do not change.
- With the default value `lambda_x = 0`, all the current results of the one-factor model do not change.

## Non-Goals

The scope limits and the rejected approaches are in `design.md`.

## Capabilities

### New Capabilities

- `schwartz-one-factor-futures-pricing`: the closed-form futures price F(t, T) of the Schwartz one-factor model, and its agreement with the simulated expected spot price.

### Modified Capabilities

- `schwartz-one-factor-model`: the parameters get the market price of risk `lambda_x` and the property `alpha_star`, and the drift, the exact transition and the mean of the log price use `alpha_star`.
- `schwartz-smith-futures-pricing`: the error for an invalid maturity names `tau`.

## Impact

- Changed code: `src/stochastic_sims_energy_markets/models/schwartz_one_factor.py`, `src/stochastic_sims_energy_markets/models/schwartz_smith.py` (the time check of `futures_price` only) and `src/stochastic_sims_energy_markets/models/_validation.py`.
- Changed tests: `tests/models/test_schwartz_one_factor.py`, `tests/models/test_schwartz_smith.py` and `tests/models/test_validation.py` (new tests; the existing tests keep their assertions).
- No new dependencies. No change to the `simulation` package.
