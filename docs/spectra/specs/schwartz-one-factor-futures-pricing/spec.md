# schwartz-one-factor-futures-pricing Specification

## Purpose

The Schwartz one-factor futures pricing capability gives the closed-form futures price F(t, T) of the Schwartz (1997) one-factor model. The futures price is the expected spot price at delivery under the dynamics of the model; with the market price of risk these are the risk-neutral dynamics. Calibration to market forward curves is a separate capability.

## Requirements

### Requirement: Closed-form Schwartz one-factor futures price

`SchwartzOneFactor.futures_price(state, *, tau)` SHALL return, for each path of `state` (shape (n_paths, 1)), the futures price `exp(e^(−kappa·tau)·X + (1 − e^(−kappa·tau))·alpha_star + sigma²·(1 − e^(−2·kappa·tau))/(4·kappa))`. `tau` is the time to maturity in years. The result SHALL have the shape (n_paths,). The method SHALL raise `InvalidParameterError` if `tau` is less than 0 or not finite, and the error message SHALL contain `tau`.

#### Scenario: Known futures prices

- **WHEN** `futures_price` is called with the state `[[ln 50]]` for `s0=50.0`, `kappa=2.0`, `mu=4.0`, `sigma=0.4` (the valid parameters) and for the priced parameters (`lambda_x=0.2`)
- **THEN** the values agree with the table to 6 decimal places

##### Example: three maturities

| tau | valid parameters | priced parameters |
| --- | ---------------- | ----------------- |
| 0 | 50.000000 | 50.000000 |
| 1 | 53.151201 | 48.748491 |
| 10 | 53.517034 | 48.424215 |

#### Scenario: One futures price for each path

- **WHEN** `futures_price` is called with the priced parameters, the state `[[3.0], [4.5]]` and `tau=1.0`
- **THEN** the result has the shape (2,) and agrees with `[43.088035, 52.786120]` to 6 decimal places

#### Scenario: Futures price at tau 0 is the spot price

- **WHEN** `futures_price` is called with `tau=0.0` and the state `[[3.0], [ln 50], [4.5]]`, for the priced parameters
- **THEN** the result equals `price` of the same state to a relative tolerance of 1e-12

#### Scenario: Futures price agrees with the moments

- **WHEN** `futures_price` is called with the state `[[ln s0]]` and `tau` equal to 0.5, 1 and 10, for the priced parameters
- **THEN** each result equals `exp(mean_log_price(tau) + variance_log_price(tau)/2)` to a relative tolerance of 1e-12

#### Scenario: Invalid maturity is rejected

- **WHEN** `futures_price` is called with `tau` equal to `-1.0`, `nan` or `inf`
- **THEN** the system raises `InvalidParameterError`, and the message contains `tau`


<!-- @trace
source: add-schwartz-one-factor-futures-pricing
updated: 2026-12-22
code:
  - src/stochastic_sims_energy_markets/models/_validation.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/models/schwartz_smith.py
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/models/test_schwartz_smith.py
  - tests/models/test_validation.py
-->

---
### Requirement: One-factor futures price equals the simulated expected spot price

The closed-form futures price SHALL agree with the mean of the simulated spot price at maturity when the paths are simulated with the same parameters.

#### Scenario: Simulation agrees with the futures price

- **WHEN** `simulate` is called with `Scheme.EXACT`, 100 000 paths, a fixed seed, the priced parameters and `TimeGrid.uniform(horizon=1.0, n_steps=12)`
- **THEN** the sample mean of the spot price at t = 1 agrees with `futures_price` of the state `[[ln 50]]` with `tau=1.0` (48.748491) within 4 standard errors, where the standard error is the sample standard deviation of the spot price divided by √100 000

<!-- @trace
source: add-schwartz-one-factor-futures-pricing
updated: 2026-12-22
code:
  - src/stochastic_sims_energy_markets/models/_validation.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/models/schwartz_smith.py
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/models/test_schwartz_smith.py
  - tests/models/test_validation.py
-->