## Why

Change `01-add-eia-futures-loader` gives typed WTI futures prices and their times to maturity. To calibrate a model to these prices, we must find the hidden factors at each date and calculate how probable the data is for a given set of parameters. This change is change 2 of 3 of the calibration plan. It adds the Kalman filter and the log-likelihood. Change `03-add-calibration-fit` uses the log-likelihood to find the parameters.

## What Changes

- Add the new package `stochastic_sims_energy_markets.calibration` with:
  - `CalibrationData`: the observation times in years, the log futures prices and the times to maturity, made from a `FuturesPanel` and a `ContractCalendar` with `CalibrationData.from_panel`.
  - `StateSpaceModel`, an abstract base class (ABC) for a linear Gaussian state-space model: the initial state, the transition over a time step and the measurement at given times to maturity. The frozen dataclasses `GaussianState`, `LinearTransition` and `LinearMeasurement` hold their vectors and matrices.
  - `kalman_filter(model, data)`, one generic filter for every `StateSpaceModel`. It returns a `FilterResult` with the log-likelihood, the filtered state means and covariances, and the innovations and their covariances.
  - `SchwartzOneFactorStateSpace` and `SchwartzSmithStateSpace`: the state-space form of the two Schwartz models. The transition uses the real-world dynamics (risk premiums 0). The measurement is the log of the model's `futures_price`, which uses the risk premiums, plus a measurement error with one standard deviation for each contract.
- The design states how the models that are not linear and Gaussian (Heston, Merton, HestonJump) can use the same `CalibrationData` and `FilterResult` in a later change.

## Capabilities

### New Capabilities

- `kalman-filter`: the calibration data, the state-space interface, the Kalman filter and the log-likelihood.
- `schwartz-state-space`: the state-space form of the Schwartz one-factor and Schwartz-Smith models.

### Modified Capabilities

(none)

## Impact

- New files: src/stochastic_sims_energy_markets/calibration/__init__.py, src/stochastic_sims_energy_markets/calibration/data.py, src/stochastic_sims_energy_markets/calibration/state_space.py, src/stochastic_sims_energy_markets/calibration/kalman.py, src/stochastic_sims_energy_markets/calibration/schwartz.py
- New test files: tests/calibration/__init__.py, tests/calibration/test_data.py, tests/calibration/test_kalman.py, tests/calibration/test_schwartz_state_space.py
- No new dependency. The models, the engine and the market package do not change.
