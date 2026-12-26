## Why

Change `02-add-kalman-filter` gives the log-likelihood of futures prices for given parameters of the Schwartz models. To calibrate a model, we must find the parameters that make this log-likelihood a maximum, and know how precise these estimates are. This change is change 3 of 3 of the calibration plan. It adds the maximum likelihood fit with standard errors.

## What Changes

- Add `scipy` as a runtime dependency (for `scipy.optimize.minimize`) and `scipy-stubs` as a development dependency (so that strict mypy knows the types of scipy).
- Add the module `stochastic_sims_energy_markets.calibration.fit` with:
  - The parameter transforms `Free`, `Positive`, `PositiveWithFloor` and `Bounded`, subclasses of the abstract base class `Transform`. The optimizer works on free numbers, and a transform gives a parameter in its range.
  - `fit_maximum_likelihood(log_likelihood, *, start, transforms, names)`, a generic fit for any function from a parameter vector to a log-likelihood. It returns a `FitResult` with the estimates, the log-likelihood, the standard errors, the covariance and the optimizer status.
- Add the module `stochastic_sims_energy_markets.calibration.schwartz_fit` with `fit_schwartz_one_factor` and `fit_schwartz_smith`. They fit the model parameters and one measurement error for each contract, and return the fitted params, the measurement errors, the `FitResult` and the filter result of the fitted model.

## Capabilities

### New Capabilities

- `maximum-likelihood-fit`: the parameter transforms and the generic fit with standard errors.
- `schwartz-calibration`: the fit of the Schwartz one-factor and Schwartz-Smith models to calibration data.

### Modified Capabilities

(none)

## Impact

- Changed file: pyproject.toml (the dependency `scipy` and the development dependency `scipy-stubs`; no gate setting changes) and uv.lock
- New files: src/stochastic_sims_energy_markets/calibration/fit.py, src/stochastic_sims_energy_markets/calibration/schwartz_fit.py
- Changed file: src/stochastic_sims_energy_markets/calibration/__init__.py (new exports)
- New test files: tests/calibration/test_fit.py, tests/calibration/test_schwartz_fit.py
