# maximum-likelihood-fit Specification

## Purpose

The maximum likelihood fit finds the parameters that make a log-likelihood function a maximum, and gives their standard errors. It works for any function from a parameter vector to a log-likelihood, with transforms that keep each parameter in its range.

## Requirements

### Requirement: Parameter transforms

The system SHALL provide in `stochastic_sims_energy_markets.calibration` the abstract base class `Transform` with the methods `from_free(u)`, `to_free(value)` and `derivative(u)`, and the subclasses `Free()` (θ = u), `Positive()` (θ = e^u), `PositiveWithFloor(floor)` (θ = floor + e^u) and `Bounded(low, high)` (θ = (low + high)/2 + (high − low)/2 · tanh(u)). For each transform, `from_free(to_free(θ))` SHALL be θ, and `derivative(u)` SHALL be dθ/du. `to_free` SHALL raise `InvalidParameterError` for a value outside the range, and for a value that is not finite. `PositiveWithFloor` SHALL raise `InvalidParameterError` if `floor` is not finite and more than 0, and `Bounded` if `low` is not less than `high`.

#### Scenario: Transforms round trip

- **WHEN** `to_free` and then `from_free` are applied to the values 0.3 (`Free`, `Positive`), 0.01 (`PositiveWithFloor(1e-4)`) and −0.4 (`Bounded(-1, 1)`)
- **THEN** each result is the start value to a relative tolerance of 1e-12, and `derivative` agrees with a central difference of `from_free` to a relative tolerance of 1e-6

#### Scenario: Value outside the range

- **WHEN** `Positive().to_free(-1.0)`, `PositiveWithFloor(1e-4).to_free(1e-4)`, `Bounded(-1, 1).to_free(1.0)` or `Free().to_free(nan)` is called, or `PositiveWithFloor(0.0)` or `Bounded(1, 1)` is created
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: 03-add-calibration-fit
updated: 2026-12-26
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/fit.py
  - src/stochastic_sims_energy_markets/calibration/schwartz_fit.py
  - uv.lock
tests:
  - tests/calibration/test_fit.py
  - tests/calibration/test_schwartz_fit.py
-->

---
### Requirement: Generic maximum likelihood fit

The system SHALL provide `fit_maximum_likelihood(log_likelihood, *, start, transforms, names) -> FitResult`. It SHALL minimize −`log_likelihood`(θ(u)) over the free parameters u with `scipy.optimize.minimize` and the method L-BFGS-B, and continue with Nelder-Mead if L-BFGS-B does not report success. A call of `log_likelihood` that raises `InvalidParameterError` or `OverflowError`, or returns a value that is not finite, SHALL count as the penalty 1e10. `FitResult` SHALL have `names`, `values`, `log_likelihood`, `standard_errors`, `covariance`, `success`, `message` and `n_evaluations`, and the methods `value(name)` and `standard_error(name)`. If no point that the optimizers visited has a value better than the penalty, `success` SHALL be False and `message` SHALL say that no valid point was found. The system SHALL raise `InvalidParameterError` if `start`, `transforms` and `names` do not have the same length of at least 1, if a name repeats, or if a start value is outside the range of its transform.

#### Scenario: Fit of a normal sample

- **WHEN** the log-likelihood of 400 values drawn from N(1.5, 0.7²) with the seed 20261226 is fitted for (mu, sigma) with the transforms (`Free()`, `Positive()`) from the start (0.0, 1.0)
- **THEN** `success` is True, `values` are the sample mean and the sample standard deviation with the divisor 400 to an absolute tolerance of 1e-5, and the standard errors are σ̂ / √400 and σ̂ / √800 to a relative tolerance of 1e-2

#### Scenario: Bad points are penalized

- **WHEN** the log-likelihood is −(θ − 1)² for θ ≤ 3, raises `InvalidParameterError` for θ > 3, and the fit with `Free()` starts at 2.9
- **THEN** the estimate is 1.0 to an absolute tolerance of 1e-5

#### Scenario: Start at an invalid point

- **WHEN** the log-likelihood raises `InvalidParameterError` for θ > 3, and the fit with `Free()` starts at 3.5
- **THEN** `success` is False, and `message` contains "no valid point"

#### Scenario: Invalid fit inputs

- **WHEN** `fit_maximum_likelihood` is called with 2 start values and 1 transform, with the names ("a", "a"), with no parameters, or with the start value −1.0 for `Positive()`
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: 03-add-calibration-fit
updated: 2026-12-26
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/fit.py
  - src/stochastic_sims_energy_markets/calibration/schwartz_fit.py
  - uv.lock
tests:
  - tests/calibration/test_fit.py
  - tests/calibration/test_schwartz_fit.py
-->

---
### Requirement: Standard errors from the Hessian

The system SHALL calculate the Hessian of −`log_likelihood` in the free parameters at the estimate with central differences, with the step 1e-4 · max(1, |u_i|). If the Hessian has a Cholesky factor, `covariance` SHALL be J H⁻¹ J with J = diag(`derivative`(u_i)), and `standard_errors` the square roots of its diagonal. Else, and also if a call of the log-likelihood for the Hessian counts as the penalty, `covariance` and `standard_errors` SHALL be NaN.

#### Scenario: Flat likelihood gives NaN standard errors

- **WHEN** the log-likelihood −(a − 1)² does not depend on the second parameter b, and (a, b) is fitted with (`Free()`, `Free()`)
- **THEN** the estimate of a is 1.0 to an absolute tolerance of 1e-5, and all the standard errors and the covariance are NaN

#### Scenario: Estimate next to an invalid region

- **WHEN** the log-likelihood is −(θ − 1)² for θ ≥ 1 and raises `InvalidParameterError` for θ < 1, and the fit with `Free()` starts at 2.0
- **THEN** the estimate is 1.0 to an absolute tolerance of 1e-3, and the standard error and the covariance are NaN

<!-- @trace
source: 03-add-calibration-fit
updated: 2026-12-26
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/fit.py
  - src/stochastic_sims_energy_markets/calibration/schwartz_fit.py
  - uv.lock
tests:
  - tests/calibration/test_fit.py
  - tests/calibration/test_schwartz_fit.py
-->