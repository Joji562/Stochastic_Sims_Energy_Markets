## Context

The calibration plan has 3 changes. Change `01-add-eia-futures-loader` (commit 4ae857b) gives the WTI data, and change `02-add-kalman-filter` (commit 3df573e) gives `CalibrationData`, `kalman_filter` and the Schwartz state-space adapters. The user chose these points on 2026-12-26:

- Add scipy as a dependency for `scipy.optimize.minimize`.
- Tests that simulate data with known parameters and then fit.
- "Also plan the other models": Heston, Merton and HestonJump must be able to use the fit later.

The prior Non-Goal "The optimizer, the parameter transforms and the standard errors (change 03)" of change 02 puts this work here. The calibration page, section 4, gives the transforms: exp(u) for κ and the volatilities, tanh(u) for ρ, floor + exp(u) for the measurement errors, and no transform for α, μ_ξ and λ. The prototype lessons (section 7) are: the measurement errors go to 0 without a floor, the drifts and λ have large standard errors, and κ of the one-factor model can go to 0.

Measurements made for this design:

- A probe with `uv run --with scipy --with scipy-stubs mypy --strict` on a call of `minimize` passed. Without `scipy-stubs`, the result fields have the type `Any`.
- One filter pass of the Schwartz-Smith model with 4 contracts took 21 ms for 300 weekly dates and 127 ms for 1771 dates.

## Goals / Non-Goals

**Goals:**

- Fit both Schwartz models to `CalibrationData` by maximum likelihood, with standard errors.
- A generic fit that a later change can use for any model with a log-likelihood.

**Non-Goals:**

- Filters and fits for Heston, Merton and HestonJump (the section "Plan for the other models" shows how they use this fit).
- Global optimization, many start points, or bounds other than the transforms.
- Analytic gradients of the log-likelihood.
- A command-line program or a notebook for the WTI fit.
- Removal of repeated prices on exchange holidays (a Non-Goal of change 02 too).

## Decisions

### Parameter transforms

`Transform` is an ABC with `from_free(u) -> float`, `to_free(value) -> float` and `derivative(u) -> float` (dθ/du). The subclasses are frozen dataclasses:

- `Free()`: θ = u.
- `Positive()`: θ = e^u, for κ, σ, σ_χ and σ_ξ.
- `PositiveWithFloor(floor)`: θ = floor + e^u, with floor > 0, for the measurement errors.
- `Bounded(low, high)`: θ = (low + high)/2 + (high − low)/2 · tanh(u), with low < high, for ρ in (−1, 1).

`to_free` raises `InvalidParameterError` for a value outside the range of the transform.

- Reason: these are the transforms of the calibration page. The optimizer then needs no bounds.

### Generic fit with L-BFGS-B and a Nelder-Mead fallback

`fit_maximum_likelihood(log_likelihood, *, start, transforms, names)` minimizes f(u) = −log_likelihood(θ(u)) with `scipy.optimize.minimize(method="L-BFGS-B")`, from u₀ = `to_free(start)`. If L-BFGS-B does not report success, it continues from the L-BFGS-B point with `method="Nelder-Mead"`. When `log_likelihood` raises `InvalidParameterError` or `OverflowError`, or returns a value that is not finite, f is the penalty 1e10.

`start`, `transforms` and `names` must have the same length, at least 1, and the names must not repeat, else `InvalidParameterError`.

- Reason: the prototype used L-BFGS-B and then Nelder-Mead. Nelder-Mead in 11 dimensions needs many evaluations, more than L-BFGS-B. This is an estimate: Nelder-Mead uses no gradient information, and the test of the fit measures the number of evaluations. So the fit uses Nelder-Mead only as a fallback.
- The penalty lets the optimizer leave a region where the parameters are not valid (for example where `SchwartzSmithParams` refuses a value).
- If the best point still has the penalty value (for example, the start point is not valid and the slope there is 0), the fit reports `success` False with the message "no valid point found". The review of this change found that L-BFGS-B otherwise reports success at such a start point.

### Standard errors from a numerical Hessian

After the optimizer, the fit calculates the Hessian of f in the free parameters at û with central differences, with the step h_i = 1e-4 · max(1, |û_i|). If the Hessian has a Cholesky factor, the covariance of u is its inverse. The covariance of θ is J Cov(u) J with J = diag(`derivative`(û_i)) (the delta method), and the standard errors are the square roots of its diagonal. If the Hessian has no Cholesky factor, or if a call for the Hessian gives the penalty (an estimate next to a region where the parameters are not valid), the covariance and the standard errors are NaN. The review of this change found that a penalty value in the Hessian otherwise gives very small standard errors that look valid.

- Reason: this is the usual asymptotic standard error of a maximum likelihood estimate. A Hessian in u is well conditioned where θ is near the edge of its range, for example near the floor of a measurement error.
- Cost: 2k² evaluations for k parameters (242 for k = 11; this is a count, not a measurement).

### FitResult

`FitResult` is a frozen dataclass with `names` (tuple), `values` (the estimates θ, read-only), `log_likelihood`, `standard_errors` (read-only), `covariance` (read-only, k × k), `success`, `message` (of the last optimizer) and `n_evaluations` (all the calls of `log_likelihood`, the Hessian included). `value(name)` and `standard_error(name)` give one parameter by name.

### Schwartz fits

`fit_schwartz_one_factor(data, *, start, start_measurement_std, measurement_floor=1e-4)` and `fit_schwartz_smith(data, *, start, start_measurement_std, measurement_floor=1e-4)` make the log-likelihood from `kalman_filter` and the adapter of change 02, and call `fit_maximum_likelihood`:

| Model | Names, in order | Transforms |
| ----- | --------------- | ---------- |
| One-factor | kappa, mu, sigma, lambda_x, h1 … hm | Positive, Free, Positive, Free, PositiveWithFloor(floor) for each h |
| Two-factor | kappa, sigma_chi, mu_xi, sigma_xi, rho, lambda_chi, lambda_xi, h1 … hm | Positive, Positive, Free, Positive, Bounded(−1, 1), Free, Free, PositiveWithFloor(floor) for each h |

`start_measurement_std` must have `data.n_contracts` values, each more than `measurement_floor`, else `InvalidParameterError`.

They return `SchwartzOneFactorFit` and `SchwartzSmithFit`: frozen dataclasses with `params` (the fitted params), `measurement_std` (tuple), `result` (the `FitResult`) and `filtered` (the `FilterResult` of the fitted model on `data`). In `params`, the initial-state fields are the filtered state at the last date: `s0 = e^X` for the one-factor model, `chi0` and `xi0` for the two-factor model. So a simulation with the fitted params starts at the last date of the data.

- Reason: the default floor of 1e-4 is the value that stopped the singular matrix error in the prototype (calibration page, section 7).

### Plan for the other models

`fit_maximum_likelihood` depends only on a function from a parameter vector to a log-likelihood. A later change for Heston, Merton or HestonJump makes such a function from its own filter (change 02, "Plan for the other models") and calls the same fit, with transforms for its own parameters.

## Implementation Contract

**Behavior:**

- `fit_schwartz_smith(data, start=..., start_measurement_std=(0.01,) * 4)` on weekly WTI calibration data returns the fitted params, the measurement errors, the standard errors by name, and the filtered states.
- On data simulated from known parameters, the estimates are near the true values: each within 4 of its standard errors.

**Interface:** `stochastic_sims_energy_markets.calibration` also exports `Transform`, `Free`, `Positive`, `PositiveWithFloor`, `Bounded`, `FitResult`, `fit_maximum_likelihood`, `SchwartzOneFactorFit`, `SchwartzSmithFit`, `fit_schwartz_one_factor` and `fit_schwartz_smith`.

**Failure modes:** `InvalidParameterError` for inputs of different lengths, repeated names, a start value outside its transform range or not finite, bad transform bounds, and start measurement errors that are not more than the floor. A failed optimizer is not an exception: `success` is False and `message` gives the reason.

**Acceptance criteria:** each scenario in `specs/maximum-likelihood-fit/spec.md` and `specs/schwartz-calibration/spec.md` has a test with a `# spectra-scenario:` marker, and all six quality gates pass.

**In scope:** `pyproject.toml` and `uv.lock` (dependencies only), `src/stochastic_sims_energy_markets/calibration/fit.py`, `src/stochastic_sims_energy_markets/calibration/schwartz_fit.py`, `src/stochastic_sims_energy_markets/calibration/__init__.py`, and the tests in `tests/calibration/`.

**Out of scope:** the gate settings in `pyproject.toml`, the models, the engine, the market and external packages, the filter and adapters of change 02, and the Non-Goals above.

## Risks / Trade-offs

- [The fit tests are slow] → they use 260 weekly dates and start near the true values. With 21 ms for 300 dates (measured), a fit with a few hundred evaluations takes some seconds (estimated); the test run measures it.
- [A statistical test can fail by chance] → fixed seeds and limits of 4 standard errors, as in the other statistical tests.
- [The numerical Hessian is not exact] → the generic test compares it with the exact standard errors of a normal sample, within 1 %.
- [On real WTI data, κ of the one-factor model can go to 0 and the drifts are poorly identified] → this is a property of the data (calibration page, section 7). The standard errors show it.
