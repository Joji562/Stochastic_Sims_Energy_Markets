## Context

The calibration plan has 3 changes. Change `01-add-eia-futures-loader` (archived, commit 4ae857b) gives `FuturesPanel`, `weekly` and `WtiCalendar`. The user chose these points on 2026-12-26, from the decisions on the calibration explainer page:

- One generic filter for both Schwartz models.
- Tests that simulate data with known parameters, and a hand-calculated example of one filter step.
- "Also plan the other models": the design must show how Heston, Merton and HestonJump can be calibrated later, but this change adds no code for them.

The prior decision "Risk premiums as fields of SchwartzSmithParams" (add-schwartz-smith-futures-pricing) says that the model with its risk premiums is the risk-neutral model and that the model with risk premiums 0 is the real-world model. The prior decision "Time grid in year fractions only" (add-schwartz-one-factor-simulation) keeps the times in years. This change uses both decisions.

The equations are on the calibration explainer page, sections 2 to 4: the transition equation x(t+Δ) = c + Φ x(t) + η with η ~ N(0, W), the measurement equation y = d(τ) + Z(τ) x + ε with ε ~ N(0, H), the predict and correct steps, and the log-likelihood −½ Σ (m ln 2π + ln det S + vᵀ S⁻¹ v).

## Goals / Non-Goals

**Goals:**

- A log-likelihood of WTI futures data for given parameters of each Schwartz model, for change 03 to make a maximum.
- The filtered factors at each date, for plots and checks.
- One filter that every linear Gaussian state-space model can use.

**Non-Goals:**

- The optimizer, the parameter transforms and the standard errors (change 03).
- Filters for models that are not linear and Gaussian (Heston, Merton, HestonJump). The section "Plan for the other models" below shows where they fit.
- Missing observations inside the data. `FuturesPanel` has no missing values.
- A smoother (estimates that also use later data).
- Removal of repeated prices on exchange holidays. The verify report of change 01 found that EIA repeats the last prices on a holiday (2019-05-27 has the prices of 2019-05-24). Weekly sampling on Wednesdays includes such a day only when a Wednesday is a holiday. Change 03 can measure the effect.

## Decisions

### State-space adapters in the calibration package

`SchwartzOneFactorStateSpace(params, *, measurement_std)` and `SchwartzSmithStateSpace(params, *, measurement_std)` are in `stochastic_sims_energy_markets.calibration.schwartz`. They take the existing params dataclasses. The models do not change.

- Reason: the measurement errors are calibration parameters, not model parameters, and the models stay focused on simulation. The calibration page suggested methods on the models. An adapter gives the same "one generic filter", and no model spec changes.
- The adapters do not use `s0`, `chi0` and `xi0`: the filter starts from `initial_state`.

### Real-world transition and risk-neutral measurement

The transition uses the parameters with the risk premiums set to 0, so it is the real-world dynamics. The adapter writes the formulas of the exact transition of each model again, and tests compare them with the model's `mean_log_price` and `variance_log_price` for the real-world parameters:

- One-factor: Φ = e^(−κΔ), c = α (1 − e^(−κΔ)), W = σ² (1 − e^(−2κΔ)) / (2κ), with α = `params.alpha`.
- Two-factor: Φ = diag(e^(−κΔ), 1), c = (0, μ_ξ Δ), W from the exact transition in `SchwartzSmith.exact_advance`.

The measurement uses the parameters with their risk premiums, and equals the log of the model's `futures_price`:

- One-factor: Z(τ) = e^(−κτ), d(τ) = (1 − e^(−κτ)) α* + σ² (1 − e^(−2κτ)) / (4κ).
- Two-factor: Z(τ) = (e^(−κτ), 1), d(τ) = A(τ) of `SchwartzSmith.futures_price`.
- H = diag(h₁², …, h_m²), with h = `measurement_std`. Each h must be finite and > 0, else `InvalidParameterError`.

- Reason: the drift under the real-world measure is in c, and the drift under the risk-neutral measure is in d(τ). The difference identifies the risk premiums (calibration page, section 2).
- A test checks that d + Z x is equal to ln `futures_price`(x, τ) for random states, so the formulas cannot drift from the model.

### Initial state

`initial_state(first_log_prices)` gives the distribution of the state at the first date, before the first prices are used:

- One-factor: the stationary distribution of X under the real-world measure, N(α, σ² / (2κ)).
- Two-factor: χ is N(0, σ_χ² / (2κ)) (stationary, real-world). ξ has no stationary distribution, so it is N(first log price of contract 1, 1.0), with no correlation between χ and ξ.

- Reason: this is the start on the calibration page, section 3. A variance of 1.0 in log price is large next to the weekly price changes (the prototype fits gave σ_ξ ≈ 0.3 per year, so about 0.04 per week, estimated from the prototype table), so the first prices decide ξ almost alone.

### One generic filter

`kalman_filter(model, data)` does, for each date i:

1. Predict: for i = 0, the prior is `model.initial_state(data.log_prices[0])`. For i > 0, a = c + Φ a and P = Φ P Φᵀ + W with the transition for Δ = times[i] − times[i−1].
2. Correct with the measurement at `data.maturities[i]`: v = y − d − Z a, S = Z P Zᵀ + H, K = P Zᵀ S⁻¹, a = a + K v, P = P − K S Kᵀ, then P = (P + Pᵀ) / 2.
3. Add −½ (m ln 2π + ln det S + vᵀ S⁻¹ v), with ln det S and S⁻¹ v from the Cholesky factor of S.

If S is not positive definite (the Cholesky factor fails), the filter stops: `log_likelihood` is −∞, and the arrays are NaN from that date on. It raises `InvalidParameterError` if `data` has a different number of contracts from `model.n_observations`, or if a transition or a measurement has shapes that do not agree with `model.n_states` and `model.n_observations`.

- Reason: an optimizer in change 03 can treat −∞ as a very bad point and continue. A Python loop over the dates is fast enough: the prototype fitted 1771 weeks in a few minutes (measured in the prototype run), with many filter passes per fit.

### Typed parts of the state-space form

`GaussianState(mean, covariance)`, `LinearTransition(offset, matrix, covariance)`, `LinearMeasurement(offset, loading, covariance)` and `FilterResult` are frozen, slots, keyword-only dataclasses with `eq=False` and read-only arrays, like `SimulationResult`. `GaussianState`, `LinearTransition` and `LinearMeasurement` check that their arrays are finite and have shapes that agree with each other, else `InvalidParameterError`. `FilterResult` does not check for finite values, because its arrays are NaN after the filter stops.

### CalibrationData from a panel

`CalibrationData.from_panel(panel, calendar)` gives:

- `dates`: the panel dates.
- `times`: (dates − first date) in days / 365.25, so times[0] = 0.
- `log_prices`: ln of the panel prices, shape (n_dates, n_contracts).
- `maturities`: column j is `calendar.time_to_maturity(dates, contract=j + 1)`.

So the columns of the panel must be contracts 1 to m in order, as `WTI_FUTURES_SERIES` is. The constructor checks that the times start at 0 and increase strictly, that the shapes agree, that the log prices are finite and that the maturities are finite and ≥ 0, else `InvalidDataError`.

### Plan for the other models

Heston, Merton and HestonJump are not linear and Gaussian, and the repository has no futures price for them. A later change can calibrate them like this, with no change to this design:

- It uses the same `CalibrationData`.
- It adds a filter for its model type (an extended Kalman filter that makes the measurement linear around the predicted state, or a particle filter), with the signature `(model, data) -> FilterResult`.
- Change 03 makes the fit depend only on a function from a parameter vector to a log-likelihood. So the fit can use any of these filters.

## Implementation Contract

**Behavior:**

- `kalman_filter(SchwartzSmithStateSpace(params, measurement_std=h), CalibrationData.from_panel(weekly(panel), WtiCalendar()))` returns the log-likelihood and the filtered (χ, ξ) for each week.
- For a linear Gaussian model, the log-likelihood is equal to the log-density of all the observations as one multivariate normal vector.

**Interface:** `stochastic_sims_energy_markets.calibration` exports `CalibrationData`, `GaussianState`, `LinearTransition`, `LinearMeasurement`, `StateSpaceModel`, `FilterResult`, `kalman_filter`, `SchwartzOneFactorStateSpace` and `SchwartzSmithStateSpace`.

**Failure modes:** `InvalidParameterError` for bad measurement standard deviations, bad shapes and a data/model size mismatch; `InvalidDataError` for bad calibration data; a log-likelihood of −∞ (not an exception) when S is not positive definite.

**Acceptance criteria:** each scenario in `specs/kalman-filter/spec.md` and `specs/schwartz-state-space/spec.md` has a test with a `# spectra-scenario:` marker, and all six quality gates pass.

**In scope:** the new package `src/stochastic_sims_energy_markets/calibration/` and the tests in `tests/calibration/`.

**Out of scope:** the models, the engine, the market package, the external package, `pyproject.toml`, and the Non-Goals above.

## Risks / Trade-offs

- [The statistical test of the innovations can fail by chance] → the test uses a fixed seed and a limit of 4 standard errors, as the other statistical tests of the repository do.
- [P can lose symmetry or become slightly negative after many steps] → the filter makes P symmetric after each step. A Joseph-form update is an option if a test or the prototype data shows a problem.
- [κ near 0 in the one-factor model makes the stationary variance σ² / (2κ) very large] → the filter still works with a large variance. The prototype found κ → 0 after 1995 (calibration page, section 7); change 03 can bound κ.
