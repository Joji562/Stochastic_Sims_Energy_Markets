## Context

The Schwartz one-factor model (change `add-schwartz-one-factor-simulation`) simulates the log price X = ln S under the real-world measure P:

    dX = κ·(α − X) dt + σ dW,    α = μ − σ²/(2κ)

With one constant market price of risk λ, the Girsanov theorem gives dW* = dW + (λ/σ) dt, and the dynamics under the risk-neutral measure Q are:

    dX = κ·(α* − X) dt + σ dW*,    α* = α − λ/κ

Only the mean level changes. With τ = T − t, X(T) is normal under Q, and E[e^X] = exp(E[X] + Var[X]/2) gives the futures price of Schwartz (1997):

    ln F(t, T) = e^(−κτ)·X(t) + (1 − e^(−κτ))·α* + σ²·(1 − e^(−2κτ))/(4κ)

The user saw this derivation, an interactive curve, a volatility chart, the link to the two-factor model and a note on calibration in an explainer page before this proposal. A Monte Carlo check with the current class and μ* = μ − λ/κ agreed with the closed form within 1 standard error at T = 0.5, 1 and 3 (measured in the scratchpad with 200 000 paths).

These prior decisions apply:

- `add-schwartz-smith-futures-pricing` / Non-Goal "The futures price and the risk-neutral dynamics of the Schwartz one-factor model. They are the next change.": this is that change.
- `add-schwartz-one-factor-simulation` / Non-Goal "Futures prices and the market price of risk λ. They come in a later change.": a scope limit of that change. This change is the later change.
- `add-schwartz-smith-futures-pricing` / "Risk premiums as fields of SchwartzSmithParams", "No measure selection: λ = 0 means the real-world measure" and "futures_price is a vectorised method on SchwartzSmith": this change uses the same three rules for the one-factor model, so the two models work in the same way.
- `add-schwartz-smith-futures-pricing` / "Shared private helpers for the premium shift and the variance": the one-factor model gets the same private variance helper.
- `add-schwartz-smith-two-factor-model` / "Shared time check for the moment methods": its text says "the check and the error message do not change". This change keeps the message for `t` unchanged and adds only an optional name, so the decision stays in force.

The user agreed to the four recommendations on the explainer page: the field name `lambda_x`, the same rule as the two-factor model, the same `futures_price` signature, and the optional name for the time check. The quality gates apply: strict mypy with no explicit `Any`, ruff (a maximum of 3 positional arguments, cyclomatic complexity 8) and complexipy (cognitive complexity 10).

## Goals / Non-Goals

**Goals:**

- The market price of risk `lambda_x` as a validated field of `SchwartzOneFactorParams`, with the default value 0.0, and the property `alpha_star`.
- Drift, exact transition and mean of the log price that use `alpha_star`.
- The closed-form futures price `futures_price(state, *, tau)` for each path.
- A Monte Carlo test that the futures price equals the simulated expected spot price.
- An error for an invalid maturity that names `tau`, in both models.

**Non-Goals:**

- A separate measure selection. The same rule as the two-factor model applies: λ = 0 gives P.
- Calibration to market forward curves, the Kalman filter and market data. They come in a later change.
- Option prices on futures. They come in a later change.
- Interest rates and discounting. With constant interest rates, the futures price equals the forward price.
- A change to the Purpose of the one-factor spec. Its text does not say "real-world measure only", so it stays correct.
- Changes to the `simulation` package.

## Decisions

### lambda_x as a field of SchwartzOneFactorParams

`SchwartzOneFactorParams` gets the field `lambda_x: float = 0.0` after the current fields. It must be finite. Negative values are valid.

- Reason: the same form as `lambda_chi` and `lambda_xi` in `SchwartzSmithParams`. The name says that it is the premium of the factor X. `lambda` is a reserved word in Python.
- Alternatives: `lambda_`, rejected because a trailing underscore does not say what the value is; `market_price_of_risk`, rejected because it does not match the two-factor names.

### alpha_star property and drift in the form kappa·(alpha_star − X)

`SchwartzOneFactorParams.alpha_star` returns `alpha − lambda_x / kappa`. `drift`, `exact_advance` and `mean_log_price` use `alpha_star` in the places where they now use `alpha`. The property `alpha` does not change: it stays the real-world level.

- Reason: under the dynamics of the model, X reverts to α*. One property gives one place for the formula, and the calibration change can read α* directly, because the measurement equation of the Kalman filter uses it.
- Alternative: a drift `kappa·(alpha − X) − lambda_x`. Rejected: it gives the same value, but `exact_advance` and `mean_log_price` would each need their own copy of the λ term.
- Result: with `lambda_x = 0`, `alpha_star` equals `alpha`, so all the current results do not change.

### No measure selection, as in the two-factor model

The model simulates the dynamics that its parameters give. To simulate P with calibrated parameters, the caller uses `dataclasses.replace(params, lambda_x=0.0)`. The class docstring states this rule.

- Reason: the user selected this rule for the two-factor model, and the two models must work in the same way.

### futures_price with the two-factor signature

`futures_price(self, state: FloatArray, *, tau: float) -> FloatArray` takes a state with the shape (n_paths, 1) and returns the shape (n_paths,), in the same form as `price`. It calls `check_time(tau, name="tau")` first. A private helper `_log_price_variance(t)` (the variance with no time check) is used by `variance_log_price` and `futures_price`, in the same form as the two-factor model.

- Reason: code that uses one model can use the other with no change.

### Optional name for the shared time check

`check_time(t: float, name: str = "t") -> None` raises `InvalidParameterError` with the message `{name} must be finite and >= 0, got {t}`. The moment methods do not change, so their message stays `t must be finite and >= 0, got ...`. Both `futures_price` methods pass `name="tau"`.

- Reason: an error must name the argument that the caller gave. Later code that calculates futures prices along simulated paths has both a time `t` and a maturity `tau`.
- Alternative: a separate `check_maturity` function. Rejected: it is a copy of the same check.

## Implementation Contract

### Package layout

- `src/stochastic_sims_energy_markets/models/_validation.py`: `check_time(t, name="t")`.
- `src/stochastic_sims_energy_markets/models/schwartz_one_factor.py`: the field `lambda_x`, the property `alpha_star`, the new drift, exact transition and mean, the method `futures_price` and the private helper `_log_price_variance`. The module docstring shows the dynamics with α*.
- `src/stochastic_sims_energy_markets/models/schwartz_smith.py`: `futures_price` calls `check_time(tau, name="tau")`. No other change.
- `tests/models/test_validation.py`, `tests/models/test_schwartz_one_factor.py` and `tests/models/test_schwartz_smith.py`: new tests. The existing tests keep their assertions.

### SchwartzOneFactorParams

- Keyword-only fields, in this order: `s0`, `kappa`, `mu`, `sigma`, `lambda_x = 0.0`.
- `__post_init__` also examines `lambda_x` for a finite value, with the field name in the message.
- `alpha` = `mu − sigma²/(2·kappa)` (no change). `alpha_star` = `alpha − lambda_x/kappa`.

### SchwartzOneFactor

| Member | Result |
| --- | --- |
| `drift(state, *, t)` | `kappa·(alpha_star − X)`. Shape (n_paths, 1) |
| `exact_advance(state, *, t, dt, rng)` | `X·e^(−κ·dt) + alpha_star·(1 − e^(−κ·dt)) + noise`. The noise is the same as now |
| `mean_log_price(t)` | `ln(s0)·e^(−κt) + alpha_star·(1 − e^(−κt))` |
| `variance_log_price(t)` | `_log_price_variance(t)`, after `check_time(t)`. No change in value |
| `futures_price(state, *, tau)` | `exp(e^(−κτ)·X + (1 − e^(−κτ))·alpha_star + ½·_log_price_variance(tau))`. Shape (n_paths,) |

`initial_state`, `diffusion`, `price`, `n_factors` and `has_exact_solution` do not change.

### Test values

The priced parameters are `s0=50.0`, `kappa=2.0`, `mu=4.0`, `sigma=0.4`, `lambda_x=0.2`, so `alpha_star` is 3.86. The reference values in the specs come from a separate script that uses the formulas above (calculated, not measured).

### Acceptance criteria

- All the scenarios in the delta specs `schwartz-one-factor-model`, `schwartz-one-factor-futures-pricing` and `schwartz-smith-futures-pricing` have a pytest test with a `# spectra-scenario:` comment, and the tests pass. Each marker line is at most 100 characters.
- The existing tests in `tests/models/` pass with no change to their assertions. The existing test of `check_time` with its default name passes with no change.
- Statistical tests use a fixed seed and a tolerance of 4 standard errors. For the mean of the spot price, the standard error is the sample standard deviation divided by √n.
- All six quality gates in `CLAUDE.md` pass, including the search for suppression comments.

### Scope boundaries

- In scope: the files in the package layout above.
- Out of scope: the Non-Goals above, the `simulation` package, the `external` package and the gate settings in `pyproject.toml`.

## Risks / Trade-offs

- [A sign error in λ gives prices that look possible.] → The spec tables have values for λ = 0 and λ = 0.2, and the Monte Carlo test compares the closed form with the simulation. With the priced parameters at τ = 1, the real-world forecast (53.15) is approximately 140 standard errors from the futures price (48.75) with 100 000 paths (estimated: the spot price standard deviation is approximately 48.75·√(e^0.0393 − 1) ≈ 9.8, so the standard error is approximately 0.031; the test run confirms the order of size).
- [A caller can forget to set λ = 0 for a real-world forecast with calibrated parameters.] → The docstrings state the rule. The user accepted this trade-off for the two-factor model.
- [The change of `mean_log_price` and `drift` changes requirements of an archived capability.] → With λ = 0 the values do not change. The existing tests confirm it.
- [The change touches the two-factor model.] → Only the time check of `futures_price` changes. All the existing two-factor tests run with no change to their assertions.
