## Context

The Schwartz-Smith two-factor model (change `add-schwartz-smith-two-factor-model`) simulates the spot price under the real-world measure P. This change adds the risk premiums and the closed-form futures price of Schwartz and Smith (2000), equation 9.

Under the risk-neutral measure Q, the Girsanov theorem changes only the drifts:

    dχ = (−κ·χ − λ_χ) dt + σ_χ dW*_χ
    dξ = (μ_ξ − λ_ξ) dt + σ_ξ dW*_ξ
    dW*_χ·dW*_ξ = ρ dt

The volatilities and the correlation do not change. Under Q, χ reverts to −λ_χ/κ, and ξ has the drift μ*_ξ = μ_ξ − λ_ξ.

The futures price is F(t, T) = E_Q[S(T) | state at t]. Because χ(T) + ξ(T) is normal, E[e^X] = exp(E[X] + Var[X]/2) gives, with τ = T − t:

    ln F(t, T) = e^(−κτ)·χ(t) + ξ(t) + A(τ)
    A(τ) = μ*_ξ·τ − (1 − e^(−κτ))·λ_χ/κ + ½·V(τ)
    V(τ) = (1 − e^(−2κτ))·σ_χ²/(2κ) + σ_ξ²·τ + 2·(1 − e^(−κτ))·ρσ_χσ_ξ/κ

V(τ) is the formula of `variance_log_price`. The user saw this derivation, an interactive futures curve and a Monte Carlo check in an explainer page before this proposal.

These prior decisions apply:

- `add-schwartz-smith-two-factor-model` / "Real-world measure only": the reason was a small change, with "futures prices come in a later change". This change is that later change. The user agreed to replace the decision; see the decision "Risk premiums as fields of SchwartzSmithParams".
- `add-schwartz-smith-two-factor-model` / "Start values chi0 and xi0 given directly": unchanged.
- `add-schwartz-one-factor-simulation` / Non-Goal "Futures prices and the market price of risk λ": still in force for the one-factor model. The user selected the one-factor futures price as the next change.

The user made the decisions about the risk premium fields, the measure selection and the scope in the conversation before this proposal. The quality gates apply: strict mypy with no explicit `Any`, ruff (a maximum of 3 positional arguments, cyclomatic complexity 8, nesting depth 3) and complexipy (cognitive complexity 10).

## Goals / Non-Goals

**Goals:**

- The risk premiums `lambda_chi` and `lambda_xi` as validated fields of `SchwartzSmithParams`, with the default value 0.0.
- Drift, exact transition and closed-form moments that include the risk premiums.
- The closed-form futures price `futures_price(state, *, tau)` for each path.
- A Monte Carlo test that the futures price equals the simulated expected spot price.

**Non-Goals:**

- A separate measure selection (for example a `Measure` enum). The user selected "λ = 0 means P".
- The futures price and the risk-neutral dynamics of the Schwartz one-factor model. They are the next change.
- Calibration to market forward curves. It comes in a later change.
- Option prices on futures. They come in a later change.
- Interest rates and discounting. With constant interest rates, the futures price equals the forward price and has no interest rate.
- Changes to the `simulation` package. The engine uses `drift` and `exact_advance` from the model, so it needs no change.

## Decisions

### Risk premiums as fields of SchwartzSmithParams

**Supersedes**: add-schwartz-smith-two-factor-model / Real-world measure only

`SchwartzSmithParams` gets the fields `lambda_chi: float = 0.0` and `lambda_xi: float = 0.0`, after the current fields. Both must be finite. Negative values are valid.

- Reason (user): one parameter set holds all the model parameters. With the default 0.0, the model is the real-world model, so the fields add flexibility and the current code does not change.
- Alternative: a separate dataclass for the risk premiums. Rejected by the user.

### No measure selection: λ = 0 means the real-world measure

The drift is always `[−κ·χ − λ_χ, μ_ξ − λ_ξ]`. The model simulates the dynamics that its parameters give. To simulate P with calibrated parameters, the caller makes a copy of the parameters with `dataclasses.replace(params, lambda_chi=0.0, lambda_xi=0.0)`.

- Reason (user): the simplest model. One rule (λ = 0 gives P) and no new type.
- Alternative: a constructor argument `measure` with a `Measure` enum, so one parameter set gives both P and Q. Rejected by the user.
- Result: `mean_log_price`, `exact_advance` and `futures_price` all use the same dynamics. Thus `futures_price` is the expected spot price under the dynamics of the model. With λ = 0 it is the real-world forecast E_P[S(T)], and with the market risk premiums it is the futures price.

### futures_price is a vectorised method on SchwartzSmith

`futures_price(self, state: FloatArray, *, tau: float) -> FloatArray` takes a state with the shape (n_paths, 2) and returns the shape (n_paths,), in the same form as `price`. It calls `check_time(tau)` first.

- Reason: the method gives the futures price from any state, not only from the initial state. Later changes can calculate the futures price along simulated paths (for example for option prices). A curve from the initial state is `futures_price(model.initial_state()[np.newaxis, :], tau=T)` for each maturity T.
- Alternative: a method `futures_curve(maturities)` from the initial state only. Rejected: it cannot use simulated states. Alternative: a free function. Rejected: it needs all the parameters, and the model object already holds them.

### Shared private helpers for the premium shift and the variance

Two private methods on `SchwartzSmith` remove repeated formulas:

- `_chi_mean_shift(dt)`: `−(1 − e^(−κ·dt))·λ_χ/κ`, calculated with `math.expm1`. `mean_log_price`, `exact_advance` and `futures_price` use it.
- `_log_price_variance(t)`: V(t) with no time check. `variance_log_price` (after `check_time`) and `futures_price` use it.

- Reason: one copy of each formula. The public methods keep their time checks.
- Alternative: `futures_price` calls `mean_log_price` and `variance_log_price`. Rejected: those methods use `chi0` and `xi0`, not the given state.

### Update the Purpose of the two-factor spec

The Purpose of `docs/spectra/specs/schwartz-smith-two-factor-model/spec.md` says "This capability covers the real-world measure only". A delta spec cannot change a Purpose, so a task changes this sentence directly: the model has the risk premiums, λ = 0 gives the real-world measure, and futures prices are in the capability `schwartz-smith-futures-pricing`.

## Implementation Contract

### Package layout

- `src/stochastic_sims_energy_markets/models/schwartz_smith.py`: new fields in `SchwartzSmithParams`; new drift, exact transition and moments in `SchwartzSmith`; new method `futures_price`; private helpers `_chi_mean_shift` and `_log_price_variance`. The module docstring shows the dynamics with λ_χ and λ_ξ.
- `tests/models/test_schwartz_smith.py`: new tests. The existing tests keep their assertions.
- `docs/spectra/specs/schwartz-smith-two-factor-model/spec.md`: the Purpose sentence only.

### SchwartzSmithParams

- Keyword-only fields, in this order: `chi0`, `xi0`, `kappa`, `sigma_chi`, `mu_xi`, `sigma_xi`, `rho`, `lambda_chi = 0.0`, `lambda_xi = 0.0`.
- `__post_init__` also examines `lambda_chi` and `lambda_xi` for finite values. The error message contains the field name, in the same form as the other fields.

### SchwartzSmith

| Member | Result |
| --- | --- |
| `drift(state, *, t)` | column 0: −κ·χ − λ_χ; column 1: μ_ξ − λ_ξ. Shape (n_paths, 2) |
| `exact_advance(state, *, t, dt, rng)` | χ·e^(−κ·dt) + `_chi_mean_shift(dt)` + ε_χ; ξ + (μ_ξ − λ_ξ)·dt + ε_ξ. The noise is the same as now |
| `mean_log_price(t)` | e^(−κt)·χ₀ + `_chi_mean_shift(t)` + ξ₀ + (μ_ξ − λ_ξ)·t |
| `variance_log_price(t)` | `_log_price_variance(t)`, after `check_time(t)`. No change in value |
| `futures_price(state, *, tau)` | exp(e^(−κτ)·χ + ξ + (μ_ξ − λ_ξ)·τ + `_chi_mean_shift(tau)` + ½·`_log_price_variance(tau)`). Shape (n_paths,) |

- `diffusion`, `price`, `initial_state`, `n_factors` and `has_exact_solution` do not change.
- `futures_price` raises `InvalidParameterError` for a `tau` that is less than 0 or not finite, through `check_time`.

### Test values

The priced parameters are the valid parameters of the spec with `lambda_chi=0.1` and `lambda_xi=0.01`. The reference values in the specs come from a separate script that uses the formulas above (calculated, not measured).

### Acceptance criteria

- All the scenarios in the delta specs `schwartz-smith-two-factor-model` and `schwartz-smith-futures-pricing` have a pytest test with a `# spectra-scenario:` comment, and the tests pass.
- The existing tests in `tests/models/test_schwartz_smith.py` pass with no change to their assertions.
- Statistical tests use a fixed seed and a tolerance of 4 standard errors, with the formulas of the archived change `add-schwartz-smith-two-factor-model`. For the mean of the spot price, the standard error is the sample standard deviation divided by √n.
- All six quality gates in `CLAUDE.md` pass, including the search for suppression comments.

### Scope boundaries

- In scope: the files in the package layout above.
- Out of scope: the Non-Goals above, `models/schwartz_one_factor.py`, the `simulation` package, the `external` package and the gate settings in `pyproject.toml`.

## Risks / Trade-offs

- [A sign error in λ_χ or λ_ξ gives prices that look possible.] → The spec tables have values for λ = 0 and for λ ≠ 0, and the Monte Carlo test compares the closed form with the simulation. With the priced parameters, the real-world forecast at τ = 1 (60.77) is approximately 77 standard errors from the futures price (57.13) with 100 000 paths (estimated: the spot price standard deviation is approximately 57.13·√(e^0.065 − 1) ≈ 14.8, so the standard error is approximately 0.047; the test run confirms the order of size).
- [A caller can forget to set λ = 0 when they want a real-world forecast with calibrated parameters.] → The class docstring and the module docstring state the rule "λ = 0 gives the real-world measure". The user accepted this trade-off for a simpler model.
- [The change of `mean_log_price` changes a requirement of an archived capability.] → With λ = 0 the value does not change. The existing moment tests confirm it.
- [Statistical tests can fail by chance.] → The seed is fixed, so each result is deterministic. The tolerance is 4 standard errors.
