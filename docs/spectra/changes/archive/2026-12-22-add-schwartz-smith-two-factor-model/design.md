## Context

The package has the shared simulation engine and one model, the Schwartz one-factor model (change `add-schwartz-one-factor-simulation`). This change adds the second model, the Schwartz-Smith (2000) two-factor model, under the real-world measure.

The log spot price is the sum of two factors:

    ln S(t) = χ(t) + ξ(t)
    dχ = −κ·χ dt + σ_χ dW_χ
    dξ = μ_ξ dt + σ_ξ dW_ξ
    dW_χ·dW_ξ = ρ dt

χ is the short-term deviation. It is an Ornstein-Uhlenbeck process with mean 0. ξ is the long-term equilibrium level. It is a Brownian motion with drift.

The engine already supports this model with no change. These prior decisions apply:

- `add-schwartz-one-factor-simulation` / "Diffusion as a matrix": `diffusion` has the shape (n_paths, n_factors, n_brownian). The reason for this decision was "later models have more than one factor and correlated noise, for example Schwartz-Smith". This change is the first use of that shape with sizes more than 1.
- `add-schwartz-one-factor-simulation` / "Exact and Euler steps in the base class, no intermediate DiffusionProcess class": the model overrides `exact_advance` and uses the shared `@final` `euler_advance`.
- `add-schwartz-one-factor-simulation` / Non-Goal "Analytic moments in the base class. Only the Schwartz model has them in this change.": this change keeps the moments on the model class, as the one-factor model does.

The user made the decisions about scope and start values in a discussion before this proposal. The quality gates apply: strict mypy with no explicit `Any`, ruff with complexity limits (a maximum of 3 positional arguments, cyclomatic complexity 8, nesting depth 3), and complexipy (cognitive complexity 10).

## Goals / Non-Goals

**Goals:**

- The Schwartz-Smith model as a `StochasticProcess` with 2 factors and 2 Brownian motions.
- The exact transition of the two factors, with the correct covariance of the noise terms over a time step.
- The closed-form mean and variance of the log price.
- Validated parameters, with errors when an object is created.
- A shared time check for the moment methods of both models.

**Non-Goals:**

- The risk-neutral measure and the risk premiums λ_χ and λ_ξ. They come in a later change, together with futures prices.
- Closed-form futures prices F(t, T). They come in a later change.
- Calibration to market forward curves. It comes in a later change.
- A start value given as S₀ with a split between χ and ξ. The user selected χ₀ and ξ₀ directly.
- Changes to the `simulation` package. The engine supports two factors already.
- Public moment methods for each factor (for example the variance of χ alone). The tests calculate these values from the formulas in the spec.
- ρ equal to −1 or 1. The two noise terms are then the same noise, and the Cholesky factor has a zero on the diagonal.

## Decisions

### Real-world measure only

The model has the real-world drifts −κ·χ and μ_ξ. It has no risk premium parameters.

- Reason: the user wants a small change, of the same size as the first model. The risk-neutral measure is necessary only for futures prices, and futures prices come in a later change together with calibration.
- Alternative: add λ_χ and λ_ξ now, with a measure selection. Rejected by the user for this change.

### Start values chi0 and xi0 given directly

`SchwartzSmithParams` has the fields `chi0` and `xi0`. The initial spot price is exp(chi0 + xi0).

- Reason: this agrees with the original paper. Calibration estimates χ₀ and ξ₀ directly, so the parameters will be available in this form.
- Alternative: a field `s0` and a split (for example a fraction for χ₀). Rejected by the user: it adds a parameter that has no meaning in the model.

### Correlation through a Cholesky diffusion matrix

The model has 2 independent Brownian motions (`n_brownian` is 2, the default). `diffusion` returns the lower-triangular Cholesky factor of the instantaneous covariance for each path:

    D = [[σ_χ,       0              ],
         [ρ·σ_ξ,     σ_ξ·√(1 − ρ²)  ]]

D·Dᵀ = [[σ_χ², ρσ_χσ_ξ], [ρσ_χσ_ξ, σ_ξ²]], which is the instantaneous covariance of dχ and dξ.

- Reason: the shared Euler step multiplies `diffusion` by independent normal increments. A Cholesky factor makes these increments correlated with no change to the engine.
- Alternative: a correlation matrix in the engine and a diagonal diffusion. Rejected: it changes the engine interface, and the prior decision "Diffusion as a matrix" already covers correlated noise.

### Exact transition with the bivariate normal covariance

For a step Δ = dt, `exact_advance` returns:

    χ(t+Δ) = χ(t)·e^(−κΔ) + ε_χ
    ξ(t+Δ) = ξ(t) + μ_ξ·Δ + ε_ξ

with:

    V_χ = σ_χ²·(1 − e^(−2κΔ)) / (2κ)
    V_ξ = σ_ξ²·Δ
    C   = ρ·σ_χ·σ_ξ·(1 − e^(−κΔ)) / κ

The method draws Z with the shape (n_paths, 2) and applies the closed-form Cholesky factor of the 2×2 matrix:

    L₁₁ = √V_χ,    L₂₁ = C / L₁₁,    L₂₂ = √(V_ξ − L₂₁²)
    ε_χ = L₁₁·Z₁,  ε_ξ = L₂₁·Z₁ + L₂₂·Z₂

The terms 1 − e^(−x) use `math.expm1` for accuracy at small steps, as in the one-factor model.

- Reason: the transition is exact for all step sizes, so one large step gives the correct distribution. The covariance C is less than ρσ_χσ_ξΔ, because the mean reversion of χ removes part of each shock before the end of the step. A test of the factor covariance after one large step finds an error in C.
- Alternative: `numpy.linalg.cholesky` on the 2×2 matrix at each step. Rejected: the closed form is shorter, has no matrix call, and is easy to compare with the spec.
- V_ξ − L₂₁² is more than 0 when |ρ| < 1, because the correlation of ε_χ and ε_ξ is less than |ρ| in magnitude.

### Shared time check for the moment methods

The private function `_check_time` in `models/schwartz_one_factor.py` moves to a new private module `models/_validation.py` as `check_time`. Both models call it. The check and the error message do not change.

- Reason: the two models need the same check. One shared function prevents two copies that can become different.
- Alternative: a copy of the function in the new module. Rejected for the reason above. Alternative: the check in the `simulation` package. Rejected: it is a check of model methods, not of the engine.

### Parameter validation in the same form as the one-factor model

`SchwartzSmithParams.__post_init__` examines all the fields for finite values, then the fields that must be more than 0, then ρ. Each error message contains the field name.

- Reason: the same form as `SchwartzOneFactorParams` makes the two models easy to compare. If the method becomes too complex for the gates, the ρ check goes into a private helper function.

## Implementation Contract

### Package layout

- `src/stochastic_sims_energy_markets/models/_validation.py`: `check_time(t: float) -> None`.
- `src/stochastic_sims_energy_markets/models/schwartz_smith.py`: `SchwartzSmithParams`, `SchwartzSmith`.
- `src/stochastic_sims_energy_markets/models/schwartz_one_factor.py`: uses `check_time` from `_validation`. Its private `_check_time` is removed.
- `src/stochastic_sims_energy_markets/models/__init__.py`: also exports `SchwartzSmith` and `SchwartzSmithParams`.
- `tests/models/test_schwartz_smith.py`: the tests of the new model.

### check_time

- `check_time(t)` raises `InvalidParameterError` with the message `t must be finite and >= 0, got {t}` if `t` is not finite or is less than 0. Otherwise it returns `None`.

### SchwartzSmithParams

- Frozen, slots, keyword-only dataclass with the `float` fields `chi0`, `xi0`, `kappa`, `sigma_chi`, `mu_xi`, `sigma_xi`, `rho`.
- It raises `InvalidParameterError` when it is created if: a field is not finite; `kappa`, `sigma_chi` or `sigma_xi` is not more than 0; or `rho` is not strictly between −1 and 1. The message contains the field name.

### SchwartzSmith

`SchwartzSmith(params)` inherits from `StochasticProcess`. All arrays are `NDArray[np.float64]`.

| Member | Result |
| --- | --- |
| `params` (property) | the `SchwartzSmithParams` object |
| `n_factors` | 2 |
| `n_brownian` | 2 (inherited default) |
| `has_exact_solution` | `True` |
| `initial_state()` | `[chi0, xi0]`, shape (2,) |
| `drift(state, *, t)` | column 0: −κ·χ; column 1: μ_ξ. Shape (n_paths, 2) |
| `diffusion(state, *, t)` | the matrix D above for each path. Shape (n_paths, 2, 2) |
| `price(state)` | exp(χ + ξ). Shape (n_paths,) |
| `exact_advance(state, *, t, dt, rng)` | the exact transition above. Shape (n_paths, 2) |
| `mean_log_price(t)` | e^(−κt)·χ₀ + ξ₀ + μ_ξ·t |
| `variance_log_price(t)` | (1 − e^(−2κt))·σ_χ²/(2κ) + σ_ξ²·t + 2·(1 − e^(−κt))·ρσ_χσ_ξ/κ |

- Both moment methods call `check_time(t)` first.
- `drift` and `diffusion` do not use `t`. The argument is in the signature because the base class requires it.

### Acceptance criteria

- All the scenarios in the spec `schwartz-smith-two-factor-model` have a pytest test with a `# spectra-scenario:` comment, and the tests pass.
- All the existing tests of the one-factor model pass with no change to their assertions, after the move of the time check.
- Statistical tests use a fixed seed and a tolerance of 4 standard errors. For a mean, the standard error is √(variance / n). For a variance V, it is V·√(2 / (n − 1)). For a covariance C of two values with the variances V₁ and V₂, it is √((V₁·V₂ + C²) / (n − 1)).
- All six quality gates in `CLAUDE.md` pass, including the search for suppression comments.

### Scope boundaries

- In scope: the files in the package layout above.
- Out of scope: the Non-Goals above, the `simulation` package, the `external` package and the gate settings in `pyproject.toml`.

## Risks / Trade-offs

- [An error in the covariance C does not change the mean of the log price, and it changes the variance only by a small amount.] → A separate test examines Var χ(1), Var ξ(1) and Cov(χ(1), ξ(1)) after one large exact step. With the valid parameters, the incorrect value ρσ_χσ_ξ·Δ = 0.0135 is approximately 49 standard errors from the correct value 0.006992 with 100 000 paths (estimated from the covariance standard error formula above).
- [Statistical tests can fail by chance.] → The seed is fixed, so each result is deterministic. The tolerance is 4 standard errors.
- [The Euler scheme has a bias in the χ variance of approximately κΔ/2.] → With 250 steps, κΔ/2 = 0.003 (relative). The tolerance for the variance with 50 000 paths is 4·√(2/49 999) ≈ 0.025 (relative). The bias is less than one eighth of the tolerance (estimated; the Euler test confirms it).
- [The move of `_check_time` changes a file of an archived change.] → The behavior and the message do not change. The existing one-factor tests confirm it.
