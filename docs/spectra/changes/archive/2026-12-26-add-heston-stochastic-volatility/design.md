## Context

The package has two models, `SchwartzOneFactor` and `SchwartzSmith`. Both have a constant volatility, an exact transition and closed-form moments. The shared Euler step `StochasticProcess.euler_advance` is `@final`: it calculates `state + drift·dt + diffusion·dW`. The prior decision "Correlation through a Cholesky diffusion matrix" (add-schwartz-smith-two-factor-model) puts the correlation of the Brownian motions in the diffusion matrix, with no engine change. The prior decision "Exact and Euler steps in the base class, no intermediate DiffusionProcess class" (add-schwartz-one-factor-simulation) keeps one level of classes.

The user chose these points before the proposal:

- The mean-reverting form: the log price has the drift of the Schwartz one-factor model, and the variance follows the Heston square-root process.
- Two separate changes. This change adds Heston. Change 2 adds the classic Merton jump-diffusion model with a jump hook in the engine.
- Simulation only, under the real-world measure.

## Goals / Non-Goals

**Goals:**

- A `Heston` model that the current engine simulates with `Scheme.EULER`, with no engine change.
- Closed-form moments of X and v, so that tests can compare simulations with known values.

**Non-Goals:**

- An exact or a QE (Andersen 2008) scheme. A later change can add it.
- Risk premiums, a measure change and futures prices. A later change can add them, as for the Schwartz models.
- Option prices and calibration.
- A seasonal long-run variance `theta(t)`.
- Jumps. Change 2 adds the Merton model.

## Decisions

### Full truncation through drift and diffusion

`drift` and `diffusion` use `v+ = max(v, 0)` and do not change the state. With the shared Euler step, one step is:

    X ← X + kappa_x·(alpha − X)·dt + √(v+·dt)·Z1
    v ← v + kappa_v·(theta − v+)·dt + sigma_v·√(v+·dt)·(rho·Z1 + √(1 − rho²)·Z2)

This is the full truncation scheme of Lord, Koekkoek and van Dijk (2010). Both lines use the variance at the start of the step, as the Itô integral needs.

- Reason: the scheme needs no engine change, because the `@final` Euler step calls `drift` and `diffusion`. Among the Euler variants for the CIR process, full truncation has the smallest bias.
- Alternative: reflection (`|v|`) or absorption (set v to 0 in the state). Rejected: both have a larger bias, and absorption needs a change to the state after the step, which the shared Euler step does not allow.
- Alternative: a model-specific QE step in `exact_advance`. Rejected: QE is not exact, and `Scheme.EXACT` must mean an exact transition.

### Correlation in a state-dependent Cholesky diffusion matrix

The diffusion matrix is `√(v+)·[[1, 0], [rho·sigma_v, sigma_v·√(1 − rho²)]]`. This follows the prior decision "Correlation through a Cholesky diffusion matrix". The difference is that the matrix depends on the state, so `diffusion` calculates it for each path.

### Parameter name alpha for the long-run log price

The long-run mean of X is the field `alpha`, not `mu`. In `SchwartzOneFactorParams`, `mu` is the drift of the spot price and `alpha = mu − sigma²/(2·kappa)` is the long-run mean of X. The name `alpha` keeps the same meaning in both models. The vol of vol is `sigma_v`, because `SchwartzSmith` already uses `xi` for its long-term factor.

### Feller condition as a property, not a check

`feller_condition_met` reports whether `2·kappa_v·theta ≥ sigma_v²`. Parameters that do not meet it are accepted.

- Reason: calibrated energy parameters often do not meet the Feller condition. The full truncation scheme works in both cases.

### Closed-form moments from the linear drift

The drift of X is linear in X and its noise has mean 0, so `E[X_t]` is the Ornstein-Uhlenbeck mean. By the Itô isometry, `Var(X_t) = ∫₀ᵗ e^(−2·kappa_x·(t−s))·E[v_s] ds`, which gives the formula in the spec. The moments of v are the known CIR moments. The implementation calculates `e^(−2·kappa_x·t)·g(t) = (e^(−kappa_v·t) − e^(−2·kappa_x·t)) / d` in a form that multiplies by the smaller exponential: `e^(−kappa_v·t)·(−expm1(−d·t))/d` when `d > 0`, `e^(−2·kappa_x·t)·expm1(d·t)/d` when `d < 0`, and `t·e^(−2·kappa_x·t)` when `d = 0`. So no factor is larger than 1, there is no overflow for a fast price reversion (for example `kappa_x = 100` and `t = 5`, where `d·t = 985`), and the result stays accurate when `d` is near 0. The review of this change found the overflow in the first form, `e^(−2·kappa_x·t)·expm1(d·t)/d` for all `d`.

## Implementation Contract

**Behavior:** a caller creates `Heston(HestonParams(...))` and calls `simulate(process, grid, n_paths=..., scheme=Scheme.EULER, rng=...)`. The result has states with the shape `(n_paths, n_steps + 1, 2)`, where column 0 is X and column 1 is v, and prices `exp(X)`. `Scheme.EXACT` raises `ExactSolutionNotAvailableError`.

**Interface:**

- `HestonParams(*, s0, v0, kappa_x, alpha, kappa_v, theta, sigma_v, rho)`, frozen, slots, keyword-only, with the property `feller_condition_met: bool`.
- `Heston(params)` with the property `params`, the `StochasticProcess` methods, and `mean_log_price(t)`, `variance_log_price(t)`, `mean_v(t)`, `variance_v(t)`, each returning a `float`.
- Both names are exported from `stochastic_sims_energy_markets.models`.

**Failure modes:** `InvalidParameterError` for invalid fields and for a negative or non-finite `t` (through `check_time`). No error for parameters that do not meet the Feller condition.

**Acceptance criteria:** each scenario in `specs/heston-stochastic-volatility-model/spec.md` has a test in `tests/models/test_heston.py` with a `# spectra-scenario:` marker, and all six quality gates pass.

**In scope:** `src/stochastic_sims_energy_markets/models/heston.py`, the exports in `src/stochastic_sims_energy_markets/models/__init__.py`, and `tests/models/test_heston.py`.

**Out of scope:** any change to `src/stochastic_sims_energy_markets/simulation/`, and the Non-Goals above.

## Risks / Trade-offs

- [The Euler scheme has a discretisation bias, mostly in v near 0] → The simulation test uses parameters that meet the Feller condition (0.54 ≥ 0.25) and 250 steps. A scratch run of the same scheme (50 000 paths, 250 steps, measured) gave errors of at most 1.6 standard errors for the four moments, and 0.002% of the paths had v < 0 at t = 1.
- [The standard error of a sample variance of v is larger than for a normal variable, because v is skewed] → The test uses the sample fourth central moment for this standard error.
- [`variance_log_price` loses accuracy when `2·kappa_x` is near `kappa_v`, or overflows when `d·t` is large] → the three forms in the decision "Closed-form moments from the linear drift", with tests for `d > 0`, `d < 0`, `d = 0`, `d` near 0 and `kappa_x = 100`.
