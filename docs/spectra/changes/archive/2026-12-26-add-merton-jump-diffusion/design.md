## Context

The shared Euler step `StochasticProcess.euler_advance` is `@final` and calculates `state + drift·dt + diffusion·ΔW`. It cannot make jumps, and models must not override it. The prior decision "Exact and Euler steps in the base class, no intermediate DiffusionProcess class" (add-schwartz-one-factor-simulation) keeps the step methods in `StochasticProcess`, with one level of classes. In that design, a capability is a flag plus a method: `has_exact_solution` and `exact_advance`. The Non-Goal "Jumps. Change 2 adds the Merton model." (add-heston-stochastic-volatility) moved jumps to this change. The prior decision "Random generator from the caller" (add-schwartz-one-factor-simulation) passes one `rng` through all the steps, so the order in which a step draws random numbers sets the results for a given seed.

The user chose these points before the proposal:

- The classic Merton (1976) form: a Brownian motion with drift for the log price, compound Poisson jumps with normal log sizes, and the jump compensator in the drift.
- A jump hook in the engine that the shared Euler step adds, and also an exact transition for Merton.
- Simulation only, under the real-world measure, with no futures prices.

## Goals / Non-Goals

**Goals:**

- A jump hook that later jump models (for example a spike factor) can use with no other engine change.
- No change to the results of the current models for a given seed.
- A `Merton` model that works with `Scheme.EXACT` and `Scheme.EULER`.

**Non-Goals:**

- A mean-reverting jump model or a spike factor. A later change can add them with the same hook.
- Jumps in the variance of the Heston model (SVJ, SVCJ).
- Other jump size distributions, for example exponential sizes.
- Risk-neutral parameters, futures prices and option prices (the Merton option formula).
- Calibration.

## Decisions

### Jump hook as a flag and a method in StochasticProcess

`StochasticProcess` gets the property `has_jumps` (default `False`) and the method `jump_increment(state, *, t, dt, rng)` (default: zeros, no random numbers). `euler_advance` adds `jump_increment` only when `has_jumps` is `True`.

- Reason: this is the same pattern as `has_exact_solution` and `exact_advance`, and it follows the prior decision "Exact and Euler steps in the base class, no intermediate DiffusionProcess class". The flag lets the Euler step skip the call for models with no jumps, so their behaviour is the same as before.
- Alternative: always call `jump_increment` and add its zeros. Rejected: it makes an extra array for each step of each model, and the interface does not show which models have jumps.
- Alternative: an intermediate class `JumpDiffusionProcess`. Rejected: the user rejected an intermediate `DiffusionProcess` class for the same kind of reason, and a model could then not have both a jump hook and other parents.
- Alternative: `jump_increment` returns `None` when there are no jumps. Rejected: `None` is an ambiguous empty value, and every caller must check it.

### Random numbers in a fixed order

In `euler_advance`, the Brownian values `Z` are drawn first, then `jump_increment` draws its numbers. A model with no jumps draws only `Z`.

- Reason: the current models then draw exactly the same random numbers as before, so their seeded tests and results do not change. A test checks this with the next value of the generator.

### Sum of the jumps in one step from one Poisson number and one normal value

For each path, `jump_increment` draws `n ~ Poisson(jump_intensity·dt)` and `Z ~ N(0, 1)`, and returns `n·jump_mean + jump_std·√n·Z`.

- Reason: the sum of `n` independent `N(jump_mean, jump_std²)` values has the distribution `N(n·jump_mean, n·jump_std²)`. So two draws for each path give the exact sum for any `n`, with vectorised numpy and no loop over the jumps.
- Alternative: draw `n` jump sizes for each path and add them. Rejected: it needs a loop or a ragged array, for the same result.

### Classic Merton drift with the compensator

The drift of X is `mu − sigma²/2 − jump_intensity·k` with `k = e^(jump_mean + jump_std²/2) − 1`. Then `E[S_t] = s0·e^(mu·t)`, so `mu` is the expected return of the spot price, as `mu` is the drift of the spot price in `SchwartzOneFactorParams`.

- Reason: the user chose the classic form. The compensator makes `mu` independent of the jump parameters, so a change in the jumps does not change the expected price.

### Parameter names jump_intensity, jump_mean and jump_std

The Poisson intensity is `jump_intensity`, not `lambda`. `lambda` is a Python keyword, and in the Schwartz models `lambda_x`, `lambda_chi` and `lambda_xi` are risk premiums. `jump_mean` and `jump_std` are the mean and the standard deviation of the log jump size J. `jump_mean` can be negative.

### Exact transition with the same jump increment

`exact_advance` returns `X + drift·dt + sigma·√dt·Z + jump_increment(...)`. The drift and the diffusion are constant, so this is exact for all step sizes. It is also the same distribution as one Euler step. The model still has `Scheme.EXACT`, so that callers can use the exact scheme for all models that have one, and a test can show that one large step is correct.

## Implementation Contract

**Behavior:**

- A caller creates `Merton(MertonParams(...))` and calls `simulate` with `Scheme.EXACT` or `Scheme.EULER`. The states have the shape `(n_paths, n_steps + 1, 1)` and the prices are `exp(X)`.
- The current models (`SchwartzOneFactor`, `SchwartzSmith`, `Heston`) give the same results for the same seed as before. Their test files need no assertion change, because `has_jumps` is `False` for them and the Euler step draws the same numbers.

**Interface:**

- `StochasticProcess.has_jumps -> bool` (property, default `False`).
- `StochasticProcess.jump_increment(state, *, t, dt, rng) -> FloatArray` with the shape `(n_paths, n_factors)` (default: zeros, no draws).
- `MertonParams(*, s0, mu, sigma, jump_intensity, jump_mean, jump_std)`, frozen, slots, keyword-only, with the property `mean_relative_jump: float`.
- `Merton(params)` with the property `params`, the `StochasticProcess` methods, `exact_advance`, `jump_increment`, and `mean_log_price(t)`, `variance_log_price(t)`, `mean_price(t)`, each returning a `float`.
- `Merton` and `MertonParams` are exported from `stochastic_sims_energy_markets.models`.

**Failure modes:** `InvalidParameterError` for invalid fields and for a negative or non-finite `t` (through `check_time`).

**Acceptance criteria:** each scenario in `specs/stochastic-simulation-engine/spec.md` and `specs/merton-jump-diffusion-model/spec.md` has a test with a `# spectra-scenario:` marker, the current tests pass with no assertion change, and all six quality gates pass.

**In scope:** `src/stochastic_sims_energy_markets/simulation/process.py`, `src/stochastic_sims_energy_markets/models/merton.py`, the exports in `src/stochastic_sims_energy_markets/models/__init__.py`, `tests/simulation/fakes.py`, `tests/simulation/test_process.py` and `tests/models/test_merton.py`.

**Out of scope:** `src/stochastic_sims_energy_markets/simulation/engine.py` (the time loop does not change), the current models, and the Non-Goals above.

## Risks / Trade-offs

- [A model can set `has_jumps` to `True` and not override `jump_increment`] → the default returns zeros, so the result is a model with no jumps and no error. The docstring of `has_jumps` says that a model with jumps overrides both.
- [The jump part makes X non-normal, so the usual standard error of a sample variance is too small] → the statistical tests use the sample fourth central moment for this standard error.
- [`rng.poisson` for each path and each step adds cost to the Euler step for Merton] → it is one vectorised call for each step. The models with no jumps do not pay it.
