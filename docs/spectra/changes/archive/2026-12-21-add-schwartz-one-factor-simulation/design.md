## Context

The package `stochastic_sims_energy_markets` is empty. It has only the `external` package for external APIs. This change adds the first model and the shared engine that all later models will use.

The decisions below come from a discussion with the user before this proposal. The quality gates apply: strict mypy with no explicit `Any`, ruff (with complexity limits: a maximum of 3 positional arguments, cyclomatic complexity 8, nesting depth 3) and complexipy (cognitive complexity 10).

The Schwartz (1997) one-factor model: the spot price is S, and the log price X = ln S follows an Ornstein-Uhlenbeck process:

    dX = κ(α − X) dt + σ dW,    α = μ − σ² / (2κ)

## Goals / Non-Goals

**Goals:**

- One abstract interface, `StochasticProcess`, that the engine uses for all models.
- One engine, `simulate()`, that does the time loop for all models, and calculates all the paths together at each step.
- Two schemes: the exact transition (for models that have one) and the Euler step (for all models).
- The Schwartz one-factor model with its exact transition and its closed-form mean and variance of the log price.
- Errors that occur before the first step when the inputs are not valid.

**Non-Goals:**

- Futures prices and the market price of risk λ. They come in a later change.
- Calibration to market data. It needs decisions about the data sources, so it comes in a later change.
- Calendar dates and day-count conventions in the time grid. A later change can add `TimeGrid.from_dates`.
- An intermediate abstract class `DiffusionProcess`. The user rejected it. The Euler step is in `StochasticProcess`.
- A `Protocol` for the process interface. The user rejected it, because the models will share code (for example the Euler step).
- Analytic moments in the base class. Only the Schwartz model has them in this change.
- Other schemes, for example Milstein.

## Decisions

### Abstract class StochasticProcess instead of a Protocol

`StochasticProcess` is an abstract class (`abc.ABC`). The models inherit from it.

- Reason: the models will share code. The first shared code is the Euler step. A `Protocol` cannot hold code.
- Alternative: a `Protocol` with no parent class in the models. Rejected, for the reason above.

### Exact and Euler steps in the base class, no intermediate DiffusionProcess class

`StochasticProcess` has two step methods:

- `euler_advance`: shared code, marked `@final`. It uses the abstract methods `drift` and `diffusion`.
- `exact_advance`: by default, it raises `ExactSolutionNotAvailableError`. A model with an exact solution overrides it and sets `has_exact_solution` to `True`.

Reason: one model can have both methods. For example, the Schwartz model uses both, and a test compares them. The hierarchy has one level only.

Alternative: an intermediate abstract class `DiffusionProcess` for the Euler step. Rejected by the user: it adds a level, and a model could get only one step method.

### Scheme support check before the first step

`simulate()` receives a `Scheme` value. If the scheme is `Scheme.EXACT` and `process.has_exact_solution` is `False`, `simulate()` raises `ExactSolutionNotAvailableError` before the first step.

Reason: mypy cannot find a call to `exact_advance` on a model with no exact solution. The engine finds it at the start, not in the middle of a long simulation.

### Keyword-only step arguments

The step methods and the drift and diffusion methods take `state` as the only positional argument. `t`, `dt` and `rng` are keyword-only.

Reason: the complexity gate permits a maximum of three positional arguments. Also, `t` and `dt` are both `float`, so keyword-only arguments prevent an exchange of the two values.

### Random generator from the caller

The caller gives a `numpy.random.Generator` to `simulate()`. The engine gives it to each step. The step methods draw their own random numbers.

Reason: the same seed gives the same paths. Later models need different random numbers (for example correlated normals or Poisson jumps). If each step draws its own numbers, the engine does not need to know about these differences.

### Diffusion as a matrix

`diffusion` returns an array with the shape (n_paths, n_factors, n_brownian). The Euler step multiplies it by the Brownian increments with the shape (n_paths, n_brownian).

Reason: later models have more than one factor and correlated noise, for example Schwartz-Smith. For the one-factor model, all the sizes are 1.

### Time grid in year fractions only

`TimeGrid` holds times as year fractions from the start of the simulation, starting at 0. The steps can have different sizes.

Reason: the parameters have units of years (κ per year, σ per square root of a year). Calendar dates need decisions about day-count conventions and energy calendars, which are not necessary now.

### Exact transition for the Schwartz model

The exact step of the Schwartz model is:

    X(t+Δ) = X(t)·e^(−κΔ) + α·(1 − e^(−κΔ)) + σ·√((1 − e^(−2κΔ)) / (2κ))·Z,    Z ~ N(0, 1)

Reason: the transition of an Ornstein-Uhlenbeck process is normal and known exactly. The result is correct for all step sizes, and the cost is the same as the Euler step. The Euler step has a variance error of approximately κΔ/2, and it becomes unstable when κΔ > 2.

## Implementation Contract

### Package layout

- `src/stochastic_sims_energy_markets/simulation/errors.py`: the error classes.
- `src/stochastic_sims_energy_markets/simulation/process.py`: `StochasticProcess`.
- `src/stochastic_sims_energy_markets/simulation/time_grid.py`: `TimeGrid`.
- `src/stochastic_sims_energy_markets/simulation/engine.py`: `Scheme`, `SimulationResult`, `simulate`.
- `src/stochastic_sims_energy_markets/models/schwartz_one_factor.py`: `SchwartzOneFactorParams`, `SchwartzOneFactor`.
- The `simulation` and `models` packages export their public names in `__init__.py`.

### Array types and shapes

All arrays have the type `numpy.typing.NDArray[np.float64]`.

| Name | Shape |
|---|---|
| state | (n_paths, n_factors) |
| initial state | (n_factors,) |
| drift | (n_paths, n_factors) |
| diffusion | (n_paths, n_factors, n_brownian) |
| price | (n_paths,) |
| `TimeGrid.times` | (n_steps + 1,) |
| `TimeGrid.steps` | (n_steps,) |
| `SimulationResult.states` | (n_paths, n_steps + 1, n_factors) |
| `SimulationResult.prices` | (n_paths, n_steps + 1) |

### Errors

- `SimulationError(Exception)`: the base class.
- `InvalidParameterError(SimulationError, ValueError)`: an input value is not valid.
- `ExactSolutionNotAvailableError(SimulationError)`: the exact scheme is requested for a process with no exact solution.

### StochasticProcess

- Abstract property `n_factors -> int`.
- Abstract methods `initial_state() -> NDArray`, `drift(state, *, t) -> NDArray`, `diffusion(state, *, t) -> NDArray`, `price(state) -> NDArray`.
- Property `n_brownian -> int`, default `n_factors`.
- Property `has_exact_solution -> bool`, default `False`.
- Method `exact_advance(state, *, t, dt, rng) -> NDArray`. The default raises `ExactSolutionNotAvailableError`.
- Method `euler_advance(state, *, t, dt, rng) -> NDArray`, marked `@final`. It draws `Z` with the shape (n_paths, n_brownian), and returns `state + drift(state, t=t)·dt + diffusion(state, t=t) @ (√dt·Z)`, with the matrix product done for each path.

### TimeGrid

- Frozen dataclass with the field `times`.
- It raises `InvalidParameterError` when you create it if: `times` is not one-dimensional, has fewer than 2 values, has a value that is not finite, does not start at exactly 0, or does not strictly increase.
- Class method `uniform(*, horizon, n_steps)`. It raises `InvalidParameterError` if `horizon` is not a finite value more than 0, or if `n_steps` is less than 1. The last time is exactly `horizon`.
- Property `steps`: the differences between the times.
- Property `n_steps`.

### Scheme, SimulationResult and simulate

- `Scheme` is an enum with the values `EXACT` and `EULER`.
- `SimulationResult` is a frozen dataclass with the fields `times`, `states` and `prices`.
- `simulate(process, grid, *, n_paths, scheme, rng) -> SimulationResult`:
  1. It raises `InvalidParameterError` if `n_paths` is less than 1.
  2. It raises `ExactSolutionNotAvailableError` if `scheme` is `Scheme.EXACT` and `process.has_exact_solution` is `False`.
  3. It copies the initial state to all the paths at time index 0.
  4. For each step i, it calls the step method of the scheme with `t = times[i]` and `dt = steps[i]`, and stores the new state at index i + 1.
  5. It calculates the prices from the states at each time index.

### SchwartzOneFactorParams and SchwartzOneFactor

- `SchwartzOneFactorParams` is a frozen, keyword-only dataclass with the fields `s0`, `kappa`, `mu` and `sigma`. It raises `InvalidParameterError` if a value is not finite, or if `s0`, `kappa` or `sigma` is not more than 0. The property `alpha` returns μ − σ² / (2κ).
- `SchwartzOneFactor(params)` inherits from `StochasticProcess`:
  - `n_factors` is 1. `has_exact_solution` is `True`.
  - `initial_state()` returns `[ln s0]`.
  - `drift` returns κ(α − X). `diffusion` returns σ for all paths.
  - `price` returns exp(X).
  - `exact_advance` uses the exact transition from the decision above.
  - `mean_log_price(t)` returns ln(s0)·e^(−κt) + α·(1 − e^(−κt)).
  - `variance_log_price(t)` returns σ²·(1 − e^(−2κt)) / (2κ).
  - Both moment methods raise `InvalidParameterError` if `t` is less than 0 or not finite.

### Acceptance criteria

- All the scenarios in the specs `stochastic-simulation-engine` and `schwartz-one-factor-model` have a pytest test, and the tests pass.
- Statistical tests use a fixed seed and a tolerance of 4 standard errors. For the mean, the standard error is √(variance / n_paths). For the variance, the standard error is variance·√(2 / (n_paths − 1)).
- `uv run ruff format --check`, `uv run ruff check`, `uv run mypy`, `uv run complexipy` and `uv run pytest` pass.

### Scope boundaries

- In scope: the files in the package layout above, their tests, and the `numpy` dependency.
- Out of scope: the Non-Goals above, and changes to the `external` package or to the gate settings.

## Risks / Trade-offs

- [The `exact_advance` error occurs at run time. mypy cannot find it.] → `simulate()` examines `has_exact_solution` before the first step. A model test makes sure that `has_exact_solution` is `True` only when `exact_advance` is overridden.
- [`has_exact_solution` and the override of `exact_advance` can disagree.] → Each model has a test that runs `simulate()` with `Scheme.EXACT`.
- [The interface has only one model, so it can be wrong for later models.] → The interface is small. The next model (Schwartz-Smith or jumps) will show if a change is necessary.
- [Statistical tests can fail by chance.] → The seed is fixed, so the result is deterministic. The tolerance is 4 standard errors.
- [`SimulationResult.states` uses memory in proportion to n_paths × n_steps.] → Estimated: 100 000 paths × 366 times × 8 bytes ≈ 290 MB. This is acceptable for this change. The tests use fewer paths at the final time only where possible.
