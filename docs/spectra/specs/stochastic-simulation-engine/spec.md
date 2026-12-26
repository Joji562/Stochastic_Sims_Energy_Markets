# stochastic-simulation-engine Specification

## Purpose

The stochastic simulation engine simulates the paths of any stochastic process model on a time grid. It gives one abstract process interface, an exact scheme and an Euler scheme, so all the models in the package share the same simulation code.

## Requirements

### Requirement: Time grid in year fractions

The system SHALL provide a `TimeGrid` that holds the simulation times as year fractions. The times MUST be one-dimensional, MUST have at least 2 values, MUST be finite, MUST start at exactly 0 and MUST strictly increase. The system SHALL raise `InvalidParameterError` when a `TimeGrid` is created with times that do not satisfy these rules. The `steps` property SHALL return the differences between consecutive times.

#### Scenario: Valid non-uniform grid

- **WHEN** a `TimeGrid` is created with the times `[0.0, 0.1, 0.5, 1.0]`
- **THEN** the grid has 3 steps, and `steps` returns `[0.1, 0.4, 0.5]`

#### Scenario: Invalid times are rejected

- **WHEN** a `TimeGrid` is created with times that break a rule
- **THEN** the system raises `InvalidParameterError`

##### Example: invalid times

| Times | Reason |
| ----- | ------ |
| `[0.0]` | fewer than 2 values |
| `[0.1, 0.5]` | does not start at 0 |
| `[0.0, 0.5, 0.5]` | does not strictly increase |
| `[0.0, 0.5, 0.3]` | does not strictly increase |
| `[0.0, nan]` | not finite |
| `[[0.0, 1.0]]` | not one-dimensional |

#### Scenario: Uniform grid

- **WHEN** `TimeGrid.uniform(horizon=1.0, n_steps=4)` is called
- **THEN** the times are `[0.0, 0.25, 0.5, 0.75, 1.0]`, and the last time is exactly `1.0`

#### Scenario: Invalid uniform grid arguments are rejected

- **WHEN** `TimeGrid.uniform` is called with a `horizon` that is not a finite value more than 0, or with `n_steps` less than 1
- **THEN** the system raises `InvalidParameterError`


<!-- @trace
source: add-schwartz-one-factor-simulation
updated: 2026-12-21
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/simulation/__init__.py
  - src/stochastic_sims_energy_markets/simulation/engine.py
  - src/stochastic_sims_energy_markets/simulation/errors.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - src/stochastic_sims_energy_markets/simulation/time_grid.py
  - tests/__init__.py
  - tests/models/__init__.py
  - tests/simulation/__init__.py
  - tests/simulation/fakes.py
  - uv.lock
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/simulation/test_engine.py
  - tests/simulation/test_errors.py
  - tests/simulation/test_process.py
  - tests/simulation/test_time_grid.py
-->

---
### Requirement: Abstract stochastic process interface

The system SHALL provide an abstract class `StochasticProcess`. A model MUST define `n_factors`, `initial_state`, `drift`, `diffusion` and `price`. By default, `n_brownian` SHALL equal `n_factors`, `has_exact_solution` SHALL be `False`, and `exact_advance` SHALL raise `ExactSolutionNotAvailableError`. By default, `has_jumps` SHALL be `False`, and `jump_increment(state, *, t, dt, rng)` SHALL return zeros with the shape (n_paths, n_factors) and SHALL NOT draw random numbers from `rng`. A model with jumps overrides `jump_increment` and sets `has_jumps` to `True`. The `t`, `dt` and `rng` arguments of the step, jump, drift and diffusion methods SHALL be keyword-only.

#### Scenario: Default exact step raises an error

- **WHEN** `exact_advance` is called on a model that does not override it
- **THEN** the system raises `ExactSolutionNotAvailableError`

#### Scenario: Default properties

- **WHEN** a model with 2 factors does not override `n_brownian`, `has_exact_solution` or `has_jumps`
- **THEN** `n_brownian` is 2, `has_exact_solution` is `False` and `has_jumps` is `False`

#### Scenario: Default jump increment is zero

- **WHEN** `jump_increment` is called on a model with 2 factors that does not override it, with a state of 3 paths and a generator with a fixed seed
- **THEN** the result is a zero array with the shape (3, 2), and the next value of the generator equals the first value of a new generator with the same seed


<!-- @trace
source: add-merton-jump-diffusion
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/merton.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - tests/simulation/fakes.py
tests:
  - tests/models/test_merton.py
  - tests/simulation/test_process.py
-->

---
### Requirement: Shared Euler step

`StochasticProcess.euler_advance` SHALL return `state + drift·dt + diffusion @ ΔW` for each path, where `ΔW = √dt·Z` and `Z` has independent standard normal values with the shape (n_paths, n_brownian). If `has_jumps` is `True`, the method SHALL also add `jump_increment(state, t=t, dt=dt, rng=rng)`, which it calls after it draws `Z`. If `has_jumps` is `False`, the method SHALL NOT call `jump_increment` and SHALL draw only `Z` from `rng`. The method SHALL be marked `@final`, so models MUST NOT override it.

#### Scenario: Deterministic process

- **WHEN** `euler_advance` is called on a model with a constant drift and a zero diffusion
- **THEN** the new state equals `state + drift·dt` exactly

##### Example: constant drift

- **GIVEN** a one-factor model with drift 2.0 and diffusion 0.0, and the state `[[1.0], [3.0]]`
- **WHEN** `euler_advance` is called with `dt = 0.5`
- **THEN** the new state is `[[2.0], [4.0]]`

#### Scenario: Diffusion matrix scales the Brownian increments

- **WHEN** `euler_advance` is called on a model with a zero drift, 2 factors, 1 Brownian motion and the diffusion `[[1.0], [2.0]]` for each path
- **THEN** for each path, the change in factor 2 is exactly 2 times the change in factor 1

#### Scenario: Jump increment is added

- **WHEN** `euler_advance` is called with `dt = 0.5` on a one-factor model with drift 2.0, diffusion 0.0, `has_jumps` equal to `True` and a `jump_increment` that returns 0.25 for each path, and the state `[[1.0], [3.0]]`
- **THEN** the new state is `[[2.25], [4.25]]`, and `jump_increment` was called one time with `dt = 0.5`

#### Scenario: No extra random numbers without jumps

- **WHEN** `euler_advance` is called on a model with `has_jumps` equal to `False`, 4 paths and 2 Brownian motions, with a generator with a fixed seed
- **THEN** the next value of the generator equals the value that a new generator with the same seed gives after it draws 8 standard normal values


<!-- @trace
source: add-merton-jump-diffusion
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/merton.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - tests/simulation/fakes.py
tests:
  - tests/models/test_merton.py
  - tests/simulation/test_process.py
-->

---
### Requirement: Simulation engine

The system SHALL provide `simulate(process, grid, *, n_paths, scheme, rng)`, where `scheme` is `Scheme.EXACT` or `Scheme.EULER`. It SHALL return a `SimulationResult` with `times` of the shape (n_steps + 1,), `states` of the shape (n_paths, n_steps + 1, n_factors) and `prices` of the shape (n_paths, n_steps + 1). The states at time index 0 SHALL equal the initial state of the process for all paths. The states at index i + 1 SHALL be the result of the step method of the scheme, called with `t = times[i]` and `dt = steps[i]`. The prices SHALL be the result of `process.price` at each time index.

#### Scenario: Result shapes and initial state

- **WHEN** `simulate` is called with a one-factor process, a grid with 10 steps and `n_paths = 5`
- **THEN** `times` has the shape (11,), `states` has the shape (5, 11, 1), `prices` has the shape (5, 11), and all the states at index 0 equal the initial state

#### Scenario: Same seed gives the same paths

- **WHEN** `simulate` is called two times with the same inputs and two generators created with the same seed
- **THEN** the two results have equal states

#### Scenario: The engine uses the step method of the scheme

- **WHEN** `simulate` is called with `Scheme.EULER` on a model with a constant drift of 1.0 and a zero diffusion, starting at 0, on the grid `[0.0, 0.5, 2.0]`
- **THEN** the states of each path are `[0.0, 0.5, 2.0]`


<!-- @trace
source: add-schwartz-one-factor-simulation
updated: 2026-12-21
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/simulation/__init__.py
  - src/stochastic_sims_energy_markets/simulation/engine.py
  - src/stochastic_sims_energy_markets/simulation/errors.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - src/stochastic_sims_energy_markets/simulation/time_grid.py
  - tests/__init__.py
  - tests/models/__init__.py
  - tests/simulation/__init__.py
  - tests/simulation/fakes.py
  - uv.lock
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/simulation/test_engine.py
  - tests/simulation/test_errors.py
  - tests/simulation/test_process.py
  - tests/simulation/test_time_grid.py
-->

---
### Requirement: Input checks before the first step

`simulate` SHALL raise `InvalidParameterError` if `n_paths` is less than 1. `simulate` SHALL raise `ExactSolutionNotAvailableError` if `scheme` is `Scheme.EXACT` and `process.has_exact_solution` is `False`. These checks MUST occur before the first step method is called.

#### Scenario: Exact scheme for a process with no exact solution

- **WHEN** `simulate` is called with `Scheme.EXACT` on a process that has `has_exact_solution` equal to `False`
- **THEN** the system raises `ExactSolutionNotAvailableError`, and no step method is called

#### Scenario: Invalid number of paths

- **WHEN** `simulate` is called with `n_paths = 0`
- **THEN** the system raises `InvalidParameterError`

<!-- @trace
source: add-schwartz-one-factor-simulation
updated: 2026-12-21
code:
  - pyproject.toml
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/schwartz_one_factor.py
  - src/stochastic_sims_energy_markets/simulation/__init__.py
  - src/stochastic_sims_energy_markets/simulation/engine.py
  - src/stochastic_sims_energy_markets/simulation/errors.py
  - src/stochastic_sims_energy_markets/simulation/process.py
  - src/stochastic_sims_energy_markets/simulation/time_grid.py
  - tests/__init__.py
  - tests/models/__init__.py
  - tests/simulation/__init__.py
  - tests/simulation/fakes.py
  - uv.lock
tests:
  - tests/models/test_schwartz_one_factor.py
  - tests/simulation/test_engine.py
  - tests/simulation/test_errors.py
  - tests/simulation/test_process.py
  - tests/simulation/test_time_grid.py
-->