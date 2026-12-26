## MODIFIED Requirements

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
