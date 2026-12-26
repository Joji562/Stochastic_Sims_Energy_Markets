# compound-poisson-jumps Specification

## Purpose

The compound Poisson jumps are public parts that a caller plugs into a jump model. A Poisson process gives the jump times, and a pluggable jump size distribution gives the log jump sizes, so one model can use normal, exponential or later distributions with no change to the model.

## Requirements

### Requirement: Jump size interface

The system SHALL provide `JumpSizes`, an abstract base class for the distribution of one log jump J, with:

- the abstract method `sum_of(counts, *, rng)`. For `counts` with the shape `(n_paths,)` that holds whole numbers from 0 up as floats, it SHALL return an array with the same shape, where the value `i` is the sum of `counts[i]` independent jumps. A count of 0 SHALL give 0.0.
- the abstract properties `first_moment` (E[J]), `second_moment` (E[J²]) and `exp_moment` (E[e^J]). `exp_moment` SHALL be `math.inf` when E[e^J] is not a finite float.

The system SHALL raise `TypeError` when a caller creates `JumpSizes` or a subclass that does not override all four abstract members.

#### Scenario: Abstract members are required

- **WHEN** a caller creates `JumpSizes()`, or a subclass of `JumpSizes` that overrides only `sum_of`
- **THEN** the system raises `TypeError`


<!-- @trace
source: add-heston-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston_jump.py
  - src/stochastic_sims_energy_markets/models/jumps.py
  - src/stochastic_sims_energy_markets/models/merton.py
tests:
  - tests/models/test_heston_jump.py
  - tests/models/test_jumps.py
  - tests/models/test_merton.py
-->

---
### Requirement: Normal jump sizes

The system SHALL provide `NormalJumpSizes`, a frozen `JumpSizes` dataclass with the keyword-only fields `mean` and `std`, for J ~ N(mean, std²). The system SHALL raise `InvalidParameterError` if a field is not finite or if `std` is less than 0, and the message SHALL contain the field name. The values `std = 0` and a negative `mean` SHALL be accepted.

- `sum_of` SHALL draw one standard normal value `Z` for each path with `rng.standard_normal(n_paths)` and return `counts·mean + std·√counts·Z`.
- `first_moment` SHALL be `mean`, `second_moment` SHALL be `mean² + std²`, and `exp_moment` SHALL be `e^(mean + std²/2)`, or `math.inf` if `mean + std²/2` is more than `ln` of the largest float (about 709.78).

#### Scenario: Normal moments

- **WHEN** the moments of `NormalJumpSizes(mean=0.1, std=0.15)` and of `NormalJumpSizes(mean=710.0, std=0.0)` are read
- **THEN** the first has `first_moment` 0.1, `second_moment` 0.0325 and `exp_moment` 1.117674291 to 9 decimal places, and the second has `exp_moment` equal to `math.inf`

#### Scenario: Normal sums

- **WHEN** `sum_of` of `NormalJumpSizes(mean=0.1, std=0.15)` is called with the counts `[0.0, 1.0, 4.0]` and a generator with a fixed seed
- **THEN** the result equals `counts·0.1 + 0.15·√counts·Z`, where `Z` is `standard_normal(3)` from a second generator with the same seed, and the first value is 0.0

#### Scenario: Invalid normal sizes

- **WHEN** `NormalJumpSizes` is created with a field that breaks a rule
- **THEN** the system raises `InvalidParameterError`, and the message contains the field name

##### Example: bad normal fields

| Field | Value | Reason |
| ----- | ----- | ------ |
| `std` | -0.1 | less than 0 |
| `mean` | nan | not finite |
| `std` | inf | not finite |


<!-- @trace
source: add-heston-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston_jump.py
  - src/stochastic_sims_energy_markets/models/jumps.py
  - src/stochastic_sims_energy_markets/models/merton.py
tests:
  - tests/models/test_heston_jump.py
  - tests/models/test_jumps.py
  - tests/models/test_merton.py
-->

---
### Requirement: Exponential jump sizes

The system SHALL provide `ExponentialJumpSizes`, a frozen `JumpSizes` dataclass with the keyword-only field `mean`, for an exponential J with the mean `mean`, so that all the jumps go up. The system SHALL raise `InvalidParameterError` if `mean` is not finite or is not more than 0, and the message SHALL contain the field name.

- `sum_of` SHALL return `rng.gamma(shape=counts, scale=mean)`, which is 0.0 for a count of 0.
- `first_moment` SHALL be `mean`, `second_moment` SHALL be `2·mean²`, and `exp_moment` SHALL be `1 / (1 − mean)` if `mean` is less than 1, and `math.inf` otherwise.

#### Scenario: Exponential moments

- **WHEN** the moments of `ExponentialJumpSizes(mean=0.2)` and of `ExponentialJumpSizes(mean=1.0)` are read
- **THEN** the first has `first_moment` 0.2, `second_moment` 0.08 and `exp_moment` 1.25 to 9 decimal places, and the second has `exp_moment` equal to `math.inf`

#### Scenario: Exponential sums

- **WHEN** `sum_of` of `ExponentialJumpSizes(mean=0.2)` is called with a fixed seed, once with the counts `[0.0, 0.0]` and once with 100 000 counts of 3.0
- **THEN** the first result is `[0.0, 0.0]`, and the sample mean and the sample variance of the second result agree with 0.6 and 0.12 within 4 standard errors, where the standard error of a sample variance uses the sample fourth central moment

#### Scenario: Invalid exponential sizes

- **WHEN** `ExponentialJumpSizes` is created with `mean` equal to 0.0, -0.1 or nan
- **THEN** the system raises `InvalidParameterError`, and the message contains `mean`


<!-- @trace
source: add-heston-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston_jump.py
  - src/stochastic_sims_energy_markets/models/jumps.py
  - src/stochastic_sims_energy_markets/models/merton.py
tests:
  - tests/models/test_heston_jump.py
  - tests/models/test_jumps.py
  - tests/models/test_merton.py
-->

---
### Requirement: Compound Poisson jumps

The system SHALL provide `CompoundPoissonJumps`, a frozen dataclass with the keyword-only fields `intensity` and `sizes` (a `JumpSizes`). The system SHALL raise `InvalidParameterError` if `intensity` is not finite or is less than 0, and the message SHALL contain `intensity`. The value `intensity = 0` SHALL be accepted. The method `sum_in_step(*, n_paths, dt, rng)` SHALL draw `counts = rng.poisson(intensity·dt, size=n_paths)` as floats, then return `sizes.sum_of(counts, rng=rng)`, with the shape `(n_paths,)`.

#### Scenario: Same draws as before

- **WHEN** `sum_in_step` of `CompoundPoissonJumps(intensity=2.0, sizes=NormalJumpSizes(mean=0.1, std=0.15))` is called for 1 000 paths with `dt = 0.5` and a generator with a fixed seed
- **THEN** the result has the shape `(1000,)` and equals `n·0.1 + 0.15·√n·Z`, where a second generator with the same seed gives `n = poisson(1.0, size=(1000, 1))`, then `Z = standard_normal((1000, 1))`

#### Scenario: No jumps with zero intensity

- **WHEN** `sum_in_step` of `CompoundPoissonJumps(intensity=0.0, sizes=NormalJumpSizes(mean=0.1, std=0.15))` is called for 1 000 paths with `dt = 1.0`
- **THEN** all the values are 0.0

#### Scenario: Compound sums agree with moments

- **WHEN** `sum_in_step` of `CompoundPoissonJumps(intensity=2.0, sizes=ExponentialJumpSizes(mean=0.2))` is called for 100 000 paths with `dt = 1.0` and a fixed seed
- **THEN** the sample mean and the sample variance agree with `intensity·first_moment` (0.4) and `intensity·second_moment` (0.16) within 4 standard errors, where the standard error of a sample variance uses the sample fourth central moment

#### Scenario: Invalid intensity

- **WHEN** `CompoundPoissonJumps` is created with `intensity` equal to -0.1, nan or inf
- **THEN** the system raises `InvalidParameterError`, and the message contains `intensity`

<!-- @trace
source: add-heston-jump-model
updated: 2026-12-26
code:
  - src/stochastic_sims_energy_markets/models/__init__.py
  - src/stochastic_sims_energy_markets/models/heston_jump.py
  - src/stochastic_sims_energy_markets/models/jumps.py
  - src/stochastic_sims_energy_markets/models/merton.py
tests:
  - tests/models/test_heston_jump.py
  - tests/models/test_jumps.py
  - tests/models/test_merton.py
-->