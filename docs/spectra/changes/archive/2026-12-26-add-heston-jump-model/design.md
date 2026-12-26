## Context

The Heston model (`add-heston-stochastic-volatility`) has a mean-reverting log price X and a CIR variance v, and it uses the shared Euler step with full truncation. The Merton model (`add-merton-jump-diffusion`) added the jump hook to `StochasticProcess`. The prior decision "Jump hook as a flag and a method in StochasticProcess" (add-merton-jump-diffusion) says that a model with jumps sets `has_jumps` to `True` and overrides `jump_increment`, and `euler_advance` adds the increment. The prior decision "Random numbers in a fixed order" (add-merton-jump-diffusion) says that the Euler step draws the Brownian values first and the jumps after them. The prior decision "Sum of the jumps in one step from one Poisson number and one normal value" (add-merton-jump-diffusion) gives the normal jump sum for each path from two draws. The Non-Goals of `add-merton-jump-diffusion` listed "A mean-reverting jump model or a spike factor. A later change can add them with the same hook.", "Jumps in the variance of the Heston model (SVJ, SVCJ)." and "Other jump size distributions, for example exponential sizes." These were scope limits of that change, and they leave this work open.

The user chose these points before the first version of the proposal:

- A mean-reverting log price with jumps in X only: `dX = kappa_x·(alpha − X) dt + √(v+) dW1 + J dN`, the same as the Heston model plus `J dN`.
- Composition: `HestonJump` holds a `Heston` object.
- The name `HestonJump`.
- Simulation only, under the real-world measure, with no futures prices, and the Euler scheme only.

After the first version, the user chose public pluggable jumps, because this is a better object-oriented design. The user's decisions for this revision:

- A full refactor of `Merton` to the new jump parts, with a breaking change of `MertonParams` and of the `Merton` constructor.
- `HestonJump(params, *, jumps)` with a `HestonParams`, and no `HestonJumpParams`.
- Normal and exponential jump sizes in this change.
- `JumpSizes` is an ABC, the same style as `StochasticProcess`.

## Goals / Non-Goals

**Goals:**

- Public jump parts that a caller plugs into a model, with one implementation of the jump draw for all jump models.
- A `HestonJump` model that works with `Scheme.EULER` and with all jump size distributions, and has closed-form moments for its tests.
- `Merton` on the new jump parts, with the same results for a given seed when it uses normal jump sizes.
- No change to the engine, the Heston model or the Schwartz models.

**Non-Goals:**

- Jumps in the variance, or jumps at the same time in the price and the variance (SVCJ).
- A jump intensity that changes with the state or the time.
- Other jump size distributions, for example the double exponential sizes of Kou (2002). A later change can add them as new `JumpSizes` subclasses.
- A jump compensator in the drift of X of `HestonJump`, or a GBM log price (the classic Bates form).
- An exact or QE scheme for the variance.
- The mean of the spot price `E[S(t)]` of `HestonJump`. It has no simple closed form in this model.
- Risk-neutral parameters, futures prices, option prices and calibration.

## Decisions

### Mean-reverting log price with jumps in X only and no compensator

The drift of X is `kappa_x·(alpha − X)`, the same as in `Heston`. The jump term `J dN` goes only into X, and the variance has no jumps.

- Reason: the user chose this form. It keeps the Heston model of this repository, and a jump decays at the rate `kappa_x`, as a price spike does in gas and power markets.
- The compensator of Merton makes `mu` the expected return. In this model `alpha` is a level of X and not a return, so a compensator has no use. The long-run mean of X is then `alpha + intensity·E[J] / kappa_x`. The docstring states this.
- Alternative: the classic Bates (1996) form with a GBM log price and a compensator. Rejected by the user: the jumps then do not decay.

### Composition with a Heston object

`HestonJump.__init__` makes a `Heston` from its `HestonParams` and keeps it. `initial_state`, `drift`, `diffusion`, `price`, `mean_v`, `variance_v` and the Heston parts of `mean_log_price` and `variance_log_price` call this object.

- Reason: the user chose this. There is no copy of the Heston code, and the class structure has one level, as in the prior decision "Exact and Euler steps in the base class, no intermediate DiffusionProcess class" (add-schwartz-one-factor-simulation).
- Alternative: `class HestonJump(Heston)`. Rejected: a subclass would get a second constructor argument that `Heston` does not have, and a change in `Heston` could change `HestonJump` with no test of `HestonJump`.
- Alternative: a separate copy of the drift and diffusion code. Rejected: about 60 lines are copied (estimate from the size of `heston.py`), and a fix in one model would not go into the other.

### Jump sizes as an abstract base class

**Supersedes**: add-heston-jump-model / Shared normal jump helper in models/_jumps.py

The public module `src/stochastic_sims_energy_markets/models/jumps.py` has `JumpSizes(ABC)` with:

- the abstract method `sum_of(counts, *, rng) -> FloatArray`. `counts` has the shape `(n_paths,)` and holds whole numbers from 0 up as floats. The result has the same shape, and its value `i` is the sum of `counts[i]` independent jumps. A count of 0 gives 0.0.
- the abstract properties `first_moment` (E[J]), `second_moment` (E[J²]) and `exp_moment` (E[e^J]). `exp_moment` is `math.inf` when E[e^J] is not a finite float.

The two subclasses are frozen, slots, keyword-only dataclasses that validate their fields in `__post_init__` and raise `InvalidParameterError`:

| Class | Fields | `sum_of` | E[J] | E[J²] | E[e^J] |
|---|---|---|---|---|---|
| `NormalJumpSizes` | `mean` finite, `std` finite ≥ 0 | `n·mean + std·√n·Z`, one `rng.standard_normal(n_paths)` | `mean` | `mean² + std²` | `e^(mean + std²/2)`, `math.inf` if the exponent is more than about 709.78 |
| `ExponentialJumpSizes` | `mean` finite > 0 | `rng.gamma(shape=n, scale=mean)` | `mean` | `2·mean²` | `1 / (1 − mean)` if `mean` < 1, else `math.inf` |

- Reason: the user chose an ABC, the same style as `StochasticProcess`. A subclass that does not override all the abstract members cannot be created (`TypeError`). The sum of `n` independent exponential sizes has the distribution Gamma(n, mean), and numpy gives 0.0 for the shape 0 (measured with numpy in the project environment), so the draw is vectorised with no loop over the jumps.
- The names `first_moment`, `second_moment` and `exp_moment` are different from the field names `mean` and `std`, so a dataclass field does not override an abstract property.
- Alternative: `typing.Protocol`. Rejected by the user: nothing checks a Protocol at run time.
- Alternative: no check for an infinite E[e^J] in the sizes. Rejected: `HestonJump` does not need E[e^J], so `ExponentialJumpSizes(mean=1.5)` is valid for it. Each model that uses E[e^J] checks it (see the Merton decision).

### Compound Poisson jumps plug into a model

`CompoundPoissonJumps` is a frozen, slots, keyword-only dataclass with the fields `intensity` (finite, ≥ 0) and `sizes` (a `JumpSizes`). Its method `sum_in_step(*, n_paths, dt, rng) -> FloatArray` draws `counts = rng.poisson(intensity·dt, size=n_paths)` as floats, then returns `sizes.sum_of(counts, rng=rng)`, shape `(n_paths,)`. A model takes it as the keyword-only constructor argument `jumps`, keeps it in the property `jumps`, and puts `sum_in_step` into its X column in `jump_increment`.

- Reason: the jump times are the same for all the jump sizes, so one class has them, and only the sizes are pluggable. The method has 3 keyword arguments, inside the ruff limit of 5 arguments.
- With `NormalJumpSizes`, the draws have the same order and the same number as in the current `Merton.jump_increment` (all Poisson numbers, then all normal values). The shape `(n_paths,)` in place of `(n_paths, 1)` gives the same values from the generator, so `Merton` gives the same results for a given seed. A test compares `sum_in_step` with the formula of the current code for the same seed.
- Alternative: one class for each jump distribution with its own Poisson draw. Rejected: the Poisson draw is then copied in each class.

### Merton takes its jumps from CompoundPoissonJumps

**Supersedes**: add-merton-jump-diffusion / Parameter names jump_intensity, jump_mean and jump_std

`MertonParams` keeps only `s0`, `mu` and `sigma`, with their current rules, and loses `mean_relative_jump`. The constructor is `Merton(params, *, jumps)`. It raises `InvalidParameterError` if `jumps.sizes.exp_moment` is not finite, because the compensator needs E[e^J]. The compensator is `intensity·(exp_moment − 1)`, the mean of X uses `first_moment`, and the variance of X uses `second_moment`. The exact transition and `jump_increment` use `jumps.sum_in_step`.

- Reason: the user chose a full refactor, so all the jump models have one style, and `Merton` can also use exponential jump sizes. The old names `jump_intensity`, `jump_mean` and `jump_std` become `CompoundPoissonJumps.intensity`, `NormalJumpSizes.mean` and `NormalJumpSizes.std`. In the new classes the context shows that they are jump values, and the name `intensity` still avoids the Python keyword `lambda`, the reason of the old decision.
- The current rule "jump_mean + jump_std²/2 must be at most about 709.78" becomes the rule "E[e^J] must be finite" in the `Merton` constructor, with the same effect for normal sizes.
- With the base values, the drift changes only in the 16th decimal place, because `exp_moment − 1` replaces `math.expm1` (measured: −0.230348581005346 in both cases to 15 digits). The spec checks the drift to 9 decimal places.
- Alternative: keep the flat `MertonParams` and build the jumps inside. Rejected by the user: `Merton` could then not use other jump sizes.

### HestonJump takes HestonParams and jumps

**Supersedes**: add-heston-jump-model / HestonJumpParams validates through HestonParams

The constructor is `HestonJump(params, *, jumps)`, where `params` is a `HestonParams` and `jumps` is a `CompoundPoissonJumps`. There is no `HestonJumpParams` class. The properties `params` and `jumps` return the two arguments. `HestonJump` accepts all jump sizes, also with an infinite E[e^J], because it does not use E[e^J].

- Reason: the user chose this. It is the same pattern as the refactored `Merton`, and `HestonParams` does all the Heston validation.

### Moments from the Heston moments plus the decayed jump sum

`X(t) = X_H(t) + Y(t)`, where `X_H` is the Heston log price and `Y(t) = ∫ e^(−kappa_x·(t − u)) J dN(u)`. The jumps are independent of `W1`, `W2` and `v`, so the means add and the variances add. Campbell's theorem gives `E[Y(t)] = intensity·E[J]·(1 − e^(−kappa_x·t)) / kappa_x` and `Var[Y(t)] = intensity·E[J²]·(1 − e^(−2·kappa_x·t)) / (2·kappa_x)`. These are correct for all jump size distributions. The code uses `expm1` for `1 − e^(−x)`. `mean_v` and `variance_v` are the Heston values.

- A prototype (scratch script, not in the repository) simulated 50 000 paths with 250 Euler steps and 4 seeds. With normal sizes (intensity 2.0, mean 0.1, std 0.15), the sample mean and variance of X at t = 1 were within 1.2 standard errors of these values. With exponential sizes (intensity 2.0, mean 0.2), they were within 1.5 standard errors (both measured).

The two decisions below are from the first version of this change. The decisions "Jump sizes as an abstract base class" and "HestonJump takes HestonParams and jumps" supersede them. They stay here as a record and do not apply to the implementation.

### Shared normal jump helper in models/_jumps.py

The private module `src/stochastic_sims_energy_markets/models/_jumps.py` has `NormalJumps`, a frozen dataclass with the fields `intensity`, `mean` and `std`, and the method `sum_in_step(*, n_paths, dt, rng) -> FloatArray`. The method draws `n ~ Poisson(intensity·dt)` with the shape `(n_paths,)`, then `Z ~ N(0, 1)` with the shape `(n_paths,)`, and returns `n·mean + std·√n·Z`, shape `(n_paths,)`.

- Reason: a dataclass keeps the method at 3 keyword arguments, inside the ruff limit of 5 arguments. `Merton.jump_increment` and `HestonJump.jump_increment` both put this vector in column 0.
- The draws have the same order and the same number as in the current `Merton.jump_increment` (all Poisson numbers, then all normal values). A shape of `(n_paths,)` in place of `(n_paths, 1)` gives the same values from the generator, so `Merton` gives the same results for a given seed. A test compares the helper with the formula of the current code for the same seed.
- The helper does no validation. The params classes validate the fields.

### HestonJumpParams validates through HestonParams

`HestonJumpParams` is frozen, slots and keyword-only, with the 11 fields in this order: `s0`, `v0`, `kappa_x`, `alpha`, `kappa_v`, `theta`, `sigma_v`, `rho`, `jump_intensity`, `jump_mean`, `jump_std`. Its `__post_init__` makes a `HestonParams` from the first 8 fields, so the Heston rules and messages apply with no copy. Then it checks that the 3 jump fields are finite and that `jump_intensity` and `jump_std` are not less than 0, with the same messages as `MertonParams`. The property `heston_params` returns the `HestonParams`, and the property `feller_condition_met` returns its value.

- Reason: the user chose flat fields, the same style as the other params classes. The `HestonParams` inside gives one source for the Heston rules.
- `MertonParams` also rejects `jump_mean + jump_std²/2` more than about 709.78, because its compensator needs `E[e^J]`. `HestonJumpParams` has no compensator and does not use `E[e^J]`, so it does not have this rule.

## Implementation Contract

**Behavior:**

- A caller creates `HestonJump(HestonParams(...), jumps=CompoundPoissonJumps(intensity=..., sizes=NormalJumpSizes(...)))`, or with `ExponentialJumpSizes`, and calls `simulate` with `Scheme.EULER`. The states have the shape `(n_paths, n_steps + 1, 2)`, and the prices are `exp(X)`. `Scheme.EXACT` raises `ExactSolutionNotAvailableError` before the first step.
- With the same state, `initial_state`, `drift`, `diffusion` and `price` of `HestonJump` give the same values as `Heston(params)`. `jump_increment` returns 0.0 in column 1 (v) for all paths.
- A caller creates `Merton(MertonParams(s0=..., mu=..., sigma=...), jumps=CompoundPoissonJumps(...))`. With `NormalJumpSizes`, it gives the same results for a given seed as the old `Merton` with the same values.
- `Merton(..., jumps=...)` with `ExponentialJumpSizes(mean=1.0)` or more raises `InvalidParameterError`.

**Interface:**

- `JumpSizes(ABC)`: `sum_of(counts, *, rng) -> FloatArray`; properties `first_moment`, `second_moment`, `exp_moment`, each a `float`.
- `NormalJumpSizes(*, mean, std)` and `ExponentialJumpSizes(*, mean)`: frozen, slots, keyword-only subclasses of `JumpSizes`.
- `CompoundPoissonJumps(*, intensity, sizes)`: frozen, slots, keyword-only; `sum_in_step(*, n_paths, dt, rng) -> FloatArray`, shape `(n_paths,)`.
- `MertonParams(*, s0, mu, sigma)`; `Merton(params, *, jumps)` with the properties `params` and `jumps`, and its current methods.
- `HestonJump(params, *, jumps)` with the properties `params` and `jumps`, the `StochasticProcess` members (`n_factors` = 2, `has_exact_solution` = `False`, `has_jumps` = `True`, `initial_state`, `drift`, `diffusion`, `price`, `jump_increment`), and `mean_log_price(t)`, `variance_log_price(t)`, `mean_v(t)`, `variance_v(t)`, each returning a `float`.
- `stochastic_sims_energy_markets.models` exports `JumpSizes`, `NormalJumpSizes`, `ExponentialJumpSizes`, `CompoundPoissonJumps`, `HestonJump`, and the current names.

**Failure modes:** `InvalidParameterError` for invalid fields (the message contains the field name), for `Merton` jumps with an infinite E[e^J], and for a negative or non-finite `t` (through `check_time`). `TypeError` when a caller creates a `JumpSizes` subclass that does not override all the abstract members.

**Acceptance criteria:** each scenario in `specs/compound-poisson-jumps/spec.md`, `specs/heston-jump-model/spec.md` and `specs/merton-jump-diffusion-model/spec.md` has a test with a `# spectra-scenario:` marker, the tests outside `tests/models/test_merton.py` pass with no assertion change, the expected numbers in `tests/models/test_merton.py` do not change, and all six quality gates pass.

**In scope:** `src/stochastic_sims_energy_markets/models/jumps.py`, `src/stochastic_sims_energy_markets/models/heston_jump.py`, `src/stochastic_sims_energy_markets/models/merton.py`, the exports in `src/stochastic_sims_energy_markets/models/__init__.py`, `tests/models/test_jumps.py`, `tests/models/test_heston_jump.py` and `tests/models/test_merton.py`.

**Out of scope:** `src/stochastic_sims_energy_markets/simulation/` (the engine and the process interface), `heston.py`, the Schwartz models, and the Non-Goals above.

## Risks / Trade-offs

- [The breaking change of `MertonParams` and `Merton` breaks code that uses the old constructor] → the only users in the repository are `tests/models/test_merton.py` and the exports (found with a search for `MertonParams` in `src`, `tests` and `README.md`). The package has no outside users yet.
- [The Euler step adds a jump at the end of the step, so the jump does not decay in that step] → this is an error of order `dt`, the same order as the Euler error. The prototype shows that 250 steps per year are sufficient for the 4 standard error tests (measured, see the moments decision).
- [The jump part makes X non-normal, so the usual standard error of a sample variance is too small] → the statistical tests use the sample fourth central moment for this standard error, as the Heston and Merton tests do.
- [A change in the draw order changes the Merton results for a given seed] → a test compares `CompoundPoissonJumps.sum_in_step` with normal sizes against the formula of the current `Merton.jump_increment` for the same seed.
