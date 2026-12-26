## Why

The Heston model gives volatility clusters, and the Merton model gives sudden large moves. Energy prices show both at the same time. For example, after an outage the price jumps and the volatility also stays high for some weeks. This change adds a stochastic volatility jump (SVJ) model: the Heston model of `add-heston-stochastic-volatility` with compound Poisson jumps, through the jump hook of `add-merton-jump-diffusion`.

Now two models have jumps, so the jumps become a separate public part that a caller plugs into a model. Then a model does not fix the jump size distribution, and a later model (for example a spike factor) can use the same parts.

## What Changes

- Add the public jump parts in a new module `stochastic_sims_energy_markets.models.jumps`:
  - `JumpSizes`, an abstract base class (ABC) for the distribution of one log jump J. It has the abstract method `sum_of(counts, *, rng)`, which gives the sum of `counts[i]` independent jumps for each path, and the abstract properties `first_moment` (E[J]), `second_moment` (E[J²]) and `exp_moment` (E[e^J]).
  - `NormalJumpSizes(mean, std)`: J ~ N(mean, std²).
  - `ExponentialJumpSizes(mean)`: J has an exponential distribution with the mean `mean` > 0, so all the jumps go up, as price spikes do. E[e^J] is infinite when `mean` is 1 or more.
  - `CompoundPoissonJumps(intensity, sizes)`: the number of jumps in a step is a Poisson number with the mean `intensity·dt`, and the sizes come from `sizes`. The method `sum_in_step(*, n_paths, dt, rng)` gives the sum of the jumps in one step for each path.
- **BREAKING**: `MertonParams` keeps only `s0`, `mu` and `sigma`, and loses the property `mean_relative_jump`. The constructor becomes `Merton(params, *, jumps)` with a `CompoundPoissonJumps`. `Merton` rejects jumps whose E[e^J] is not finite, because its compensator needs E[e^J]. With `NormalJumpSizes`, `Merton` gives the same results for a given seed as before.
- Add `HestonJump(params, *, jumps)`, where `params` is a `HestonParams`. It is a `StochasticProcess` with the state `[X, v]`, 2 factors and 2 Brownian motions:

      dX = kappa_x·(alpha − X) dt + √(v+) dW1 + J dN
      dv = kappa_v·(theta − v+) dt + sigma_v·√(v+) dW2,   dW1·dW2 = rho dt,   v+ = max(v, 0)

  The jumps go only into X. The drift has no jump compensator, so the jumps move the long-run mean of X to `alpha + intensity·E[J] / kappa_x`. Each jump decays at the rate `kappa_x`, as a price spike does. Only `Scheme.EULER` is available.
- Add the closed-form moments of `HestonJump`: `mean_log_price(t)`, `variance_log_price(t)`, `mean_v(t)` and `variance_v(t)`. They use only `intensity`, E[J] and E[J²], so they are correct for all jump size distributions.
- Export `JumpSizes`, `NormalJumpSizes`, `ExponentialJumpSizes`, `CompoundPoissonJumps` and `HestonJump` from `stochastic_sims_energy_markets.models`.

## Capabilities

### New Capabilities

- `compound-poisson-jumps`: the jump size interface, the normal and exponential jump sizes, and the compound Poisson jumps that a model plugs in.
- `heston-jump-model`: the dynamics with stochastic volatility and jumps, the closed-form moments and the Euler simulation of the Heston model with jumps.

### Modified Capabilities

- `merton-jump-diffusion-model`: the parameters keep only `s0`, `mu` and `sigma`; the model gets its jumps from a `CompoundPoissonJumps`; the drift and the moments use the moments of the jump sizes.

## Impact

- New file: src/stochastic_sims_energy_markets/models/jumps.py
- New file: src/stochastic_sims_energy_markets/models/heston_jump.py
- Changed file: src/stochastic_sims_energy_markets/models/merton.py (**BREAKING** constructor and parameters)
- Changed file: src/stochastic_sims_energy_markets/models/__init__.py (exports)
- New test files: tests/models/test_jumps.py, tests/models/test_heston_jump.py
- Changed test file: tests/models/test_merton.py (the new constructor; the expected values do not change)
- The engine, the Heston model and the Schwartz models do not change. No new dependency.
