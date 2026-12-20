## Why

The verification and the review of `add-schwartz-one-factor-simulation` gave four optional improvements. They make the engine faster on long grids, make the closed-form moments accurate at very small times, make the array types consistent, and make the search for suppression comments reliable.

## What Changes

- **Engine:** `simulate()` calculates the step sizes of the grid one time, before the time loop. At the moment, the loop reads `grid.steps` at each step, and each read calculates all the differences again. The cost thus increases with the square of the number of steps.
- **Schwartz moments:** `SchwartzOneFactor.mean_log_price` and `variance_log_price` calculate 1 − e^(−x) with `-math.expm1(-x)`, as `exact_advance` already does. At the moment, they use `1.0 - math.exp(-x)`, which loses precision when x is very small. For example, at t = 1e-12 the variance has a relative error of approximately 6e-6 (measured: 5.6e-6).
- **Array types:** `simulation/time_grid.py` uses the `FloatArray` alias from `simulation/process.py`, as the other modules do, in place of `npt.NDArray[np.float64]`.
- **Suppression gate:** `CLAUDE.md` gets a sixth gate: `git grep --untracked -n -E "noqa|type: ignore" -- src tests` must give no output. The path limit excludes the documents that state the rule. The option `--untracked` also searches new files that git does not track yet.

## Non-Goals

- No change to the formulas, the interfaces or the results of the tests. The moment formulas are mathematically the same.
- No change to the specs. Affected specs: none.
- No cached `steps` field in `TimeGrid`. The engine is the only caller in a loop, so a local value in the engine is sufficient.
- No change to the precision of `mean_log_price` beyond the use of `expm1`. The value ln(s0) dominates the mean at small t, so a test cannot show the difference.
- No pre-commit hook or CI step for the suppression search. The user decided before that the rule in `CLAUDE.md` is sufficient.

## Impact

- Affected specs: none
- Affected code:
  - New: (none)
  - Modified: src/stochastic_sims_energy_markets/simulation/engine.py, src/stochastic_sims_energy_markets/simulation/time_grid.py, src/stochastic_sims_energy_markets/models/schwartz_one_factor.py, tests/models/test_schwartz_one_factor.py, CLAUDE.md
  - Removed: (none)
- Compatibility: no capability-level observable behavior changes
