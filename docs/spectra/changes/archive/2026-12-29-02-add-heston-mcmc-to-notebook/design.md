## Context

Change 01-add-heston-mcmc added `fit_heston_mcmc(log_prices, *, dt, rng, settings, priors)` in `stochastic_sims_energy_markets.calibration`. It returns a `HestonMcmcFit` with `names`, `draws` (one row for each kept sweep), `last_variance`, `variance_mean`, `jump_probability`, `acceptance_rate`, `s0`, and the methods `values(name)`, `params_at(index)` and `jumps_at(index)`. The sampler starts at the two-stage fit. The package also has `effective_sample_size(draws)` for one chain and `r_hat(chains)` for a (chains, draws) array.

The examples notebook `examples/simulation_and_calibration.ipynb` already fits HestonJump with `fit_heston_jump_two_stage` in section 2.7, on `daily_log_prices` (contract 1 RCLC1, from 2010-01-01 to 2024-04-05, 3597 dates, measured in change 02-add-examples-notebook). The decision "Gibbs sampler on the Euler model with Bernoulli jumps" (01-add-heston-mcmc) gives the model of the sampler, and the non-goal "Several chains in parallel inside `fit_heston_mcmc`. A caller runs it several times with different seeds and uses `r_hat`." (01-add-heston-mcmc) tells how to get several chains.

A design is useful here because the run time, the number of chains and the format of the diagnostics are choices that the implementer must not guess.

## Goals / Non-Goals

**Goals:**

- Show a reader how to run the MCMC fit on real data, how to read ESS and R-hat, and how to simulate from the posterior.
- Compare the posterior with the two-stage estimates of section 2.7.

**Non-Goals:**

- The non-goals of the proposal: no package or test change, no MCMC fit without jumps, no roll-day correction, no model comparison, no parallel chains, no layout change.
- No change to the priors: the section uses `HestonPriors()` (the defaults).

## Decisions

### 4 chains of 50 000 sweeps with a burn-in of 10 000

The user chose 50 000 sweeps for each chain because `sigma_v` mixes slowly. The burn-in is 10 000 sweeps, so each chain keeps 40 000 draws. 4 chains give R-hat a between-chain variance with 3 degrees of freedom; 2 chains give 1 degree of freedom only. The seeds are `SEED + k`, k = 0 to 3, with `np.random.default_rng`.

The run time is an estimate: 0.67 ms for each sweep at 3597 dates (measured in change 01-add-heston-mcmc) gives approximately 34 s for each chain and 2.2 minutes for 4 chains. The code cell prints the time of each chain; this measurement confirms or refutes the estimate. The full notebook ran in approximately 110 s before (measured in change 02-add-examples-notebook), so the run becomes approximately 4 minutes (estimate).

Alternative: 2 chains of 100 000 sweeps. The same run time, but R-hat is weaker with 2 chains. Rejected.

### The ESS of the pooled chains is the sum of the ESS of each chain

`effective_sample_size` takes the draws of one chain. The draws of 2 chains do not have one autocorrelation, so the table shows the sum of the 4 values. The table also shows the ESS of each chain for `sigma_v` in the printed text, so that a reader sees if one chain is different.

### The section is 2.8, after the two-stage fit of section 2.7

The MCMC fit uses the same model and the same data as section 2.7, and its table compares with that fit. The mean-reverting jump section becomes 2.9 and the simulation of the calibrated models becomes 2.10.

### The posterior simulation mixes 200 draws with 50 paths each

A simulation from one point estimate ignores the parameter uncertainty. The posterior predictive distribution of the price after 1 year mixes the paths of many draws. 200 draws × 50 paths = 10 000 paths, the same `N_PATHS` as the other simulations. The 200 indices are `np.linspace(0, n_pooled - 1, 200)` rounded to whole numbers, in the draws of the 4 chains put one after the other. Each draw starts at `params_at(i)`, so `v0` is the draw of the variance at the last date, and `s0` is the last price. The seed of draw j is `SEED + 100 + j`. The scheme is `Scheme.EULER`, as for HestonJump in section 2.9 of the current notebook.

The simulation uses `simulate` with `n_paths=50` for each draw and stacks the 200 results. The helper `run` prints one line for each call, so the cell calls `simulate` directly to keep the output short.

### The trace plots thin the draws

The trace plots show each 20th draw (2000 points for each chain), so the plot shows the slow movement and the PNG stays small. The histograms use all the pooled draws.

## Implementation Contract

Capability-level observable behavior is unchanged: the package code in `src/` and the tests do not change.

Observable behavior of the notebook after the change:

- Section 2.8 has, in this order: a Markdown cell with the sampler and the diagnostics in KaTeX; a code cell that runs the 4 chains and prints the time of each chain and its acceptance rate; a code cell that shows the parameter table (columns: two-stage, posterior mean, 5 %, 95 %, ESS, R-hat; 9 rows: `kappa_x`, `alpha`, `kappa_v`, `theta`, `sigma_v`, `rho`, `intensity`, `jump_mean`, `jump_std` in the order of `fit.names`); a code cell with the trace plots of `sigma_v` and `kappa_x`; a code cell with the 9 posterior histograms; a code cell with the variance path and the jump probability; a code cell with the posterior simulation and its comparison with the two-stage HestonJump simulation; a Markdown cell that explains the result with the numbers of this run.
- The explanation cell states the R-hat and the ESS of `sigma_v` and `kappa_x` of this run. If an R-hat is more than 1.1 or an ESS is less than 100, the text says that the chains have not mixed for that parameter and that more sweeps are necessary. The text does not hide a bad result.
- The text says that the 4 chains start at the same point (the two-stage fit), so that R-hat checks only the variation from the random numbers.
- Section 2.10 shows "Heston with jumps (MCMC)" in the final KDE plot and in the quantile table.
- The summary table has the new row, and the Limits text names the MCMC fit.
- All cells have an `id`, and the notebook code passes `uv run ruff format --check examples` and `uv run ruff check examples`.

Failure modes:

- If a chain raises an error, the notebook run stops with the error; the change is not done until all 4 chains run.
- If the run time of one chain is more than 3 times the estimate (more than 100 s), report it to the user before the commit.

Acceptance criteria: the notebook runs in place with nbconvert with no error output and no `MissingIDFieldWarning`, the six quality gates pass, and the notebook does not contain the API key value.

## Risks / Trade-offs

- [`sigma_v` can still have a small ESS with 40 000 kept draws] -> The explanation cell states the measured value. If the ESS of `sigma_v` is less than 100, tell the user before the commit, so that the user decides about more sweeps or a later change to the sampler.
- [The 4 chains start at the same point, so R-hat can miss a second mode] -> The text states this limit. `fit_heston_mcmc` has no argument for a start point; a change to the package is out of scope.
- [The notebook file grows with the new plots] -> Each plot is one PNG; the trace plots are thinned. The notebook was approximately 3.8 MB (measured in change 02-add-examples-notebook); the new section adds 5 figures.
- [The run time of the notebook doubles] -> The first cell of section 2.8 says the expected time, so that a reader can lower `n_sweeps`.

## Migration Plan

No migration. Rollback: revert the commit of the notebook.

## Open Questions

None.
