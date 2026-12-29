## Why

Change 01-add-heston-mcmc (commit 322608e) added `fit_heston_mcmc`, a Bayesian MCMC fit of Heston and HestonJump, and the diagnostics `effective_sample_size` and `r_hat`. The examples notebook does not use them yet. The user wants a notebook section that fits WTI with the sampler, compares the result with the two-stage fit, checks the mixing and simulates from the posterior. The recovery test of change 01 showed that `sigma_v` mixes slowly (ESS 8 of 1800 draws, measured), so the user chose 50 000 sweeps for each chain.

## What Changes

- In `examples/simulation_and_calibration.ipynb`, add a new section 2.8 "Bayesian MCMC fit of the Heston model with jumps", after section 2.7:
  - A Markdown cell that explains the sampler in KaTeX: the Euler model with Bernoulli jumps, the Gibbs blocks, the priors, the burn-in, and what ESS and R-hat tell us.
  - A code cell that runs 4 chains of `fit_heston_mcmc` on `daily_log_prices` (contract 1, from 2010) with `McmcSettings(n_sweeps=50_000, burn_in=10_000)` and the seeds `SEED + k` for k = 0 to 3. It prints the run time of each chain.
  - A table with one row for each of the 9 parameters: the two-stage estimate, the posterior mean, the 5 % and 95 % posterior quantiles of the pooled chains, the ESS (the sum of the ESS of the 4 chains) and the R-hat.
  - Plots: the trace of `sigma_v` and `kappa_x` for the 4 chains, the posterior histograms of the 9 parameters with the two-stage estimate as a vertical line, the posterior mean of the variance path against the realized variance, and the jump probability of each day against the jump flags of the two-stage fit.
  - A posterior simulation: 200 draws, evenly spaced in the pooled draws, each with 50 paths of 1 year (10 000 paths in total), with `HestonJump(fit.params_at(i), jumps=fit.jumps_at(i))`. A plot and a quantile table compare the price after 1 year with the simulation of the two-stage HestonJump fit.
  - A Markdown cell that explains the result: the ESS and R-hat of `sigma_v` and `kappa_x`, the shift from the two-stage estimates, and the note that some jumps can be roll days of contract 1.
- Rename section 2.8 (mean-reverting jump) to 2.9, and section 2.9 (simulation of the calibrated models) to 2.10.
- Add the posterior simulation to the final comparison plot and the quantile table of section 2.10, as "Heston with jumps (MCMC)".
- Add a row to the summary table ("daily contract 1", "Bayesian MCMC: Gibbs sampler with a Metropolis step for the variance", "the posterior of the Euler model"), and change the Limits text: the MCMC fit replaces the "possible later change" of an exact fit.
- Import `McmcSettings`, `fit_heston_mcmc`, `effective_sample_size` and `r_hat` in the first code cell.
- Run the notebook again and commit it with its outputs.

## Non-Goals

- No change to the package code in `src/` or to the tests.
- No MCMC fit of Heston without jumps (`McmcSettings(jumps=False)`): it adds approximately 2 minutes (estimate, see design) and the two-stage Heston fit already shows the effect of the jumps.
- No correction of the returns on the roll days of contract 1 (a non-goal of change 01-add-heston-mcmc). The notebook only mentions them.
- No model comparison (DIC, WAIC or a particle filter likelihood), as in change 01-add-heston-mcmc.
- No chains in parallel processes: the chains run one after the other, as the non-goal of change 01-add-heston-mcmc says.
- No change to the layout rules of the notebook (one column, `FIG_WIDTH`, `PANEL_HEIGHT`).

## Impact

- Affected specs: none
- Affected code:
  - New: (none)
  - Modified: examples/simulation_and_calibration.ipynb
  - Removed: (none)
- Compatibility: no capability-level observable behavior changes
