## 1. Notebook

- [x] 1.1 Add section 2.8 to `examples/simulation_and_calibration.ipynb`, after section 2.7, with the cells and the order that the Implementation Contract of design.md gives: the KaTeX Markdown cell, the 4 chains of `fit_heston_mcmc` with `McmcSettings(n_sweeps=50_000, burn_in=10_000)` and seeds `SEED + k`, the parameter table, the trace plots, the posterior histograms, the variance path and jump probability plot, the posterior simulation of 200 draws × 50 paths, and an explanation cell; add `McmcSettings`, `fit_heston_mcmc`, `effective_sample_size` and `r_hat` to the imports of the first code cell; verification: `uv run ruff format --check examples` and `uv run ruff check examples` pass, and agent content review shows the cell order of the contract and the 9 table rows in the order of `fit.names`.
- [x] 1.2 [after: 1.1] Rename the mean-reverting jump section to 2.9 and the simulation of the calibrated models to 2.10, add "Heston with jumps (MCMC)" to the final KDE plot and the quantile table of section 2.10, add the MCMC row to the summary table, and change the Limits text so that it names the MCMC fit; give each new cell an `id`; verification: agent content review shows no section number used twice and no reference to an old section number, and `uv run ruff check examples` passes.

## 2. Run and gates

- [x] 2.1 [after: 1.2] Run the notebook in place with `uv run --env-file .env --group examples jupyter nbconvert --to notebook --execute --inplace examples/simulation_and_calibration.ipynb`; verification: no cell has an error output, nbconvert prints no `MissingIDFieldWarning`, the printed time of each chain is at most 100 s, and the notebook does not contain the API key value.
- [x] 2.2 [after: 2.1] Write the numbers of this run (the R-hat and ESS of `sigma_v` and `kappa_x`, the shift of the posterior means from the two-stage estimates) into the explanation cell of section 2.8, then run the notebook again so that the committed outputs come from one full run; verification: agent content review shows that each number in the text agrees with the output of the run, and the text says "not mixed" for each parameter with an R-hat above 1.1 or an ESS below 100.
- [x] 2.3 [after: 2.2] Run the six quality gates of CLAUDE.md; verification: `uv run ruff format`, `uv run ruff check`, `uv run mypy`, `uv run complexipy` and `uv run pytest` pass, and `git grep --untracked -n -E "noqa|type: ignore" -- src tests` gives no output.

## 3. Owner acceptance

- [x] 3.1 [after: 2.3] The owner reads section 2.8 and its diagnostics; verification: the owner accepts the mixing result, or chooses more sweeps or a later sampler change if the ESS of `sigma_v` is below 100.
