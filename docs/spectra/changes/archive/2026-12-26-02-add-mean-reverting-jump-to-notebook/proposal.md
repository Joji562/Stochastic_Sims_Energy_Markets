## Why

Change 01-add-mean-reverting-jump-model (commit 54d4961) added the sixth model, `MeanRevertingJump`, and its fit `fit_mean_reverting_jump`. The user wants the model also in the examples notebook, with a simulation, a fit to the EIA data and diagnostics, as for the other five models.

## What Changes

- In `examples/simulation_and_calibration.ipynb`, add section 1.6: a Markdown cell with the SDE, the exact moments and the Euler method in KaTeX, a cell that simulates 10 000 paths of 1 year with chosen parameters (fast reversion and upward spikes, as for a power price), and a cell with the plots of `plot_simulation` and the moment table.
- Add section 2.8: a Markdown cell with the Poisson mixture likelihood, the fit of the model to the daily log prices of contract 1, the estimates with standard errors, a table that compares ln L and AIC with Merton and gives the half-life of a deviation, and two plots (the fitted mixture density on the histogram of the deviations from the no-jump mean, on a log scale, and a QQ plot of the data deviations against simulated deviations). A Markdown cell after them explains the result.
- Rename the simulation section of the calibrated models to 2.9 and add the new model to it, to the final comparison and to the summary table. Change "five" to "six" in the text.
- Give each cell an `id`, so that nbformat gives no `MissingIDFieldWarning`.
- Run the notebook again and commit it with its outputs.

## Non-Goals

- No change to the package code in `src/` or to the tests.
- No change to the layout rules of the notebook (one column, `FIG_WIDTH`, `PANEL_HEIGHT`).

## Impact

- Affected specs: none
- Affected code:
  - New: (none)
  - Modified: examples/simulation_and_calibration.ipynb
  - Removed: (none)
- Compatibility: no capability-level observable behavior changes
