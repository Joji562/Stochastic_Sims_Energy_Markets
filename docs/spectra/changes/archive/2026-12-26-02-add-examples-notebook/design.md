## Context

The package has five models and a calibration for each (Kalman filter fits for the two Schwartz models from change 03-add-calibration-fit, and `fit_merton`, `fit_heston_two_stage` and `fit_heston_jump_two_stage` from change 01-add-spot-calibration). The EIA loader `fetch_futures_panel`, `save_panel` and `load_panel` is in `stochastic_sims_energy_markets.external.eia` (change 01-add-eia-futures-loader). The user chose: live download with a saved copy, the notebook committed with its outputs, and the full Spectra workflow without a stop.

Measured in this session: a Schwartz-Smith fit took 290 s on 2049 weeks (1985 to 2024), and a one-factor fit took 149 s. On that full sample the one-factor fit failed (κ → 0, NaN standard errors). An earlier prototype fit on 2008 to 2024 gave κ = 0.31 for the one-factor model.

## Goals / Non-Goals

**Goals:** a notebook that a reader can run from top to bottom, which explains each model and each calibration in Markdown with KaTeX and shows with plots that each simulation and each calibration works.

**Non-Goals:** see the proposal (no package code, no automatic notebook test, no mypy check of the notebook).

## Decisions

### Calibrate to the data from 2010 onward

A shorter sample makes the Kalman filter fits faster (the fit time grows with the number of weeks, measured above), and the one-factor model fails on the full sample. The EIA series end on 2024-04-05 (measured: a download on 2026-12-26 gave no later date), so data from 2010 gives 744 weeks and 3597 daily dates (measured). A reader can change one date in the notebook to use another period.

### The data folder is examples/data and is not in git

The first run downloads the panel with `api_key_from_env()` and writes it with `save_panel`. The next runs use `load_panel`. The API key is never printed: `fetch_futures_panel` does not put the key in its error messages.

### Diagnostics that show a calibration works

- Schwartz models: observed and fitted futures prices; the standardized innovations v/√S with a density plot against N(0, 1), a QQ plot, and their mean and standard deviation for each contract; the estimates with standard errors.
- Merton: the histogram of the daily returns on a log scale with the fitted mixture density (from `merton_log_likelihood` on two-point series) and the normal density; a QQ plot of the data against returns simulated from the fit.
- Heston and Heston with jumps: the monthly realized variance with θ; the density of ln realized variance for the data and for a path simulated from the fit; the autocorrelation of squared returns for both; the flagged jumps and the fitted jump-size density; a tail QQ plot of the daily returns of Merton, Heston and Heston with jumps against the data.
- Section 1: a table of the simulated and the exact mean and variance of ln S(1), from the methods `mean_log_price` and `variance_log_price` of each model.

### The notebook code obeys the ruff rules

ruff format and ruff check run on `.ipynb` files. All imports are in the first code cell, and each helper function is annotated. A `Protocol` gives the type of a model with `mean_log_price` and `variance_log_price`. There is no suppression comment.

### Run the notebook with nbconvert before the commit

The notebook is executed in place with `uv run --env-file .env --group examples jupyter nbconvert --to notebook --execute --inplace`, so the committed outputs come from one full run of the committed code.

## Implementation Contract

**Behavior.** `uv sync --group examples` installs the notebook dependencies. Started from `examples/`, the notebook runs from top to bottom with no error, with either the API key in the environment or the saved data file.

**Interface.** New file `examples/simulation_and_calibration.ipynb`; new dependency group `examples` in `pyproject.toml`; the line `examples/data/` in `.gitignore`.

**Failure modes.** With no saved file and no key, the first data cell raises the error of `api_key_from_env`, which names the variable `EIA_API_KEY`. A calibration that fails raises its library error (for example `EstimationError`), and the cell shows it.

**Acceptance.**
- nbconvert runs the notebook with no error, and the run time is written in the completion report.
- Every code cell in section 1 is preceded by a Markdown cell with the model's SDEs and the simulation method.
- `uv run ruff format --check` and `uv run ruff check` pass on the notebook, and the six quality gates pass.
- `git grep -n "EIA_API_KEY=" -- examples` and a search of the notebook outputs for the key value give no result.

**Scope.** In scope: the notebook, the dependency group, `.gitignore`. Out of scope: any file in `src/` or `tests/`.

## Risks / Trade-offs

- [The committed outputs make the file large] → images are PNG; the measured size with all outputs is about 3.8 MB. The size is written in the completion report.
- [EIA data changes each day, so a new run gives slightly different numbers] → the Markdown text describes the results qualitatively, not with fixed numbers.
- [A fit fails on new data] → the start values are near the values measured on WTI, and the sample starts in 2010, where the one-factor fit worked in the prototype.
