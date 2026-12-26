## Why

The user wants one place that shows all five models at work: a Jupyter notebook in a new `examples/` folder. Change 01-add-spot-calibration (commit 34d1256) added the last calibration functions, so the notebook can calibrate all five models with library code only.

## What Changes

- Add `examples/simulation_and_calibration.ipynb` with two sections.
  - Section 1: each model (Schwartz one-factor, Schwartz-Smith, Merton, Heston, Heston with jumps) simulates 10 000 paths of 1 year with daily steps and chosen parameters. Before each simulation cell, a Markdown cell shows the SDEs (KaTeX) and how the simulation works. After it, seaborn plots show the paths, the quantiles and the distribution after 1 year, and a table compares the simulated and exact moments of ln S(1).
  - Section 2: the notebook loads WTI futures from EIA (download with `EIA_API_KEY` and save to `examples/data/`, or load the saved file), calibrates each model, shows diagnostics that the calibration works, and simulates 10 000 paths of 1 year with each calibrated model.
- Add the dependency group `examples` (jupyterlab, seaborn, matplotlib, pandas) with `uv add --group examples`. The default install and the dev group do not change.
- Add `examples/data/` to `.gitignore`, so that the downloaded data is not committed.
- Commit the notebook with its outputs, so that the plots show on GitHub.

## Non-Goals

- No change to the package code in `src/`.
- No automatic test that runs the notebook: it needs the network or the saved data, and it runs for minutes. The notebook is run by hand before the commit.
- No mypy check of the notebook: the gate settings in `pyproject.toml` check only `src` and `tests`, and they do not change. ruff format and ruff check do check the notebook.

## Impact

- Affected specs: none
- Affected code:
  - New: examples/simulation_and_calibration.ipynb
  - Modified: pyproject.toml (dependency group `examples`), uv.lock, .gitignore
  - Removed: (none)
- Compatibility: no capability-level observable behavior changes
