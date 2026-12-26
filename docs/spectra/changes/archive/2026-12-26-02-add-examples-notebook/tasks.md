## 1. Setup

- [x] 1.1 Add the dependency group `examples` (jupyterlab, seaborn, matplotlib, pandas) with `uv add --group examples`, and add `examples/data/` to `.gitignore`; verification: `uv sync --group examples` succeeds, `uv run --group examples python -c "import seaborn, pandas, matplotlib"` succeeds, and `git check-ignore examples/data/x.json` prints the path.

## 2. Notebook

- [x] 2.1 [after: 1.1] Write section 1 of `examples/simulation_and_calibration.ipynb`, with code that obeys the ruff rules (design decision "The notebook code obeys the ruff rules"): for each of the five models, a Markdown cell with the SDEs in KaTeX and the simulation method, a cell that simulates 10 000 paths of 1 year, and a cell with the seaborn plots and the moment table; verification: agent content review that each simulation cell has its Markdown cell before it and its plot cell after it.
- [x] 2.2 [after: 2.1] Write section 2: the data cell with the saved copy in `examples/data/` and the sample from 2010 (design decision "Calibrate to the data from 2010 onward"), a Markdown cell with the method of each calibration, the five calibrations, the diagnostics of the design decision "Diagnostics that show a calibration works", and the simulation of the five calibrated models; verification: agent content review against that design decision.

## 3. Run and gates

- [x] 3.1 [after: 2.2] Run the notebook in place with nbconvert (design decision "Run the notebook with nbconvert before the commit"), then run the six quality gates; verification: nbconvert finishes with no error (the run time and the file size are written in the completion report), the six gates pass, and a search of the notebook for the API key value gives no result.
