## 1. Layout

- [x] 1.1 In `examples/simulation_and_calibration.ipynb`, add `FIG_WIDTH` and `PANEL_HEIGHT` to the first code cell, set `font_scale=1.2` in `sns.set_theme`, and change every `plt.subplots(1, n, ...)` to `plt.subplots(n, 1, figsize=(FIG_WIDTH, n * PANEL_HEIGHT))`; verification: `grep -c "plt.subplots(1," examples/simulation_and_calibration.ipynb` gives 0, and `uv run ruff format --check examples` and `uv run ruff check examples` pass.

## 2. Run and gates

- [x] 2.1 [after: 1.1] Run the notebook in place with `uv run --env-file .env --group examples jupyter nbconvert --to notebook --execute --inplace`, then run the six quality gates; verification: nbconvert finishes with no error output in any cell, an extracted figure shows its panels in one column, the six gates pass, and the notebook does not contain the API key value.
