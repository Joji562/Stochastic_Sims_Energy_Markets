## 1. Notebook

- [x] 1.1 Add sections 1.6 and 2.8, the new model in section 2.9, the final comparison and the summary table, "six" for "five", and cell ids, in `examples/simulation_and_calibration.ipynb`; verification: `uv run ruff format --check examples` and `uv run ruff check examples` pass, and agent content review shows that the simulation cell of section 1.6 has its Markdown cell before it and its plot cell after it.

## 2. Run and gates

- [x] 2.1 [after: 1.1] Run the notebook in place with `uv run --env-file .env --group examples jupyter nbconvert --to notebook --execute --inplace`, then run the six quality gates; verification: no cell has an error output, nbconvert prints no `MissingIDFieldWarning`, the moment table of section 1.6 shows the simulated mean of ln S(1) within 4 standard errors of the exact value, `fit_mean_reverting_jump` reports success True, the six gates pass, and the notebook does not contain the API key value.
