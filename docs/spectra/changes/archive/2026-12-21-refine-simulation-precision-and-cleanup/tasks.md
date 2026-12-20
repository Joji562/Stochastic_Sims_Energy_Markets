## 1. Code improvements

- [x] 1.1 Make the closed-form moments of `SchwartzOneFactor` use `-math.expm1(...)` for 1 − e^(−x), in `mean_log_price` and in `variance_log_price`, as `exact_advance` does. Write the failing test first in `tests/models/test_schwartz_one_factor.py`: with `s0=50.0`, `kappa=2.0`, `mu=4.0`, `sigma=0.4`, `variance_log_price(1e-12)` agrees with the independent Taylor value σ²·t·(1 − κt) = 1.6e-13 × (1 − 2e-12) to a relative tolerance of 1e-9. Behavior: the variance stays accurate at very small times, and all the existing moment tests still pass. Verification: `uv run pytest tests/models/test_schwartz_one_factor.py` passes, and the new test fails before the change.
- [x] 1.2 Make `simulate()` in `simulation/engine.py` calculate the step sizes of the grid one time, before the time loop, so that the loop does not read `grid.steps` at each step. Behavior: the results do not change. This is a performance change with no observable result, so it gets no new test; the existing engine and model tests protect the results. Verification: content review that the loop does not read `grid.steps`, and `uv run pytest` passes.
- [x] 1.3 Make `simulation/time_grid.py` use the `FloatArray` alias from `simulation/process.py` for the `times` field, the `steps` property and the `_validate_times` argument, in place of `npt.NDArray[np.float64]`. Behavior: the types are the same, so mypy reports no change. Verification: `uv run mypy` passes, and content review that `time_grid.py` no longer writes `npt.NDArray[np.float64]`.

## 2. Project rules

- [x] 2.1 Add a sixth gate to the list "Always run the quality gates" in `CLAUDE.md`: `git grep --untracked -n -E "noqa|type: ignore" -- src tests` must give no output. Explain in one sentence that the path limit excludes the documents that state the rule, and that `--untracked` also searches new files. Behavior: the gate list in `CLAUDE.md` has six gates, and the new command gives no output on the current code. Verification: content review of `CLAUDE.md`, and the command gives no output (exit code 1).

## 3. Quality gates

- [x] 3.1 [after: 1.1, 1.2, 1.3, 2.1] Run all the quality gates on the complete change. Behavior: the code passes all six gates. Verification: `uv run ruff format --check`, `uv run ruff check`, `uv run mypy`, `uv run complexipy` and `uv run pytest` pass, and `git grep --untracked -n -E "noqa|type: ignore" -- src tests` gives no output.
