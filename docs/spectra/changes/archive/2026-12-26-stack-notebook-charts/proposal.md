## Why

The user wants the charts in `examples/simulation_and_calibration.ipynb` to be larger and stacked vertically. Now each figure puts 2 or 3 panels side by side in a row about 4 inches high, so the panels are small and hard to read.

## What Changes

- Each multi-panel figure in the notebook puts its panels in one column (`plt.subplots(n, 1)`), not in one row.
- A constant `FIG_WIDTH = 13` (inches) and `PANEL_HEIGHT = 5.5` (inches) in the first code cell set the size of each panel. A figure with n panels is FIG_WIDTH wide and n × PANEL_HEIGHT high. Single-panel figures also use FIG_WIDTH. The QQ plot of the tails stays approximately square (11 × 10).
- The seaborn theme uses `font_scale=1.2`, so that the text keeps its size relative to the larger panels.
- The notebook is run again with nbconvert and committed with the new outputs.

## Non-Goals

- No change to the content of the plots, the calculations, the Markdown text or the package code in `src/`.
- No design.md: the change is a layout change with no technical decision.

## Impact

- Affected specs: none
- Affected code:
  - New: (none)
  - Modified: examples/simulation_and_calibration.ipynb
  - Removed: (none)
- Compatibility: no capability-level observable behavior changes
