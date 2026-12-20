import numpy as np
import numpy.typing as npt
import pytest

from stochastic_sims_energy_markets.simulation.errors import InvalidParameterError
from stochastic_sims_energy_markets.simulation.time_grid import TimeGrid


# spectra-scenario: stochastic-simulation-engine / Valid non-uniform grid
def test_valid_non_uniform_grid() -> None:
    grid = TimeGrid(np.array([0.0, 0.1, 0.5, 1.0]))

    assert grid.n_steps == 3
    np.testing.assert_allclose(grid.steps, [0.1, 0.4, 0.5])


# spectra-scenario: stochastic-simulation-engine / Invalid times are rejected
# spectra-scenario: stochastic-simulation-engine / Invalid times are rejected / invalid times
@pytest.mark.parametrize(
    "times",
    [
        pytest.param(np.array([0.0]), id="fewer than 2 values"),
        pytest.param(np.array([0.1, 0.5]), id="does not start at 0"),
        pytest.param(np.array([0.0, 0.5, 0.5]), id="equal times"),
        pytest.param(np.array([0.0, 0.5, 0.3]), id="decreasing times"),
        pytest.param(np.array([0.0, np.nan]), id="not finite"),
        pytest.param(np.array([[0.0, 1.0]]), id="not one-dimensional"),
    ],
)
def test_invalid_times_are_rejected(times: npt.NDArray[np.float64]) -> None:
    with pytest.raises(InvalidParameterError):
        TimeGrid(times)


def test_grid_does_not_change_when_the_input_array_changes() -> None:
    source = np.array([0.0, 0.5, 1.0])
    grid = TimeGrid(source)

    source[1] = 0.9

    np.testing.assert_array_equal(grid.times, [0.0, 0.5, 1.0])
    with pytest.raises(ValueError, match="read-only"):
        grid.times[1] = 0.9


# spectra-scenario: stochastic-simulation-engine / Uniform grid
def test_uniform_grid() -> None:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=4)

    np.testing.assert_array_equal(grid.times, [0.0, 0.25, 0.5, 0.75, 1.0])
    assert grid.times[-1] == 1.0


def test_uniform_grid_last_time_is_exactly_the_horizon() -> None:
    grid = TimeGrid.uniform(horizon=0.7, n_steps=3)

    assert grid.times[-1] == 0.7


# spectra-scenario: stochastic-simulation-engine / Invalid uniform grid arguments are rejected
@pytest.mark.parametrize(
    ("horizon", "n_steps"),
    [
        pytest.param(0.0, 4, id="zero horizon"),
        pytest.param(-1.0, 4, id="negative horizon"),
        pytest.param(float("inf"), 4, id="infinite horizon"),
        pytest.param(float("nan"), 4, id="nan horizon"),
        pytest.param(1.0, 0, id="zero steps"),
    ],
)
def test_invalid_uniform_grid_arguments_are_rejected(horizon: float, n_steps: int) -> None:
    with pytest.raises(InvalidParameterError):
        TimeGrid.uniform(horizon=horizon, n_steps=n_steps)
