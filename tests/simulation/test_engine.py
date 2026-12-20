import numpy as np
import pytest

from stochastic_sims_energy_markets.simulation import (
    ExactSolutionNotAvailableError,
    InvalidParameterError,
    Scheme,
    TimeGrid,
    simulate,
)
from tests.simulation.fakes import ClockProcess, LinearProcess, SpyProcess


def _noisy_process() -> LinearProcess:
    return LinearProcess(x0=np.array([1.5]), drift=np.array([0.0]), diffusion=np.array([[1.0]]))


# spectra-scenario: stochastic-simulation-engine / Result shapes and initial state
def test_result_shapes_and_initial_state() -> None:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=10)

    result = simulate(
        _noisy_process(), grid, n_paths=5, scheme=Scheme.EULER, rng=np.random.default_rng(0)
    )

    assert result.times.shape == (11,)
    assert result.states.shape == (5, 11, 1)
    assert result.prices.shape == (5, 11)
    np.testing.assert_array_equal(result.times, grid.times)
    np.testing.assert_array_equal(result.states[:, 0, :], np.full((5, 1), 1.5))
    np.testing.assert_array_equal(result.prices, result.states[:, :, 0])


# spectra-scenario: stochastic-simulation-engine / Same seed gives the same paths
def test_same_seed_gives_the_same_paths() -> None:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=10)

    first = simulate(
        _noisy_process(), grid, n_paths=4, scheme=Scheme.EULER, rng=np.random.default_rng(7)
    )
    second = simulate(
        _noisy_process(), grid, n_paths=4, scheme=Scheme.EULER, rng=np.random.default_rng(7)
    )

    np.testing.assert_array_equal(first.states, second.states)


# spectra-scenario: stochastic-simulation-engine / The engine uses the step method of the scheme
def test_the_engine_uses_the_euler_step() -> None:
    process = LinearProcess(x0=np.array([0.0]), drift=np.array([1.0]), diffusion=np.array([[0.0]]))
    grid = TimeGrid(np.array([0.0, 0.5, 2.0]))

    result = simulate(process, grid, n_paths=3, scheme=Scheme.EULER, rng=np.random.default_rng(0))

    np.testing.assert_array_equal(result.states[:, :, 0], np.tile([0.0, 0.5, 2.0], (3, 1)))


def test_the_engine_calls_the_exact_step_with_each_time_and_step() -> None:
    process = ClockProcess()
    grid = TimeGrid(np.array([0.0, 0.5, 2.0]))

    result = simulate(process, grid, n_paths=2, scheme=Scheme.EXACT, rng=np.random.default_rng(0))

    assert process.times_seen == [0.0, 0.5]
    np.testing.assert_array_equal(result.states[:, :, 0], np.tile([0.0, 0.5, 2.0], (2, 1)))


# spectra-scenario: stochastic-simulation-engine / Exact scheme for a process with no exact solution
def test_exact_scheme_for_a_process_with_no_exact_solution() -> None:
    process = SpyProcess()
    grid = TimeGrid.uniform(horizon=1.0, n_steps=3)

    with pytest.raises(ExactSolutionNotAvailableError):
        simulate(process, grid, n_paths=2, scheme=Scheme.EXACT, rng=np.random.default_rng(0))

    assert process.exact_calls == 0
    assert process.drift_calls == 0


# spectra-scenario: stochastic-simulation-engine / Invalid number of paths
def test_invalid_number_of_paths() -> None:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=3)

    with pytest.raises(InvalidParameterError):
        simulate(
            _noisy_process(), grid, n_paths=0, scheme=Scheme.EULER, rng=np.random.default_rng(0)
        )


def test_result_arrays_are_read_only() -> None:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=2)
    result = simulate(
        _noisy_process(), grid, n_paths=2, scheme=Scheme.EULER, rng=np.random.default_rng(0)
    )

    with pytest.raises(ValueError, match="read-only"):
        result.states[0, 0, 0] = 9.0
    with pytest.raises(ValueError, match="read-only"):
        result.prices[0, 0] = 9.0
