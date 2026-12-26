import numpy as np
import pytest

from stochastic_sims_energy_markets.simulation.errors import ExactSolutionNotAvailableError
from tests.simulation.fakes import JumpProcess, LinearProcess, ZeroProcess


# spectra-scenario: stochastic-simulation-engine / Default exact step raises an error
def test_default_exact_step_raises_an_error() -> None:
    process = ZeroProcess(n_factors=1)

    with pytest.raises(ExactSolutionNotAvailableError, match="ZeroProcess"):
        process.exact_advance(np.zeros((3, 1)), t=0.0, dt=0.1, rng=np.random.default_rng(0))


# spectra-scenario: stochastic-simulation-engine / Default properties
def test_default_properties() -> None:
    process = ZeroProcess(n_factors=2)

    assert process.n_brownian == 2
    assert process.has_exact_solution is False
    assert process.has_jumps is False


# spectra-scenario: stochastic-simulation-engine / Default jump increment is zero
def test_default_jump_increment_is_zero() -> None:
    rng = np.random.default_rng(3)

    jumps = ZeroProcess(n_factors=2).jump_increment(np.ones((3, 2)), t=0.0, dt=0.5, rng=rng)

    np.testing.assert_array_equal(jumps, np.zeros((3, 2)))
    assert rng.random() == np.random.default_rng(3).random()


# spectra-scenario: stochastic-simulation-engine / Deterministic process
# spectra-scenario: stochastic-simulation-engine / Deterministic process / constant drift
def test_euler_step_of_a_deterministic_process() -> None:
    process = LinearProcess(x0=np.array([0.0]), drift=np.array([2.0]), diffusion=np.array([[0.0]]))
    state = np.array([[1.0], [3.0]])

    new_state = process.euler_advance(state, t=0.0, dt=0.5, rng=np.random.default_rng(0))

    np.testing.assert_array_equal(new_state, [[2.0], [4.0]])


# spectra-scenario: stochastic-simulation-engine / Diffusion matrix scales the Brownian increments
def test_diffusion_matrix_multiplies_the_brownian_increments() -> None:
    process = LinearProcess(x0=np.zeros(2), drift=np.zeros(2), diffusion=np.array([[1.0], [2.0]]))
    state = np.zeros((1000, 2))

    change = process.euler_advance(state, t=0.0, dt=0.25, rng=np.random.default_rng(1)) - state

    assert np.all(change[:, 0] != 0.0)
    np.testing.assert_array_equal(change[:, 1], 2.0 * change[:, 0])


def test_euler_noise_has_variance_dt() -> None:
    n_paths = 100_000
    dt = 0.25
    process = LinearProcess(x0=np.zeros(1), drift=np.zeros(1), diffusion=np.array([[1.0]]))

    change = process.euler_advance(
        np.zeros((n_paths, 1)), t=0.0, dt=dt, rng=np.random.default_rng(2)
    )

    standard_error_of_mean = np.sqrt(dt / n_paths)
    standard_error_of_variance = dt * np.sqrt(2.0 / (n_paths - 1))
    assert abs(change.mean()) < 4 * standard_error_of_mean
    assert abs(change.var(ddof=1) - dt) < 4 * standard_error_of_variance


# spectra-scenario: stochastic-simulation-engine / Jump increment is added
def test_jump_increment_is_added() -> None:
    process = JumpProcess(drift=2.0)
    state = np.array([[1.0], [3.0]])

    new_state = process.euler_advance(state, t=0.0, dt=0.5, rng=np.random.default_rng(0))

    np.testing.assert_array_equal(new_state, [[2.25], [4.25]])
    assert process.jump_dts == [0.5]


# spectra-scenario: stochastic-simulation-engine / No extra random numbers without jumps
def test_no_extra_random_numbers_without_jumps() -> None:
    process = LinearProcess(x0=np.zeros(2), drift=np.zeros(2), diffusion=np.eye(2))
    rng = np.random.default_rng(4)
    reference = np.random.default_rng(4)

    process.euler_advance(np.zeros((4, 2)), t=0.0, dt=0.1, rng=rng)
    reference.standard_normal((4, 2))

    assert rng.random() == reference.random()
