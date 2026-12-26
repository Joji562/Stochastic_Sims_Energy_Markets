import math

import numpy as np
import pytest

from stochastic_sims_energy_markets import models
from stochastic_sims_energy_markets.models.heston import HestonParams
from stochastic_sims_energy_markets.models.heston_jump import HestonJump
from stochastic_sims_energy_markets.models.jumps import (
    CompoundPoissonJumps,
    ExponentialJumpSizes,
    JumpSizes,
    NormalJumpSizes,
)
from stochastic_sims_energy_markets.models.mean_reverting_jump import (
    MeanRevertingJump,
    MeanRevertingJumpParams,
)
from stochastic_sims_energy_markets.simulation import (
    ExactSolutionNotAvailableError,
    FloatArray,
    InvalidParameterError,
    Scheme,
    TimeGrid,
    simulate,
)

MEAN_X_AT_ONE_YEAR = 4.074560  # mean_log_price(1.0) from the spec table
VARIANCE_X_AT_ONE_YEAR = 0.038040  # variance_log_price(1.0) from the spec table
EXPONENTIAL_MEAN_X_AT_ONE_YEAR = 4.161027  # exponential sizes table
EXPONENTIAL_VARIANCE_X_AT_ONE_YEAR = 0.061355  # exponential sizes table


def _params() -> MeanRevertingJumpParams:
    return MeanRevertingJumpParams(s0=50.0, kappa=2.0, alpha=4.0, sigma=0.3)


def _jumps(*, intensity: float = 2.0, sizes: JumpSizes | None = None) -> CompoundPoissonJumps:
    if sizes is None:
        sizes = NormalJumpSizes(mean=0.1, std=0.15)
    return CompoundPoissonJumps(intensity=intensity, sizes=sizes)


def _model(*, intensity: float = 2.0, sizes: JumpSizes | None = None) -> MeanRevertingJump:
    return MeanRevertingJump(_params(), jumps=_jumps(intensity=intensity, sizes=sizes))


# spectra-scenario: mean-reverting-jump-model / Invalid parameters
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("s0", 0.0),
        ("kappa", 0.0),
        ("sigma", -0.1),
        ("alpha", float("nan")),
        ("kappa", float("inf")),
    ],
)
def test_invalid_parameters(field: str, value: float) -> None:
    values = {"s0": 50.0, "kappa": 2.0, "alpha": 4.0, "sigma": 0.3, field: value}

    with pytest.raises(InvalidParameterError, match=field):
        MeanRevertingJumpParams(
            s0=values["s0"], kappa=values["kappa"], alpha=values["alpha"], sigma=values["sigma"]
        )


# spectra-scenario: mean-reverting-jump-model / Model definition
def test_model_definition() -> None:
    model = _model()
    state = np.array([[3.0]])

    assert model.params == _params()
    assert model.jumps == _jumps()
    assert (model.n_factors, model.n_brownian) == (1, 1)
    assert model.has_exact_solution is False
    assert model.has_jumps is True
    np.testing.assert_allclose(model.initial_state(), [math.log(50.0)], rtol=1e-15)
    np.testing.assert_allclose(model.drift(state, t=0.0), [[2.0]], atol=1e-12)
    np.testing.assert_allclose(model.diffusion(state, t=0.0), [[[0.3]]], atol=1e-15)
    np.testing.assert_allclose(model.price(np.array([[math.log(50.0)]])), [50.0])


# spectra-scenario: mean-reverting-jump-model / Jumps come from the jump part
def test_jumps_come_from_the_jump_part() -> None:
    model = _model(sizes=NormalJumpSizes(mean=0.1, std=0.0))

    jumps = model.jump_increment(np.zeros((10_000, 1)), t=0.0, dt=1.0, rng=np.random.default_rng(6))
    counts = jumps[:, 0] / 0.1

    assert jumps.shape == (10_000, 1)
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-9)
    assert counts.min() > -1e-9
    assert np.count_nonzero(np.round(counts)) > 0


# spectra-scenario: mean-reverting-jump-model / No jumps with zero intensity
def test_no_jumps_with_zero_intensity() -> None:
    jumps = _model(intensity=0.0).jump_increment(
        np.zeros((1000, 1)), t=0.0, dt=1.0, rng=np.random.default_rng(5)
    )

    np.testing.assert_array_equal(jumps, np.zeros((1000, 1)))


# spectra-scenario: mean-reverting-jump-model / Large exponential jumps are accepted
def test_large_exponential_jumps_are_accepted() -> None:
    model = _model(sizes=ExponentialJumpSizes(mean=1.5))

    assert model.jumps.sizes.exp_moment == math.inf


# spectra-scenario: mean-reverting-jump-model / Exact scheme is refused
def test_exact_scheme_is_refused() -> None:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=4)

    with pytest.raises(ExactSolutionNotAvailableError):
        simulate(_model(), grid, n_paths=10, scheme=Scheme.EXACT, rng=np.random.default_rng(1))


# spectra-scenario: mean-reverting-jump-model / Known moment values
# spectra-scenario: mean-reverting-jump-model / Known moment values / three times
@pytest.mark.parametrize(
    ("t", "expected"),
    [(0.0, (3.912023, 0.0)), (1.0, (4.074560, 0.038040)), (10.0, (4.1, 0.03875))],
)
def test_known_moment_values(t: float, expected: tuple[float, float]) -> None:
    model = _model()

    values = (model.mean_log_price(t), model.variance_log_price(t))

    assert values == pytest.approx(expected, abs=5e-7)


# spectra-scenario: mean-reverting-jump-model / Moments with exponential sizes
# spectra-scenario: mean-reverting-jump-model / Moments with exponential sizes / exponential sizes
@pytest.mark.parametrize(
    ("t", "expected"),
    [(1.0, (4.161027, 0.061355)), (10.0, (4.2, 0.0625))],
)
def test_moments_with_exponential_sizes(t: float, expected: tuple[float, float]) -> None:
    model = _model(sizes=ExponentialJumpSizes(mean=0.2))

    values = (model.mean_log_price(t), model.variance_log_price(t))

    assert values == pytest.approx(expected, abs=5e-7)


# spectra-scenario: mean-reverting-jump-model / Same moments as HestonJump
def test_same_moments_as_heston_jump() -> None:
    heston_params = HestonParams(
        s0=50.0, v0=0.09, kappa_x=2.0, alpha=4.0, kappa_v=3.0, theta=0.09, sigma_v=1e-8, rho=0.0
    )
    heston_jump = HestonJump(heston_params, jumps=_jumps())
    model = _model()

    for t in (0.5, 1.0, 10.0):
        assert model.mean_log_price(t) == pytest.approx(heston_jump.mean_log_price(t), abs=1e-12)
        assert model.variance_log_price(t) == pytest.approx(
            heston_jump.variance_log_price(t), abs=1e-12
        )


# spectra-scenario: mean-reverting-jump-model / Invalid time is rejected
@pytest.mark.parametrize("t", [-1.0, float("nan")])
def test_invalid_time_is_rejected(t: float) -> None:
    model = _model()

    for moment in (model.mean_log_price, model.variance_log_price):
        with pytest.raises(InvalidParameterError, match="t must be"):
            moment(t)


def _final_log_prices(model: MeanRevertingJump, *, seed: int) -> FloatArray:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=250)
    rng = np.random.default_rng(seed)
    return simulate(model, grid, n_paths=50_000, scheme=Scheme.EULER, rng=rng).states[:, -1, 0]


def _assert_within_4_standard_errors(sample: float, expected: float, standard_error: float) -> None:
    assert abs(sample - expected) <= 4.0 * standard_error


def _assert_mean_and_variance(values: FloatArray, *, mean: float, variance: float) -> None:
    n = values.size
    sample_variance = float(values.var(ddof=1))
    fourth_moment = float(np.mean((values - values.mean()) ** 4))
    variance_standard_error = math.sqrt((fourth_moment - sample_variance**2) / n)
    _assert_within_4_standard_errors(float(values.mean()), mean, math.sqrt(sample_variance / n))
    _assert_within_4_standard_errors(sample_variance, variance, variance_standard_error)


# spectra-scenario: mean-reverting-jump-model / Euler agrees with the moments
def test_euler_agrees_with_the_moments() -> None:
    final = _final_log_prices(_model(), seed=20261226)

    _assert_mean_and_variance(final, mean=MEAN_X_AT_ONE_YEAR, variance=VARIANCE_X_AT_ONE_YEAR)


# spectra-scenario: mean-reverting-jump-model / Euler with exponential jumps
def test_euler_with_exponential_jumps() -> None:
    final = _final_log_prices(_model(sizes=ExponentialJumpSizes(mean=0.2)), seed=20261227)

    _assert_mean_and_variance(
        final, mean=EXPONENTIAL_MEAN_X_AT_ONE_YEAR, variance=EXPONENTIAL_VARIANCE_X_AT_ONE_YEAR
    )


def test_model_is_exported_from_the_models_package() -> None:
    assert models.MeanRevertingJump is MeanRevertingJump
    assert models.MeanRevertingJumpParams is MeanRevertingJumpParams
