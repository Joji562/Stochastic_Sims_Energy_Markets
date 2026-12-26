import dataclasses
import math

import numpy as np
import pytest

from stochastic_sims_energy_markets import models
from stochastic_sims_energy_markets.models.jumps import (
    CompoundPoissonJumps,
    ExponentialJumpSizes,
    JumpSizes,
    NormalJumpSizes,
)
from stochastic_sims_energy_markets.models.merton import Merton, MertonParams
from stochastic_sims_energy_markets.simulation import (
    FloatArray,
    InvalidParameterError,
    Scheme,
    TimeGrid,
    simulate,
)

MEAN_X_AT_ONE_YEAR = 3.881674  # mean_log_price(1.0) from the spec table
VARIANCE_X_AT_ONE_YEAR = 0.155  # variance_log_price(1.0) from the spec table
MEAN_PRICE_AT_ONE_YEAR = 52.563555  # mean_price(1.0) from the spec table


def _params() -> MertonParams:
    return MertonParams(s0=50.0, mu=0.05, sigma=0.3)


def _jumps(*, intensity: float = 2.0, sizes: JumpSizes | None = None) -> CompoundPoissonJumps:
    if sizes is None:
        sizes = NormalJumpSizes(mean=0.1, std=0.15)
    return CompoundPoissonJumps(intensity=intensity, sizes=sizes)


# spectra-scenario: merton-jump-diffusion-model / Valid parameters
@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({}, id="base parameters"),
        pytest.param({"mu": -0.1}, id="negative mu"),
    ],
)
def test_valid_parameters(changes: dict[str, float]) -> None:
    params = dataclasses.replace(_params(), **changes)

    assert (params.s0, params.sigma) == (50.0, 0.3)
    assert params.mu == changes.get("mu", 0.05)


# spectra-scenario: merton-jump-diffusion-model / Invalid parameters
# spectra-scenario: merton-jump-diffusion-model / Invalid parameters / bad fields
@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("s0", 0.0, id="s0 not more than 0"),
        pytest.param("sigma", 0.0, id="sigma not more than 0"),
        pytest.param("mu", float("nan"), id="mu not finite"),
        pytest.param("s0", float("inf"), id="s0 not finite"),
    ],
)
def test_invalid_parameters(field: str, value: float) -> None:
    with pytest.raises(InvalidParameterError, match=field):
        dataclasses.replace(_params(), **{field: value})


def _model(*, intensity: float = 2.0, sizes: JumpSizes | None = None) -> Merton:
    return Merton(_params(), jumps=_jumps(intensity=intensity, sizes=sizes))


# spectra-scenario: merton-jump-diffusion-model / Model definition
def test_model_definition() -> None:
    model = _model()
    state = np.array([[3.0], [4.0]])

    assert model.params == _params()
    assert model.jumps == _jumps()
    assert (model.n_factors, model.n_brownian) == (1, 1)
    assert model.has_exact_solution is True
    assert model.has_jumps is True
    np.testing.assert_allclose(model.initial_state(), [math.log(50.0)], rtol=1e-15)
    np.testing.assert_allclose(model.drift(state, t=0.0), [[-0.230348581]] * 2, atol=5e-10)
    np.testing.assert_array_equal(model.diffusion(state, t=0.0), [[[0.3]], [[0.3]]])
    np.testing.assert_allclose(model.price(np.array([[math.log(50.0)]])), [50.0])


# spectra-scenario: merton-jump-diffusion-model / Infinite exp moment is rejected
@pytest.mark.parametrize(
    "sizes",
    [
        pytest.param(ExponentialJumpSizes(mean=1.0), id="exponential mean 1"),
        pytest.param(NormalJumpSizes(mean=710.0, std=0.0), id="normal exponent overflows"),
        pytest.param(NormalJumpSizes(mean=0.0, std=1e160), id="normal std squared overflows"),
    ],
)
def test_infinite_exp_moment_is_rejected(sizes: JumpSizes) -> None:
    with pytest.raises(InvalidParameterError, match="E\\[e\\^J\\]"):
        Merton(_params(), jumps=_jumps(sizes=sizes))


def test_exponential_jump_sizes_set_the_compensator() -> None:
    # mu - sigma^2 / 2 - intensity (E[e^J] - 1) = 0.05 - 0.045 - 2.0 * 0.25
    model = _model(sizes=ExponentialJumpSizes(mean=0.2))

    np.testing.assert_allclose(model.drift(np.zeros((1, 1)), t=0.0), [[-0.495]], atol=1e-12)


# spectra-scenario: merton-jump-diffusion-model / No jumps with zero intensity
def test_no_jumps_with_zero_intensity() -> None:
    jumps = _model(intensity=0.0).jump_increment(
        np.zeros((1000, 1)), t=0.0, dt=1.0, rng=np.random.default_rng(5)
    )

    np.testing.assert_array_equal(jumps, np.zeros((1000, 1)))


# spectra-scenario: merton-jump-diffusion-model / Fixed jump size with zero jump_std
def test_fixed_jump_size_with_zero_jump_std() -> None:
    jumps = _model(sizes=NormalJumpSizes(mean=0.1, std=0.0)).jump_increment(
        np.zeros((10_000, 1)), t=0.0, dt=1.0, rng=np.random.default_rng(6)
    )
    counts = jumps[:, 0] / 0.1

    assert jumps.shape == (10_000, 1)
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-9)
    assert counts.min() > -1e-9
    assert np.count_nonzero(np.round(counts)) > 0


def test_jump_increment_has_the_compound_poisson_moments() -> None:
    # Mean lambda dt m = 0.1, variance lambda dt (m^2 + delta^2) = 0.0325 for dt = 0.5
    n_paths = 200_000
    jumps = _model().jump_increment(
        np.zeros((n_paths, 1)), t=0.0, dt=0.5, rng=np.random.default_rng(8)
    )[:, 0]

    assert abs(jumps.mean() - 0.1) <= 4.0 * math.sqrt(0.0325 / n_paths)
    assert jumps.var(ddof=1) == pytest.approx(0.0325, rel=0.03)


# spectra-scenario: merton-jump-diffusion-model / Known moment values
# spectra-scenario: merton-jump-diffusion-model / Known moment values / three times
@pytest.mark.parametrize(
    ("t", "expected"),
    [
        (0.0, (3.912023, 0.0, 50.0)),
        (1.0, (3.881674, 0.155, 52.563555)),
        (10.0, (3.608537, 1.55, 82.436064)),
    ],
)
def test_known_moment_values(t: float, expected: tuple[float, float, float]) -> None:
    model = _model()
    values = (model.mean_log_price(t), model.variance_log_price(t), model.mean_price(t))

    assert values == pytest.approx(expected, abs=5e-7)


# spectra-scenario: merton-jump-diffusion-model / Invalid time is rejected
@pytest.mark.parametrize("t", [-1.0, float("nan"), float("inf")])
def test_invalid_time_is_rejected(t: float) -> None:
    model = _model()

    for moment in (model.mean_log_price, model.variance_log_price, model.mean_price):
        with pytest.raises(InvalidParameterError, match="t must be"):
            moment(t)


def _final_log_prices(*, scheme: Scheme, n_steps: int, n_paths: int, seed: int) -> FloatArray:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=n_steps)
    result = simulate(
        _model(), grid, n_paths=n_paths, scheme=scheme, rng=np.random.default_rng(seed)
    )
    return result.states[:, -1, 0]


def _assert_within_4_standard_errors(sample: float, expected: float, standard_error: float) -> None:
    assert abs(sample - expected) <= 4.0 * standard_error


def _assert_moments_at_one_year(log_prices: FloatArray) -> None:
    n = log_prices.size
    sample_variance = float(log_prices.var(ddof=1))
    fourth_moment = float(np.mean((log_prices - log_prices.mean()) ** 4))
    prices = np.exp(log_prices)
    _assert_within_4_standard_errors(
        float(log_prices.mean()), MEAN_X_AT_ONE_YEAR, math.sqrt(sample_variance / n)
    )
    _assert_within_4_standard_errors(
        sample_variance, VARIANCE_X_AT_ONE_YEAR, math.sqrt((fourth_moment - sample_variance**2) / n)
    )
    _assert_within_4_standard_errors(
        float(prices.mean()), MEAN_PRICE_AT_ONE_YEAR, float(prices.std(ddof=1)) / math.sqrt(n)
    )


# spectra-scenario: merton-jump-diffusion-model / One large exact step is correct
def test_one_large_exact_step_is_correct() -> None:
    log_prices = _final_log_prices(scheme=Scheme.EXACT, n_steps=1, n_paths=100_000, seed=11)
    _assert_moments_at_one_year(log_prices)


# spectra-scenario: merton-jump-diffusion-model / Euler agrees with the moments
def test_euler_agrees_with_the_moments() -> None:
    log_prices = _final_log_prices(scheme=Scheme.EULER, n_steps=250, n_paths=50_000, seed=12)
    _assert_moments_at_one_year(log_prices)


def test_model_is_exported_from_the_models_package() -> None:
    assert models.Merton is Merton
    assert models.MertonParams is MertonParams
