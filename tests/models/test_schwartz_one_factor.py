import dataclasses
import math

import numpy as np
import pytest

from stochastic_sims_energy_markets.models.schwartz_one_factor import (
    SchwartzOneFactor,
    SchwartzOneFactorParams,
)
from stochastic_sims_energy_markets.simulation import (
    FloatArray,
    InvalidParameterError,
    Scheme,
    TimeGrid,
    simulate,
)

MEAN_AT_ONE_YEAR = 3.953507  # mean_log_price(1.0) from the spec table
VARIANCE_AT_ONE_YEAR = 0.039267  # variance_log_price(1.0) from the spec table


def _params() -> SchwartzOneFactorParams:
    return SchwartzOneFactorParams(s0=50.0, kappa=2.0, mu=4.0, sigma=0.4)


# spectra-scenario: schwartz-one-factor-model / Valid parameters
def test_valid_parameters() -> None:
    assert _params().alpha == pytest.approx(3.96, abs=1e-12)


# spectra-scenario: schwartz-one-factor-model / Invalid parameters are rejected
# spectra-scenario: schwartz-one-factor-model / Invalid parameters are rejected / invalid parameters
@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("s0", 0.0, id="s0 not more than 0"),
        pytest.param("kappa", -1.0, id="kappa not more than 0"),
        pytest.param("sigma", 0.0, id="sigma not more than 0"),
        pytest.param("mu", float("inf"), id="mu not finite"),
        pytest.param("sigma", float("nan"), id="sigma not finite"),
    ],
)
def test_invalid_parameters_are_rejected(field: str, value: float) -> None:
    with pytest.raises(InvalidParameterError, match=field):
        dataclasses.replace(_params(), **{field: value})


def _model() -> SchwartzOneFactor:
    return SchwartzOneFactor(_params())


# spectra-scenario: schwartz-one-factor-model / Model definition
def test_model_definition() -> None:
    model = _model()

    assert model.n_factors == 1
    assert model.has_exact_solution is True
    np.testing.assert_allclose(model.initial_state(), [math.log(50.0)])
    np.testing.assert_allclose(model.drift(np.array([[3.0]]), t=0.0), [[1.92]])
    np.testing.assert_array_equal(model.diffusion(np.array([[3.0]]), t=0.0), [[[0.4]]])
    np.testing.assert_allclose(model.price(np.array([[math.log(50.0)]])), [50.0])


def test_drift_and_diffusion_have_one_row_for_each_path() -> None:
    model = _model()
    state = np.array([[3.0], [4.0], [5.0]])

    np.testing.assert_allclose(model.drift(state, t=0.0), [[1.92], [-0.08], [-2.08]])
    np.testing.assert_array_equal(model.diffusion(state, t=0.0), np.full((3, 1, 1), 0.4))


# spectra-scenario: schwartz-one-factor-model / Known moment values
# spectra-scenario: schwartz-one-factor-model / Known moment values / moments at three times
@pytest.mark.parametrize(
    ("t", "mean", "variance"),
    [(0.0, 3.912023, 0.0), (1.0, 3.953507, 0.039267), (10.0, 3.960000, 0.040000)],
)
def test_known_moment_values(t: float, mean: float, variance: float) -> None:
    model = _model()

    assert model.mean_log_price(t) == pytest.approx(mean, abs=5e-7)
    assert model.variance_log_price(t) == pytest.approx(variance, abs=5e-7)


def test_variance_is_accurate_at_a_very_small_time() -> None:
    t = 1e-12
    taylor_value = 0.4**2 * t * (1.0 - 2.0 * t)  # sigma^2 t (1 - kappa t), kappa = 2

    assert _model().variance_log_price(t) == pytest.approx(taylor_value, rel=1e-9, abs=0.0)


# spectra-scenario: schwartz-one-factor-model / Invalid time is rejected
@pytest.mark.parametrize("t", [-1.0, float("nan"), float("inf")])
def test_invalid_time_is_rejected(t: float) -> None:
    model = _model()

    with pytest.raises(InvalidParameterError):
        model.mean_log_price(t)
    with pytest.raises(InvalidParameterError):
        model.variance_log_price(t)


def _final_log_prices(*, scheme: Scheme, n_steps: int, n_paths: int) -> FloatArray:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=n_steps)
    result = simulate(
        _model(), grid, n_paths=n_paths, scheme=scheme, rng=np.random.default_rng(n_steps)
    )
    return result.states[:, -1, 0]


def _assert_moments_at_one_year(log_prices: FloatArray) -> None:
    n_paths = log_prices.size
    standard_error_of_mean = math.sqrt(VARIANCE_AT_ONE_YEAR / n_paths)
    standard_error_of_variance = VARIANCE_AT_ONE_YEAR * math.sqrt(2.0 / (n_paths - 1))
    assert abs(float(log_prices.mean()) - MEAN_AT_ONE_YEAR) < 4 * standard_error_of_mean
    variance = float(log_prices.var(ddof=1))
    assert abs(variance - VARIANCE_AT_ONE_YEAR) < 4 * standard_error_of_variance


# spectra-scenario: schwartz-one-factor-model / Exact simulation agrees with the closed-form moments
def test_exact_simulation_agrees_with_the_closed_form_moments() -> None:
    _assert_moments_at_one_year(_final_log_prices(scheme=Scheme.EXACT, n_steps=12, n_paths=100_000))


# spectra-scenario: schwartz-one-factor-model / One large exact step is correct
def test_one_large_exact_step_is_correct() -> None:
    _assert_moments_at_one_year(_final_log_prices(scheme=Scheme.EXACT, n_steps=1, n_paths=100_000))


# spectra-scenario: schwartz-one-factor-model / Euler with small steps agrees with the moments
def test_euler_with_small_steps_agrees_with_the_moments() -> None:
    _assert_moments_at_one_year(_final_log_prices(scheme=Scheme.EULER, n_steps=250, n_paths=50_000))
