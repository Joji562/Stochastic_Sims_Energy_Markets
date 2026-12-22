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
PRICED_MEAN_AT_ONE_YEAR = 3.867041  # mean_log_price(1.0), priced parameters, spec table


def _params() -> SchwartzOneFactorParams:
    return SchwartzOneFactorParams(s0=50.0, kappa=2.0, mu=4.0, sigma=0.4)


# spectra-scenario: schwartz-one-factor-model / Valid parameters
def test_valid_parameters() -> None:
    assert _params().alpha == pytest.approx(3.96, abs=1e-12)
    assert _params().lambda_x == 0.0
    assert _params().alpha_star == pytest.approx(3.96, abs=5e-13)


def _priced_params() -> SchwartzOneFactorParams:
    return dataclasses.replace(_params(), lambda_x=0.2)


# spectra-scenario: schwartz-one-factor-model / Valid parameters with a market price of risk
@pytest.mark.parametrize(
    ("lambda_x", "alpha_star"),
    [pytest.param(0.2, 3.86, id="priced parameters"), pytest.param(-0.3, 4.11, id="negative")],
)
def test_valid_parameters_with_a_market_price_of_risk(lambda_x: float, alpha_star: float) -> None:
    params = dataclasses.replace(_params(), lambda_x=lambda_x)

    assert params.lambda_x == lambda_x
    assert params.alpha == pytest.approx(3.96, abs=1e-12)
    assert params.alpha_star == pytest.approx(alpha_star, abs=5e-13)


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
        pytest.param("lambda_x", float("nan"), id="lambda_x not finite"),
        pytest.param("lambda_x", float("-inf"), id="lambda_x minus infinity"),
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


# spectra-scenario: schwartz-one-factor-model / Drift with a market price of risk
def test_drift_with_a_market_price_of_risk() -> None:
    model = SchwartzOneFactor(_priced_params())
    state = np.array([[3.0], [4.0]])

    np.testing.assert_allclose(model.drift(state, t=0.0), [[1.72], [-0.28]], atol=5e-13)
    np.testing.assert_array_equal(model.diffusion(state, t=0.0), [[[0.4]], [[0.4]]])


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


# spectra-scenario: schwartz-one-factor-model / Known moment values
# spectra-scenario: schwartz-one-factor-model / Known moment values / moments at three times
@pytest.mark.parametrize(
    ("t", "mean", "variance"),
    [(0.0, 3.912023, 0.0), (1.0, 3.867041, 0.039267), (10.0, 3.860000, 0.040000)],
)
def test_known_moment_values_with_a_market_price_of_risk(
    t: float, mean: float, variance: float
) -> None:
    model = SchwartzOneFactor(_priced_params())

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


def _final_log_prices(
    *, scheme: Scheme, n_steps: int, n_paths: int, model: SchwartzOneFactor | None = None
) -> FloatArray:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=n_steps)
    result = simulate(
        model or _model(), grid, n_paths=n_paths, scheme=scheme, rng=np.random.default_rng(n_steps)
    )
    return result.states[:, -1, 0]


def _assert_moments_at_one_year(log_prices: FloatArray, *, mean: float = MEAN_AT_ONE_YEAR) -> None:
    n_paths = log_prices.size
    standard_error_of_mean = math.sqrt(VARIANCE_AT_ONE_YEAR / n_paths)
    standard_error_of_variance = VARIANCE_AT_ONE_YEAR * math.sqrt(2.0 / (n_paths - 1))
    assert abs(float(log_prices.mean()) - mean) < 4 * standard_error_of_mean
    variance = float(log_prices.var(ddof=1))
    assert abs(variance - VARIANCE_AT_ONE_YEAR) < 4 * standard_error_of_variance


# spectra-scenario: schwartz-one-factor-model / Exact simulation agrees with the closed-form moments
def test_exact_simulation_agrees_with_the_closed_form_moments() -> None:
    _assert_moments_at_one_year(_final_log_prices(scheme=Scheme.EXACT, n_steps=12, n_paths=100_000))


# spectra-scenario: schwartz-one-factor-model / One large exact step is correct
def test_one_large_exact_step_is_correct() -> None:
    _assert_moments_at_one_year(_final_log_prices(scheme=Scheme.EXACT, n_steps=1, n_paths=100_000))


# spectra-scenario: schwartz-one-factor-model / Exact simulation with a market price of risk
def test_exact_simulation_with_a_market_price_of_risk() -> None:
    model = SchwartzOneFactor(_priced_params())
    log_prices = _final_log_prices(scheme=Scheme.EXACT, n_steps=1, n_paths=100_000, model=model)
    _assert_moments_at_one_year(log_prices, mean=PRICED_MEAN_AT_ONE_YEAR)


# spectra-scenario: schwartz-one-factor-model / Euler with small steps agrees with the moments
def test_euler_with_small_steps_agrees_with_the_moments() -> None:
    _assert_moments_at_one_year(_final_log_prices(scheme=Scheme.EULER, n_steps=250, n_paths=50_000))


LOG_50 = math.log(50.0)


# spectra-scenario: schwartz-one-factor-futures-pricing / Known futures prices
# spectra-scenario: schwartz-one-factor-futures-pricing / Known futures prices / three maturities
@pytest.mark.parametrize(
    ("tau", "valid", "priced"),
    [(0.0, 50.0, 50.0), (1.0, 53.151201, 48.748491), (10.0, 53.517034, 48.424215)],
)
def test_known_one_factor_futures_prices(tau: float, valid: float, priced: float) -> None:
    state = np.array([[LOG_50]])

    np.testing.assert_allclose(_model().futures_price(state, tau=tau), [valid], atol=5e-7)
    np.testing.assert_allclose(
        SchwartzOneFactor(_priced_params()).futures_price(state, tau=tau), [priced], atol=5e-7
    )


# spectra-scenario: schwartz-one-factor-futures-pricing / One futures price for each path
def test_one_one_factor_futures_price_for_each_path() -> None:
    prices = SchwartzOneFactor(_priced_params()).futures_price(np.array([[3.0], [4.5]]), tau=1.0)

    assert prices.shape == (2,)
    np.testing.assert_allclose(prices, [43.088035, 52.786120], atol=5e-7)


# spectra-scenario: schwartz-one-factor-futures-pricing / Futures price at tau 0 is the spot price
def test_one_factor_futures_price_at_maturity_is_the_spot_price() -> None:
    model = SchwartzOneFactor(_priced_params())
    state = np.array([[3.0], [LOG_50], [4.5]])

    np.testing.assert_allclose(model.futures_price(state, tau=0.0), model.price(state), rtol=1e-12)


# spectra-scenario: schwartz-one-factor-futures-pricing / Futures price agrees with the moments
@pytest.mark.parametrize("tau", [0.5, 1.0, 10.0])
def test_one_factor_futures_price_agrees_with_log_normal_moments(tau: float) -> None:
    model = SchwartzOneFactor(_priced_params())
    expected = math.exp(model.mean_log_price(tau) + model.variance_log_price(tau) / 2.0)

    np.testing.assert_allclose(
        model.futures_price(np.array([[LOG_50]]), tau=tau), [expected], rtol=1e-12
    )


# spectra-scenario: schwartz-one-factor-futures-pricing / Invalid maturity is rejected
@pytest.mark.parametrize("tau", [-1.0, float("nan"), float("inf")])
def test_invalid_one_factor_maturity_is_rejected(tau: float) -> None:
    with pytest.raises(InvalidParameterError, match="tau"):
        _model().futures_price(np.array([[LOG_50]]), tau=tau)


# spectra-scenario: schwartz-one-factor-futures-pricing / Simulation agrees with the futures price
def test_simulation_agrees_with_the_futures_price() -> None:
    model = SchwartzOneFactor(_priced_params())
    log_prices = _final_log_prices(scheme=Scheme.EXACT, n_steps=12, n_paths=100_000, model=model)
    spot_prices = np.exp(log_prices)
    standard_error = float(spot_prices.std(ddof=1)) / math.sqrt(spot_prices.size)

    assert abs(float(spot_prices.mean()) - 48.748491) < 4 * standard_error
    np.testing.assert_allclose(
        model.futures_price(np.array([[LOG_50]]), tau=1.0), [48.748491], atol=5e-7
    )
