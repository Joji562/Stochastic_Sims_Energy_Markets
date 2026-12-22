import dataclasses
import math

import numpy as np
import pytest

from stochastic_sims_energy_markets import models
from stochastic_sims_energy_markets.models.schwartz_smith import SchwartzSmith, SchwartzSmithParams
from stochastic_sims_energy_markets.simulation import (
    FloatArray,
    InvalidParameterError,
    Scheme,
    TimeGrid,
    simulate,
)

MEAN_AT_ONE_YEAR = 4.074626  # mean_log_price(1.0) from the spec table
VARIANCE_AT_ONE_YEAR = 0.064990  # variance_log_price(1.0) from the spec table
VAR_CHI_AT_ONE_YEAR = 0.028506  # from the spec table "at t = 1"
VAR_XI_AT_ONE_YEAR = 0.022500  # from the spec table "at t = 1"
COV_AT_ONE_YEAR = 0.006992  # from the spec table "at t = 1"
PRICED_MEAN_AT_ONE_YEAR = 4.012835  # mean_log_price(1.0), priced parameters, spec table
PRICED_CHI_MEAN_AT_ONE_YEAR = -0.007165  # from the spec scenario with risk premiums
PRICED_XI_MEAN_AT_ONE_YEAR = 4.020000  # from the spec scenario with risk premiums


def _params() -> SchwartzSmithParams:
    return SchwartzSmithParams(
        chi0=0.2, xi0=4.0, kappa=1.5, sigma_chi=0.3, mu_xi=0.03, sigma_xi=0.15, rho=0.3
    )


# spectra-scenario: schwartz-smith-two-factor-model / Valid parameters
def test_valid_parameters() -> None:
    params = _params()

    assert (params.chi0, params.xi0, params.kappa) == (0.2, 4.0, 1.5)
    assert (params.sigma_chi, params.mu_xi, params.sigma_xi, params.rho) == (0.3, 0.03, 0.15, 0.3)
    assert (params.lambda_chi, params.lambda_xi) == (0.0, 0.0)


def _priced_params() -> SchwartzSmithParams:
    return dataclasses.replace(_params(), lambda_chi=0.1, lambda_xi=0.01)


# spectra-scenario: schwartz-smith-two-factor-model / Valid parameters with risk premiums
@pytest.mark.parametrize(
    ("lambda_chi", "lambda_xi"),
    [pytest.param(0.1, 0.01, id="priced parameters"), pytest.param(-0.2, -0.05, id="negative")],
)
def test_valid_parameters_with_risk_premiums(lambda_chi: float, lambda_xi: float) -> None:
    params = dataclasses.replace(_params(), lambda_chi=lambda_chi, lambda_xi=lambda_xi)

    assert (params.lambda_chi, params.lambda_xi) == (lambda_chi, lambda_xi)


# spectra-scenario: schwartz-smith-two-factor-model / Invalid parameters are rejected
# spectra-scenario: schwartz-smith-two-factor-model / Invalid parameters are rejected / bad values
@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("kappa", 0.0, id="kappa not more than 0"),
        pytest.param("sigma_chi", -0.1, id="sigma_chi not more than 0"),
        pytest.param("sigma_xi", 0.0, id="sigma_xi not more than 0"),
        pytest.param("rho", 1.0, id="rho equal to 1"),
        pytest.param("rho", -1.0, id="rho equal to -1"),
        pytest.param("chi0", float("nan"), id="chi0 not finite"),
        pytest.param("mu_xi", float("inf"), id="mu_xi not finite"),
        pytest.param("lambda_chi", float("nan"), id="lambda_chi not finite"),
        pytest.param("lambda_xi", float("-inf"), id="lambda_xi not finite"),
    ],
)
def test_invalid_parameters_are_rejected(field: str, value: float) -> None:
    with pytest.raises(InvalidParameterError, match=field):
        dataclasses.replace(_params(), **{field: value})


def test_rho_just_inside_the_limits_is_accepted() -> None:
    dataclasses.replace(_params(), rho=0.999)
    dataclasses.replace(_params(), rho=-0.999)


def _model() -> SchwartzSmith:
    return SchwartzSmith(_params())


# spectra-scenario: schwartz-smith-two-factor-model / Model definition
def test_model_definition() -> None:
    model = _model()

    assert model.params == _params()
    assert model.n_factors == 2
    assert model.n_brownian == 2
    assert model.has_exact_solution is True
    np.testing.assert_array_equal(model.initial_state(), [0.2, 4.0])
    np.testing.assert_allclose(model.drift(np.array([[0.2, 4.0]]), t=0.0), [[-0.3, 0.03]])
    np.testing.assert_allclose(
        model.diffusion(np.array([[0.2, 4.0]]), t=0.0),
        [[[0.3, 0.0], [0.045, 0.143091]]],
        atol=5e-7,
    )
    np.testing.assert_allclose(model.price(np.array([[0.2, 4.0]])), [66.686331], atol=5e-7)


# spectra-scenario: schwartz-smith-two-factor-model / Drift with risk premiums
def test_drift_with_risk_premiums() -> None:
    model = SchwartzSmith(_priced_params())
    state = np.array([[0.2, 4.0], [-0.4, 3.0]])

    np.testing.assert_allclose(model.drift(state, t=0.0), [[-0.4, 0.02], [0.5, 0.02]], atol=5e-13)
    np.testing.assert_array_equal(model.diffusion(state, t=0.0), _model().diffusion(state, t=0.0))


# spectra-scenario: schwartz-smith-two-factor-model / Diffusion gives the instantaneous covariance
def test_diffusion_gives_the_instantaneous_covariance() -> None:
    d = _model().diffusion(np.array([[0.2, 4.0]]), t=0.0)[0]

    np.testing.assert_allclose(d @ d.T, [[0.09, 0.0135], [0.0135, 0.0225]], atol=1e-15)


# spectra-scenario: schwartz-smith-two-factor-model / Drift and diffusion have one row for each path
def test_drift_and_diffusion_have_one_row_for_each_path() -> None:
    model = _model()
    state = np.array([[0.2, 4.0], [-0.4, 3.0], [0.0, 5.0]])

    np.testing.assert_allclose(
        model.drift(state, t=0.0), [[-0.3, 0.03], [0.6, 0.03], [0.0, 0.03]], atol=1e-15
    )
    diffusion = model.diffusion(state, t=0.0)
    assert diffusion.shape == (3, 2, 2)
    np.testing.assert_array_equal(diffusion[1], diffusion[0])
    np.testing.assert_array_equal(diffusion[2], diffusion[0])


# spectra-scenario: schwartz-smith-two-factor-model / Known moment values
# spectra-scenario: schwartz-smith-two-factor-model / Known moment values / moments at three times
@pytest.mark.parametrize(
    ("t", "mean", "variance"),
    [(0.0, 4.200000, 0.000000), (1.0, 4.074626, 0.064990), (10.0, 4.300000, 0.273000)],
)
def test_known_moment_values(t: float, mean: float, variance: float) -> None:
    model = _model()

    assert model.mean_log_price(t) == pytest.approx(mean, abs=5e-7)
    assert model.variance_log_price(t) == pytest.approx(variance, abs=5e-7)


# spectra-scenario: schwartz-smith-two-factor-model / Known moment values
# spectra-scenario: schwartz-smith-two-factor-model / Known moment values / moments at three times
@pytest.mark.parametrize(
    ("t", "mean", "variance"),
    [(0.0, 4.200000, 0.000000), (1.0, 4.012835, 0.064990), (10.0, 4.133333, 0.273000)],
)
def test_known_moment_values_with_risk_premiums(t: float, mean: float, variance: float) -> None:
    model = SchwartzSmith(_priced_params())

    assert model.mean_log_price(t) == pytest.approx(mean, abs=5e-7)
    assert model.variance_log_price(t) == pytest.approx(variance, abs=5e-7)


# spectra-scenario: schwartz-smith-two-factor-model / Variance is accurate at a very small time
def test_variance_is_accurate_at_a_very_small_time() -> None:
    t = 1e-12
    leading_term = (0.3**2 + 0.15**2 + 2 * 0.3 * 0.3 * 0.15) * t  # 1.395e-13

    assert _model().variance_log_price(t) == pytest.approx(leading_term, rel=1e-9, abs=0.0)


# spectra-scenario: schwartz-smith-two-factor-model / Invalid time is rejected
@pytest.mark.parametrize("t", [-1.0, float("nan"), float("inf")])
def test_invalid_time_is_rejected(t: float) -> None:
    model = _model()

    with pytest.raises(InvalidParameterError):
        model.mean_log_price(t)
    with pytest.raises(InvalidParameterError):
        model.variance_log_price(t)


def _final_states(
    *, scheme: Scheme, n_steps: int, n_paths: int, model: SchwartzSmith | None = None
) -> FloatArray:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=n_steps)
    result = simulate(
        model or _model(), grid, n_paths=n_paths, scheme=scheme, rng=np.random.default_rng(n_steps)
    )
    return result.states[:, -1, :]


def _assert_within_4_standard_errors(sample: float, expected: float, standard_error: float) -> None:
    assert abs(sample - expected) < 4 * standard_error


def _assert_log_price_moments_at_one_year(
    states: FloatArray, *, mean: float = MEAN_AT_ONE_YEAR
) -> None:
    log_prices = states[:, 0] + states[:, 1]
    n_paths = log_prices.size
    _assert_within_4_standard_errors(
        float(log_prices.mean()), mean, math.sqrt(VARIANCE_AT_ONE_YEAR / n_paths)
    )
    _assert_within_4_standard_errors(
        float(log_prices.var(ddof=1)),
        VARIANCE_AT_ONE_YEAR,
        VARIANCE_AT_ONE_YEAR * math.sqrt(2.0 / (n_paths - 1)),
    )


# spectra-scenario: schwartz-smith-two-factor-model / Exact simulation agrees with the moments
def test_exact_simulation_agrees_with_the_moments() -> None:
    states = _final_states(scheme=Scheme.EXACT, n_steps=12, n_paths=100_000)
    _assert_log_price_moments_at_one_year(states)


# spectra-scenario: schwartz-smith-two-factor-model / One large exact step is correct
def test_one_large_exact_step_is_correct() -> None:
    states = _final_states(scheme=Scheme.EXACT, n_steps=1, n_paths=100_000)
    _assert_log_price_moments_at_one_year(states)


# spectra-scenario: schwartz-smith-two-factor-model / Exact simulation with risk premiums
def test_exact_simulation_with_risk_premiums_agrees_with_the_moments() -> None:
    model = SchwartzSmith(_priced_params())
    states = _final_states(scheme=Scheme.EXACT, n_steps=1, n_paths=100_000, model=model)
    n = states.shape[0]

    _assert_within_4_standard_errors(
        float(states[:, 0].mean()), PRICED_CHI_MEAN_AT_ONE_YEAR, math.sqrt(VAR_CHI_AT_ONE_YEAR / n)
    )
    _assert_within_4_standard_errors(
        float(states[:, 1].mean()), PRICED_XI_MEAN_AT_ONE_YEAR, math.sqrt(VAR_XI_AT_ONE_YEAR / n)
    )
    _assert_log_price_moments_at_one_year(states, mean=PRICED_MEAN_AT_ONE_YEAR)


# spectra-scenario: schwartz-smith-two-factor-model / Factor covariance after one step
# spectra-scenario: schwartz-smith-two-factor-model / Factor covariance after one step / at t = 1
def test_factor_covariance_after_one_step() -> None:
    states = _final_states(scheme=Scheme.EXACT, n_steps=1, n_paths=100_000)
    n = states.shape[0]
    sample = np.cov(states, rowvar=False, ddof=1)

    _assert_within_4_standard_errors(
        float(sample[0, 0]), VAR_CHI_AT_ONE_YEAR, VAR_CHI_AT_ONE_YEAR * math.sqrt(2.0 / (n - 1))
    )
    _assert_within_4_standard_errors(
        float(sample[1, 1]), VAR_XI_AT_ONE_YEAR, VAR_XI_AT_ONE_YEAR * math.sqrt(2.0 / (n - 1))
    )
    cov_standard_error = math.sqrt(
        (VAR_CHI_AT_ONE_YEAR * VAR_XI_AT_ONE_YEAR + COV_AT_ONE_YEAR**2) / (n - 1)
    )
    _assert_within_4_standard_errors(float(sample[0, 1]), COV_AT_ONE_YEAR, cov_standard_error)


def test_exact_step_gives_each_path_its_own_noise() -> None:
    state = np.array([[0.2, 4.0], [0.2, 4.0], [0.2, 4.0]])

    advanced = _model().exact_advance(state, t=0.0, dt=0.5, rng=np.random.default_rng(0))

    assert advanced.shape == (3, 2)
    assert len({tuple(row) for row in advanced.tolist()}) == 3


# spectra-scenario: schwartz-smith-two-factor-model / Euler with small steps agrees with the moments
def test_euler_with_small_steps_agrees_with_the_moments() -> None:
    states = _final_states(scheme=Scheme.EULER, n_steps=250, n_paths=50_000)
    _assert_log_price_moments_at_one_year(states)


def test_model_is_exported_from_the_models_package() -> None:
    assert models.SchwartzSmith is SchwartzSmith
    assert models.SchwartzSmithParams is SchwartzSmithParams


# spectra-scenario: schwartz-smith-futures-pricing / Known futures prices
# spectra-scenario: schwartz-smith-futures-pricing / Known futures prices / three maturities
@pytest.mark.parametrize(
    ("tau", "valid", "priced"),
    [(0.0, 66.686331, 66.686331), (1.0, 60.771508, 57.130021), (10.0, 84.478753, 71.509722)],
)
def test_known_futures_prices_from_the_initial_state(
    tau: float, valid: float, priced: float
) -> None:
    state = np.array([[0.2, 4.0]])

    np.testing.assert_allclose(_model().futures_price(state, tau=tau), [valid], atol=5e-7)
    np.testing.assert_allclose(
        SchwartzSmith(_priced_params()).futures_price(state, tau=tau), [priced], atol=5e-7
    )


# spectra-scenario: schwartz-smith-futures-pricing / One futures price for each path
def test_one_futures_price_for_each_path() -> None:
    state = np.array([[0.2, 4.0], [-0.4, 3.0], [0.0, 5.0]])

    prices = SchwartzSmith(_priced_params()).futures_price(state, tau=1.0)

    assert prices.shape == (3,)
    np.testing.assert_allclose(prices, [57.130021, 18.383465, 148.517634], atol=5e-7)


# spectra-scenario: schwartz-smith-futures-pricing / Futures price at maturity is the spot price
def test_futures_price_at_maturity_is_the_spot_price() -> None:
    model = SchwartzSmith(_priced_params())
    state = np.array([[0.2, 4.0], [-0.4, 3.0], [0.0, 5.0]])

    np.testing.assert_allclose(model.futures_price(state, tau=0.0), model.price(state), rtol=1e-12)


# spectra-scenario: schwartz-smith-futures-pricing / Futures price agrees with log-normal moments
@pytest.mark.parametrize("tau", [0.5, 1.0, 10.0])
def test_futures_price_agrees_with_the_log_normal_moments(tau: float) -> None:
    model = SchwartzSmith(_priced_params())
    expected = math.exp(model.mean_log_price(tau) + model.variance_log_price(tau) / 2.0)

    np.testing.assert_allclose(
        model.futures_price(np.array([[0.2, 4.0]]), tau=tau), [expected], rtol=1e-12
    )


# spectra-scenario: schwartz-smith-futures-pricing / Invalid maturity is rejected
@pytest.mark.parametrize("tau", [-1.0, float("nan"), float("inf")])
def test_invalid_maturity_is_rejected(tau: float) -> None:
    with pytest.raises(InvalidParameterError, match="tau"):
        _model().futures_price(np.array([[0.2, 4.0]]), tau=tau)


# spectra-scenario: schwartz-smith-futures-pricing / Exact simulation agrees with the futures price
def test_exact_simulation_agrees_with_the_futures_price() -> None:
    model = SchwartzSmith(_priced_params())
    states = _final_states(scheme=Scheme.EXACT, n_steps=12, n_paths=100_000, model=model)
    spot_prices = model.price(states)
    standard_error = float(spot_prices.std(ddof=1)) / math.sqrt(spot_prices.size)

    _assert_within_4_standard_errors(float(spot_prices.mean()), 57.130021, standard_error)
    np.testing.assert_allclose(
        model.futures_price(np.array([[0.2, 4.0]]), tau=1.0), [57.130021], atol=5e-7
    )
