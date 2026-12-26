import dataclasses
import math

import numpy as np
import pytest

from stochastic_sims_energy_markets import models
from stochastic_sims_energy_markets.models.heston import Heston, HestonParams
from stochastic_sims_energy_markets.simulation import (
    ExactSolutionNotAvailableError,
    FloatArray,
    InvalidParameterError,
    Scheme,
    TimeGrid,
    simulate,
)

MEAN_X_AT_ONE_YEAR = 3.988094  # mean_log_price(1.0) from the spec table
VARIANCE_X_AT_ONE_YEAR = 0.024291  # variance_log_price(1.0) from the spec table
MEAN_V_AT_ONE_YEAR = 0.093485  # mean_v(1.0) from the spec table
VARIANCE_V_AT_ONE_YEAR = 0.004017  # variance_v(1.0) from the spec table
RHO = 0.4


def _params() -> HestonParams:
    return HestonParams(
        s0=50.0, v0=0.16, kappa_x=2.0, alpha=4.0, kappa_v=3.0, theta=0.09, sigma_v=0.5, rho=0.4
    )


# spectra-scenario: heston-stochastic-volatility-model / Valid parameters
@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({}, id="base parameters"),
        pytest.param({"v0": 0.0}, id="v0 equal to 0"),
        pytest.param({"rho": -0.4}, id="negative rho"),
    ],
)
def test_valid_parameters(changes: dict[str, float]) -> None:
    params = dataclasses.replace(_params(), **changes)

    assert (params.s0, params.kappa_x, params.alpha) == (50.0, 2.0, 4.0)
    assert (params.kappa_v, params.theta, params.sigma_v) == (3.0, 0.09, 0.5)
    assert all(getattr(params, name) == value for name, value in changes.items())


# spectra-scenario: heston-stochastic-volatility-model / Feller condition
def test_feller_condition() -> None:
    assert _params().feller_condition_met is True
    assert dataclasses.replace(_params(), sigma_v=0.8).feller_condition_met is False


def test_feller_condition_at_the_limit_is_met() -> None:
    # 2 * 2.0 * 0.25 = 1.0 = 1.0 ** 2
    params = dataclasses.replace(_params(), kappa_v=2.0, theta=0.25, sigma_v=1.0)

    assert params.feller_condition_met is True


# spectra-scenario: heston-stochastic-volatility-model / Invalid parameters
# spectra-scenario: heston-stochastic-volatility-model / Invalid parameters / bad fields
@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("s0", 0.0, id="s0 not more than 0"),
        pytest.param("v0", -0.01, id="v0 less than 0"),
        pytest.param("kappa_x", 0.0, id="kappa_x not more than 0"),
        pytest.param("kappa_v", -1.0, id="kappa_v not more than 0"),
        pytest.param("theta", 0.0, id="theta not more than 0"),
        pytest.param("sigma_v", 0.0, id="sigma_v not more than 0"),
        pytest.param("rho", 1.0, id="rho equal to 1"),
        pytest.param("rho", -1.0, id="rho equal to -1"),
        pytest.param("alpha", float("nan"), id="alpha not finite"),
        pytest.param("v0", float("inf"), id="v0 not finite"),
    ],
)
def test_invalid_parameters(field: str, value: float) -> None:
    with pytest.raises(InvalidParameterError, match=field):
        dataclasses.replace(_params(), **{field: value})


def _model() -> Heston:
    return Heston(_params())


# spectra-scenario: heston-stochastic-volatility-model / Model definition
def test_model_definition() -> None:
    model = _model()
    state = np.array([[3.0, 0.04]])

    assert model.params == _params()
    assert (model.n_factors, model.n_brownian) == (2, 2)
    assert model.has_exact_solution is False
    np.testing.assert_allclose(model.initial_state(), [math.log(50.0), 0.16], rtol=1e-15)
    np.testing.assert_allclose(model.drift(state, t=0.0), [[2.0, 0.15]], atol=1e-15)
    np.testing.assert_allclose(
        model.diffusion(state, t=0.0), [[[0.2, 0.0], [0.04, 0.0916515139]]], atol=5e-10
    )
    np.testing.assert_allclose(model.price(np.array([[math.log(50.0), 0.04]])), [50.0])


# spectra-scenario: heston-stochastic-volatility-model / Truncation of a negative variance
def test_truncation_of_a_negative_variance() -> None:
    model = _model()
    state = np.array([[4.0, -0.01]])

    np.testing.assert_allclose(model.drift(state, t=0.0), [[0.0, 0.27]], atol=1e-15)
    np.testing.assert_array_equal(model.diffusion(state, t=0.0), [[[0.0, 0.0], [0.0, 0.0]]])
    np.testing.assert_array_equal(state, [[4.0, -0.01]])


def test_drift_and_diffusion_have_one_row_for_each_path() -> None:
    model = _model()
    state = np.array([[3.0, 0.04], [4.0, -0.01], [5.0, 0.25]])

    drift = model.drift(state, t=0.0)
    diffusion = model.diffusion(state, t=0.0)

    assert drift.shape == (3, 2)
    assert diffusion.shape == (3, 2, 2)
    np.testing.assert_allclose(drift[2], [-2.0, -0.48], atol=1e-15)
    np.testing.assert_allclose(diffusion[2], [[0.5, 0.0], [0.1, 0.229128785]], atol=5e-10)


def test_diffusion_gives_the_instantaneous_covariance() -> None:
    d = _model().diffusion(np.array([[3.0, 0.04]]), t=0.0)[0]

    # v * [[1, rho sigma_v], [rho sigma_v, sigma_v^2]] with v = 0.04
    np.testing.assert_allclose(d @ d.T, [[0.04, 0.008], [0.008, 0.01]], atol=1e-15)


# spectra-scenario: heston-stochastic-volatility-model / Exact scheme is refused
def test_exact_scheme_is_refused() -> None:
    grid = TimeGrid.uniform(horizon=1.0, n_steps=12)

    with pytest.raises(ExactSolutionNotAvailableError):
        simulate(_model(), grid, n_paths=10, scheme=Scheme.EXACT, rng=np.random.default_rng(0))


# spectra-scenario: heston-stochastic-volatility-model / Known moment values
# spectra-scenario: heston-stochastic-volatility-model / Known moment values / three times
@pytest.mark.parametrize(
    ("t", "expected"),
    [
        (0.0, (3.912023, 0.0, 0.16, 0.0)),
        (1.0, (3.988094, 0.024291, 0.093485, 0.004017)),
        (10.0, (4.0, 0.0225, 0.09, 0.00375)),
    ],
)
def test_known_moment_values(t: float, expected: tuple[float, float, float, float]) -> None:
    model = _model()
    values = (
        model.mean_log_price(t),
        model.variance_log_price(t),
        model.mean_v(t),
        model.variance_v(t),
    )

    assert values == pytest.approx(expected, abs=5e-7)


# spectra-scenario: heston-stochastic-volatility-model / Equal speeds case
def test_equal_speeds_case() -> None:
    model = Heston(dataclasses.replace(_params(), kappa_x=1.5))

    assert model.variance_log_price(1.0) == pytest.approx(0.031991, abs=5e-7)


def test_variance_is_continuous_near_equal_speeds() -> None:
    near = Heston(dataclasses.replace(_params(), kappa_x=1.5 + 1e-9))

    assert near.variance_log_price(1.0) == pytest.approx(0.0319914827, abs=1e-9)


def test_variance_with_slow_price_reversion() -> None:
    # d = 2 * 1.0 - 3.0 = -1. Expected value from the form (e^(-kappa_v t) - e^(-2 kappa_x t)) / d.
    model = Heston(dataclasses.replace(_params(), kappa_x=1.0))

    assert model.variance_log_price(1.0) == pytest.approx(0.04489828729516484, rel=1e-12)


def test_variance_has_no_overflow_with_fast_reversion() -> None:
    # Power-like reversion: d * t = (200 - 3) * 5 = 985, past the float range of e^(d t).
    # Expected value from the form (e^(-kappa_v t) - e^(-2 kappa_x t)) / d.
    model = Heston(dataclasses.replace(_params(), kappa_x=100.0))

    assert model.variance_log_price(5.0) == pytest.approx(0.000450000108696256, rel=1e-12)


# spectra-scenario: heston-stochastic-volatility-model / Invalid time is rejected
@pytest.mark.parametrize("t", [-1.0, float("nan"), float("inf")])
def test_invalid_time_is_rejected(t: float) -> None:
    model = _model()
    moments = (model.mean_log_price, model.variance_log_price, model.mean_v, model.variance_v)

    for moment in moments:
        with pytest.raises(InvalidParameterError, match="t must be"):
            moment(t)


def _euler_states(*, horizon: float, n_steps: int, n_paths: int, seed: int) -> FloatArray:
    grid = TimeGrid.uniform(horizon=horizon, n_steps=n_steps)
    rng = np.random.default_rng(seed)
    return simulate(_model(), grid, n_paths=n_paths, scheme=Scheme.EULER, rng=rng).states


def _assert_within_4_standard_errors(sample: float, expected: float, standard_error: float) -> None:
    assert abs(sample - expected) <= 4.0 * standard_error


def _assert_mean_and_variance(values: FloatArray, *, mean: float, variance: float) -> None:
    n = values.size
    sample_variance = float(values.var(ddof=1))
    fourth_moment = float(np.mean((values - values.mean()) ** 4))
    variance_standard_error = math.sqrt((fourth_moment - sample_variance**2) / n)
    _assert_within_4_standard_errors(float(values.mean()), mean, math.sqrt(sample_variance / n))
    _assert_within_4_standard_errors(sample_variance, variance, variance_standard_error)


# spectra-scenario: heston-stochastic-volatility-model / Euler agrees with the moments
def test_euler_agrees_with_the_moments() -> None:
    states = _euler_states(horizon=1.0, n_steps=250, n_paths=50_000, seed=20261226)
    final = states[:, -1, :]

    _assert_mean_and_variance(final[:, 0], mean=MEAN_X_AT_ONE_YEAR, variance=VARIANCE_X_AT_ONE_YEAR)
    _assert_mean_and_variance(final[:, 1], mean=MEAN_V_AT_ONE_YEAR, variance=VARIANCE_V_AT_ONE_YEAR)


# spectra-scenario: heston-stochastic-volatility-model / Correlation of the increments
def test_correlation_of_the_increments() -> None:
    n_paths = 100_000
    states = _euler_states(horizon=0.001, n_steps=1, n_paths=n_paths, seed=7)
    increments = states[:, 1, :] - states[:, 0, :]
    centred = increments - increments.mean(axis=0)
    sample = float(np.mean(centred[:, 0] * centred[:, 1]) / np.prod(centred.std(axis=0)))

    _assert_within_4_standard_errors(sample, RHO, (1.0 - RHO**2) / math.sqrt(n_paths))


def test_model_is_exported_from_the_models_package() -> None:
    assert models.Heston is Heston
    assert models.HestonParams is HestonParams
