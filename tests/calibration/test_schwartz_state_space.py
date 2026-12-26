import dataclasses
import math

import numpy as np
import pytest

from stochastic_sims_energy_markets.calibration.data import CalibrationData
from stochastic_sims_energy_markets.calibration.kalman import kalman_filter
from stochastic_sims_energy_markets.calibration.schwartz import (
    SchwartzOneFactorStateSpace,
    SchwartzSmithStateSpace,
)
from stochastic_sims_energy_markets.models import (
    SchwartzOneFactor,
    SchwartzOneFactorParams,
    SchwartzSmith,
    SchwartzSmithParams,
)
from stochastic_sims_energy_markets.simulation import (
    InvalidParameterError,
    Scheme,
    TimeGrid,
    simulate,
)

_WEEK = 7 / 365.25
_ATOL = 5e-10
_TWO_FACTOR = SchwartzSmithParams(
    chi0=0.0,
    xi0=3.0,
    kappa=1.5,
    sigma_chi=0.3,
    mu_xi=-0.01,
    sigma_xi=0.15,
    rho=0.3,
    lambda_chi=0.15,
    lambda_xi=-0.02,
)
_ONE_FACTOR = SchwartzOneFactorParams(s0=20.0, kappa=0.8, mu=3.0, sigma=0.35, lambda_x=0.05)


def _one_factor() -> SchwartzOneFactorStateSpace:
    return SchwartzOneFactorStateSpace(_ONE_FACTOR, measurement_std=(0.01, 0.02))


# spectra-scenario: schwartz-state-space / One-factor parts
# spectra-scenario: schwartz-state-space / One-factor parts / one-factor values
def test_one_factor_parts() -> None:
    model = _one_factor()

    step = model.transition(_WEEK)
    measurement = model.measurement(np.array([0.25, 0.5]))
    initial = model.initial_state(np.array([3.0, 3.1]))

    assert (model.n_states, model.n_observations) == (1, 2)
    np.testing.assert_allclose(step.matrix, [[0.984784972]], atol=_ATOL)
    np.testing.assert_allclose(step.offset, [0.044480184], atol=_ATOL)
    np.testing.assert_allclose(step.covariance, [[0.002312077]], atol=_ATOL)
    np.testing.assert_allclose(measurement.loading[0], [0.818730753], atol=_ATOL)
    np.testing.assert_allclose(measurement.offset[0], 0.531220547, atol=_ATOL)
    np.testing.assert_allclose(measurement.covariance, np.diag([0.0001, 0.0004]), atol=1e-15)
    np.testing.assert_allclose(initial.mean, [2.9234375], atol=1e-15)
    np.testing.assert_allclose(initial.covariance, [[0.0765625]], atol=1e-15)


_MATURITIES = np.array([0.0, 0.1, 0.5, 2.0])


# spectra-scenario: schwartz-state-space / Measurement equals the log futures price
def test_one_factor_measurement_equals_the_log_futures_price() -> None:
    model = SchwartzOneFactorStateSpace(_ONE_FACTOR, measurement_std=(0.01,) * 4)
    states = np.random.default_rng(1).normal(3.0, 0.5, size=(20, 1))

    measurement = model.measurement(_MATURITIES)

    process = SchwartzOneFactor(_ONE_FACTOR)
    for j, tau in enumerate(_MATURITIES):
        expected = np.log(process.futures_price(states, tau=float(tau)))
        result = measurement.offset[j] + states @ measurement.loading[j]
        np.testing.assert_allclose(result, expected, rtol=1e-12)


# spectra-scenario: schwartz-state-space / Invalid measurement errors
@pytest.mark.parametrize("std", [(), (0.0,), (-0.01,), (np.nan,)])
def test_one_factor_invalid_measurement_errors(std: tuple[float, ...]) -> None:
    with pytest.raises(InvalidParameterError, match="measurement_std"):
        SchwartzOneFactorStateSpace(_ONE_FACTOR, measurement_std=std)


def test_one_factor_measurement_needs_one_maturity_per_observation() -> None:
    with pytest.raises(InvalidParameterError, match="maturities"):
        _one_factor().measurement(np.array([0.25]))


# spectra-scenario: schwartz-state-space / Two-factor parts
# spectra-scenario: schwartz-state-space / Two-factor parts / two-factor values
def test_two_factor_parts() -> None:
    model = SchwartzSmithStateSpace(_TWO_FACTOR, measurement_std=(0.01,))

    step = model.transition(_WEEK)
    measurement = model.measurement(np.array([0.25]))
    initial = model.initial_state(np.array([4.0]))

    assert (model.n_states, model.n_observations) == (2, 1)
    np.testing.assert_allclose(step.matrix, np.diag([0.971661843, 1.0]), atol=_ATOL)
    np.testing.assert_allclose(step.offset, [0.0, -0.000191650], atol=_ATOL)
    np.testing.assert_allclose(
        step.covariance, [[0.001676198, 0.000255043], [0.000255043, 0.000431211]], atol=_ATOL
    )
    np.testing.assert_allclose(measurement.loading, [[0.687289279, 1.0]], atol=_ATOL)
    np.testing.assert_allclose(measurement.offset, [-0.015229674], atol=_ATOL)
    np.testing.assert_allclose(measurement.covariance, [[0.0001]], atol=1e-15)
    np.testing.assert_allclose(initial.mean, [0.0, 4.0], atol=1e-15)
    np.testing.assert_allclose(initial.covariance, np.diag([0.03, 1.0]), atol=1e-15)


# spectra-scenario: schwartz-state-space / Measurement equals the log futures price
def test_two_factor_measurement_equals_the_log_futures_price() -> None:
    model = SchwartzSmithStateSpace(_TWO_FACTOR, measurement_std=(0.01,) * 4)
    rng = np.random.default_rng(2)
    states = np.column_stack([rng.normal(0.0, 0.3, 20), rng.normal(3.0, 0.5, 20)])

    measurement = model.measurement(_MATURITIES)

    process = SchwartzSmith(_TWO_FACTOR)
    for j, tau in enumerate(_MATURITIES):
        expected = np.log(process.futures_price(states, tau=float(tau)))
        result = measurement.offset[j] + states @ measurement.loading[j]
        np.testing.assert_allclose(result, expected, rtol=1e-12)


# spectra-scenario: schwartz-state-space / Invalid measurement errors
@pytest.mark.parametrize("std", [(), (0.0,), (-0.01,), (np.nan,)])
def test_two_factor_invalid_measurement_errors(std: tuple[float, ...]) -> None:
    with pytest.raises(InvalidParameterError, match="measurement_std"):
        SchwartzSmithStateSpace(_TWO_FACTOR, measurement_std=std)


# spectra-scenario: schwartz-state-space / Standardized innovations on simulated data
def test_standardized_innovations_on_simulated_data() -> None:
    n_dates, maturities = 1000, np.array([0.1, 0.2, 0.3, 0.4])
    real_world = dataclasses.replace(_TWO_FACTOR, lambda_chi=0.0, lambda_xi=0.0)
    rng = np.random.default_rng(20261226)
    grid = TimeGrid.uniform(horizon=(n_dates - 1) * _WEEK, n_steps=n_dates - 1)
    paths = simulate(SchwartzSmith(real_world), grid, n_paths=1, scheme=Scheme.EXACT, rng=rng)
    model = SchwartzSmithStateSpace(_TWO_FACTOR, measurement_std=(0.01,) * 4)
    measurement = model.measurement(maturities)
    states = paths.states[0]
    noise = 0.01 * rng.standard_normal((n_dates, 4))
    log_prices = measurement.offset + states @ measurement.loading.T + noise
    data = CalibrationData(
        dates=(np.arange(n_dates) * 7).astype("datetime64[D]"),
        times=paths.times,
        log_prices=log_prices,
        maturities=np.tile(maturities, (n_dates, 1)),
    )

    result = kalman_filter(model, data)

    quadratic = [
        float(v @ np.linalg.solve(s, v))
        for v, s in zip(result.innovations, result.innovation_covariances, strict=True)
    ]
    standard_error = math.sqrt(2 * 4 / n_dates)
    assert abs(np.mean(quadratic) - 4.0) < 4 * standard_error
    assert math.isfinite(result.log_likelihood)


def test_one_factor_transition_agrees_with_the_real_world_moments() -> None:
    log_price = 3.2
    real_world = dataclasses.replace(_ONE_FACTOR, s0=math.exp(log_price), lambda_x=0.0)
    process = SchwartzOneFactor(real_world)

    step = SchwartzOneFactorStateSpace(_ONE_FACTOR, measurement_std=(0.01,)).transition(_WEEK)

    mean = step.offset[0] + step.matrix[0, 0] * log_price
    assert mean == pytest.approx(process.mean_log_price(_WEEK), rel=1e-12)
    assert step.covariance[0, 0] == pytest.approx(process.variance_log_price(_WEEK), rel=1e-12)


def test_two_factor_transition_agrees_with_the_real_world_moments() -> None:
    state = np.array([0.2, 3.1])
    real_world = dataclasses.replace(_TWO_FACTOR, chi0=0.2, xi0=3.1, lambda_chi=0.0, lambda_xi=0.0)
    process = SchwartzSmith(real_world)

    step = SchwartzSmithStateSpace(_TWO_FACTOR, measurement_std=(0.01,)).transition(_WEEK)

    mean = step.offset + step.matrix @ state
    assert float(np.sum(mean)) == pytest.approx(process.mean_log_price(_WEEK), rel=1e-12)
    total_variance = float(np.sum(step.covariance))
    assert total_variance == pytest.approx(process.variance_log_price(_WEEK), rel=1e-12)
