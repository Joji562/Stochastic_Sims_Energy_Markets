import dataclasses
import math

import numpy as np
import pytest

from stochastic_sims_energy_markets import calibration
from stochastic_sims_energy_markets.calibration.data import CalibrationData
from stochastic_sims_energy_markets.calibration.fit import FitResult
from stochastic_sims_energy_markets.calibration.kalman import kalman_filter
from stochastic_sims_energy_markets.calibration.schwartz import (
    SchwartzOneFactorStateSpace,
    SchwartzSmithStateSpace,
)
from stochastic_sims_energy_markets.calibration.schwartz_fit import (
    fit_schwartz_one_factor,
    fit_schwartz_smith,
)
from stochastic_sims_energy_markets.calibration.state_space import StateSpaceModel
from stochastic_sims_energy_markets.market import WtiCalendar
from stochastic_sims_energy_markets.models import (
    SchwartzOneFactor,
    SchwartzOneFactorParams,
    SchwartzSmith,
    SchwartzSmithParams,
)
from stochastic_sims_energy_markets.simulation import (
    FloatArray,
    InvalidParameterError,
    Scheme,
    StochasticProcess,
    TimeGrid,
    simulate,
)

_N_DATES = 260
_SEED = 20261226
_DATES = np.datetime64("2019-01-02") + 7 * np.arange(_N_DATES)


def _simulated_data(
    process: StochasticProcess, model: StateSpaceModel, rng: np.random.Generator
) -> CalibrationData:
    """Weekly states of `process`, and log prices of `model` with its measurement errors."""
    times = (_DATES - _DATES[0]).astype(np.int64) / 365.25
    grid = TimeGrid.uniform(horizon=float(times[-1]), n_steps=_N_DATES - 1)
    states = simulate(process, grid, n_paths=1, scheme=Scheme.EXACT, rng=rng).states[0]
    calendar = WtiCalendar()
    m = model.n_observations
    maturities = np.column_stack(
        [calendar.time_to_maturity(_DATES, contract=j + 1) for j in range(m)]
    )
    log_prices = np.empty((_N_DATES, m))
    for i in range(_N_DATES):
        measurement = model.measurement(maturities[i])
        std = np.sqrt(np.diag(measurement.covariance))
        noise = std * rng.standard_normal(m)
        log_prices[i] = measurement.offset + measurement.loading @ states[i] + noise
    return CalibrationData(dates=_DATES, times=times, log_prices=log_prices, maturities=maturities)


def _assert_within_four_standard_errors(result: FitResult, true_values: FloatArray) -> None:
    assert np.all(np.isfinite(result.standard_errors)), result.standard_errors
    distance = np.abs(result.values - true_values) / result.standard_errors
    assert np.all(distance < 4.0), dict(zip(result.names, distance.round(2), strict=True))


_ONE_FACTOR = SchwartzOneFactorParams(
    s0=math.exp(2.9), kappa=0.8, mu=3.0, sigma=0.35, lambda_x=0.05
)


# spectra-scenario: schwartz-calibration / Simulate then fit the one-factor model
def test_simulate_then_fit_the_one_factor_model() -> None:
    rng = np.random.default_rng(_SEED)
    real_world = SchwartzOneFactor(dataclasses.replace(_ONE_FACTOR, lambda_x=0.0))
    data = _simulated_data(
        real_world, SchwartzOneFactorStateSpace(_ONE_FACTOR, measurement_std=(0.01, 0.01)), rng
    )
    start = SchwartzOneFactorParams(s0=1.0, kappa=0.5, mu=2.5, sigma=0.3, lambda_x=0.0)

    fit = fit_schwartz_one_factor(data, start=start, start_measurement_std=(0.02, 0.02))

    true_values = np.array([0.8, 3.0, 0.35, 0.05, 0.01, 0.01])
    assert fit.result.names == ("kappa", "mu", "sigma", "lambda_x", "h1", "h2")
    _assert_within_four_standard_errors(fit.result, true_values)
    assert all(h >= 1e-4 for h in fit.measurement_std)
    assert fit.params.s0 == pytest.approx(math.exp(fit.filtered.filtered_means[-1, 0]))
    assert fit.params.kappa == fit.result.value("kappa")
    refit = kalman_filter(
        SchwartzOneFactorStateSpace(fit.params, measurement_std=fit.measurement_std), data
    )
    assert fit.result.log_likelihood == pytest.approx(refit.log_likelihood, rel=1e-12)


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
_TWO_FACTOR_START = SchwartzSmithParams(
    chi0=0.0, xi0=0.0, kappa=1.0, sigma_chi=0.25, mu_xi=0.0, sigma_xi=0.2, rho=0.0
)


# spectra-scenario: schwartz-calibration / Simulate then fit the two-factor model
def test_simulate_then_fit_the_two_factor_model() -> None:
    rng = np.random.default_rng(_SEED)
    real_world = SchwartzSmith(dataclasses.replace(_TWO_FACTOR, lambda_chi=0.0, lambda_xi=0.0))
    data = _simulated_data(
        real_world, SchwartzSmithStateSpace(_TWO_FACTOR, measurement_std=(0.01,) * 4), rng
    )

    fit = fit_schwartz_smith(data, start=_TWO_FACTOR_START, start_measurement_std=(0.02,) * 4)

    true_values = np.array([1.5, 0.3, -0.01, 0.15, 0.3, 0.15, -0.02, 0.01, 0.01, 0.01, 0.01])
    assert fit.result.names == (
        "kappa",
        "sigma_chi",
        "mu_xi",
        "sigma_xi",
        "rho",
        "lambda_chi",
        "lambda_xi",
        "h1",
        "h2",
        "h3",
        "h4",
    )
    _assert_within_four_standard_errors(fit.result, true_values)
    np.testing.assert_array_equal(
        [fit.params.chi0, fit.params.xi0], fit.filtered.filtered_means[-1]
    )
    refit = kalman_filter(
        SchwartzSmithStateSpace(fit.params, measurement_std=fit.measurement_std), data
    )
    assert fit.result.log_likelihood == pytest.approx(refit.log_likelihood, rel=1e-12)


def _small_data() -> CalibrationData:
    return CalibrationData(
        dates=_DATES[:3],
        times=np.array([0.0, 1.0, 2.0]) * 7 / 365.25,
        log_prices=np.full((3, 4), 4.0),
        maturities=np.tile([0.05, 0.13, 0.21, 0.3], (3, 1)),
    )


# spectra-scenario: schwartz-calibration / Invalid start measurement errors
@pytest.mark.parametrize("std", [(0.01,), (0.01, 0.01, 0.01, 1e-5)])
def test_invalid_start_measurement_errors(std: tuple[float, ...]) -> None:
    one_factor_start = SchwartzOneFactorParams(s0=1.0, kappa=0.5, mu=2.5, sigma=0.3)

    with pytest.raises(InvalidParameterError, match="start_measurement_std"):
        fit_schwartz_smith(_small_data(), start=_TWO_FACTOR_START, start_measurement_std=std)
    with pytest.raises(InvalidParameterError, match="start_measurement_std"):
        fit_schwartz_one_factor(_small_data(), start=one_factor_start, start_measurement_std=std)


def test_fit_names_are_exported() -> None:
    assert calibration.fit_schwartz_smith is fit_schwartz_smith
    assert calibration.fit_schwartz_one_factor is fit_schwartz_one_factor
    assert calibration.FitResult is FitResult
    for name in (
        "Transform",
        "Free",
        "Positive",
        "PositiveWithFloor",
        "Bounded",
        "fit_maximum_likelihood",
        "SchwartzOneFactorFit",
        "SchwartzSmithFit",
    ):
        assert name in calibration.__all__
