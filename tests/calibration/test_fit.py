import math
from collections.abc import Callable

import numpy as np
import pytest

from stochastic_sims_energy_markets.calibration.fit import (
    Bounded,
    FitResult,
    Free,
    Positive,
    PositiveWithFloor,
    Transform,
    fit_maximum_likelihood,
)
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError


# spectra-scenario: maximum-likelihood-fit / Transforms round trip
@pytest.mark.parametrize(
    ("transform", "value"),
    [
        pytest.param(Free(), 0.3, id="free"),
        pytest.param(Positive(), 0.3, id="positive"),
        pytest.param(PositiveWithFloor(1e-4), 0.01, id="positive with floor"),
        pytest.param(Bounded(-1.0, 1.0), -0.4, id="bounded"),
    ],
)
def test_transforms_round_trip(transform: Transform, value: float) -> None:
    u = transform.to_free(value)
    step = 1e-5

    assert transform.from_free(u) == pytest.approx(value, rel=1e-12)
    difference = (transform.from_free(u + step) - transform.from_free(u - step)) / (2 * step)
    assert transform.derivative(u) == pytest.approx(difference, rel=1e-6)


# spectra-scenario: maximum-likelihood-fit / Value outside the range
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda: Positive().to_free(-1.0), id="positive"),
        pytest.param(lambda: PositiveWithFloor(1e-4).to_free(1e-4), id="at the floor"),
        pytest.param(lambda: Bounded(-1.0, 1.0).to_free(1.0), id="at the bound"),
        pytest.param(lambda: PositiveWithFloor(0.0), id="floor 0"),
        pytest.param(lambda: Bounded(1.0, 1.0), id="empty range"),
        pytest.param(lambda: Free().to_free(math.nan), id="free nan"),
        pytest.param(lambda: Free().to_free(math.inf), id="free inf"),
        pytest.param(lambda: Positive().to_free(math.inf), id="positive inf"),
        pytest.param(lambda: PositiveWithFloor(1e-4).to_free(math.inf), id="floor inf"),
    ],
)
def test_value_outside_the_range(call: Callable[[], object]) -> None:
    with pytest.raises(InvalidParameterError):
        call()


def test_bounded_derivative_does_not_overflow() -> None:
    assert Bounded(-1.0, 1.0).derivative(400.0) == 0.0


def test_floor_is_kept_for_very_negative_free_values() -> None:
    assert PositiveWithFloor(1e-4).from_free(-800.0) >= 1e-4
    assert Positive().from_free(-800.0) >= 0.0


_SAMPLE = np.random.default_rng(20261226).normal(1.5, 0.7, size=400)


def _normal_log_likelihood(theta: FloatArray) -> float:
    mu, sigma = float(theta[0]), float(theta[1])
    residuals = (_SAMPLE - mu) / sigma
    n = _SAMPLE.shape[0]
    return float(
        -0.5 * np.sum(residuals**2) - n * math.log(sigma) - 0.5 * n * math.log(2 * math.pi)
    )


# spectra-scenario: maximum-likelihood-fit / Fit of a normal sample
def test_fit_of_a_normal_sample() -> None:
    result = fit_maximum_likelihood(
        _normal_log_likelihood,
        start=(0.0, 1.0),
        transforms=(Free(), Positive()),
        names=("mu", "sigma"),
    )

    sigma_hat = float(np.std(_SAMPLE))
    assert isinstance(result, FitResult)
    assert result.success
    assert result.names == ("mu", "sigma")
    np.testing.assert_allclose(result.values, [np.mean(_SAMPLE), sigma_hat], atol=1e-5)
    np.testing.assert_allclose(
        result.standard_errors, [sigma_hat / math.sqrt(400), sigma_hat / math.sqrt(800)], rtol=1e-2
    )
    assert result.value("sigma") == result.values[1]
    assert result.standard_error("mu") == result.standard_errors[0]
    assert result.log_likelihood == pytest.approx(_normal_log_likelihood(result.values))
    assert result.covariance.shape == (2, 2)
    assert result.n_evaluations > 0


def _log_likelihood_with_a_wall(theta: FloatArray) -> float:
    value = float(theta[0])
    if value > 3.0:
        raise InvalidParameterError("theta must be <= 3")
    return -((value - 1.0) ** 2)


# spectra-scenario: maximum-likelihood-fit / Bad points are penalized
def test_bad_points_are_penalized() -> None:
    result = fit_maximum_likelihood(
        _log_likelihood_with_a_wall, start=(2.9,), transforms=(Free(),), names=("theta",)
    )

    assert result.values[0] == pytest.approx(1.0, abs=1e-5)


def test_non_finite_log_likelihood_is_penalized() -> None:
    def log_likelihood(theta: FloatArray) -> float:
        value = float(theta[0])
        return -math.inf if value > 3.0 else -((value - 1.0) ** 2)

    result = fit_maximum_likelihood(
        log_likelihood, start=(2.9,), transforms=(Free(),), names=("t",)
    )

    assert result.values[0] == pytest.approx(1.0, abs=1e-5)


# spectra-scenario: maximum-likelihood-fit / Start at an invalid point
def test_start_at_an_invalid_point() -> None:
    result = fit_maximum_likelihood(
        _log_likelihood_with_a_wall, start=(3.5,), transforms=(Free(),), names=("theta",)
    )

    assert not result.success
    assert "no valid point" in result.message


# spectra-scenario: maximum-likelihood-fit / Invalid fit inputs
@pytest.mark.parametrize(
    ("start", "transforms", "names"),
    [
        pytest.param((1.0, 2.0), (Free(),), ("a", "b"), id="lengths differ"),
        pytest.param((1.0, 2.0), (Free(), Free()), ("a", "a"), id="repeated name"),
        pytest.param((), (), (), id="no parameters"),
        pytest.param((-1.0,), (Positive(),), ("a",), id="start outside range"),
    ],
)
def test_invalid_fit_inputs(
    start: tuple[float, ...], transforms: tuple[Transform, ...], names: tuple[str, ...]
) -> None:
    with pytest.raises(InvalidParameterError):
        fit_maximum_likelihood(
            _log_likelihood_with_a_wall, start=start, transforms=transforms, names=names
        )


# spectra-scenario: maximum-likelihood-fit / Flat likelihood gives NaN standard errors
def test_flat_likelihood_gives_nan_standard_errors() -> None:
    def log_likelihood(theta: FloatArray) -> float:
        return -((float(theta[0]) - 1.0) ** 2)

    result = fit_maximum_likelihood(
        log_likelihood, start=(0.0, 5.0), transforms=(Free(), Free()), names=("a", "b")
    )

    assert result.values[0] == pytest.approx(1.0, abs=1e-5)
    assert np.all(np.isnan(result.standard_errors))
    assert np.all(np.isnan(result.covariance))


# spectra-scenario: maximum-likelihood-fit / Estimate next to an invalid region
def test_estimate_next_to_an_invalid_region() -> None:
    def log_likelihood(theta: FloatArray) -> float:
        value = float(theta[0])
        if value < 1.0:
            raise InvalidParameterError("theta must be >= 1")
        return -((value - 1.0) ** 2)

    result = fit_maximum_likelihood(
        log_likelihood, start=(2.0,), transforms=(Free(),), names=("t",)
    )

    assert result.values[0] == pytest.approx(1.0, abs=1e-3)
    assert np.all(np.isnan(result.standard_errors))
    assert np.all(np.isnan(result.covariance))
