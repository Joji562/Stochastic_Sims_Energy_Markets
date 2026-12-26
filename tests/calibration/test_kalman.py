import math
from collections.abc import Callable
from typing import override

import numpy as np
import pytest

from stochastic_sims_energy_markets import calibration
from stochastic_sims_energy_markets.calibration.data import CalibrationData
from stochastic_sims_energy_markets.calibration.kalman import FilterResult, kalman_filter
from stochastic_sims_energy_markets.calibration.state_space import (
    GaussianState,
    LinearMeasurement,
    LinearTransition,
    StateSpaceModel,
)
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError


class _NoOverride(StateSpaceModel):
    __slots__ = ()


# spectra-scenario: kalman-filter / Abstract state-space model is refused
@pytest.mark.parametrize("abstract_class", [StateSpaceModel, _NoOverride])
def test_abstract_state_space_model_is_refused(abstract_class: Callable[[], object]) -> None:
    with pytest.raises(TypeError, match="abstract"):
        abstract_class()


def _zeros(*shape: int) -> FloatArray:
    return np.zeros(shape)


# spectra-scenario: kalman-filter / Shapes that do not agree are refused
@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: GaussianState(mean=_zeros(2), covariance=_zeros(1, 1)), id="state"),
        pytest.param(
            lambda: LinearTransition(
                offset=_zeros(1), matrix=_zeros(2, 2), covariance=_zeros(2, 2)
            ),
            id="transition",
        ),
        pytest.param(
            lambda: LinearMeasurement(
                offset=_zeros(3), loading=_zeros(2, 1), covariance=_zeros(2, 2)
            ),
            id="measurement",
        ),
        pytest.param(
            lambda: GaussianState(mean=np.array([np.nan]), covariance=_zeros(1, 1)),
            id="not finite",
        ),
    ],
)
def test_shapes_that_do_not_agree_are_refused(make: Callable[[], object]) -> None:
    with pytest.raises(InvalidParameterError):
        make()


class _WrongStateCount(StateSpaceModel):
    """It says 2 states, but its parts have 1 state (or a 2-state transition only)."""

    __slots__ = ("_transition_states",)

    def __init__(self, transition_states: int) -> None:
        self._transition_states = transition_states

    @property
    @override
    def n_states(self) -> int:
        return 2

    @property
    @override
    def n_observations(self) -> int:
        return 1

    @override
    def initial_state(self, first_log_prices: FloatArray) -> GaussianState:
        return GaussianState(mean=np.zeros(1), covariance=np.eye(1))

    @override
    def transition(self, dt: float) -> LinearTransition:
        k = self._transition_states
        return LinearTransition(offset=np.zeros(k), matrix=np.eye(k), covariance=np.eye(k))

    @override
    def measurement(self, maturities: FloatArray) -> LinearMeasurement:
        return LinearMeasurement(offset=np.zeros(1), loading=np.ones((1, 1)), covariance=np.eye(1))


# spectra-scenario: kalman-filter / Shapes that do not agree are refused
@pytest.mark.parametrize("transition_states", [1, 2])
def test_filter_refuses_parts_that_do_not_agree_with_n_states(transition_states: int) -> None:
    data = CalibrationData(
        dates=np.arange(2).astype("datetime64[D]"),
        times=np.array([0.0, 1.0]),
        log_prices=np.ones((2, 1)),
        maturities=np.zeros((2, 1)),
    )

    with pytest.raises(InvalidParameterError, match="states"):
        kalman_filter(_WrongStateCount(transition_states), data)


def test_parts_have_read_only_copies() -> None:
    mean = np.array([1.0, 2.0])

    state = GaussianState(mean=mean, covariance=np.eye(2))
    mean[0] = 9.0

    assert state.mean[0] == 1.0
    assert state.n_states == 2
    with pytest.raises(ValueError, match="read-only"):
        state.covariance[0, 0] = 5.0


class _ToyModel(StateSpaceModel):
    """Phi = diag(exp(-decay dt)), c = drift dt, W = noise dt, and a fixed measurement."""

    __slots__ = ("_decay", "_drift", "_initial", "_measurement", "_noise")

    def __init__(
        self,
        *,
        initial: GaussianState,
        measurement: LinearMeasurement,
        dynamics: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    ) -> None:
        k = initial.n_states
        decay, drift, noise = dynamics or (np.zeros(k), np.zeros(k), np.zeros((k, k)))
        self._initial = initial
        self._measurement = measurement
        self._decay = decay
        self._drift = drift
        self._noise = noise

    @property
    @override
    def n_states(self) -> int:
        return self._initial.n_states

    @property
    @override
    def n_observations(self) -> int:
        return int(self._measurement.offset.shape[0])

    @override
    def initial_state(self, first_log_prices: FloatArray) -> GaussianState:
        return self._initial

    @override
    def transition(self, dt: float) -> LinearTransition:
        return LinearTransition(
            offset=self._drift * dt,
            matrix=np.diag(np.exp(-self._decay * dt)),
            covariance=self._noise * dt,
        )

    @override
    def measurement(self, maturities: FloatArray) -> LinearMeasurement:
        return self._measurement


def _data(times: list[float], log_prices: FloatArray) -> CalibrationData:
    return CalibrationData(
        dates=np.arange(len(times)).astype("datetime64[D]"),
        times=np.array(times),
        log_prices=log_prices,
        maturities=np.zeros_like(log_prices),
    )


# spectra-scenario: kalman-filter / One filter step by hand
def test_one_filter_step_by_hand() -> None:
    model = _ToyModel(
        initial=GaussianState(mean=np.zeros(1), covariance=np.eye(1)),
        measurement=LinearMeasurement(offset=np.zeros(1), loading=np.eye(1), covariance=np.eye(1)),
    )

    result = kalman_filter(model, _data([0.0], np.array([[1.0]])))

    np.testing.assert_allclose(result.innovations, [[1.0]])
    np.testing.assert_allclose(result.innovation_covariances, [[[2.0]]])
    np.testing.assert_allclose(result.filtered_means, [[0.5]])
    np.testing.assert_allclose(result.filtered_covariances, [[[0.5]]])
    assert result.log_likelihood == pytest.approx(-1.5155121235, abs=5e-10)


def _two_state_model() -> _ToyModel:
    return _ToyModel(
        initial=GaussianState(
            mean=np.array([0.1, 4.0]), covariance=np.array([[0.05, 0.01], [0.01, 0.5]])
        ),
        measurement=LinearMeasurement(
            offset=np.array([0.02, -0.01]),
            loading=np.array([[0.8, 1.0], [0.4, 1.0]]),
            covariance=np.diag([1e-4, 4e-4]),
        ),
        dynamics=(
            np.array([1.5, 0.0]),
            np.array([0.0, 0.05]),
            np.array([[0.09, 0.0135], [0.0135, 0.0225]]),
        ),
    )


def _joint_observation_moments(
    model: _ToyModel, times: list[float]
) -> tuple[FloatArray, FloatArray]:
    """The mean and covariance of all the observations as one vector, with no filter."""
    k, n = model.n_states, len(times)
    initial = model.initial_state(np.zeros(model.n_observations))
    mean = np.zeros(n * k)
    cov = np.zeros((n * k, n * k))
    mean[:k] = initial.mean
    cov[:k, :k] = initial.covariance
    for i in range(1, n):
        step = model.transition(times[i] - times[i - 1])
        prev, cur, before = slice((i - 1) * k, i * k), slice(i * k, (i + 1) * k), slice(0, i * k)
        mean[cur] = step.offset + step.matrix @ mean[prev]
        cov[cur, before] = step.matrix @ cov[prev, before]
        cov[before, cur] = cov[cur, before].T
        cov[cur, cur] = step.matrix @ cov[prev, prev] @ step.matrix.T + step.covariance
    measure = model.measurement(np.zeros(model.n_observations))
    loading = np.kron(np.eye(n), measure.loading)
    y_mean = np.tile(measure.offset, n) + loading @ mean
    y_cov = loading @ cov @ loading.T + np.kron(np.eye(n), measure.covariance)
    return y_mean, y_cov


def _normal_log_density(x: FloatArray, mean: FloatArray, cov: FloatArray) -> float:
    residual = x - mean
    _, log_det = np.linalg.slogdet(cov)
    quadratic = float(residual @ np.linalg.solve(cov, residual))
    return float(-0.5 * (x.shape[0] * math.log(2.0 * math.pi) + float(log_det) + quadratic))


# spectra-scenario: kalman-filter / Likelihood equals the joint normal density
def test_likelihood_equals_the_joint_normal_density() -> None:
    model = _two_state_model()
    times = [0.0, 0.02, 0.05, 0.25]
    log_prices = np.array([[4.15, 4.05], [4.2, 4.1], [4.1, 4.08], [4.3, 4.2]])

    result = kalman_filter(model, _data(times, log_prices))

    y_mean, y_cov = _joint_observation_moments(model, times)
    expected = _normal_log_density(log_prices.reshape(-1), y_mean, y_cov)
    assert result.log_likelihood == pytest.approx(expected, rel=1e-10)
    assert result.filtered_means.shape == (4, 2)
    assert result.filtered_covariances.shape == (4, 2, 2)
    assert result.innovations.shape == (4, 2)
    assert result.innovation_covariances.shape == (4, 2, 2)


# spectra-scenario: kalman-filter / Singular innovation covariance
def test_singular_innovation_covariance() -> None:
    model = _ToyModel(
        initial=GaussianState(mean=np.zeros(1), covariance=np.zeros((1, 1))),
        measurement=LinearMeasurement(
            offset=np.zeros(1), loading=np.eye(1), covariance=np.zeros((1, 1))
        ),
    )

    result = kalman_filter(model, _data([0.0, 1.0], np.array([[1.0], [1.0]])))

    assert result.log_likelihood == -math.inf
    assert np.all(np.isnan(result.filtered_means))


# spectra-scenario: kalman-filter / Data and model sizes do not agree
def test_data_and_model_sizes_do_not_agree() -> None:
    model = _two_state_model()
    wrong_loading = _ToyModel(
        initial=GaussianState(mean=np.zeros(2), covariance=np.eye(2)),
        measurement=LinearMeasurement(
            offset=np.zeros(2), loading=np.ones((2, 1)), covariance=np.eye(2)
        ),
    )

    with pytest.raises(InvalidParameterError, match="contracts"):
        kalman_filter(model, _data([0.0], np.ones((1, 3))))
    with pytest.raises(InvalidParameterError, match="loading"):
        kalman_filter(wrong_loading, _data([0.0], np.ones((1, 2))))


def test_filter_result_arrays_are_read_only() -> None:
    result = kalman_filter(_two_state_model(), _data([0.0, 0.1], np.full((2, 2), 4.0)))

    assert isinstance(result, FilterResult)
    with pytest.raises(ValueError, match="read-only"):
        result.filtered_means[0, 0] = 0.0


def test_calibration_names_are_exported() -> None:
    assert calibration.kalman_filter is kalman_filter
    assert calibration.FilterResult is FilterResult
    assert calibration.CalibrationData is CalibrationData
    assert calibration.StateSpaceModel is StateSpaceModel
    assert calibration.GaussianState is GaussianState
    assert calibration.LinearTransition is LinearTransition
    assert calibration.LinearMeasurement is LinearMeasurement
    assert calibration.SchwartzOneFactorStateSpace.__name__ == "SchwartzOneFactorStateSpace"
    assert calibration.SchwartzSmithStateSpace.__name__ == "SchwartzSmithStateSpace"
