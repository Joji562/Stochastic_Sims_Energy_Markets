"""The Kalman filter and the log-likelihood of a linear Gaussian state-space model."""

import math
from dataclasses import dataclass

import numpy as np

from stochastic_sims_energy_markets.calibration.data import CalibrationData
from stochastic_sims_energy_markets.calibration.state_space import (
    LinearMeasurement,
    LinearTransition,
    StateSpaceModel,
)
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

_LOG_TWO_PI = math.log(2.0 * math.pi)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FilterResult:
    """The result of a filter. All the arrays are read-only.

    - log_likelihood: the log-likelihood of all the data, -inf if the filter stopped
    - filtered_means: (n, k), the state mean after the prices of each date are used
    - filtered_covariances: (n, k, k)
    - innovations: (n, m), the prediction errors of the log prices
    - innovation_covariances: (n, m, m)

    If the filter stopped, the arrays are NaN from the date where it stopped.
    """

    log_likelihood: float
    filtered_means: FloatArray
    filtered_covariances: FloatArray
    innovations: FloatArray
    innovation_covariances: FloatArray

    def __post_init__(self) -> None:
        for array in (
            self.filtered_means,
            self.filtered_covariances,
            self.innovations,
            self.innovation_covariances,
        ):
            array.setflags(write=False)


@dataclass(frozen=True, slots=True)
class _Correction:
    mean: FloatArray
    covariance: FloatArray
    innovation: FloatArray
    innovation_covariance: FloatArray
    log_likelihood: float


def kalman_filter(model: StateSpaceModel, data: CalibrationData) -> FilterResult:
    """Run the Kalman filter of `model` over `data`.

    For date 0 the prior is model.initial_state(data.log_prices[0]). For a date i > 0
    the filter predicts with model.transition(times[i] - times[i-1]). It corrects with
    model.measurement(data.maturities[i]) and adds the log-density of the prices,
    -1/2 (m ln 2 pi + ln det S + v' S^-1 v), to the log-likelihood. If S is not
    positive definite, the filter stops and the log-likelihood is -inf.
    """
    k, m, n = model.n_states, model.n_observations, data.times.shape[0]
    if data.n_contracts != m:
        raise InvalidParameterError(
            f"the data has {data.n_contracts} contracts, but the model has {m} observations"
        )
    means = np.full((n, k), np.nan)
    covariances = np.full((n, k, k), np.nan)
    innovations = np.full((n, m), np.nan)
    innovation_covariances = np.full((n, m, m), np.nan)
    prior = model.initial_state(data.log_prices[0])
    if prior.n_states != k:
        raise InvalidParameterError(
            f"the initial state has {prior.n_states} states, the model has {k} states"
        )
    mean, covariance = prior.mean, prior.covariance
    total = 0.0
    for i in range(n):
        if i > 0:
            step = model.transition(float(data.times[i] - data.times[i - 1]))
            mean, covariance = _predict(step, mean, covariance)
        measurement = model.measurement(data.maturities[i])
        correction = _correct(measurement, mean, covariance, y=data.log_prices[i])
        if correction is None:
            total = -math.inf
            break
        mean, covariance = correction.mean, correction.covariance
        means[i], covariances[i] = mean, covariance
        innovations[i] = correction.innovation
        innovation_covariances[i] = correction.innovation_covariance
        total += correction.log_likelihood
    return FilterResult(
        log_likelihood=total,
        filtered_means=means,
        filtered_covariances=covariances,
        innovations=innovations,
        innovation_covariances=innovation_covariances,
    )


def _predict(
    step: LinearTransition, mean: FloatArray, covariance: FloatArray
) -> tuple[FloatArray, FloatArray]:
    if step.offset.shape != mean.shape:
        raise InvalidParameterError(
            f"the transition has {step.offset.shape[0]} states, "
            f"the model has {mean.shape[0]} states"
        )
    predicted = step.offset + step.matrix @ mean
    return predicted, step.matrix @ covariance @ step.matrix.T + step.covariance


def _correct(
    measurement: LinearMeasurement, mean: FloatArray, covariance: FloatArray, *, y: FloatArray
) -> _Correction | None:
    """The corrected state, or None if S is not positive definite."""
    if measurement.loading.shape != (y.shape[0], mean.shape[0]):
        raise InvalidParameterError(
            f"the measurement loading must have the shape {(y.shape[0], mean.shape[0])}, "
            f"got {measurement.loading.shape}"
        )
    loading = measurement.loading
    innovation = y - measurement.offset - loading @ mean
    s = loading @ covariance @ loading.T + measurement.covariance
    try:
        factor = np.linalg.cholesky(s)
    except np.linalg.LinAlgError:
        return None
    whitened = np.linalg.solve(factor, innovation)
    gain = np.linalg.solve(factor.T, np.linalg.solve(factor, loading @ covariance)).T
    corrected = covariance - gain @ s @ gain.T
    log_det = 2.0 * float(np.sum(np.log(np.diag(factor))))
    return _Correction(
        mean=mean + gain @ innovation,
        covariance=0.5 * (corrected + corrected.T),
        innovation=innovation,
        innovation_covariance=s,
        log_likelihood=-0.5 * (y.shape[0] * _LOG_TWO_PI + log_det + float(whitened @ whitened)),
    )
