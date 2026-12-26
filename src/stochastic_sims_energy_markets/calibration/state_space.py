"""The linear Gaussian state-space form of a model.

Transition: x(t + dt) = c + Phi x(t) + eta,  eta ~ N(0, W)
Measurement: y = d + Z x + eps,              eps ~ N(0, H)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError


def _frozen_copy(owner: object, name: str, value: FloatArray) -> FloatArray:
    array = np.array(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise InvalidParameterError(f"{name} must be finite")
    array.setflags(write=False)
    object.__setattr__(owner, name, array)
    return array


def _check_shape(name: str, array: FloatArray, shape: tuple[int, ...]) -> None:
    if array.shape != shape:
        raise InvalidParameterError(f"{name} must have the shape {shape}, got {array.shape}")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GaussianState:
    """A normal distribution of the state: mean (k,) and covariance (k, k)."""

    mean: FloatArray
    covariance: FloatArray

    def __post_init__(self) -> None:
        mean = _frozen_copy(self, "mean", self.mean)
        covariance = _frozen_copy(self, "covariance", self.covariance)
        if mean.ndim != 1:
            raise InvalidParameterError("mean must be 1-D")
        _check_shape("covariance", covariance, (mean.shape[0], mean.shape[0]))

    @property
    def n_states(self) -> int:
        """The number of states (k)."""
        return int(self.mean.shape[0])


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LinearTransition:
    """One time step: offset c (k,), matrix Phi (k, k), covariance W (k, k)."""

    offset: FloatArray
    matrix: FloatArray
    covariance: FloatArray

    def __post_init__(self) -> None:
        offset = _frozen_copy(self, "offset", self.offset)
        matrix = _frozen_copy(self, "matrix", self.matrix)
        covariance = _frozen_copy(self, "covariance", self.covariance)
        if offset.ndim != 1:
            raise InvalidParameterError("offset must be 1-D")
        k = offset.shape[0]
        _check_shape("matrix", matrix, (k, k))
        _check_shape("covariance", covariance, (k, k))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LinearMeasurement:
    """The prices at one date: offset d (m,), loading Z (m, k), covariance H (m, m)."""

    offset: FloatArray
    loading: FloatArray
    covariance: FloatArray

    def __post_init__(self) -> None:
        offset = _frozen_copy(self, "offset", self.offset)
        loading = _frozen_copy(self, "loading", self.loading)
        covariance = _frozen_copy(self, "covariance", self.covariance)
        if offset.ndim != 1 or loading.ndim != 2:
            raise InvalidParameterError("offset must be 1-D and loading must be 2-D")
        m = offset.shape[0]
        _check_shape("loading", loading, (m, loading.shape[1]))
        _check_shape("covariance", covariance, (m, m))


class StateSpaceModel(ABC):
    """A model in the linear Gaussian state-space form, for the Kalman filter."""

    __slots__ = ()

    @property
    @abstractmethod
    def n_states(self) -> int:
        """The number of states (k)."""

    @property
    @abstractmethod
    def n_observations(self) -> int:
        """The number of prices at each date (m)."""

    @abstractmethod
    def initial_state(self, first_log_prices: FloatArray) -> GaussianState:
        """The distribution of the state at the first date, before its prices are used."""

    @abstractmethod
    def transition(self, dt: float) -> LinearTransition:
        """The transition over a time step of `dt` years, under the real-world measure."""

    @abstractmethod
    def measurement(self, maturities: FloatArray) -> LinearMeasurement:
        """The measurement of the log prices with the times to maturity `maturities` (m,)."""
