"""The Schwartz one-factor and Schwartz-Smith models in the state-space form.

The transition uses the real-world dynamics: the risk premiums are 0. The
measurement is the log of the model's futures price, which uses the risk premiums,
plus a measurement error with the standard deviation h_i for contract i. The
parameters s0, chi0 and xi0 are not used: the filter starts from initial_state.
"""

import math
from collections.abc import Sequence
from typing import override

import numpy as np

from stochastic_sims_energy_markets.calibration.state_space import (
    GaussianState,
    LinearMeasurement,
    LinearTransition,
    StateSpaceModel,
)
from stochastic_sims_energy_markets.models import SchwartzOneFactorParams, SchwartzSmithParams
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

_XI_INITIAL_VARIANCE = 1.0
"""The variance of xi at the first date: large next to a weekly change of xi."""


def _measurement_variances(measurement_std: Sequence[float]) -> FloatArray:
    std = np.array(measurement_std, dtype=np.float64)
    if std.ndim != 1 or std.shape[0] == 0:
        raise InvalidParameterError("measurement_std must have at least 1 value")
    if not (np.all(np.isfinite(std)) and np.all(std > 0.0)):
        raise InvalidParameterError("each measurement_std must be finite and > 0")
    return std * std


def _checked_maturities(maturities: FloatArray, n_observations: int) -> FloatArray:
    tau = np.asarray(maturities, dtype=np.float64)
    if tau.shape != (n_observations,):
        raise InvalidParameterError(
            f"maturities must have the shape ({n_observations},), got {tau.shape}"
        )
    return tau


def _one_minus_exp(rate: float, t: FloatArray | float) -> FloatArray:
    """1 - e^(-rate t), accurate for a small rate t."""
    return np.asarray(-np.expm1(-rate * np.asarray(t, dtype=np.float64)), dtype=np.float64)


class SchwartzOneFactorStateSpace(StateSpaceModel):
    """The Schwartz one-factor model with the state X = ln S.

    Transition (real world): Phi = e^(-kappa dt), c = alpha (1 - e^(-kappa dt)),
    W = sigma^2 (1 - e^(-2 kappa dt)) / (2 kappa).
    Measurement: Z = e^(-kappa tau),
    d = (1 - e^(-kappa tau)) alpha_star + sigma^2 (1 - e^(-2 kappa tau)) / (4 kappa).
    Initial state: the stationary distribution N(alpha, sigma^2 / (2 kappa)).
    """

    __slots__ = ("_params", "_variances")

    def __init__(
        self, params: SchwartzOneFactorParams, *, measurement_std: Sequence[float]
    ) -> None:
        self._params = params
        self._variances = _measurement_variances(measurement_std)

    @property
    def params(self) -> SchwartzOneFactorParams:
        """The model parameters."""
        return self._params

    @property
    @override
    def n_states(self) -> int:
        return 1

    @property
    @override
    def n_observations(self) -> int:
        return int(self._variances.shape[0])

    @override
    def initial_state(self, first_log_prices: FloatArray) -> GaussianState:
        p = self._params
        return GaussianState(
            mean=np.array([p.alpha]),
            covariance=np.array([[p.sigma * p.sigma / (2.0 * p.kappa)]]),
        )

    @override
    def transition(self, dt: float) -> LinearTransition:
        p = self._params
        variance = p.sigma * p.sigma * float(_one_minus_exp(2.0 * p.kappa, dt)) / (2.0 * p.kappa)
        return LinearTransition(
            offset=np.array([p.alpha * float(_one_minus_exp(p.kappa, dt))]),
            matrix=np.array([[math.exp(-p.kappa * dt)]]),
            covariance=np.array([[variance]]),
        )

    @override
    def measurement(self, maturities: FloatArray) -> LinearMeasurement:
        p = self._params
        tau = _checked_maturities(maturities, self.n_observations)
        half_variance = p.sigma * p.sigma * _one_minus_exp(2.0 * p.kappa, tau) / (4.0 * p.kappa)
        return LinearMeasurement(
            offset=_one_minus_exp(p.kappa, tau) * p.alpha_star + half_variance,
            loading=np.exp(-p.kappa * tau)[:, np.newaxis],
            covariance=np.diag(self._variances),
        )


class SchwartzSmithStateSpace(StateSpaceModel):
    """The Schwartz-Smith model with the state (chi, xi).

    Transition (real world): Phi = diag(e^(-kappa dt), 1), c = (0, mu_xi dt), and W with
    Var chi = sigma_chi^2 (1 - e^(-2 kappa dt)) / (2 kappa), Var xi = sigma_xi^2 dt and
    Cov = rho sigma_chi sigma_xi (1 - e^(-kappa dt)) / kappa.
    Measurement: Z = (e^(-kappa tau), 1) and d = A(tau) of SchwartzSmith.futures_price.
    Initial state: chi ~ N(0, sigma_chi^2 / (2 kappa)) (stationary) and
    xi ~ N(first log price of contract 1, 1.0), not correlated.
    """

    __slots__ = ("_params", "_variances")

    def __init__(self, params: SchwartzSmithParams, *, measurement_std: Sequence[float]) -> None:
        self._params = params
        self._variances = _measurement_variances(measurement_std)

    @property
    def params(self) -> SchwartzSmithParams:
        """The model parameters."""
        return self._params

    @property
    @override
    def n_states(self) -> int:
        return 2

    @property
    @override
    def n_observations(self) -> int:
        return int(self._variances.shape[0])

    @override
    def initial_state(self, first_log_prices: FloatArray) -> GaussianState:
        p = self._params
        chi_variance = p.sigma_chi * p.sigma_chi / (2.0 * p.kappa)
        return GaussianState(
            mean=np.array([0.0, float(first_log_prices[0])]),
            covariance=np.diag([chi_variance, _XI_INITIAL_VARIANCE]),
        )

    @override
    def transition(self, dt: float) -> LinearTransition:
        p = self._params
        var_chi = p.sigma_chi**2 * float(_one_minus_exp(2.0 * p.kappa, dt)) / (2.0 * p.kappa)
        cov = p.rho * p.sigma_chi * p.sigma_xi * float(_one_minus_exp(p.kappa, dt)) / p.kappa
        return LinearTransition(
            offset=np.array([0.0, p.mu_xi * dt]),
            matrix=np.diag([math.exp(-p.kappa * dt), 1.0]),
            covariance=np.array([[var_chi, cov], [cov, p.sigma_xi**2 * dt]]),
        )

    @override
    def measurement(self, maturities: FloatArray) -> LinearMeasurement:
        p = self._params
        tau = _checked_maturities(maturities, self.n_observations)
        decay = _one_minus_exp(p.kappa, tau)
        variance = (
            _one_minus_exp(2.0 * p.kappa, tau) * p.sigma_chi**2 / (2.0 * p.kappa)
            + p.sigma_xi**2 * tau
            + 2.0 * decay * p.rho * p.sigma_chi * p.sigma_xi / p.kappa
        )
        offset = (p.mu_xi - p.lambda_xi) * tau - decay * p.lambda_chi / p.kappa + 0.5 * variance
        return LinearMeasurement(
            offset=offset,
            loading=np.column_stack([np.exp(-p.kappa * tau), np.ones_like(tau)]),
            covariance=np.diag(self._variances),
        )
