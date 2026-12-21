"""The Schwartz-Smith (2000) two-factor model of an energy spot price, real-world measure.

The log price is the sum of a short-term deviation chi and a long-term level xi:

    ln S = chi + xi
    d chi = -kappa * chi dt + sigma_chi dW_chi
    d xi  = mu_xi dt + sigma_xi dW_xi
    dW_chi * dW_xi = rho dt
"""

import math
from dataclasses import dataclass
from typing import override

import numpy as np

from stochastic_sims_energy_markets.models._validation import check_time
from stochastic_sims_energy_markets.simulation import (
    FloatArray,
    InvalidParameterError,
    StochasticProcess,
)

_POSITIVE_FIELDS = ("kappa", "sigma_chi", "sigma_xi")


@dataclass(frozen=True, slots=True, kw_only=True)
class SchwartzSmithParams:
    """The parameters of the Schwartz-Smith two-factor model.

    - chi0: initial short-term deviation
    - xi0: initial long-term level of the log price
    - kappa: speed of mean reversion of chi, per year, > 0
    - sigma_chi: volatility of chi, per square root of a year, > 0
    - mu_xi: drift of xi, per year
    - sigma_xi: volatility of xi, per square root of a year, > 0
    - rho: correlation of the two Brownian motions, strictly between -1 and 1
    """

    chi0: float
    xi0: float
    kappa: float
    sigma_chi: float
    mu_xi: float
    sigma_xi: float
    rho: float

    def __post_init__(self) -> None:
        values = {
            "chi0": self.chi0,
            "xi0": self.xi0,
            "kappa": self.kappa,
            "sigma_chi": self.sigma_chi,
            "mu_xi": self.mu_xi,
            "sigma_xi": self.sigma_xi,
            "rho": self.rho,
        }
        for name, value in values.items():
            if not math.isfinite(value):
                raise InvalidParameterError(f"{name} must be finite, got {value}")
        for name in _POSITIVE_FIELDS:
            if values[name] <= 0:
                raise InvalidParameterError(f"{name} must be > 0, got {values[name]}")
        if not -1.0 < self.rho < 1.0:
            raise InvalidParameterError(f"rho must be strictly between -1 and 1, got {self.rho}")


class SchwartzSmith(StochasticProcess):
    """The Schwartz-Smith two-factor model. The state is [chi, xi], with 2 factors.

    The model has 2 independent Brownian motions. The diffusion matrix is the
    Cholesky factor of the instantaneous covariance, so it holds the correlation rho.
    """

    def __init__(self, params: SchwartzSmithParams) -> None:
        self._params = params
        rho = params.rho
        self._diffusion_matrix = np.array(
            [
                [params.sigma_chi, 0.0],
                [rho * params.sigma_xi, params.sigma_xi * math.sqrt(1.0 - rho * rho)],
            ],
            dtype=np.float64,
        )

    @property
    def params(self) -> SchwartzSmithParams:
        """The model parameters."""
        return self._params

    @property
    @override
    def n_factors(self) -> int:
        return 2

    @property
    @override
    def has_exact_solution(self) -> bool:
        return True

    @override
    def initial_state(self) -> FloatArray:
        return np.array([self._params.chi0, self._params.xi0], dtype=np.float64)

    @override
    def drift(self, state: FloatArray, *, t: float) -> FloatArray:
        drift = np.empty_like(state)
        drift[:, 0] = -self._params.kappa * state[:, 0]
        drift[:, 1] = self._params.mu_xi
        return drift

    @override
    def diffusion(self, state: FloatArray, *, t: float) -> FloatArray:
        return np.broadcast_to(self._diffusion_matrix, (state.shape[0], 2, 2)).copy()

    @override
    def price(self, state: FloatArray) -> FloatArray:
        return np.exp(state[:, 0] + state[:, 1])

    @override
    def exact_advance(
        self, state: FloatArray, *, t: float, dt: float, rng: np.random.Generator
    ) -> FloatArray:
        """Move [chi, xi] forward by `dt` with the exact transition.

        chi(t+dt) = chi(t) e^(-kappa dt) + eps_chi
        xi(t+dt)  = xi(t) + mu_xi dt + eps_xi

        (eps_chi, eps_xi) is bivariate normal with mean 0 and:
        Var(eps_chi) = sigma_chi^2 (1 - e^(-2 kappa dt)) / (2 kappa)
        Var(eps_xi)  = sigma_xi^2 dt
        Cov          = rho sigma_chi sigma_xi (1 - e^(-kappa dt)) / kappa
        """
        p = self._params
        var_chi = p.sigma_chi**2 * -math.expm1(-2.0 * p.kappa * dt) / (2.0 * p.kappa)
        var_xi = p.sigma_xi**2 * dt
        cov = p.rho * p.sigma_chi * p.sigma_xi * -math.expm1(-p.kappa * dt) / p.kappa
        l11 = math.sqrt(var_chi)
        l21 = cov / l11
        l22 = math.sqrt(var_xi - l21 * l21)

        z = rng.standard_normal((state.shape[0], 2))
        advanced = np.empty_like(state)
        advanced[:, 0] = state[:, 0] * math.exp(-p.kappa * dt) + l11 * z[:, 0]
        advanced[:, 1] = state[:, 1] + p.mu_xi * dt + l21 * z[:, 0] + l22 * z[:, 1]
        return advanced

    def mean_log_price(self, t: float) -> float:
        """The mean of chi(t) + xi(t): e^(-kappa t) chi0 + xi0 + mu_xi t."""
        check_time(t)
        p = self._params
        return math.exp(-p.kappa * t) * p.chi0 + p.xi0 + p.mu_xi * t

    def variance_log_price(self, t: float) -> float:
        """The variance of chi(t) + xi(t).

        (1 - e^(-2 kappa t)) sigma_chi^2 / (2 kappa) + sigma_xi^2 t
        + 2 (1 - e^(-kappa t)) rho sigma_chi sigma_xi / kappa
        """
        check_time(t)
        p = self._params
        chi_part = -math.expm1(-2.0 * p.kappa * t) * p.sigma_chi**2 / (2.0 * p.kappa)
        xi_part = p.sigma_xi**2 * t
        cross_part = 2.0 * -math.expm1(-p.kappa * t) * p.rho * p.sigma_chi * p.sigma_xi / p.kappa
        return chi_part + xi_part + cross_part
