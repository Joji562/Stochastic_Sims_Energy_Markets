"""The exact Merton log-likelihood of log prices, and its maximum likelihood fit."""

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from stochastic_sims_energy_markets.calibration._mixture import (
    checked_start_sizes,
    normal_mixture_log_likelihood,
    normal_sizes,
)
from stochastic_sims_energy_markets.calibration._series import check_positive, checked_series
from stochastic_sims_energy_markets.calibration.fit import (
    FitResult,
    Free,
    Positive,
    fit_maximum_likelihood,
)
from stochastic_sims_energy_markets.market._checks import check_whole_number
from stochastic_sims_energy_markets.models import (
    CompoundPoissonJumps,
    MertonParams,
    NormalJumpSizes,
)
from stochastic_sims_energy_markets.simulation import FloatArray

_DEFAULT_TERMS = 10
"""The largest number of jumps in one step that the mixture counts."""


_NAMES = ("mu", "sigma", "intensity", "jump_mean", "jump_std")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MertonFit:
    """The fit of the Merton model.

    - params: the fitted mu and sigma; s0 is e^(last log price)
    - jumps: the fitted compound Poisson jumps with normal sizes
    - result: the FitResult, with the standard errors by name
    """

    params: MertonParams
    jumps: CompoundPoissonJumps
    result: FitResult


def fit_merton(
    log_prices: FloatArray,
    *,
    dt: float,
    start: MertonParams,
    start_jumps: CompoundPoissonJumps,
) -> MertonFit:
    """Fit mu, sigma, intensity, jump_mean and jump_std by maximum likelihood.

    The transforms are Free, Positive, Positive, Free and Positive.
    """
    prices = checked_series(log_prices, name="log_prices", min_length=2)
    check_positive(dt, name="dt")
    sizes = checked_start_sizes(start_jumps, model="Merton")
    returns = np.diff(prices)

    def model_of(theta: FloatArray) -> tuple[MertonParams, CompoundPoissonJumps]:
        params = dataclasses.replace(start, mu=float(theta[0]), sigma=float(theta[1]))
        jumps = CompoundPoissonJumps(
            intensity=float(theta[2]),
            sizes=NormalJumpSizes(mean=float(theta[3]), std=float(theta[4])),
        )
        return params, jumps

    def log_likelihood(theta: FloatArray) -> float:
        params, jumps = model_of(theta)
        return _log_likelihood(returns, params=params, jumps=jumps, dt=dt, n_max=_DEFAULT_TERMS)

    result = fit_maximum_likelihood(
        log_likelihood,
        start=(start.mu, start.sigma, start_jumps.intensity, sizes.mean, sizes.std),
        transforms=(Free(), Positive(), Positive(), Free(), Positive()),
        names=_NAMES,
    )
    params, jumps = model_of(result.values)
    params = dataclasses.replace(params, s0=math.exp(float(prices[-1])))
    return MertonFit(params=params, jumps=jumps, result=result)


def merton_log_likelihood(
    log_prices: FloatArray,
    *,
    params: MertonParams,
    jumps: CompoundPoissonJumps,
    dt: float,
    n_max: int = _DEFAULT_TERMS,
) -> float:
    """The sum of ln p(r) over the log returns r, with p the Poisson mixture of normals.

    p(r) = sum over n = 0 .. n_max of Poisson(n; intensity dt) N(r; a + n m, sigma^2 dt + n s^2)
    a = (mu - sigma^2 / 2 - intensity k) dt,  k = e^(m + s^2 / 2) - 1

    This is the drift of Merton.exact_advance. The jump sizes must be NormalJumpSizes.
    """
    prices = checked_series(log_prices, name="log_prices", min_length=2)
    check_positive(dt, name="dt")
    check_whole_number(n_max, name="n_max", low=1)
    normal_sizes(jumps, model="Merton")
    return _log_likelihood(np.diff(prices), params=params, jumps=jumps, dt=dt, n_max=n_max)


def _log_likelihood(
    returns: FloatArray,
    *,
    params: MertonParams,
    jumps: CompoundPoissonJumps,
    dt: float,
    n_max: int,
) -> float:
    sizes = normal_sizes(jumps, model="Merton")
    compensator = jumps.intensity * math.expm1(sizes.mean + 0.5 * sizes.std * sizes.std)
    drift = (params.mu - 0.5 * params.sigma**2 - compensator) * dt
    return normal_mixture_log_likelihood(
        returns - drift,
        base_variance=params.sigma**2 * dt,
        rate=jumps.intensity * dt,
        sizes=sizes,
        n_max=n_max,
    )
