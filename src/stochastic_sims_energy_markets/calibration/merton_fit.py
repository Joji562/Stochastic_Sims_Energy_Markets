"""The exact Merton log-likelihood of log prices, and its maximum likelihood fit."""

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp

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
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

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
    sizes = _normal_sizes(start_jumps)
    if not sizes.std > 0.0:
        raise InvalidParameterError(f"the start jump std must be > 0, got {sizes.std}")
    if not start_jumps.intensity > 0.0:
        raise InvalidParameterError(
            f"the start jump intensity must be > 0, got {start_jumps.intensity}"
        )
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
    _normal_sizes(jumps)
    return _log_likelihood(np.diff(prices), params=params, jumps=jumps, dt=dt, n_max=n_max)


def _normal_sizes(jumps: CompoundPoissonJumps) -> NormalJumpSizes:
    sizes = jumps.sizes
    if not isinstance(sizes, NormalJumpSizes):
        raise InvalidParameterError(
            f"the Merton likelihood needs NormalJumpSizes, got {type(sizes).__name__}"
        )
    return sizes


def _log_likelihood(
    returns: FloatArray,
    *,
    params: MertonParams,
    jumps: CompoundPoissonJumps,
    dt: float,
    n_max: int,
) -> float:
    sizes = _normal_sizes(jumps)
    mean, std = sizes.mean, sizes.std
    compensator = jumps.intensity * math.expm1(mean + 0.5 * std * std)
    drift = (params.mu - 0.5 * params.sigma**2 - compensator) * dt
    rate = jumps.intensity * dt
    n = np.arange(n_max + 1 if rate > 0.0 else 1, dtype=np.float64)
    log_weight = -rate + n * math.log(rate) - gammaln(n + 1.0) if rate > 0.0 else np.zeros(1)
    variance = params.sigma**2 * dt + n * std * std
    z = returns[:, np.newaxis] - drift - n * mean
    log_terms = log_weight - 0.5 * np.log(2.0 * math.pi * variance) - z * z / (2.0 * variance)
    return float(np.sum(logsumexp(log_terms, axis=1)))
