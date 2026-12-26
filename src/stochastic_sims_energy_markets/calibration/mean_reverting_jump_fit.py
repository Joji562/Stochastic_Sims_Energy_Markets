"""The log-likelihood of log prices under the mean-reverting jump model, and its fit."""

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
from stochastic_sims_energy_markets.calibration.heston_fit import _price_stage
from stochastic_sims_energy_markets.market._checks import check_whole_number
from stochastic_sims_energy_markets.models import (
    CompoundPoissonJumps,
    MeanRevertingJumpParams,
    NormalJumpSizes,
)
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

_DEFAULT_TERMS = 10
"""The largest number of jumps in one step that the mixture counts."""

_MIN_LENGTH_FOR_START = 4
"""The AR(1) start needs 3 residuals: the regression removes 2 degrees of freedom."""

_MODEL = "mean-reverting jump"
_NAMES = ("kappa", "alpha", "sigma", "intensity", "jump_mean", "jump_std")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MeanRevertingJumpFit:
    """The fit of the mean-reverting jump model.

    - params: the fitted kappa, alpha and sigma; s0 is e^(last log price)
    - jumps: the fitted compound Poisson jumps with normal sizes
    - result: the FitResult, with the standard errors by name
    """

    params: MeanRevertingJumpParams
    jumps: CompoundPoissonJumps
    result: FitResult


def fit_mean_reverting_jump(
    log_prices: FloatArray,
    *,
    dt: float,
    start_jumps: CompoundPoissonJumps,
    start: MeanRevertingJumpParams | None = None,
) -> MeanRevertingJumpFit:
    """Fit kappa, alpha, sigma, intensity, jump_mean and jump_std by maximum likelihood.

    The transforms are Positive, Free, Positive, Positive, Free and Positive. When `start`
    is None, an AR(1) regression of the log prices gives the start kappa, alpha and sigma.
    """
    prices = checked_series(log_prices, name="log_prices", min_length=2)
    check_positive(dt, name="dt")
    sizes = checked_start_sizes(start_jumps, model=_MODEL)
    if start is None:
        start = _ar1_start(prices, dt=dt)

    def model_of(theta: FloatArray) -> tuple[MeanRevertingJumpParams, CompoundPoissonJumps]:
        params = MeanRevertingJumpParams(
            s0=math.exp(float(prices[-1])),
            kappa=float(theta[0]),
            alpha=float(theta[1]),
            sigma=float(theta[2]),
        )
        jumps = CompoundPoissonJumps(
            intensity=float(theta[3]),
            sizes=NormalJumpSizes(mean=float(theta[4]), std=float(theta[5])),
        )
        return params, jumps

    def log_likelihood(theta: FloatArray) -> float:
        params, jumps = model_of(theta)
        return _log_likelihood(prices, params=params, jumps=jumps, dt=dt, n_max=_DEFAULT_TERMS)

    result = fit_maximum_likelihood(
        log_likelihood,
        start=(start.kappa, start.alpha, start.sigma, start_jumps.intensity, sizes.mean, sizes.std),
        transforms=(Positive(), Free(), Positive(), Positive(), Free(), Positive()),
        names=_NAMES,
    )
    params, jumps = model_of(result.values)
    return MeanRevertingJumpFit(params=params, jumps=jumps, result=result)


def mean_reverting_jump_log_likelihood(
    log_prices: FloatArray,
    *,
    params: MeanRevertingJumpParams,
    jumps: CompoundPoissonJumps,
    dt: float,
    n_max: int = _DEFAULT_TERMS,
) -> float:
    """The sum of ln p(x_(t+1) | x_t) over the steps, with p a Poisson mixture of normals.

    p = sum over n = 0 .. n_max of Poisson(n; intensity dt) N(x_(t+1); a_t + n m, b + n s^2)
    a_t = x_t e^(-kappa dt) + alpha (1 - e^(-kappa dt))
    b = sigma^2 (1 - e^(-2 kappa dt)) / (2 kappa)

    This is the exact Ornstein-Uhlenbeck step plus the jumps of the step, without their
    decay in that step. The jump sizes must be NormalJumpSizes.
    """
    prices = checked_series(log_prices, name="log_prices", min_length=2)
    check_positive(dt, name="dt")
    check_whole_number(n_max, name="n_max", low=1)
    normal_sizes(jumps, model=_MODEL)
    return _log_likelihood(prices, params=params, jumps=jumps, dt=dt, n_max=n_max)


def _ar1_start(prices: FloatArray, *, dt: float) -> MeanRevertingJumpParams:
    """Start values from the AR(1) regression of the price stage of the Heston fit.

    With a window of 1 the stage regresses each log price on the previous one. It raises
    EstimationError if phi is not in (0, 1). sigma comes from the residual std.
    """
    if prices.shape[0] < _MIN_LENGTH_FOR_START:
        raise InvalidParameterError(
            f"log_prices needs at least {_MIN_LENGTH_FOR_START} values for the AR(1) start, "
            f"got {prices.shape[0]}"
        )
    stage = _price_stage(prices, window=1, h=dt)
    phi = math.exp(-stage.kappa_x * dt)
    residual_std = float(np.std(stage.residuals, ddof=2))
    sigma = residual_std * math.sqrt(2.0 * stage.kappa_x / (1.0 - phi * phi))
    return MeanRevertingJumpParams(
        s0=math.exp(float(prices[-1])), kappa=stage.kappa_x, alpha=stage.level, sigma=sigma
    )


def _log_likelihood(
    prices: FloatArray,
    *,
    params: MeanRevertingJumpParams,
    jumps: CompoundPoissonJumps,
    dt: float,
    n_max: int,
) -> float:
    decay = math.exp(-params.kappa * dt)
    means = prices[:-1] * decay + params.alpha * -math.expm1(-params.kappa * dt)
    base_variance = params.sigma**2 * -math.expm1(-2.0 * params.kappa * dt) / (2.0 * params.kappa)
    sizes = normal_sizes(jumps, model=_MODEL)
    return normal_mixture_log_likelihood(
        prices[1:] - means,
        base_variance=base_variance,
        rate=jumps.intensity * dt,
        sizes=sizes,
        n_max=n_max,
    )
