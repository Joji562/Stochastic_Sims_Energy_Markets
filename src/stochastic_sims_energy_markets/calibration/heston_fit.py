"""Two-stage estimators of the Heston and HestonJump parameters from log prices.

Stage 1 measures the hidden variance with the realized variance of blocks of returns.
Stage 2 fits each SDE with a regression. The method is fast, but it is not maximum
likelihood: sigma_v is too high and rho is too near 0, because the realized variance
is a noisy measure of v (see the design of change 01-add-spot-calibration).
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from stochastic_sims_energy_markets.calibration._series import check_positive, checked_series
from stochastic_sims_energy_markets.market._checks import check_whole_number
from stochastic_sims_energy_markets.models import (
    CompoundPoissonJumps,
    HestonParams,
    NormalJumpSizes,
)
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

type BoolArray = npt.NDArray[np.bool_]

_DEFAULT_WINDOW = 21
_MIN_BLOCKS = 4
_DEFAULT_THRESHOLD = 4.0


class EstimationError(ValueError):
    """The data gives no valid estimate, for example a log price that does not revert."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HestonFit:
    """The two-stage fit of the Heston model.

    - params: the estimates; v0 is the last realized variance, s0 is e^(last log price)
    - realized_variance: the realized variance of each block, per year (read-only)
    """

    params: HestonParams
    realized_variance: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class JumpDetection:
    """The returns flagged as jumps, and the jumps fitted to them.

    - flags: True for each flagged return (read-only)
    - jumps: intensity = flags per year; NormalJumpSizes with the mean and the std of
      the flagged returns (0 when there are too few flags)
    """

    flags: BoolArray
    jumps: CompoundPoissonJumps


def detect_jumps(
    returns: FloatArray,
    *,
    dt: float,
    window: int = _DEFAULT_WINDOW,
    threshold: float = _DEFAULT_THRESHOLD,
) -> JumpDetection:
    """Flag the returns r_t with |r_t| > threshold sqrt(b_t), for t >= window.

    b_t = (pi / 2) * mean of |r_j| |r_(j+1)| for j = t - window .. t - 2 is the bipower
    variation of the previous returns. One jump makes only one factor of a product
    large, so b_t stays near the diffusion variance of one step.
    """
    check_whole_number(window, name="window", low=3)
    check_positive(dt, name="dt")
    check_positive(threshold, name="threshold")
    values = checked_series(returns, name="returns", min_length=window + 1)
    flags = _jump_flags(values, window=window, threshold=threshold)
    flags.flags.writeable = False
    return JumpDetection(
        flags=flags, jumps=_fitted_jumps(values[flags], years=values.shape[0] * dt)
    )


def _jump_flags(returns: FloatArray, *, window: int, threshold: float) -> BoolArray:
    size = np.abs(returns)
    sums = np.concatenate([[0.0], np.cumsum(size[1:] * size[:-1])])
    t = np.arange(window, returns.shape[0])
    bipower = (math.pi / 2.0) * (sums[t - 1] - sums[t - window]) / (window - 1)
    flags = np.zeros(returns.shape[0], dtype=np.bool_)
    flags[window:] = size[window:] > threshold * np.sqrt(bipower)
    return flags


def _fitted_jumps(flagged: FloatArray, *, years: float) -> CompoundPoissonJumps:
    count = flagged.shape[0]
    mean = float(np.mean(flagged)) if count > 0 else 0.0
    std = float(np.std(flagged, ddof=1)) if count > 1 else 0.0
    return CompoundPoissonJumps(intensity=count / years, sizes=NormalJumpSizes(mean=mean, std=std))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HestonJumpFit:
    """The two-stage fit of the HestonJump model.

    - params: the Heston part; alpha is corrected for the mean effect of the jumps
    - jumps: the jumps that detect_jumps found
    - realized_variance: the realized variance of the clean returns (read-only)
    - jump_flags: the flags of detect_jumps (read-only)
    """

    params: HestonParams
    jumps: CompoundPoissonJumps
    realized_variance: FloatArray
    jump_flags: BoolArray


def fit_heston_jump_two_stage(
    log_prices: FloatArray,
    *,
    dt: float,
    window: int = _DEFAULT_WINDOW,
    threshold: float = _DEFAULT_THRESHOLD,
) -> HestonJumpFit:
    """Estimate the HestonJump parameters: detect the jumps, then do the two stages.

    The variance stage uses the returns with each flagged return set to 0. The X stage
    uses the full log prices, because each jump decays at the speed kappa_x. Thus the
    AR(1) mean is alpha + intensity m / kappa_x, and alpha = c / (1 - phi) - intensity m / kappa_x.
    """
    prices = _checked_prices(log_prices, dt=dt, window=window)
    returns = np.diff(prices)
    detection = detect_jumps(returns, dt=dt, window=window, threshold=threshold)
    clean = np.where(detection.flags, 0.0, returns)
    jump_mean = detection.jumps.intensity * detection.jumps.sizes.first_moment
    fit = _two_stage(prices, clean, dt=dt, window=window, jump_mean_rate=jump_mean)
    return HestonJumpFit(
        params=fit.params,
        jumps=detection.jumps,
        realized_variance=fit.realized_variance,
        jump_flags=detection.flags,
    )


@dataclass(frozen=True, slots=True)
class _PriceStage:
    kappa_x: float
    level: float
    residuals: FloatArray


@dataclass(frozen=True, slots=True)
class _VarianceStage:
    kappa_v: float
    theta: float
    sigma_v: float
    residuals: FloatArray


def fit_heston_two_stage(
    log_prices: FloatArray, *, dt: float, window: int = _DEFAULT_WINDOW
) -> HestonFit:
    """Estimate the Heston parameters from daily log prices with two stages.

    1. v_k = (sum of r^2 in block k) / h, with blocks of `window` returns and h = window dt.
    2. X stage: X_(k+1) = c + phi X_k at the block ends; kappa_x = -ln(phi) / h and
       alpha = c / (1 - phi). Variance stage: the CIR Euler step divided by sqrt(v_k).
       rho is the correlation of the two residuals.
    """
    prices = _checked_prices(log_prices, dt=dt, window=window)
    return _two_stage(prices, np.diff(prices), dt=dt, window=window, jump_mean_rate=0.0)


def _checked_prices(log_prices: FloatArray, *, dt: float, window: int) -> FloatArray:
    check_whole_number(window, name="window", low=2)
    check_positive(dt, name="dt")
    return checked_series(log_prices, name="log_prices", min_length=_MIN_BLOCKS * window + 1)


def _two_stage(
    prices: FloatArray,
    variance_returns: FloatArray,
    *,
    dt: float,
    window: int,
    jump_mean_rate: float,
) -> HestonFit:
    h = window * dt
    realized = _realized_variance(variance_returns, window=window, h=h)
    price = _price_stage(prices, window=window, h=h)
    variance = _variance_stage(realized, h=h)
    rho = float(np.corrcoef(price.residuals[1:], variance.residuals)[0, 1])
    try:
        params = HestonParams(
            s0=math.exp(float(prices[-1])),
            v0=float(realized[-1]),
            kappa_x=price.kappa_x,
            alpha=price.level - jump_mean_rate / price.kappa_x,
            kappa_v=variance.kappa_v,
            theta=variance.theta,
            sigma_v=variance.sigma_v,
            rho=rho,
        )
    except InvalidParameterError as error:
        raise EstimationError(f"the estimates are not valid Heston parameters: {error}") from None
    realized.flags.writeable = False
    return HestonFit(params=params, realized_variance=realized)


def _realized_variance(returns: FloatArray, *, window: int, h: float) -> FloatArray:
    n_blocks = returns.shape[0] // window
    blocks = returns[: n_blocks * window].reshape(n_blocks, window)
    realized = np.sum(blocks**2, axis=1) / h
    if not bool(np.all(realized > 0.0)):
        raise EstimationError("a block has a realized variance of 0")
    return realized


def _price_stage(prices: FloatArray, *, window: int, h: float) -> _PriceStage:
    n_blocks = (prices.shape[0] - 1) // window
    ends = prices[: n_blocks * window + 1 : window]
    design = np.column_stack([np.ones(n_blocks), ends[:-1]])
    coefficients = np.linalg.lstsq(design, ends[1:], rcond=None)[0]
    c, phi = float(coefficients[0]), float(coefficients[1])
    if not 0.0 < phi < 1.0:
        raise EstimationError(f"the log price does not revert: phi = {phi} is not in (0, 1)")
    return _PriceStage(
        kappa_x=-math.log(phi) / h,
        level=c / (1.0 - phi),
        residuals=ends[1:] - design @ coefficients,
    )


def _variance_stage(realized: FloatArray, *, h: float) -> _VarianceStage:
    root = np.sqrt(realized[:-1])
    target = (realized[1:] - realized[:-1]) / root
    design = np.column_stack([h / root, -h * root])
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    kappa_theta, kappa_v = float(coefficients[0]), float(coefficients[1])
    if not (kappa_v > 0.0 and kappa_theta > 0.0):
        raise EstimationError(
            f"the variance does not revert: kappa_v = {kappa_v}, kappa_v theta = {kappa_theta}"
        )
    residuals = target - design @ coefficients
    return _VarianceStage(
        kappa_v=kappa_v,
        theta=kappa_theta / kappa_v,
        sigma_v=float(np.std(residuals, ddof=2)) / math.sqrt(h),
        residuals=residuals,
    )
