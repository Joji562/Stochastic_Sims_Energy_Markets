"""The conditional draws and the variance target of the Heston Gibbs sampler.

The functions here have no knowledge of the sweep order. `heston_mcmc` calls them.
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import expit

from stochastic_sims_energy_markets.models import NormalJumpSizes
from stochastic_sims_energy_markets.simulation import FloatArray

type IntArray = npt.NDArray[np.intp]
type BoolArray = npt.NDArray[np.bool_]


@dataclass(slots=True, kw_only=True, eq=False)
class GibbsState:
    """The current values of all the unknowns of the sampler. The sweep changes them in place.

    With n + 1 log prices X_0 .. X_n:

    - log_prices, variance: (n + 1,); variance holds v_0 .. v_n, all > 0
    - jump_days, jump_sizes: (n,); jump_sizes is 0 where jump_days is False
    - beta0, beta1: the price drift beta0 + beta1 X_t of one step
    - gamma0, gamma1: the variance drift gamma0 + gamma1 v_t of one step
    - phi, omega: sigma_v rho and sigma_v^2 (1 - rho^2)
    - rate: lambda dt; jump_mean, jump_variance: mu_J and sigma_J^2
    """

    log_prices: FloatArray
    dt: float
    variance: FloatArray
    jump_days: BoolArray
    jump_sizes: FloatArray
    beta0: float
    beta1: float
    gamma0: float
    gamma1: float
    phi: float
    omega: float
    rate: float
    jump_mean: float
    jump_variance: float


def _price_changes(state: GibbsState) -> FloatArray:
    """X_(t+1) - X_t - beta0 - beta1 X_t - B_t J_t, shape (n,)."""
    x = state.log_prices
    return np.asarray(
        np.diff(x) - state.beta0 - state.beta1 * x[:-1] - state.jump_sizes, dtype=np.float64
    )


def _variance_changes(state: GibbsState, start: FloatArray, end: FloatArray) -> FloatArray:
    """v_(t+1) - v_t - gamma0 - gamma1 v_t, for the given start and end values."""
    return np.asarray(end - start * (1.0 + state.gamma1) - state.gamma0, dtype=np.float64)


def price_shocks(state: GibbsState) -> FloatArray:
    """e_t = (X_(t+1) - X_t - beta0 - beta1 X_t - B_t J_t) / sqrt(v_t dt), shape (n,)."""
    return np.asarray(
        _price_changes(state) / np.sqrt(state.variance[:-1] * state.dt), dtype=np.float64
    )


def variance_shocks(state: GibbsState) -> FloatArray:
    """w_t = (v_(t+1) - v_t - gamma0 - gamma1 v_t) / sqrt(v_t dt), shape (n,)."""
    v = state.variance
    change = _variance_changes(state, v[:-1], v[1:])
    return np.asarray(change / np.sqrt(v[:-1] * state.dt), dtype=np.float64)


def variance_log_target(
    state: GibbsState, candidate: FloatArray, *, indexes: IntArray
) -> FloatArray:
    """The log target of v_t for each t in `indexes`, with v_t = `candidate` there.

    All the other dates keep their current values. The terms (constants left out) are
    -ln v_t - e_t^2 / 2 - (w_t - phi e_t)^2 / (2 omega) for t < n, and
    -(w_(t-1) - phi e_(t-1))^2 / (2 omega) for t > 0.
    """
    n = state.jump_sizes.shape[0]
    v, dt, phi, omega = state.variance, state.dt, state.phi, state.omega
    changes = _price_changes(state)
    target = np.zeros(indexes.shape[0])

    after = indexes < n
    t, value = indexes[after], candidate[after]
    root = np.sqrt(value * dt)
    shock = changes[t] / root
    variance_shock = _variance_changes(state, value, v[t + 1]) / root
    target[after] = (
        -np.log(value) - 0.5 * shock * shock - (variance_shock - phi * shock) ** 2 / (2.0 * omega)
    )

    before = indexes > 0
    s = indexes[before] - 1
    root_before = np.sqrt(v[s] * dt)
    shock_before = changes[s] / root_before
    variance_before = _variance_changes(state, v[s], candidate[before]) / root_before
    target[before] -= (variance_before - phi * shock_before) ** 2 / (2.0 * omega)
    return target


_GROW = 1.02
_SHRINK = 0.99
_MIN_STEP = 0.01
_MAX_STEP = 2.0


def update_variance(
    state: GibbsState, step_sizes: FloatArray, *, adapt: bool, rng: np.random.Generator
) -> int:
    """One Metropolis-Hastings update of all of v_0 .. v_n. Return the number of accepted proposals.

    The even dates move together, then the odd dates. The proposal is
    ln v' = ln v_t + h_t z. With `adapt`, h_t (`step_sizes`, changed in place) is multiplied
    by 1.02 after an accepted proposal and by 0.99 after a refused one, from 0.01 to 2.
    """
    accepted = 0
    for parity in (0, 1):
        indexes = np.arange(parity, state.variance.shape[0], 2)
        current = state.variance[indexes]
        proposal = current * np.exp(step_sizes[indexes] * rng.standard_normal(indexes.shape[0]))
        log_ratio = (
            variance_log_target(state, proposal, indexes=indexes)
            - variance_log_target(state, current, indexes=indexes)
            + np.log(proposal / current)
        )
        accept = np.log(rng.random(indexes.shape[0])) < log_ratio
        state.variance[indexes] = np.where(accept, proposal, current)
        accepted += int(np.sum(accept))
        if adapt:
            factor = np.where(accept, _GROW, _SHRINK)
            step_sizes[indexes] = np.clip(step_sizes[indexes] * factor, _MIN_STEP, _MAX_STEP)
    return accepted


@dataclass(frozen=True, slots=True, kw_only=True)
class NigPrior:
    """The normal-inverse-gamma prior of a slope g and a noise variance w.

    g | w ~ N(0, w / precision), w ~ IG(shape, scale).
    """

    precision: float
    shape: float
    scale: float


def draw_regression(
    regressors: FloatArray,
    targets: FloatArray,
    *,
    noise_variance: float,
    prior_variance: float,
    rng: np.random.Generator,
) -> FloatArray:
    """One draw of the coefficients b of z = R b + noise, noise ~ N(0, noise_variance).

    The prior is b ~ N(0, prior_variance I). The posterior is N(m, V), with
    V = (R'R / s^2 + I / tau^2)^-1 and m = V R'z / s^2.
    """
    k = regressors.shape[1]
    precision = regressors.T @ regressors / noise_variance + np.eye(k) / prior_variance
    mean = np.linalg.solve(precision, regressors.T @ targets / noise_variance)
    factor = np.linalg.cholesky(precision)
    return np.asarray(mean + np.linalg.solve(factor.T, rng.standard_normal(k)), dtype=np.float64)


def draw_slope_and_noise(
    x: FloatArray, y: FloatArray, *, prior: NigPrior, rng: np.random.Generator
) -> tuple[float, float]:
    """One draw of (g, w) for y = g x + noise, noise ~ N(0, w), with the prior `prior`.

    w ~ IG(a0 + N/2, b0 + (sum y^2 - k_N g_hat^2) / 2), then g ~ N(g_hat, w / k_N), with
    k_N = k0 + sum x^2 and g_hat = sum x y / k_N. With N = 0 the draw is from the prior.
    """
    precision = prior.precision + float(x @ x)
    slope = float(x @ y) / precision
    shape = prior.shape + 0.5 * x.shape[0]
    scale = prior.scale + 0.5 * (float(y @ y) - precision * slope * slope)
    noise_variance = scale / float(rng.gamma(shape))
    drawn_slope = slope + math.sqrt(noise_variance / precision) * float(rng.standard_normal())
    return drawn_slope, noise_variance


def _log_normal_density(x: FloatArray, mean: float, variance: FloatArray) -> FloatArray:
    return np.asarray(
        -0.5 * np.log(2.0 * math.pi * variance) - (x - mean) ** 2 / (2.0 * variance),
        dtype=np.float64,
    )


def jump_probability(
    residuals: FloatArray,
    return_variance: FloatArray,
    *,
    rate: float,
    sizes: NormalJumpSizes,
) -> FloatArray:
    """P(jump) of each step, with the jump size integrated out.

    p N(r; m, q^2 + s^2) / (p N(r; m, q^2 + s^2) + (1 - p) N(r; 0, q^2)), with p = `rate`,
    r = `residuals`, q^2 = `return_variance`, m and s from `sizes`. The calculation uses
    the log odds, so a very large residual gives 1 and not NaN.
    """
    jump_variance = return_variance + sizes.std * sizes.std
    log_odds = (
        math.log(rate)
        - math.log1p(-rate)
        + _log_normal_density(residuals, sizes.mean, jump_variance)
        - _log_normal_density(residuals, 0.0, return_variance)
    )
    return np.asarray(expit(log_odds), dtype=np.float64)
