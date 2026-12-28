"""The Bayesian MCMC fit of HestonJump, or Heston without jumps, to daily log prices.

A Gibbs sampler (Eraker, Johannes and Polson, 2003) draws the variance path, the jumps
and the parameters from their joint posterior. The Euler step of one observation
interval gives the model of the data. See the design of change 01-add-heston-mcmc.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields

import numpy as np

from stochastic_sims_energy_markets.calibration._gibbs import (
    BoolArray,
    GibbsState,
    NigPrior,
    draw_regression,
    draw_slope_and_noise,
    jump_probability,
    price_shocks,
    update_variance,
    variance_shocks,
)
from stochastic_sims_energy_markets.calibration._mixture import normal_sizes
from stochastic_sims_energy_markets.calibration.heston_fit import (
    fit_heston_jump_two_stage,
    fit_heston_two_stage,
)
from stochastic_sims_energy_markets.market._checks import check_whole_number
from stochastic_sims_energy_markets.models import (
    CompoundPoissonJumps,
    HestonParams,
    NormalJumpSizes,
)
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

_START_WINDOW = 21
"""The width of the centered moving mean of the squared returns of the start variance path."""

_START_CAP = 9.0
"""A squared return counts at most _START_CAP times the mean squared return."""

_START_FLOOR = 0.05
"""The start variance is at least _START_FLOOR times the mean squared return per year."""

_START_STEP = 0.5
"""The start step size h_t of the variance proposals."""

_MAX_REGRESSION_DRAWS = 100
"""A drift step draws at most this number of times, then keeps the current coefficients."""

_HESTON_NAMES = ("kappa_x", "alpha", "kappa_v", "theta", "sigma_v", "rho")
_JUMP_NAMES = ("intensity", "jump_mean", "jump_std")


@dataclass(frozen=True, slots=True, kw_only=True)
class HestonPriors:
    """The priors of the Heston sampler. All the values must be finite and > 0.

    - drift_variance: the prior variance of each drift coefficient (beta0, beta1, gamma0,
      gamma1); the price intercept is the intercept at the mean log price
    - phi_precision, omega_shape, omega_scale: phi | omega ~ N(0, omega / phi_precision),
      omega ~ IG(omega_shape, omega_scale), with phi = sigma_v rho and
      omega = sigma_v^2 (1 - rho^2)
    - rate_alpha, rate_beta: lambda dt ~ Beta(rate_alpha, rate_beta)
    - jump_mean_precision, jump_variance_shape, jump_variance_scale:
      mu_J | sigma_J^2 ~ N(0, sigma_J^2 / jump_mean_precision),
      sigma_J^2 ~ IG(jump_variance_shape, jump_variance_scale)
    """

    drift_variance: float = 1.0
    phi_precision: float = 0.01
    omega_shape: float = 2.0
    omega_scale: float = 0.05
    rate_alpha: float = 2.0
    rate_beta: float = 200.0
    jump_mean_precision: float = 0.1
    jump_variance_shape: float = 10.0
    jump_variance_scale: float = 0.025

    def __post_init__(self) -> None:
        for prior in fields(self):
            value = getattr(self, prior.name)
            if not (math.isfinite(value) and value > 0.0):
                raise InvalidParameterError(f"{prior.name} must be finite and > 0, got {value}")


@dataclass(frozen=True, slots=True, kw_only=True)
class McmcSettings:
    """The run settings of the Heston sampler.

    - n_sweeps: the number of sweeps, the burn-in included, a whole number >= 2
    - burn_in: the number of sweeps that are not kept, from 1 to n_sweeps - 1
    - jumps: True fits HestonJump, False fits Heston (no jumps)
    """

    n_sweeps: int = 20000
    burn_in: int = 5000
    jumps: bool = True

    def __post_init__(self) -> None:
        check_whole_number(self.n_sweeps, name="n_sweeps", low=2)
        check_whole_number(self.burn_in, name="burn_in", low=1, high=self.n_sweeps - 1)
        if not isinstance(self.jumps, bool):
            raise InvalidParameterError(f"jumps must be a bool, got {self.jumps!r}")


def _start_variance(returns: FloatArray, *, dt: float) -> FloatArray:
    """The centered moving mean of the capped squared returns per year, v_0 .. v_n."""
    squared = returns * returns
    mean = float(np.mean(squared))
    capped = np.minimum(squared, _START_CAP * mean)
    kernel = np.ones(_START_WINDOW)
    sums = np.convolve(capped, kernel, mode="same")
    counts = np.convolve(np.ones_like(capped), kernel, mode="same")
    path = np.maximum(sums / counts, _START_FLOOR * mean) / dt
    return np.append(path, path[-1])


def _start_jumps(
    detected: CompoundPoissonJumps, *, dt: float, priors: HestonPriors
) -> tuple[float, float, float]:
    """The start (lambda dt, mu_J, sigma_J^2): the detected values, or the prior means if 0.

    The inverse-gamma prior of sigma_J^2 has no mean if its shape is <= 1: then its mode.
    """
    sizes = normal_sizes(detected, model="HestonJump")
    rate = detected.intensity * dt
    if not rate > 0.0:
        rate = priors.rate_alpha / (priors.rate_alpha + priors.rate_beta)
    variance = sizes.std * sizes.std
    if not variance > 0.0:
        shape, scale = priors.jump_variance_shape, priors.jump_variance_scale
        variance = scale / (shape - 1.0) if shape > 1.0 else scale / (shape + 1.0)
    return rate, sizes.mean, variance


def _start_fit(
    log_prices: FloatArray, *, dt: float, jumps: bool
) -> tuple[HestonParams, CompoundPoissonJumps, BoolArray]:
    """The two-stage parameters, jumps and jump flags. Without jumps there are no flags."""
    if jumps:
        fit = fit_heston_jump_two_stage(log_prices, dt=dt)
        return fit.params, fit.jumps, fit.jump_flags.copy()
    params = fit_heston_two_stage(log_prices, dt=dt).params
    no_jumps = CompoundPoissonJumps(intensity=0.0, sizes=NormalJumpSizes(mean=0.0, std=0.0))
    return params, no_jumps, np.zeros(np.shape(log_prices)[0] - 1, dtype=np.bool_)


def _start_state(
    log_prices: FloatArray, *, dt: float, jumps: bool, priors: HestonPriors
) -> GibbsState:
    """The start values of the sampler, from the two-stage fit.

    The two-stage fit also does the input checks of `log_prices` and `dt`.
    """
    params, detected, flags = _start_fit(log_prices, dt=dt, jumps=jumps)
    prices = np.asarray(log_prices, dtype=np.float64).copy()
    returns = np.diff(prices)
    rate, jump_mean, jump_variance = _start_jumps(detected, dt=dt, priors=priors)
    kx, kv, sv, rho = params.kappa_x, params.kappa_v, params.sigma_v, params.rho
    return GibbsState(
        log_prices=prices,
        dt=dt,
        variance=_start_variance(np.where(flags, 0.0, returns), dt=dt),
        jump_days=flags,
        jump_sizes=np.where(flags, returns, 0.0),
        beta0=kx * params.alpha * dt,
        beta1=-kx * dt,
        gamma0=kv * params.theta * dt,
        gamma1=-kv * dt,
        phi=sv * rho,
        omega=sv * sv * (1.0 - rho * rho),
        rate=rate,
        jump_mean=jump_mean,
        jump_variance=jump_variance,
    )


@dataclass(frozen=True, slots=True)
class _Regression:
    """z = R b + noise, noise ~ N(0, noise_variance)."""

    regressors: FloatArray
    targets: FloatArray
    noise_variance: float


def _valid_draw(
    problem: _Regression,
    *,
    prior_variance: float,
    rng: np.random.Generator,
    valid: Callable[[FloatArray], bool],
) -> FloatArray | None:
    """The first of at most 100 draws for which `valid` is True, or None."""
    for _ in range(_MAX_REGRESSION_DRAWS):
        draw = draw_regression(
            problem.regressors,
            problem.targets,
            noise_variance=problem.noise_variance,
            prior_variance=prior_variance,
            rng=rng,
        )
        if valid(draw):
            return draw
    return None


def _reverting_price(draw: FloatArray) -> bool:
    return bool(draw[1] < 0.0)


def _reverting_variance(draw: FloatArray) -> bool:
    return bool(draw[1] < 0.0 and draw[0] > 0.0)


@dataclass(slots=True, kw_only=True, eq=False)
class _Sampler:
    """The sweep of the Gibbs sampler on one state. The steps change `state` in place."""

    state: GibbsState
    priors: HestonPriors
    jumps: bool
    step_sizes: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        self.step_sizes = np.full(self.state.variance.shape[0], _START_STEP)

    def sweep(self, *, adapt: bool, rng: np.random.Generator) -> int:
        """One sweep. Return the number of accepted variance proposals."""
        accepted = update_variance(self.state, self.step_sizes, adapt=adapt, rng=rng)
        if self.jumps:
            self.update_jumps(rng)
        self.update_price_drift(rng)
        self.update_variance_drift(rng)
        self.update_correlation(rng)
        if self.jumps:
            self.update_jump_parameters(rng)
        return accepted

    def _correlation(self) -> tuple[float, float]:
        """(sigma_v, rho) of the current phi and omega."""
        sigma_v = math.sqrt(self.state.omega + self.state.phi**2)
        return sigma_v, self.state.phi / sigma_v

    def _roots(self) -> FloatArray:
        return np.asarray(np.sqrt(self.state.variance[:-1] * self.state.dt), dtype=np.float64)

    def update_jumps(self, rng: np.random.Generator) -> None:
        """Step 2: B_t with J_t integrated out, then J_t on the jump days."""
        s = self.state
        sigma_v, rho = self._correlation()
        x = s.log_prices
        expected = s.beta0 + s.beta1 * x[:-1] + rho * self._roots() * variance_shocks(s) / sigma_v
        residuals = np.diff(x) - expected
        return_variance = s.variance[:-1] * s.dt * (1.0 - rho * rho)
        sizes = NormalJumpSizes(mean=s.jump_mean, std=math.sqrt(s.jump_variance))
        probability = jump_probability(residuals, return_variance, rate=s.rate, sizes=sizes)
        s.jump_days = rng.random(residuals.shape[0]) < probability
        precision = 1.0 / s.jump_variance + 1.0 / return_variance
        mean = (s.jump_mean / s.jump_variance + residuals / return_variance) / precision
        draws = mean + rng.standard_normal(residuals.shape[0]) / np.sqrt(precision)
        s.jump_sizes = np.where(s.jump_days, draws, 0.0)

    def update_price_drift(self, rng: np.random.Generator) -> None:
        """Step 3: beta0 and beta1 from the weighted regression on the centered log price."""
        s = self.state
        sigma_v, rho = self._correlation()
        x, roots = s.log_prices, self._roots()
        level = float(np.mean(x[:-1]))
        targets = (np.diff(x) - s.jump_sizes) / roots - rho * variance_shocks(s) / sigma_v
        regressors = np.column_stack([1.0 / roots, (x[:-1] - level) / roots])
        problem = _Regression(regressors, targets, 1.0 - rho * rho)
        draw = _valid_draw(
            problem, prior_variance=self.priors.drift_variance, rng=rng, valid=_reverting_price
        )
        if draw is not None:
            s.beta1 = float(draw[1])
            s.beta0 = float(draw[0]) - s.beta1 * level

    def update_variance_drift(self, rng: np.random.Generator) -> None:
        """Step 4: gamma0 and gamma1 from the weighted regression of the variance changes."""
        s = self.state
        v, roots = s.variance, self._roots()
        targets = np.diff(v) / roots - s.phi * price_shocks(s)
        regressors = np.column_stack([1.0 / roots, v[:-1] / roots])
        problem = _Regression(regressors, targets, s.omega)
        draw = _valid_draw(
            problem, prior_variance=self.priors.drift_variance, rng=rng, valid=_reverting_variance
        )
        if draw is not None:
            s.gamma0, s.gamma1 = float(draw[0]), float(draw[1])

    def update_correlation(self, rng: np.random.Generator) -> None:
        """Step 5: phi and omega from the regression of w_t on e_t."""
        s, p = self.state, self.priors
        prior = NigPrior(precision=p.phi_precision, shape=p.omega_shape, scale=p.omega_scale)
        s.phi, s.omega = draw_slope_and_noise(
            price_shocks(s), variance_shocks(s), prior=prior, rng=rng
        )

    def update_jump_parameters(self, rng: np.random.Generator) -> None:
        """Steps 6 and 7: lambda dt from the count, mu_J and sigma_J^2 from the jump sizes."""
        s, p = self.state, self.priors
        count = int(np.sum(s.jump_days))
        s.rate = float(rng.beta(p.rate_alpha + count, p.rate_beta + s.jump_days.shape[0] - count))
        prior = NigPrior(
            precision=p.jump_mean_precision,
            shape=p.jump_variance_shape,
            scale=p.jump_variance_scale,
        )
        sizes = s.jump_sizes[s.jump_days]
        s.jump_mean, s.jump_variance = draw_slope_and_noise(
            np.ones(count), sizes, prior=prior, rng=rng
        )


def _parameters(state: GibbsState, *, jumps: bool) -> FloatArray:
    """The parameters of the current state, in the order of the names."""
    dt = state.dt
    sigma_v = math.sqrt(state.omega + state.phi**2)
    values = [
        -state.beta1 / dt,
        -state.beta0 / state.beta1,
        -state.gamma1 / dt,
        -state.gamma0 / state.gamma1,
        sigma_v,
        state.phi / sigma_v,
    ]
    if jumps:
        values += [state.rate / dt, state.jump_mean, math.sqrt(state.jump_variance)]
    return np.array(values)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HestonMcmcFit:
    """The draws of the Heston MCMC fit after the burn-in. All the arrays are read-only.

    - names: the parameter names, 6 for Heston and 9 with jumps
    - draws: (n_kept, len(names)), one row for each sweep after the burn-in
    - last_variance: (n_kept,), the draws of the variance at the last date
    - variance_mean: (n + 1,), the mean of the draws of v_t
    - jump_probability: (n,), the fraction of the kept sweeps with a jump in step t
    - acceptance_rate: the fraction of the accepted variance proposals after the burn-in
    - s0: e^(last log price)
    """

    names: tuple[str, ...]
    draws: FloatArray
    last_variance: FloatArray
    variance_mean: FloatArray
    jump_probability: FloatArray
    acceptance_rate: float
    s0: float

    def __post_init__(self) -> None:
        for array in (self.draws, self.last_variance, self.variance_mean, self.jump_probability):
            array.setflags(write=False)

    def values(self, name: str) -> FloatArray:
        """The draws of one parameter (a read-only view of one column of `draws`)."""
        if name not in self.names:
            raise InvalidParameterError(f"unknown parameter {name!r}, the names are {self.names}")
        return self.draws[:, self.names.index(name)]

    def params_at(self, index: int) -> HestonParams:
        """The Heston parameters of the draw `index`, with v0 = last_variance[index] and s0."""
        row = self._row(index)
        return HestonParams(
            s0=self.s0,
            v0=float(self.last_variance[index]),
            kappa_x=float(row[0]),
            alpha=float(row[1]),
            kappa_v=float(row[2]),
            theta=float(row[3]),
            sigma_v=float(row[4]),
            rho=float(row[5]),
        )

    def jumps_at(self, index: int) -> CompoundPoissonJumps:
        """The jumps of the draw `index`. A fit without jumps has none."""
        row = self._row(index)
        if len(self.names) != len(_HESTON_NAMES) + len(_JUMP_NAMES):
            raise InvalidParameterError("the fit has no jumps: it used McmcSettings(jumps=False)")
        sizes = NormalJumpSizes(mean=float(row[7]), std=float(row[8]))
        return CompoundPoissonJumps(intensity=float(row[6]), sizes=sizes)

    def _row(self, index: int) -> FloatArray:
        rows = self.draws.shape[0]
        check_whole_number(index, name="index", low=-rows, high=rows - 1)
        return np.asarray(self.draws[index], dtype=np.float64)


@dataclass(slots=True, eq=False)
class _Recorder:
    """The sums and the draws of the kept sweeps."""

    draws: FloatArray
    last_variance: FloatArray
    variance_sum: FloatArray
    jump_count: FloatArray
    accepted: int = 0
    kept: int = 0

    @classmethod
    def empty(cls, *, n_kept: int, n_names: int, n_dates: int) -> "_Recorder":
        return cls(
            draws=np.empty((n_kept, n_names)),
            last_variance=np.empty(n_kept),
            variance_sum=np.zeros(n_dates),
            jump_count=np.zeros(n_dates - 1),
        )

    def record(self, state: GibbsState, *, parameters: FloatArray, accepted: int) -> None:
        self.draws[self.kept] = parameters
        self.last_variance[self.kept] = state.variance[-1]
        self.variance_sum += state.variance
        self.jump_count += state.jump_days
        self.accepted += accepted
        self.kept += 1

    def result(self, names: tuple[str, ...], *, s0: float) -> HestonMcmcFit:
        n_dates = self.variance_sum.shape[0]
        return HestonMcmcFit(
            names=names,
            draws=self.draws,
            last_variance=self.last_variance,
            variance_mean=self.variance_sum / self.kept,
            jump_probability=self.jump_count / self.kept,
            acceptance_rate=self.accepted / (self.kept * n_dates),
            s0=s0,
        )


def fit_heston_mcmc(
    log_prices: FloatArray,
    *,
    dt: float,
    rng: np.random.Generator,
    settings: McmcSettings | None = None,
    priors: HestonPriors | None = None,
) -> HestonMcmcFit:
    """Draw the HestonJump (or, with settings.jumps False, Heston) parameters from the posterior.

    The sampler starts at the two-stage fit, which also checks `log_prices` and `dt`. Each
    sweep draws the variance path, the jumps and the parameters in the order of the spec
    `heston-mcmc-calibration`. The step sizes of the variance proposals adapt in the
    burn-in sweeps only. Only `rng` gives random numbers.
    """
    run = McmcSettings() if settings is None else settings
    prior = HestonPriors() if priors is None else priors
    state = _start_state(log_prices, dt=dt, jumps=run.jumps, priors=prior)
    sampler = _Sampler(state=state, priors=prior, jumps=run.jumps)
    names = _HESTON_NAMES + _JUMP_NAMES if run.jumps else _HESTON_NAMES
    recorder = _Recorder.empty(
        n_kept=run.n_sweeps - run.burn_in, n_names=len(names), n_dates=state.variance.shape[0]
    )
    for sweep in range(run.n_sweeps):
        accepted = sampler.sweep(adapt=sweep < run.burn_in, rng=rng)
        if sweep >= run.burn_in:
            parameters = _parameters(state, jumps=run.jumps)
            recorder.record(state, parameters=parameters, accepted=accepted)
    return recorder.result(names, s0=math.exp(float(state.log_prices[-1])))
