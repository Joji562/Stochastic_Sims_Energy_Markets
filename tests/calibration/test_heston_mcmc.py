import math

import numpy as np
import pytest

from stochastic_sims_energy_markets.calibration._gibbs import GibbsState
from stochastic_sims_energy_markets.calibration.heston_fit import (
    fit_heston_jump_two_stage,
    fit_heston_two_stage,
)
from stochastic_sims_energy_markets.calibration.heston_mcmc import (
    HestonMcmcFit,
    HestonPriors,
    McmcSettings,
    _Sampler,
    _start_jumps,
    _start_state,
    fit_heston_mcmc,
)
from stochastic_sims_energy_markets.models import (
    CompoundPoissonJumps,
    Heston,
    HestonJump,
    HestonParams,
    NormalJumpSizes,
)
from stochastic_sims_energy_markets.simulation import (
    FloatArray,
    InvalidParameterError,
    Scheme,
    TimeGrid,
    simulate,
)

_DT = 1 / 252
_SEED = 20261228
_PARAMS = HestonParams(
    s0=60.0,
    v0=0.1,
    kappa_x=1.0,
    alpha=math.log(60.0),
    kappa_v=3.0,
    theta=0.1,
    sigma_v=0.5,
    rho=-0.4,
)
_JUMPS = CompoundPoissonJumps(intensity=5.0, sizes=NormalJumpSizes(mean=-0.03, std=0.06))


def _simulated(n_steps: int, *, jumps: bool) -> tuple[FloatArray, FloatArray]:
    """The log prices and the variance path of one simulated path."""
    process = HestonJump(_PARAMS, jumps=_JUMPS) if jumps else Heston(_PARAMS)
    grid = TimeGrid.uniform(horizon=n_steps * _DT, n_steps=n_steps)
    rng = np.random.default_rng(_SEED)
    states = simulate(process, grid, n_paths=1, scheme=Scheme.EULER, rng=rng).states[0]
    return states[:, 0].copy(), states[:, 1].copy()


# spectra-scenario: heston-mcmc-calibration / Default priors and settings
def test_default_priors_and_settings() -> None:
    priors = HestonPriors()
    settings = McmcSettings()

    assert (priors.drift_variance, priors.phi_precision) == (1.0, 0.01)
    assert (priors.omega_shape, priors.omega_scale) == (2.0, 0.05)
    assert (priors.rate_alpha, priors.rate_beta) == (2.0, 200.0)
    assert priors.jump_mean_precision == 0.1
    assert (priors.jump_variance_shape, priors.jump_variance_scale) == (10.0, 0.025)
    assert (settings.n_sweeps, settings.burn_in, settings.jumps) == (20000, 5000, True)


# spectra-scenario: heston-mcmc-calibration / Invalid priors or settings
@pytest.mark.parametrize(
    ("field", "value"),
    [("omega_shape", 0.0), ("rate_beta", -1.0), ("drift_variance", math.inf)],
)
def test_invalid_priors(field: str, value: float) -> None:
    with pytest.raises(InvalidParameterError, match=field):
        HestonPriors(**{field: value})


# spectra-scenario: heston-mcmc-calibration / Invalid priors or settings
@pytest.mark.parametrize("n_sweeps", [1, 2.5, True])
def test_invalid_number_of_sweeps(n_sweeps: int) -> None:
    with pytest.raises(InvalidParameterError, match="n_sweeps"):
        McmcSettings(n_sweeps=n_sweeps, burn_in=1)


# spectra-scenario: heston-mcmc-calibration / Invalid priors or settings
@pytest.mark.parametrize(("n_sweeps", "burn_in"), [(100, 0), (100, 100), (100, True)])
def test_invalid_burn_in(n_sweeps: int, burn_in: int) -> None:
    with pytest.raises(InvalidParameterError, match="burn_in"):
        McmcSettings(n_sweeps=n_sweeps, burn_in=burn_in)


# spectra-scenario: heston-mcmc-calibration / Invalid priors or settings
@pytest.mark.parametrize("jumps", [1, "yes"])
def test_invalid_jump_switch(jumps: bool) -> None:
    with pytest.raises(InvalidParameterError, match="jumps"):
        McmcSettings(jumps=jumps)


def test_start_state_from_the_two_stage_fit_with_jumps() -> None:
    log_prices, _ = _simulated(600, jumps=True)
    fit = fit_heston_jump_two_stage(log_prices, dt=_DT)

    state = _start_state(log_prices, dt=_DT, jumps=True, priors=HestonPriors())

    p = fit.params
    assert state.beta1 == pytest.approx(-p.kappa_x * _DT)
    assert state.beta0 == pytest.approx(p.kappa_x * p.alpha * _DT)
    assert state.gamma1 == pytest.approx(-p.kappa_v * _DT)
    assert state.gamma0 == pytest.approx(p.kappa_v * p.theta * _DT)
    assert state.phi == pytest.approx(p.sigma_v * p.rho)
    assert state.omega == pytest.approx(p.sigma_v**2 * (1 - p.rho**2))
    assert np.array_equal(state.jump_days, fit.jump_flags)
    returns = np.diff(log_prices)
    assert np.array_equal(state.jump_sizes, np.where(fit.jump_flags, returns, 0.0))
    assert state.variance.shape == (601,)
    assert np.all(state.variance > 0.0)
    assert state.variance[-1] == state.variance[-2]


def test_start_state_without_jumps() -> None:
    log_prices, _ = _simulated(600, jumps=False)
    fit = fit_heston_two_stage(log_prices, dt=_DT)

    state = _start_state(log_prices, dt=_DT, jumps=False, priors=HestonPriors())

    assert state.beta1 == pytest.approx(-fit.params.kappa_x * _DT)
    assert not np.any(state.jump_days)
    assert np.all(state.jump_sizes == 0.0)


def test_start_jumps_use_the_prior_means_when_none_are_found() -> None:
    priors = HestonPriors()
    detected = CompoundPoissonJumps(intensity=0.0, sizes=NormalJumpSizes(mean=0.0, std=0.0))

    rate, mean, variance = _start_jumps(detected, dt=_DT, priors=priors)

    assert rate == pytest.approx(2.0 / 202.0)
    assert mean == 0.0
    assert variance == pytest.approx(0.025 / 9.0)


def test_start_jumps_use_the_detected_jumps() -> None:
    detected = CompoundPoissonJumps(intensity=4.0, sizes=NormalJumpSizes(mean=-0.05, std=0.08))

    rate, mean, variance = _start_jumps(detected, dt=_DT, priors=HestonPriors())

    assert (rate, mean, variance) == pytest.approx((4.0 * _DT, -0.05, 0.08**2))


def _assert_valid(state: GibbsState) -> None:
    assert state.beta1 < 0.0
    assert state.gamma1 < 0.0
    assert state.gamma0 > 0.0
    assert state.omega > 0.0
    assert 0.0 < state.rate < 1.0
    assert state.jump_variance > 0.0
    assert np.all(state.variance > 0.0)
    assert np.all(state.jump_sizes[~state.jump_days] == 0.0)


@pytest.mark.parametrize("jumps", [True, False])
def test_sweeps_keep_all_values_valid(jumps: bool) -> None:
    log_prices, _ = _simulated(600, jumps=jumps)
    state = _start_state(log_prices, dt=_DT, jumps=jumps, priors=HestonPriors())
    sampler = _Sampler(state=state, priors=HestonPriors(), jumps=jumps)
    rng = np.random.default_rng(_SEED)

    for sweep in range(30):
        sampler.sweep(adapt=sweep < 15, rng=rng)
        _assert_valid(state)
    if not jumps:
        assert not np.any(state.jump_days)


def _explosive_state() -> GibbsState:
    """Log prices that grow by 1 % of their level each day, with almost no noise."""
    x = 4.0 * 1.01 ** np.arange(51) + 1e-6 * np.random.default_rng(3).standard_normal(51)
    return GibbsState(
        log_prices=x,
        dt=_DT,
        variance=np.full(51, 1e-4),
        jump_days=np.zeros(50, dtype=np.bool_),
        jump_sizes=np.zeros(50),
        beta0=0.01,
        beta1=-0.002,
        gamma0=0.0005,
        gamma1=-0.01,
        phi=0.0,
        omega=0.1,
        rate=0.01,
        jump_mean=0.0,
        jump_variance=0.0025,
    )


def test_a_refused_price_regression_keeps_the_coefficients() -> None:
    state = _explosive_state()
    sampler = _Sampler(state=state, priors=HestonPriors(), jumps=False)

    sampler.update_price_drift(np.random.default_rng(_SEED))

    assert (state.beta0, state.beta1) == (0.01, -0.002)


def _short_fit(seed: int) -> HestonMcmcFit:
    log_prices, _ = _simulated(2520, jumps=True)
    return fit_heston_mcmc(
        log_prices[:300],
        dt=_DT,
        rng=np.random.default_rng(seed),
        settings=McmcSettings(n_sweeps=50, burn_in=10),
    )


# spectra-scenario: heston-mcmc-calibration / Same seed gives same draws
def test_same_seed_gives_same_draws() -> None:
    first, second, third = _short_fit(7), _short_fit(7), _short_fit(8)

    assert first.draws.shape == (40, 9)
    assert np.array_equal(first.draws, second.draws)
    assert np.array_equal(first.last_variance, second.last_variance)
    assert np.array_equal(first.variance_mean, second.variance_mean)
    assert np.array_equal(first.jump_probability, second.jump_probability)
    assert not np.array_equal(first.draws, third.draws)


def test_fit_result_shapes_and_read_only_arrays() -> None:
    fit = _short_fit(7)

    assert fit.names == (
        "kappa_x",
        "alpha",
        "kappa_v",
        "theta",
        "sigma_v",
        "rho",
        "intensity",
        "jump_mean",
        "jump_std",
    )
    assert fit.last_variance.shape == (40,)
    assert fit.variance_mean.shape == (300,)
    assert fit.jump_probability.shape == (299,)
    assert np.all((fit.jump_probability >= 0.0) & (fit.jump_probability <= 1.0))
    assert 0.0 < fit.acceptance_rate < 1.0
    assert fit.s0 == pytest.approx(math.exp(_simulated(2520, jumps=True)[0][299]))
    for array in (fit.draws, fit.last_variance, fit.variance_mean, fit.jump_probability):
        assert not array.flags.writeable


# spectra-scenario: heston-mcmc-calibration / Invalid MCMC inputs
@pytest.mark.parametrize(
    "log_prices",
    [np.linspace(4.0, 4.1, 84), np.array([4.0, math.nan] * 100), np.zeros((100, 2))],
    ids=["too short", "nan", "two-dimensional"],
)
def test_invalid_mcmc_log_prices(log_prices: FloatArray) -> None:
    with pytest.raises(InvalidParameterError, match="log_prices"):
        fit_heston_mcmc(log_prices, dt=_DT, rng=np.random.default_rng(_SEED))


# spectra-scenario: heston-mcmc-calibration / Invalid MCMC inputs
def test_invalid_mcmc_step() -> None:
    log_prices, _ = _simulated(600, jumps=True)
    with pytest.raises(InvalidParameterError, match="dt"):
        fit_heston_mcmc(log_prices, dt=0.0, rng=np.random.default_rng(_SEED))


# spectra-scenario: heston-mcmc-calibration / A draw as model parameters
def test_a_draw_as_model_parameters() -> None:
    fit = _short_fit(7)
    row = fit.draws[5]

    params = fit.params_at(5)
    jumps = fit.jumps_at(5)

    assert (params.kappa_x, params.alpha, params.kappa_v) == tuple(row[:3])
    assert (params.theta, params.sigma_v, params.rho) == tuple(row[3:6])
    assert (params.v0, params.s0) == (fit.last_variance[5], fit.s0)
    assert jumps.intensity == row[6]
    assert isinstance(jumps.sizes, NormalJumpSizes)
    assert (jumps.sizes.mean, jumps.sizes.std) == (row[7], row[8])
    assert np.array_equal(fit.values("theta"), fit.draws[:, 3])
    grid = TimeGrid.uniform(horizon=1.0, n_steps=252)
    rng = np.random.default_rng(_SEED)
    result = simulate(
        HestonJump(params, jumps=jumps), grid, n_paths=10, scheme=Scheme.EULER, rng=rng
    )
    assert np.all(np.isfinite(result.prices))


def test_a_negative_index_counts_from_the_end() -> None:
    fit = _short_fit(7)

    assert fit.params_at(-1).kappa_v == fit.draws[-1, 2]


# spectra-scenario: heston-mcmc-calibration / Invalid draw access
@pytest.mark.parametrize("index", [40, -41])
def test_invalid_draw_index(index: int) -> None:
    fit = _short_fit(7)

    with pytest.raises(InvalidParameterError, match="index"):
        fit.params_at(index)
    with pytest.raises(InvalidParameterError, match="index"):
        fit.jumps_at(index)


# spectra-scenario: heston-mcmc-calibration / Invalid draw access
def test_unknown_parameter_name() -> None:
    with pytest.raises(InvalidParameterError, match="gamma"):
        _short_fit(7).values("gamma")


# spectra-scenario: heston-mcmc-calibration / Invalid draw access
def test_no_jumps_to_return() -> None:
    log_prices, _ = _simulated(600, jumps=False)
    fit = fit_heston_mcmc(
        log_prices,
        dt=_DT,
        rng=np.random.default_rng(_SEED),
        settings=McmcSettings(n_sweeps=20, burn_in=5, jumps=False),
    )

    with pytest.raises(InvalidParameterError, match="jumps"):
        fit.jumps_at(0)


def _assert_inside_the_middle_99_percent(fit: HestonMcmcFit, true: dict[str, float]) -> None:
    for name, value in true.items():
        low, high = np.quantile(fit.values(name), [0.005, 0.995])
        assert low < value < high, (name, value, low, high)


# spectra-scenario: heston-mcmc-calibration / Recover HestonJump parameters
def test_recover_heston_jump_parameters() -> None:
    log_prices, variance = _simulated(2520, jumps=True)

    fit = fit_heston_mcmc(
        log_prices,
        dt=_DT,
        rng=np.random.default_rng(_SEED),
        settings=McmcSettings(n_sweeps=2500, burn_in=700),
    )

    assert fit.draws.shape == (1800, 9)
    true = {"theta": 0.1, "sigma_v": 0.5, "rho": -0.4, "intensity": 5.0, "jump_std": 0.06}
    _assert_inside_the_middle_99_percent(fit, true)
    assert np.corrcoef(fit.variance_mean, variance)[0, 1] > 0.7
    assert 0.15 < fit.acceptance_rate < 0.6


# spectra-scenario: heston-mcmc-calibration / Fit Heston without jumps
def test_fit_heston_without_jumps() -> None:
    log_prices, _ = _simulated(2520, jumps=False)

    fit = fit_heston_mcmc(
        log_prices,
        dt=_DT,
        rng=np.random.default_rng(_SEED),
        settings=McmcSettings(n_sweeps=2000, burn_in=500, jumps=False),
    )

    assert len(fit.names) == 6
    assert fit.draws.shape == (1500, 6)
    _assert_inside_the_middle_99_percent(fit, {"theta": 0.1, "sigma_v": 0.5, "rho": -0.4})
    assert np.all(fit.jump_probability == 0.0)


def test_public_names_are_exported() -> None:
    from stochastic_sims_energy_markets import calibration

    for name in (
        "HestonMcmcFit",
        "HestonPriors",
        "McmcSettings",
        "fit_heston_mcmc",
        "effective_sample_size",
        "r_hat",
    ):
        assert name in calibration.__all__
        assert hasattr(calibration, name)


@pytest.mark.parametrize("shape", [0.5, 1.0])
def test_start_jump_variance_without_a_prior_mean(shape: float) -> None:
    priors = HestonPriors(jump_variance_shape=shape)
    detected = CompoundPoissonJumps(intensity=0.0, sizes=NormalJumpSizes(mean=0.0, std=0.0))

    _, _, variance = _start_jumps(detected, dt=_DT, priors=priors)

    assert variance == pytest.approx(0.025 / (shape + 1.0))


@pytest.mark.parametrize("index", [1.5, True])
def test_draw_index_must_be_a_whole_number(index: int) -> None:
    with pytest.raises(InvalidParameterError, match="index"):
        _short_fit(7).params_at(index)


def test_a_refused_variance_regression_keeps_the_coefficients() -> None:
    state = _explosive_state()
    state.variance = 1e-4 * 1.05 ** np.arange(51)
    state.omega = 1e-10
    sampler = _Sampler(state=state, priors=HestonPriors(), jumps=False)

    sampler.update_variance_drift(np.random.default_rng(_SEED))

    assert (state.gamma0, state.gamma1) == (0.0005, -0.01)
