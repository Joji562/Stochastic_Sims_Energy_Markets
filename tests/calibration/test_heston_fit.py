import math

import numpy as np
import pytest

from stochastic_sims_energy_markets.calibration.heston_fit import (
    EstimationError,
    detect_jumps,
    fit_heston_jump_two_stage,
    fit_heston_two_stage,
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
    StochasticProcess,
    TimeGrid,
    simulate,
)

_DT = 1 / 252
_SEED = 20261226
_TRUE = HestonParams(
    s0=60.0,
    v0=0.12,
    kappa_x=0.3,
    alpha=math.log(60.0),
    kappa_v=4.0,
    theta=0.12,
    sigma_v=0.6,
    rho=0.2,
)


def _simulated_log_prices(process: StochasticProcess) -> FloatArray:
    n_steps = 25200
    grid = TimeGrid.uniform(horizon=n_steps * _DT, n_steps=n_steps)
    rng = np.random.default_rng(_SEED)
    return simulate(process, grid, n_paths=1, scheme=Scheme.EULER, rng=rng).states[0, :, 0]


def _assert_variance_parameters(params: HestonParams) -> None:
    assert params.theta == pytest.approx(0.12, rel=0.15)
    assert params.kappa_v == pytest.approx(4.0, rel=0.25)
    assert params.sigma_v == pytest.approx(0.6, rel=0.25)


# spectra-scenario: heston-calibration / Recover the variance parameters
def test_recover_the_variance_parameters() -> None:
    log_prices = _simulated_log_prices(Heston(_TRUE))

    fit = fit_heston_two_stage(log_prices, dt=_DT)

    _assert_variance_parameters(fit.params)
    assert fit.realized_variance.shape == (1200,)
    assert not fit.realized_variance.flags.writeable
    assert fit.params.v0 == fit.realized_variance[-1]
    assert fit.params.s0 == pytest.approx(math.exp(log_prices[-1]), rel=1e-12)


# spectra-scenario: heston-calibration / Explosive log price
def test_explosive_log_price() -> None:
    t = np.arange(421, dtype=np.float64)
    log_prices = 1e-4 * t**2 + 0.01 * (-1.0) ** t

    with pytest.raises(EstimationError, match="phi"):
        fit_heston_two_stage(log_prices, dt=_DT)


# spectra-scenario: heston-calibration / Variance that does not revert
def test_variance_that_does_not_revert() -> None:
    shocks = np.random.default_rng(_SEED).standard_normal(2520)
    log_prices = np.zeros(2521)
    for t in range(2520):
        log_prices[t + 1] = 0.98 * log_prices[t] + 0.005 * math.exp(t / 500) * shocks[t]

    with pytest.raises(EstimationError, match="variance does not revert"):
        fit_heston_two_stage(log_prices, dt=_DT)


# spectra-scenario: heston-calibration / Constant price
def test_constant_price() -> None:
    with pytest.raises(EstimationError, match="realized variance"):
        fit_heston_two_stage(np.full(421, 4.0), dt=_DT)


# spectra-scenario: heston-calibration / Invalid two-stage inputs
@pytest.mark.parametrize(
    "log_prices",
    [np.linspace(4.0, 4.1, 84), np.array([4.0, math.nan] * 100), np.zeros((100, 2))],
    ids=["too short", "nan", "two-dimensional"],
)
def test_invalid_two_stage_log_prices(log_prices: FloatArray) -> None:
    with pytest.raises(InvalidParameterError, match="log_prices"):
        fit_heston_two_stage(log_prices, dt=_DT)


# spectra-scenario: heston-calibration / Invalid two-stage inputs
@pytest.mark.parametrize("window", [1, 2.5, True])
def test_invalid_two_stage_window(window: int) -> None:
    with pytest.raises(InvalidParameterError, match="window"):
        fit_heston_two_stage(np.linspace(4.0, 4.1, 421), dt=_DT, window=window)


# spectra-scenario: heston-calibration / Invalid two-stage inputs
def test_invalid_two_stage_step() -> None:
    with pytest.raises(InvalidParameterError, match="dt"):
        fit_heston_two_stage(np.linspace(4.0, 4.1, 421), dt=0.0)


# spectra-scenario: heston-calibration / Injected jumps are found
def test_injected_jumps_are_found() -> None:
    returns = np.random.default_rng(_SEED).normal(0.0, 0.02, 5000)
    injected = {1000: 0.25, 2000: -0.25, 3000: -0.3, 4000: 0.2}
    for index, size in injected.items():
        returns[index] += size

    detection = detect_jumps(returns, dt=_DT, window=63, threshold=4.0)

    assert np.flatnonzero(detection.flags).tolist() == sorted(injected)
    assert not detection.flags.flags.writeable
    assert detection.jumps.intensity == pytest.approx(4 / (5000 * _DT), rel=1e-12)
    flagged = returns[sorted(injected)]
    sizes = detection.jumps.sizes
    assert isinstance(sizes, NormalJumpSizes)
    assert sizes.mean == pytest.approx(float(np.mean(flagged)), rel=1e-12)
    assert sizes.std == pytest.approx(float(np.std(flagged, ddof=1)), rel=1e-12)


# spectra-scenario: heston-calibration / Calm returns have no jumps
def test_calm_returns_have_no_jumps() -> None:
    returns = np.array([0.01, -0.01] * 100)

    detection = detect_jumps(returns, dt=_DT)

    assert not np.any(detection.flags)
    assert detection.jumps.intensity == 0.0
    sizes = detection.jumps.sizes
    assert isinstance(sizes, NormalJumpSizes)
    assert (sizes.mean, sizes.std) == (0.0, 0.0)


# spectra-scenario: heston-calibration / Invalid detection inputs
@pytest.mark.parametrize(
    "returns",
    [np.full(21, 0.01), np.array([0.01, math.inf] * 50)],
    ids=["too short", "inf"],
)
def test_invalid_detection_returns(returns: FloatArray) -> None:
    with pytest.raises(InvalidParameterError, match="returns"):
        detect_jumps(returns, dt=_DT)


# spectra-scenario: heston-calibration / Invalid detection inputs
def test_invalid_detection_settings() -> None:
    returns = np.array([0.01, -0.01] * 100)
    with pytest.raises(InvalidParameterError, match="window"):
        detect_jumps(returns, dt=_DT, window=2)
    for threshold in (0.0, math.nan):
        with pytest.raises(InvalidParameterError, match="threshold"):
            detect_jumps(returns, dt=_DT, threshold=threshold)
    with pytest.raises(InvalidParameterError, match="dt"):
        detect_jumps(returns, dt=-1.0)


# spectra-scenario: heston-calibration / Jumps are removed before the variance stage
def test_jumps_are_removed_before_the_variance_stage() -> None:
    jumps = CompoundPoissonJumps(intensity=2.0, sizes=NormalJumpSizes(mean=-0.05, std=0.12))
    log_prices = _simulated_log_prices(HestonJump(_TRUE, jumps=jumps))

    fit = fit_heston_jump_two_stage(log_prices, dt=_DT)

    _assert_variance_parameters(fit.params)
    assert 1.0 <= fit.jumps.intensity <= 3.0
    expected_flags = detect_jumps(np.diff(log_prices), dt=_DT).flags
    np.testing.assert_array_equal(fit.jump_flags, expected_flags)
    plain = fit_heston_two_stage(log_prices, dt=_DT)
    assert plain.params.sigma_v > 2.0 * fit.params.sigma_v
    shift = fit.jumps.intensity * fit.jumps.sizes.first_moment / plain.params.kappa_x
    assert fit.params.alpha == pytest.approx(plain.params.alpha - shift, rel=1e-12)


def test_spot_calibration_names_are_exported() -> None:
    from stochastic_sims_energy_markets import calibration

    for name in (
        "merton_log_likelihood",
        "fit_merton",
        "MertonFit",
        "fit_heston_two_stage",
        "HestonFit",
        "detect_jumps",
        "JumpDetection",
        "fit_heston_jump_two_stage",
        "HestonJumpFit",
        "EstimationError",
    ):
        assert name in calibration.__all__
        assert hasattr(calibration, name)
