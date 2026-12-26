import itertools
import math

import numpy as np
import pytest
from scipy.stats import norm

from stochastic_sims_energy_markets import calibration
from stochastic_sims_energy_markets.calibration.heston_fit import EstimationError
from stochastic_sims_energy_markets.calibration.mean_reverting_jump_fit import (
    MeanRevertingJumpFit,
    fit_mean_reverting_jump,
    mean_reverting_jump_log_likelihood,
)
from stochastic_sims_energy_markets.calibration.merton_fit import merton_log_likelihood
from stochastic_sims_energy_markets.models import (
    CompoundPoissonJumps,
    ExponentialJumpSizes,
    MeanRevertingJump,
    MeanRevertingJumpParams,
    MertonParams,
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
_SEED = 20261226
_LOG_PRICES = np.array([4.0, 4.01, 3.98, 4.05])
_PARAMS = MeanRevertingJumpParams(s0=1.0, kappa=2.0, alpha=4.0, sigma=0.3)
_JUMPS = CompoundPoissonJumps(intensity=5.0, sizes=NormalJumpSizes(mean=-0.02, std=0.08))
_START_JUMPS = CompoundPoissonJumps(intensity=5.0, sizes=NormalJumpSizes(mean=0.0, std=0.1))
_TRUE_VALUES = np.array([3.0, math.log(60.0), 0.3, 10.0, 0.05, 0.06])


def _step_mean_and_variance(previous: float) -> tuple[float, float]:
    decay = math.exp(-_PARAMS.kappa * _DT)
    mean = previous * decay + _PARAMS.alpha * (1 - decay)
    variance = _PARAMS.sigma**2 * (1 - decay * decay) / (2 * _PARAMS.kappa)
    return mean, variance


def _direct_sum(log_prices: FloatArray, jumps: CompoundPoissonJumps, n_max: int) -> float:
    lam = jumps.intensity
    sizes = jumps.sizes
    assert isinstance(sizes, NormalJumpSizes)
    total = 0.0
    for previous, current in itertools.pairwise(log_prices):
        mean, variance = _step_mean_and_variance(float(previous))
        density = 0.0
        for n in range(n_max + 1):
            weight = math.exp(-lam * _DT) * (lam * _DT) ** n / math.factorial(n)
            std = math.sqrt(variance + n * sizes.std**2)
            density += weight * float(norm.pdf(current, loc=mean + n * sizes.mean, scale=std))
        total += math.log(density)
    return total


def _simulated_log_prices() -> FloatArray:
    true_jumps = CompoundPoissonJumps(intensity=10.0, sizes=NormalJumpSizes(mean=0.05, std=0.06))
    params = MeanRevertingJumpParams(s0=60.0, kappa=3.0, alpha=math.log(60.0), sigma=0.3)
    n_steps = 10080
    grid = TimeGrid.uniform(horizon=n_steps * _DT, n_steps=n_steps)
    rng = np.random.default_rng(_SEED)
    process = MeanRevertingJump(params, jumps=true_jumps)
    return simulate(process, grid, n_paths=1, scheme=Scheme.EULER, rng=rng).states[0, :, 0]


def _assert_near_true_values(fit: MeanRevertingJumpFit) -> None:
    assert fit.result.success
    distance = np.abs(fit.result.values - _TRUE_VALUES) / fit.result.standard_errors
    assert np.all(distance < 4.0), distance


# spectra-scenario: mean-reverting-jump-calibration / Mixture equals a direct sum
def test_mixture_equals_a_direct_sum() -> None:
    result = mean_reverting_jump_log_likelihood(
        _LOG_PRICES, params=_PARAMS, jumps=_JUMPS, dt=_DT, n_max=10
    )

    assert result == pytest.approx(_direct_sum(_LOG_PRICES, _JUMPS, 10), rel=1e-12)


# spectra-scenario: mean-reverting-jump-calibration / No jumps gives the AR(1) likelihood
def test_no_jumps_gives_the_ar1_likelihood() -> None:
    no_jumps = CompoundPoissonJumps(intensity=0.0, sizes=NormalJumpSizes(mean=-0.02, std=0.08))

    result = mean_reverting_jump_log_likelihood(_LOG_PRICES, params=_PARAMS, jumps=no_jumps, dt=_DT)

    expected = 0.0
    for previous, current in itertools.pairwise(_LOG_PRICES):
        mean, variance = _step_mean_and_variance(float(previous))
        expected += float(norm.logpdf(current, loc=mean, scale=math.sqrt(variance)))
    assert result == pytest.approx(expected, rel=1e-12)


# spectra-scenario: mean-reverting-jump-calibration / Invalid likelihood inputs
@pytest.mark.parametrize(
    "log_prices",
    [np.array([4.0]), np.array([4.0, math.nan, 4.1]), np.zeros((3, 2))],
    ids=["one value", "nan", "two-dimensional"],
)
def test_invalid_log_prices(log_prices: FloatArray) -> None:
    with pytest.raises(InvalidParameterError, match="log_prices"):
        mean_reverting_jump_log_likelihood(log_prices, params=_PARAMS, jumps=_JUMPS, dt=_DT)


# spectra-scenario: mean-reverting-jump-calibration / Invalid likelihood inputs
@pytest.mark.parametrize("n_max", [0, 1.5, True])
def test_invalid_number_of_terms(n_max: int) -> None:
    with pytest.raises(InvalidParameterError, match="n_max"):
        mean_reverting_jump_log_likelihood(
            _LOG_PRICES, params=_PARAMS, jumps=_JUMPS, dt=_DT, n_max=n_max
        )


# spectra-scenario: mean-reverting-jump-calibration / Invalid likelihood inputs
def test_invalid_step_and_jump_sizes() -> None:
    with pytest.raises(InvalidParameterError, match="dt"):
        mean_reverting_jump_log_likelihood(_LOG_PRICES, params=_PARAMS, jumps=_JUMPS, dt=0.0)
    exponential = CompoundPoissonJumps(intensity=5.0, sizes=ExponentialJumpSizes(mean=0.1))
    with pytest.raises(InvalidParameterError, match="NormalJumpSizes"):
        mean_reverting_jump_log_likelihood(_LOG_PRICES, params=_PARAMS, jumps=exponential, dt=_DT)


# spectra-scenario: mean-reverting-jump-calibration / Merton likelihood does not change
def test_merton_likelihood_does_not_change() -> None:
    log_prices = np.array([0.0, 0.01, -0.02, 0.05])
    params = MertonParams(s0=1.0, mu=0.1, sigma=0.3)
    k = math.exp(-0.02 + 0.08**2 / 2) - 1
    drift = (0.1 - 0.3**2 / 2 - 5.0 * k) * _DT
    expected = 0.0
    for r in np.diff(log_prices):
        density = 0.0
        for n in range(11):
            weight = math.exp(-5.0 * _DT) * (5.0 * _DT) ** n / math.factorial(n)
            std = math.sqrt(0.3**2 * _DT + n * 0.08**2)
            density += weight * float(norm.pdf(r, loc=drift - 0.02 * n, scale=std))
        expected += math.log(density)

    result = merton_log_likelihood(log_prices, params=params, jumps=_JUMPS, dt=_DT)

    assert result == pytest.approx(expected, rel=1e-12)


# spectra-scenario: mean-reverting-jump-calibration / Simulate then fit the model
def test_simulate_then_fit_the_model() -> None:
    log_prices = _simulated_log_prices()

    fit = fit_mean_reverting_jump(log_prices, dt=_DT, start_jumps=_START_JUMPS)

    _assert_near_true_values(fit)
    assert fit.result.names == ("kappa", "alpha", "sigma", "intensity", "jump_mean", "jump_std")
    assert fit.params.s0 == pytest.approx(math.exp(log_prices[-1]), rel=1e-12)
    refit = mean_reverting_jump_log_likelihood(
        log_prices, params=fit.params, jumps=fit.jumps, dt=_DT
    )
    assert fit.result.log_likelihood == pytest.approx(refit, rel=1e-12)


# spectra-scenario: mean-reverting-jump-calibration / Fit from an explicit start
def test_fit_from_an_explicit_start() -> None:
    start = MeanRevertingJumpParams(s0=1.0, kappa=1.0, alpha=4.0, sigma=0.2)

    fit = fit_mean_reverting_jump(
        _simulated_log_prices(), dt=_DT, start_jumps=_START_JUMPS, start=start
    )

    _assert_near_true_values(fit)


# spectra-scenario: mean-reverting-jump-calibration / No reversion in the data
def test_no_reversion_in_the_data() -> None:
    shocks = np.random.default_rng(_SEED).standard_normal(999)
    log_prices = np.ones(1000)
    for t in range(999):
        log_prices[t + 1] = 1.002 * log_prices[t] + 0.001 * shocks[t]

    with pytest.raises(EstimationError, match="phi"):
        fit_mean_reverting_jump(log_prices, dt=_DT, start_jumps=_START_JUMPS)


# spectra-scenario: mean-reverting-jump-calibration / Too short for the AR(1) start
def test_too_short_for_the_ar1_start() -> None:
    with pytest.raises(InvalidParameterError, match="log_prices"):
        fit_mean_reverting_jump(np.array([4.0, 4.1, 4.05]), dt=_DT, start_jumps=_START_JUMPS)


# spectra-scenario: mean-reverting-jump-calibration / Invalid start jumps
@pytest.mark.parametrize(
    "start_jumps",
    [
        CompoundPoissonJumps(intensity=5.0, sizes=ExponentialJumpSizes(mean=0.1)),
        CompoundPoissonJumps(intensity=5.0, sizes=NormalJumpSizes(mean=0.0, std=0.0)),
        CompoundPoissonJumps(intensity=0.0, sizes=NormalJumpSizes(mean=0.0, std=0.1)),
    ],
    ids=["exponential sizes", "zero std", "zero intensity"],
)
def test_invalid_start_jumps(start_jumps: CompoundPoissonJumps) -> None:
    with pytest.raises(InvalidParameterError, match=r"NormalJumpSizes|std|intensity"):
        fit_mean_reverting_jump(_LOG_PRICES, dt=_DT, start_jumps=start_jumps)


def test_calibration_names_are_exported() -> None:
    assert calibration.fit_mean_reverting_jump is fit_mean_reverting_jump
    assert calibration.mean_reverting_jump_log_likelihood is mean_reverting_jump_log_likelihood
    assert calibration.MeanRevertingJumpFit is MeanRevertingJumpFit
