import math

import numpy as np
import pytest
from scipy.stats import norm

from stochastic_sims_energy_markets.calibration.merton_fit import fit_merton, merton_log_likelihood
from stochastic_sims_energy_markets.models import (
    CompoundPoissonJumps,
    ExponentialJumpSizes,
    Merton,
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
_LOG_PRICES = np.array([0.0, 0.01, -0.02, 0.05])
_PARAMS = MertonParams(s0=1.0, mu=0.1, sigma=0.3)
_JUMPS = CompoundPoissonJumps(intensity=5.0, sizes=NormalJumpSizes(mean=-0.02, std=0.08))


def _direct_sum(returns: FloatArray, jumps: CompoundPoissonJumps, n_max: int) -> float:
    lam = jumps.intensity
    sizes = jumps.sizes
    assert isinstance(sizes, NormalJumpSizes)
    m, s = sizes.mean, sizes.std
    k = math.exp(m + s * s / 2) - 1
    a = (_PARAMS.mu - _PARAMS.sigma**2 / 2 - lam * k) * _DT
    total = 0.0
    for r in returns:
        density = 0.0
        for n in range(n_max + 1):
            weight = math.exp(-lam * _DT) * (lam * _DT) ** n / math.factorial(n)
            std = math.sqrt(_PARAMS.sigma**2 * _DT + n * s * s)
            density += weight * float(norm.pdf(r, loc=a + n * m, scale=std))
        total += math.log(density)
    return total


# spectra-scenario: merton-calibration / Mixture equals a direct sum
def test_mixture_equals_a_direct_sum() -> None:
    result = merton_log_likelihood(_LOG_PRICES, params=_PARAMS, jumps=_JUMPS, dt=_DT, n_max=10)

    expected = _direct_sum(np.diff(_LOG_PRICES), _JUMPS, 10)
    assert result == pytest.approx(expected, rel=1e-12)


# spectra-scenario: merton-calibration / No jumps gives the normal likelihood
def test_no_jumps_gives_the_normal_likelihood() -> None:
    no_jumps = CompoundPoissonJumps(intensity=0.0, sizes=NormalJumpSizes(mean=-0.02, std=0.08))

    result = merton_log_likelihood(_LOG_PRICES, params=_PARAMS, jumps=no_jumps, dt=_DT)

    mean = (_PARAMS.mu - _PARAMS.sigma**2 / 2) * _DT
    std = _PARAMS.sigma * math.sqrt(_DT)
    expected = float(np.sum(norm.logpdf(np.diff(_LOG_PRICES), loc=mean, scale=std)))
    assert result == pytest.approx(expected, rel=1e-12)


# spectra-scenario: merton-calibration / Invalid likelihood inputs
@pytest.mark.parametrize(
    "log_prices",
    [np.array([0.0]), np.array([0.0, math.nan, 0.1]), np.zeros((3, 2))],
    ids=["one value", "nan", "two-dimensional"],
)
def test_invalid_log_prices(log_prices: FloatArray) -> None:
    with pytest.raises(InvalidParameterError, match="log_prices"):
        merton_log_likelihood(log_prices, params=_PARAMS, jumps=_JUMPS, dt=_DT)


# spectra-scenario: merton-calibration / Invalid likelihood inputs
@pytest.mark.parametrize("n_max", [0, 1.5, True])
def test_invalid_number_of_terms(n_max: int) -> None:
    with pytest.raises(InvalidParameterError, match="n_max"):
        merton_log_likelihood(_LOG_PRICES, params=_PARAMS, jumps=_JUMPS, dt=_DT, n_max=n_max)


# spectra-scenario: merton-calibration / Invalid likelihood inputs
def test_invalid_step_and_jump_sizes() -> None:
    with pytest.raises(InvalidParameterError, match="dt"):
        merton_log_likelihood(_LOG_PRICES, params=_PARAMS, jumps=_JUMPS, dt=0.0)
    exponential = CompoundPoissonJumps(intensity=5.0, sizes=ExponentialJumpSizes(mean=0.1))
    with pytest.raises(InvalidParameterError, match="NormalJumpSizes"):
        merton_log_likelihood(_LOG_PRICES, params=_PARAMS, jumps=exponential, dt=_DT)


# spectra-scenario: merton-calibration / Simulate then fit the Merton model
def test_simulate_then_fit_the_merton_model() -> None:
    true_jumps = CompoundPoissonJumps(intensity=10.0, sizes=NormalJumpSizes(mean=-0.03, std=0.06))
    process = Merton(MertonParams(s0=60.0, mu=0.05, sigma=0.3), jumps=true_jumps)
    n_steps = 10080
    grid = TimeGrid.uniform(horizon=n_steps * _DT, n_steps=n_steps)
    rng = np.random.default_rng(20261226)
    log_prices = simulate(process, grid, n_paths=1, scheme=Scheme.EXACT, rng=rng).states[0, :, 0]

    fit = fit_merton(
        log_prices,
        dt=_DT,
        start=MertonParams(s0=1.0, mu=0.0, sigma=0.2),
        start_jumps=CompoundPoissonJumps(intensity=5.0, sizes=NormalJumpSizes(mean=0.0, std=0.1)),
    )

    assert fit.result.success
    assert fit.result.names == ("mu", "sigma", "intensity", "jump_mean", "jump_std")
    true_values = np.array([0.05, 0.3, 10.0, -0.03, 0.06])
    distance = np.abs(fit.result.values - true_values) / fit.result.standard_errors
    assert np.all(distance < 4.0), distance
    assert fit.params.s0 == pytest.approx(math.exp(log_prices[-1]), rel=1e-12)
    refit = merton_log_likelihood(log_prices, params=fit.params, jumps=fit.jumps, dt=_DT)
    assert fit.result.log_likelihood == pytest.approx(refit, rel=1e-12)


# spectra-scenario: merton-calibration / Invalid start jumps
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
        fit_merton(
            _LOG_PRICES,
            dt=_DT,
            start=MertonParams(s0=1.0, mu=0.0, sigma=0.2),
            start_jumps=start_jumps,
        )
