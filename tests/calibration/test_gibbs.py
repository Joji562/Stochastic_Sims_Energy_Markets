import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from stochastic_sims_energy_markets.calibration._gibbs import (
    GibbsState,
    NigPrior,
    draw_regression,
    draw_slope_and_noise,
    jump_probability,
    update_variance,
    variance_log_target,
)
from stochastic_sims_energy_markets.models import NormalJumpSizes
from stochastic_sims_energy_markets.simulation import FloatArray

_SEED = 20261228
_N_DRAWS = 20_000


def _regression_data() -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(1)
    regressors = np.column_stack([np.ones(50), rng.normal(2.0, 1.0, 50)])
    targets = regressors @ np.array([0.5, -1.0]) + rng.normal(0.0, 0.7, 50)
    return regressors, targets


# spectra-scenario: heston-mcmc-calibration / Regression draw moments
def test_regression_draw_moments() -> None:
    regressors, targets = _regression_data()
    precision = regressors.T @ regressors / 0.5 + np.eye(2)
    covariance = np.linalg.inv(precision)
    mean = covariance @ regressors.T @ targets / 0.5
    rng = np.random.default_rng(_SEED)

    draws = np.array(
        [
            draw_regression(regressors, targets, noise_variance=0.5, prior_variance=1.0, rng=rng)
            for _ in range(_N_DRAWS)
        ]
    )

    sd = np.sqrt(np.diag(covariance))
    assert np.all(np.abs(draws.mean(axis=0) - mean) < 0.05 * sd)
    assert np.all(np.abs(np.cov(draws.T) - covariance) < 0.05 * np.max(np.abs(covariance)))


def _nig_moments(x: FloatArray, y: FloatArray, prior: NigPrior) -> tuple[float, float, float]:
    k_n = prior.precision + float(x @ x)
    slope = float(x @ y) / k_n
    shape = prior.shape + x.shape[0] / 2
    scale = prior.scale + 0.5 * (float(y @ y) - k_n * slope**2)
    return slope, scale / (shape - 1), k_n


def _slope_and_noise_draws(x: FloatArray, y: FloatArray, prior: NigPrior) -> FloatArray:
    rng = np.random.default_rng(_SEED)
    return np.array([draw_slope_and_noise(x, y, prior=prior, rng=rng) for _ in range(_N_DRAWS)])


# spectra-scenario: heston-mcmc-calibration / Slope and noise draw moments
def test_slope_and_noise_draw_moments() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal(200)
    y = -0.3 * x + 0.6 * rng.standard_normal(200)
    prior = NigPrior(precision=0.01, shape=2.0, scale=0.05)
    slope, noise_mean, k_n = _nig_moments(x, y, prior)

    draws = _slope_and_noise_draws(x, y, prior)

    assert abs(draws[:, 1].mean() / noise_mean - 1) < 0.02
    slope_sd = np.sqrt(noise_mean / k_n)
    assert abs(draws[:, 0].mean() - slope) < 0.05 * slope_sd


def test_slope_and_noise_without_data_uses_the_prior() -> None:
    prior = NigPrior(precision=0.1, shape=10.0, scale=0.025)
    empty = np.empty(0)

    draws = _slope_and_noise_draws(empty, empty, prior)

    assert abs(draws[:, 1].mean() / (0.025 / 9) - 1) < 0.02
    assert abs(draws[:, 0].mean()) < 0.05 * np.sqrt(0.025 / 9 / 0.1)


# spectra-scenario: heston-mcmc-calibration / Jump probability formula
def test_jump_probability_formula() -> None:
    residuals = np.array([-0.16, -0.03, 0.0])
    variances = np.array([0.029, 0.03, 0.02]) ** 2
    sizes = NormalJumpSizes(mean=0.0, std=0.05)

    result = jump_probability(residuals, variances, rate=0.01, sizes=sizes)

    jump = 0.01 * norm.pdf(residuals, 0.0, np.sqrt(variances + 0.05**2))
    no_jump = 0.99 * norm.pdf(residuals, 0.0, np.sqrt(variances))
    assert result == pytest.approx(jump / (jump + no_jump), rel=1e-12)
    assert result[0] > 0.99


def _small_state() -> GibbsState:
    return GibbsState(
        log_prices=np.array([4.0, 4.02, 3.97, 4.01, 3.85, 3.9]),
        dt=1 / 252,
        variance=np.array([0.10, 0.12, 0.09, 0.11, 0.15, 0.13]),
        jump_days=np.array([False, False, False, True, False]),
        jump_sizes=np.array([0.0, 0.0, 0.0, -0.12, 0.0]),
        beta0=0.012,
        beta1=-0.003,
        gamma0=0.0012,
        gamma1=-0.012,
        phi=-0.2,
        omega=0.21,
        rate=0.02,
        jump_mean=-0.03,
        jump_variance=0.0036,
    )


def _joint_log_density(state: GibbsState) -> float:
    """The sum over the steps of the 2-D normal log density of the price and variance changes."""
    x, v, dt = state.log_prices, state.variance, state.dt
    total = 0.0
    for t in range(x.shape[0] - 1):
        jump = state.jump_sizes[t] if state.jump_days[t] else 0.0
        mean = [state.beta0 + state.beta1 * x[t] + jump, state.gamma0 + state.gamma1 * v[t]]
        vol_squared = state.phi**2 + state.omega
        covariance = v[t] * dt * np.array([[1.0, state.phi], [state.phi, vol_squared]])
        change = [x[t + 1] - x[t], v[t + 1] - v[t]]
        total += float(multivariate_normal.logpdf(change, mean=mean, cov=covariance))
    return total


# spectra-scenario: heston-mcmc-calibration / Variance target matches joint density
@pytest.mark.parametrize("t", range(6))
def test_variance_target_matches_joint_density(t: int) -> None:
    state = _small_state()
    old, new = float(state.variance[t]), float(state.variance[t]) * 1.3
    indexes = np.array([t])
    target_old = variance_log_target(state, np.array([old]), indexes=indexes)[0]
    target_new = variance_log_target(state, np.array([new]), indexes=indexes)[0]
    joint_old = _joint_log_density(state)
    state.variance[t] = new
    joint_new = _joint_log_density(state)

    assert target_new - target_old == pytest.approx(joint_new - joint_old, abs=1e-9)


# spectra-scenario: heston-mcmc-calibration / Step size adapts only in the burn-in
def test_step_size_adapts_only_in_the_burn_in() -> None:
    state = _small_state()
    step_sizes = np.full(6, 0.5)
    rng = np.random.default_rng(_SEED)

    for _ in range(20):
        update_variance(state, step_sizes, adapt=True, rng=rng)
    after_burn_in = step_sizes.copy()
    for _ in range(20):
        update_variance(state, step_sizes, adapt=False, rng=rng)

    assert not np.allclose(after_burn_in, 0.5)
    assert np.array_equal(step_sizes, after_burn_in)
    assert np.all((step_sizes >= 0.01) & (step_sizes <= 2.0))
    assert np.all(state.variance > 0.0)


def test_variance_update_counts_the_accepted_proposals() -> None:
    state = _small_state()
    rng = np.random.default_rng(_SEED)
    before = state.variance.copy()

    accepted = update_variance(state, np.full(6, 0.05), adapt=False, rng=rng)

    assert accepted == int(np.sum(state.variance != before))
    assert 0 < accepted <= 6
