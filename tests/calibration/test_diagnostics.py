import math

import numpy as np
import pytest

from stochastic_sims_energy_markets.calibration.diagnostics import effective_sample_size, r_hat
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

_SEED = 20261228


def _ar1_chain(n: int, phi: float) -> FloatArray:
    z = np.random.default_rng(_SEED).standard_normal(n)
    chain = np.empty(n)
    chain[0] = 0.0
    for i in range(1, n):
        chain[i] = phi * chain[i - 1] + z[i - 1]
    return chain


# spectra-scenario: mcmc-diagnostics / ESS of independent draws
def test_ess_of_independent_draws() -> None:
    draws = np.random.default_rng(_SEED).standard_normal(100_000)

    assert 90_000 < effective_sample_size(draws) < 110_000


# spectra-scenario: mcmc-diagnostics / ESS of an AR(1) chain
def test_ess_of_an_ar1_chain() -> None:
    expected = 100_000 * (1 - 0.5) / (1 + 0.5)

    assert effective_sample_size(_ar1_chain(100_000, 0.5)) == pytest.approx(expected, rel=0.1)


# spectra-scenario: mcmc-diagnostics / Invalid ESS input
@pytest.mark.parametrize(
    "draws",
    [
        np.array([1.0, 2.0, 3.0]),
        np.ones((5, 5)),
        np.array([1.0, 2.0, np.nan, 4.0, 5.0]),
        np.full(10, 2.5),
    ],
)
def test_invalid_ess_input(draws: FloatArray) -> None:
    with pytest.raises(InvalidParameterError):
        effective_sample_size(draws)


# spectra-scenario: mcmc-diagnostics / Agreeing chains
def test_agreeing_chains() -> None:
    chains = np.random.default_rng(_SEED).standard_normal((4, 10_000))

    assert r_hat(chains) < 1.01


# spectra-scenario: mcmc-diagnostics / Hand-computed R-hat
def test_hand_computed_r_hat() -> None:
    chains = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])

    assert r_hat(chains) == pytest.approx(math.sqrt(31 / 6), rel=1e-12)


# spectra-scenario: mcmc-diagnostics / Chains that do not agree
def test_chains_that_do_not_agree() -> None:
    chains = np.random.default_rng(_SEED).standard_normal((4, 1000))
    chains[-1] += 3.0

    assert r_hat(chains) > 1.2


# spectra-scenario: mcmc-diagnostics / Invalid R-hat input
@pytest.mark.parametrize(
    "chains",
    [
        np.arange(10.0),
        np.arange(10.0).reshape(1, 10),
        np.arange(3.0).reshape(3, 1),
        np.array([[1.0, 2.0, np.inf], [1.0, 2.0, 3.0]]),
        np.full((2, 5), 1.5),
    ],
)
def test_invalid_r_hat_input(chains: FloatArray) -> None:
    with pytest.raises(InvalidParameterError):
        r_hat(chains)
