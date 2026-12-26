import math
from collections.abc import Callable
from typing import override

import numpy as np
import pytest

from stochastic_sims_energy_markets import models
from stochastic_sims_energy_markets.models.jumps import (
    CompoundPoissonJumps,
    ExponentialJumpSizes,
    JumpSizes,
    NormalJumpSizes,
)
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError


class _OnlySumOf(JumpSizes):
    @override
    def sum_of(self, counts: FloatArray, *, rng: np.random.Generator) -> FloatArray:
        return counts


# spectra-scenario: compound-poisson-jumps / Abstract members are required
@pytest.mark.parametrize("abstract_class", [JumpSizes, _OnlySumOf], ids=["base", "only sum_of"])
def test_abstract_members_are_required(abstract_class: Callable[[], object]) -> None:
    with pytest.raises(TypeError, match="abstract"):
        abstract_class()


# spectra-scenario: compound-poisson-jumps / Normal moments
def test_normal_moments() -> None:
    sizes = NormalJumpSizes(mean=0.1, std=0.15)

    assert sizes.first_moment == 0.1
    assert sizes.second_moment == pytest.approx(0.0325, abs=1e-15)
    assert sizes.exp_moment == pytest.approx(1.117674291, abs=5e-10)
    assert NormalJumpSizes(mean=710.0, std=0.0).exp_moment == math.inf


# spectra-scenario: compound-poisson-jumps / Normal sums
def test_normal_sums() -> None:
    counts = np.array([0.0, 1.0, 4.0])
    z = np.random.default_rng(3).standard_normal(3)

    sums = NormalJumpSizes(mean=0.1, std=0.15).sum_of(counts, rng=np.random.default_rng(3))

    np.testing.assert_array_equal(sums, counts * 0.1 + 0.15 * np.sqrt(counts) * z)
    assert sums[0] == 0.0


def test_normal_sizes_accept_zero_std_and_negative_mean() -> None:
    sizes = NormalJumpSizes(mean=-0.2, std=0.0)

    assert (sizes.mean, sizes.std) == (-0.2, 0.0)


# spectra-scenario: compound-poisson-jumps / Invalid normal sizes
# spectra-scenario: compound-poisson-jumps / Invalid normal sizes / bad normal fields
@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("std", -0.1, id="std less than 0"),
        pytest.param("mean", float("nan"), id="mean not finite"),
        pytest.param("std", float("inf"), id="std not finite"),
    ],
)
def test_invalid_normal_sizes(field: str, value: float) -> None:
    fields = {"mean": 0.1, "std": 0.15} | {field: value}

    with pytest.raises(InvalidParameterError, match=field):
        NormalJumpSizes(**fields)


def _assert_within_4_standard_errors(sample: float, expected: float, standard_error: float) -> None:
    assert abs(sample - expected) <= 4.0 * standard_error


def _assert_mean_and_variance(values: FloatArray, *, mean: float, variance: float) -> None:
    n = values.size
    sample_variance = float(values.var(ddof=1))
    fourth_moment = float(np.mean((values - values.mean()) ** 4))
    variance_standard_error = math.sqrt((fourth_moment - sample_variance**2) / n)
    _assert_within_4_standard_errors(float(values.mean()), mean, math.sqrt(sample_variance / n))
    _assert_within_4_standard_errors(sample_variance, variance, variance_standard_error)


# spectra-scenario: compound-poisson-jumps / Exponential moments
def test_exponential_moments() -> None:
    sizes = ExponentialJumpSizes(mean=0.2)

    assert sizes.first_moment == 0.2
    assert sizes.second_moment == pytest.approx(0.08, abs=1e-15)
    assert sizes.exp_moment == pytest.approx(1.25, abs=5e-10)
    assert ExponentialJumpSizes(mean=1.0).exp_moment == math.inf
    assert ExponentialJumpSizes(mean=1.5).exp_moment == math.inf


# spectra-scenario: compound-poisson-jumps / Exponential sums
def test_exponential_sums() -> None:
    sizes = ExponentialJumpSizes(mean=0.2)
    rng = np.random.default_rng(4)

    zero_sums = sizes.sum_of(np.zeros(2), rng=rng)
    sums = sizes.sum_of(np.full(100_000, 3.0), rng=rng)

    np.testing.assert_array_equal(zero_sums, [0.0, 0.0])
    assert sums.shape == (100_000,)
    _assert_mean_and_variance(sums, mean=0.6, variance=0.12)


# spectra-scenario: compound-poisson-jumps / Invalid exponential sizes
@pytest.mark.parametrize("mean", [0.0, -0.1, float("nan")])
def test_invalid_exponential_sizes(mean: float) -> None:
    with pytest.raises(InvalidParameterError, match="mean"):
        ExponentialJumpSizes(mean=mean)


def _normal_jumps(intensity: float = 2.0) -> CompoundPoissonJumps:
    return CompoundPoissonJumps(intensity=intensity, sizes=NormalJumpSizes(mean=0.1, std=0.15))


# spectra-scenario: compound-poisson-jumps / Same draws as before
def test_same_draws_as_before() -> None:
    # The formula of Merton.jump_increment before this change, for the same seed.
    old_rng = np.random.default_rng(9)
    n = old_rng.poisson(2.0 * 0.5, size=(1000, 1)).astype(np.float64)
    z = old_rng.standard_normal((1000, 1))
    expected = (n * 0.1 + 0.15 * np.sqrt(n) * z)[:, 0]

    sums = _normal_jumps().sum_in_step(n_paths=1000, dt=0.5, rng=np.random.default_rng(9))

    assert sums.shape == (1000,)
    np.testing.assert_array_equal(sums, expected)


# spectra-scenario: compound-poisson-jumps / No jumps with zero intensity
def test_no_jumps_with_zero_intensity() -> None:
    sums = _normal_jumps(0.0).sum_in_step(n_paths=1000, dt=1.0, rng=np.random.default_rng(5))

    np.testing.assert_array_equal(sums, np.zeros(1000))


# spectra-scenario: compound-poisson-jumps / Compound sums agree with moments
def test_compound_sums_agree_with_moments() -> None:
    jumps = CompoundPoissonJumps(intensity=2.0, sizes=ExponentialJumpSizes(mean=0.2))

    sums = jumps.sum_in_step(n_paths=100_000, dt=1.0, rng=np.random.default_rng(10))

    _assert_mean_and_variance(sums, mean=0.4, variance=0.16)


# spectra-scenario: compound-poisson-jumps / Invalid intensity
@pytest.mark.parametrize("intensity", [-0.1, float("nan"), float("inf")])
def test_invalid_intensity(intensity: float) -> None:
    with pytest.raises(InvalidParameterError, match="intensity"):
        _normal_jumps(intensity)


def test_jump_parts_are_exported_from_the_models_package() -> None:
    assert models.JumpSizes is JumpSizes
    assert models.NormalJumpSizes is NormalJumpSizes
    assert models.ExponentialJumpSizes is ExponentialJumpSizes
    assert models.CompoundPoissonJumps is CompoundPoissonJumps


def test_very_large_sizes_give_infinite_moments_with_no_overflow_error() -> None:
    normal = NormalJumpSizes(mean=1e160, std=1e160)
    exponential = ExponentialJumpSizes(mean=1e160)

    assert (normal.second_moment, normal.exp_moment) == (math.inf, math.inf)
    assert (exponential.second_moment, exponential.exp_moment) == (math.inf, math.inf)
