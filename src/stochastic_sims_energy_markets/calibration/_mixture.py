"""The Poisson mixture of normals that the jump likelihoods use."""

import math

import numpy as np
from scipy.special import gammaln, logsumexp

from stochastic_sims_energy_markets.models import CompoundPoissonJumps, NormalJumpSizes
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError


def normal_sizes(jumps: CompoundPoissonJumps, *, model: str) -> NormalJumpSizes:
    """The jump sizes, or InvalidParameterError if they are not NormalJumpSizes."""
    sizes = jumps.sizes
    if not isinstance(sizes, NormalJumpSizes):
        raise InvalidParameterError(
            f"the {model} likelihood needs NormalJumpSizes, got {type(sizes).__name__}"
        )
    return sizes


def checked_start_sizes(start_jumps: CompoundPoissonJumps, *, model: str) -> NormalJumpSizes:
    """The start jump sizes of a fit, after the checks that the optimizer needs.

    The sizes must be NormalJumpSizes, the std must be > 0 and the intensity must be > 0,
    because the fit starts from the logarithms of these values.
    """
    sizes = normal_sizes(start_jumps, model=model)
    if not sizes.std > 0.0:
        raise InvalidParameterError(f"the start jump std must be > 0, got {sizes.std}")
    if not start_jumps.intensity > 0.0:
        raise InvalidParameterError(
            f"the start jump intensity must be > 0, got {start_jumps.intensity}"
        )
    return sizes


def normal_mixture_log_likelihood(
    deviations: FloatArray,
    *,
    base_variance: float,
    rate: float,
    sizes: NormalJumpSizes,
    n_max: int,
) -> float:
    """The sum over the deviations d of ln p(d), with p the Poisson mixture of normals.

    p(d) = sum over n = 0 .. n_max of Poisson(n; rate) N(d; n m, base_variance + n s^2)

    A deviation is the observed value minus its mean without jumps, and `rate` is the
    jump intensity times the step. When the rate is 0, only the term n = 0 counts.
    """
    n = np.arange(n_max + 1 if rate > 0.0 else 1, dtype=np.float64)
    log_weight = -rate + n * math.log(rate) - gammaln(n + 1.0) if rate > 0.0 else np.zeros(1)
    variance = base_variance + n * sizes.std * sizes.std
    z = deviations[:, np.newaxis] - n * sizes.mean
    log_terms = log_weight - 0.5 * np.log(2.0 * math.pi * variance) - z * z / (2.0 * variance)
    return float(np.sum(logsumexp(log_terms, axis=1)))
