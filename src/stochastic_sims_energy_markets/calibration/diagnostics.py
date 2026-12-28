"""Diagnostics of MCMC draws: the effective sample size and the Gelman-Rubin R-hat."""

import numpy as np

from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

_MIN_DRAWS = 4


def _checked(values: FloatArray, *, name: str, ndim: int) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != ndim:
        raise InvalidParameterError(f"{name} must be {ndim}-D, got the shape {array.shape}")
    if not bool(np.all(np.isfinite(array))):
        raise InvalidParameterError(f"{name} must have only finite values")
    return array


def _autocorrelation(draws: FloatArray) -> FloatArray:
    """rho_k for k = 0 .. N - 1, from the autocovariance divided by N, with the FFT."""
    n = draws.shape[0]
    centered = draws - draws.mean()
    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centered, size)
    autocovariance = np.fft.irfft(spectrum * np.conj(spectrum), size)[:n] / n
    return np.asarray(autocovariance / autocovariance[0], dtype=np.float64)


def effective_sample_size(draws: FloatArray) -> float:
    """The number of independent draws that the 1-D `draws` of one chain are worth.

    N / (-1 + 2 sum Gamma_m), with Gamma_m = rho_(2m) + rho_(2m+1), summed up to and
    without the first Gamma_m <= 0 (the initial positive sequence of Geyer, 1992).
    """
    values = _checked(draws, name="draws", ndim=1)
    if values.shape[0] < _MIN_DRAWS:
        raise InvalidParameterError(f"draws must have at least {_MIN_DRAWS} values")
    if not float(np.var(values)) > 0.0:
        raise InvalidParameterError("draws must not be constant")
    rho = _autocorrelation(values)
    pairs = rho[: 2 * (rho.shape[0] // 2)].reshape(-1, 2).sum(axis=1)
    negative = np.flatnonzero(pairs <= 0.0)
    count = int(negative[0]) if negative.size > 0 else pairs.shape[0]
    tau = -1.0 + 2.0 * float(np.sum(pairs[:count]))
    return float(values.shape[0] / tau)


def r_hat(chains: FloatArray) -> float:
    """The Gelman-Rubin R-hat of one parameter: one row for each chain, one column for each draw.

    sqrt(((n - 1) / n * W + B / n) / W), with W the mean of the chain variances and B = n
    times the variance of the chain means (both with 1 degree of freedom less).
    """
    values = _checked(chains, name="chains", ndim=2)
    n_chains, n_draws = values.shape
    if n_chains < 2 or n_draws < 2:
        raise InvalidParameterError(
            f"chains must have at least 2 chains of 2 draws, got the shape {values.shape}"
        )
    within = float(np.mean(np.var(values, axis=1, ddof=1)))
    if not within > 0.0:
        raise InvalidParameterError("the chains must not be constant")
    between = n_draws * float(np.var(np.mean(values, axis=1), ddof=1))
    pooled = (n_draws - 1) / n_draws * within + between / n_draws
    return float(np.sqrt(pooled / within))
