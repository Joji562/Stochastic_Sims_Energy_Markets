"""Maximum likelihood fits of the Schwartz models to calibration data."""

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from stochastic_sims_energy_markets.calibration.data import CalibrationData
from stochastic_sims_energy_markets.calibration.fit import (
    Bounded,
    FitResult,
    Free,
    Positive,
    PositiveWithFloor,
    Transform,
    fit_maximum_likelihood,
)
from stochastic_sims_energy_markets.calibration.kalman import FilterResult, kalman_filter
from stochastic_sims_energy_markets.calibration.schwartz import (
    SchwartzOneFactorStateSpace,
    SchwartzSmithStateSpace,
)
from stochastic_sims_energy_markets.models import SchwartzOneFactorParams, SchwartzSmithParams
from stochastic_sims_energy_markets.simulation import FloatArray, InvalidParameterError

_DEFAULT_FLOOR = 1e-4
"""The floor of the measurement errors. Without it, an error can go to 0 and S can
become singular (calibration page, section 7)."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SchwartzOneFactorFit:
    """The fit of the Schwartz one-factor model.

    - params: the fitted parameters; s0 is e^X of the filtered state at the last date
    - measurement_std: the fitted measurement error of each contract
    - result: the FitResult, with the standard errors by name
    - filtered: the filter result of the fitted model on the data
    """

    params: SchwartzOneFactorParams
    measurement_std: tuple[float, ...]
    result: FitResult
    filtered: FilterResult


def fit_schwartz_one_factor(
    data: CalibrationData,
    *,
    start: SchwartzOneFactorParams,
    start_measurement_std: Sequence[float],
    measurement_floor: float = _DEFAULT_FLOOR,
) -> SchwartzOneFactorFit:
    """Fit kappa, mu, sigma, lambda_x and h1 ... hm by maximum likelihood.

    The transforms are Positive, Free, Positive, Free and PositiveWithFloor for each h.
    """
    std = _checked_start_std(start_measurement_std, data.n_contracts, measurement_floor)
    h_names = _h_names(data.n_contracts)

    def model_of(theta: FloatArray) -> SchwartzOneFactorStateSpace:
        params = dataclasses.replace(
            start,
            kappa=float(theta[0]),
            mu=float(theta[1]),
            sigma=float(theta[2]),
            lambda_x=float(theta[3]),
        )
        return SchwartzOneFactorStateSpace(params, measurement_std=_floats(theta[4:]))

    def log_likelihood(theta: FloatArray) -> float:
        return kalman_filter(model_of(theta), data).log_likelihood

    transforms: list[Transform] = [Positive(), Free(), Positive(), Free()]
    result = fit_maximum_likelihood(
        log_likelihood,
        start=(start.kappa, start.mu, start.sigma, start.lambda_x, *std),
        transforms=transforms + _floors(data.n_contracts, measurement_floor),
        names=("kappa", "mu", "sigma", "lambda_x", *h_names),
    )
    best = model_of(result.values)
    filtered = kalman_filter(best, data)
    last = _last_state(filtered)
    params = best.params if last is None else dataclasses.replace(best.params, s0=math.exp(last[0]))
    return SchwartzOneFactorFit(
        params=params, measurement_std=_floats(result.values[4:]), result=result, filtered=filtered
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SchwartzSmithFit:
    """The fit of the Schwartz-Smith model.

    - params: the fitted parameters; chi0 and xi0 are the filtered state at the last date
    - measurement_std: the fitted measurement error of each contract
    - result: the FitResult, with the standard errors by name
    - filtered: the filter result of the fitted model on the data
    """

    params: SchwartzSmithParams
    measurement_std: tuple[float, ...]
    result: FitResult
    filtered: FilterResult


_TWO_FACTOR_NAMES = ("kappa", "sigma_chi", "mu_xi", "sigma_xi", "rho", "lambda_chi", "lambda_xi")


def fit_schwartz_smith(
    data: CalibrationData,
    *,
    start: SchwartzSmithParams,
    start_measurement_std: Sequence[float],
    measurement_floor: float = _DEFAULT_FLOOR,
) -> SchwartzSmithFit:
    """Fit kappa, sigma_chi, mu_xi, sigma_xi, rho, lambda_chi, lambda_xi and h1 ... hm.

    The transforms are Positive, Positive, Free, Positive, Bounded(-1, 1), Free, Free
    and PositiveWithFloor for each h.
    """
    std = _checked_start_std(start_measurement_std, data.n_contracts, measurement_floor)
    n_model = len(_TWO_FACTOR_NAMES)

    def model_of(theta: FloatArray) -> SchwartzSmithStateSpace:
        fields = dict(zip(_TWO_FACTOR_NAMES, _floats(theta[:n_model]), strict=True))
        params = dataclasses.replace(start, **fields)
        return SchwartzSmithStateSpace(params, measurement_std=_floats(theta[n_model:]))

    def log_likelihood(theta: FloatArray) -> float:
        return kalman_filter(model_of(theta), data).log_likelihood

    transforms: list[Transform] = [
        Positive(),
        Positive(),
        Free(),
        Positive(),
        Bounded(-1.0, 1.0),
        Free(),
        Free(),
    ]
    result = fit_maximum_likelihood(
        log_likelihood,
        start=(*(float(getattr(start, name)) for name in _TWO_FACTOR_NAMES), *std),
        transforms=transforms + _floors(data.n_contracts, measurement_floor),
        names=(*_TWO_FACTOR_NAMES, *_h_names(data.n_contracts)),
    )
    best = model_of(result.values)
    filtered = kalman_filter(best, data)
    last = _last_state(filtered)
    params = (
        best.params
        if last is None
        else dataclasses.replace(best.params, chi0=float(last[0]), xi0=float(last[1]))
    )
    return SchwartzSmithFit(
        params=params,
        measurement_std=_floats(result.values[n_model:]),
        result=result,
        filtered=filtered,
    )


def _checked_start_std(std: Sequence[float], n_contracts: int, floor: float) -> tuple[float, ...]:
    values = tuple(float(h) for h in std)
    if len(values) != n_contracts:
        raise InvalidParameterError(
            f"start_measurement_std must have {n_contracts} values, got {len(values)}"
        )
    if not all(h > floor for h in values):
        raise InvalidParameterError(
            f"each start_measurement_std must be > the floor {floor}, got {values}"
        )
    return values


def _h_names(n_contracts: int) -> tuple[str, ...]:
    return tuple(f"h{i + 1}" for i in range(n_contracts))


def _floors(n_contracts: int, floor: float) -> list[Transform]:
    return [PositiveWithFloor(floor) for _ in range(n_contracts)]


def _floats(values: FloatArray) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def _last_state(filtered: FilterResult) -> FloatArray | None:
    """The filtered state at the last date, or None if the filter stopped."""
    last = filtered.filtered_means[-1]
    return last if bool(np.all(np.isfinite(last))) else None
