import numpy as np
import pytest

from stochastic_sims_energy_markets.calibration.data import CalibrationData
from stochastic_sims_energy_markets.market import FuturesPanel, InvalidDataError, WtiCalendar
from stochastic_sims_energy_markets.market.panel import DateArray


def _dates(*values: str) -> DateArray:
    return np.array(values, dtype="datetime64[D]")


# spectra-scenario: kalman-filter / Data from a WTI panel
def test_data_from_a_wti_panel() -> None:
    panel = FuturesPanel(
        series=("RCLC1", "RCLC2"),
        dates=_dates("2019-05-15", "2019-05-22"),
        prices=np.array([[60.0, 61.0], [62.0, 63.0]]),
    )

    data = CalibrationData.from_panel(panel, WtiCalendar())

    np.testing.assert_array_equal(data.dates, panel.dates)
    np.testing.assert_allclose(data.times, [0.0, 0.019164956], rtol=0.0, atol=5e-10)
    np.testing.assert_allclose(data.log_prices[0], [4.094344562, 4.110873864], atol=5e-10)
    np.testing.assert_allclose(
        data.maturities, [[0.016427105, 0.098562628], [0.079397673, 0.167008898]], atol=5e-10
    )
    with pytest.raises(ValueError, match="read-only"):
        data.log_prices[0, 0] = 0.0


_TIMES = [0.0, 1.0]
_LOG_PRICES = [[4.0, 4.1], [4.2, 4.3]]
_MATURITIES = [[0.1, 0.2], [0.1, 0.2]]


# spectra-scenario: kalman-filter / Invalid calibration data
@pytest.mark.parametrize(
    ("times", "log_prices", "maturities"),
    [
        pytest.param([0.5, 1.0], _LOG_PRICES, _MATURITIES, id="times do not start at 0"),
        pytest.param([0.0, 0.0], _LOG_PRICES, _MATURITIES, id="times not increasing"),
        pytest.param(_TIMES, _LOG_PRICES, [[0.1, -0.1], [0.1, 0.2]], id="negative maturity"),
        pytest.param(_TIMES, [[4.0, np.nan], [4.2, 4.3]], _MATURITIES, id="log price nan"),
        pytest.param(_TIMES, _LOG_PRICES, [[0.1], [0.1]], id="maturity shape"),
    ],
)
def test_invalid_calibration_data(
    times: list[float], log_prices: list[list[float]], maturities: list[list[float]]
) -> None:
    with pytest.raises(InvalidDataError):
        CalibrationData(
            dates=_dates("2019-05-15", "2019-05-22"),
            times=np.array(times),
            log_prices=np.array(log_prices),
            maturities=np.array(maturities),
        )
