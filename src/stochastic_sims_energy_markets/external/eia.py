"""Daily futures prices from the EIA API v2 (https://www.eia.gov/opendata/).

The API key is a query value of each request URL. No error of this module contains
the key, and no error has the original exception attached, because its text or its
URL can contain the key.
"""

import datetime as dt
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from stochastic_sims_energy_markets.market import FuturesPanel, InvalidDataError, align_series

WTI_FUTURES_SERIES = ("RCLC1", "RCLC2", "RCLC3", "RCLC4")
"""NYMEX WTI crude oil futures, contracts 1 to 4 (EIA route petroleum/pri/fut)."""

_BASE_URL = "https://api.eia.gov/v2"
_PAGE_LENGTH = 5000
_TIMEOUT_SECONDS = 60
_FILE_FORMAT = "futures-panel"
_FILE_VERSION = 1

type Opener = Callable[[str], bytes]
type Observation = tuple[dt.date, float]


class EiaRequestError(RuntimeError):
    """An EIA request failed, or its response has an unexpected form."""


def api_key_from_env(name: str = "EIA_API_KEY") -> str:
    """The EIA API key from the environment variable `name`."""
    key = os.environ.get(name, "")
    if not key:
        raise EiaRequestError(f"the environment variable {name} is not set or is empty")
    return key


def fetch_futures_panel(
    series: Sequence[str],
    *,
    api_key: str,
    route: str = "petroleum/pri/fut",
    opener: Opener | None = None,
) -> FuturesPanel:
    """Download the daily prices of each series and align them into a panel.

    `opener` returns the response body for a URL. The default uses
    `urllib.request.urlopen` with a timeout of 60 seconds. A test can give a fake
    opener, so that it needs no internet.
    """
    open_url = _urlopen if opener is None else opener
    observations = {
        series_id: _fetch_series(series_id, api_key=api_key, route=route, open_url=open_url)
        for series_id in series
    }
    return align_series(observations)


def _urlopen(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as response:
        body: bytes = response.read()
    return body


def _fetch_series(
    series_id: str, *, api_key: str, route: str, open_url: Opener
) -> list[Observation]:
    observations: list[Observation] = []
    offset = 0
    while True:
        url = _page_url(series_id, api_key=api_key, route=route, offset=offset)
        rows = _page_rows(series_id, _request(series_id, url, open_url))
        observations.extend(_observations(series_id, rows))
        if len(rows) < _PAGE_LENGTH:
            return observations
        offset += _PAGE_LENGTH


def _page_url(series_id: str, *, api_key: str, route: str, offset: int) -> str:
    query = urllib.parse.urlencode(
        [
            ("api_key", api_key),
            ("frequency", "daily"),
            ("data[0]", "value"),
            ("facets[series][]", series_id),
            ("sort[0][column]", "period"),
            ("sort[0][direction]", "asc"),
            ("offset", str(offset)),
            ("length", str(_PAGE_LENGTH)),
        ]
    )
    return f"{_BASE_URL}/{route}/data/?{query}"


def _request(series_id: str, url: str, open_url: Opener) -> bytes:
    """The response body. An error message names the series, never the URL."""
    try:
        return open_url(url)
    except urllib.error.HTTPError as error:
        message = f"the EIA request for series {series_id} failed with HTTP status {error.code}"
    except Exception as error:  # every failure: the original text can contain the key
        message = f"the EIA request for series {series_id} failed ({type(error).__name__})"
    raise EiaRequestError(message) from None


def _page_rows(series_id: str, body: bytes) -> list[Any]:
    try:
        rows = json.loads(body)["response"]["data"]
    except (ValueError, KeyError, TypeError):
        raise EiaRequestError(
            f"the EIA response for series {series_id} has no response.data"
        ) from None
    if not isinstance(rows, list):
        raise EiaRequestError(f"response.data for series {series_id} is not a list")
    return rows


def _observations(series_id: str, rows: list[Any]) -> list[Observation]:
    """The (date, value) pairs of the rows. A row with a null value is skipped."""
    try:
        return [_observation(row) for row in rows if row["value"] is not None]
    except (ValueError, KeyError, TypeError):
        raise EiaRequestError(
            f"a row of the EIA response for series {series_id} has a bad period or value"
        ) from None


def _observation(row: Any) -> Observation:
    value = row["value"]
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise TypeError("value must be a number or a numeric string")
    return dt.date.fromisoformat(row["period"]), float(value)


def save_panel(panel: FuturesPanel, path: str | os.PathLike[str]) -> None:
    """Write the panel to a UTF-8 JSON file (format "futures-panel", version 1)."""
    content = {
        "format": _FILE_FORMAT,
        "version": _FILE_VERSION,
        "series": list(panel.series),
        "dates": [str(day) for day in panel.dates],
        "prices": panel.prices.tolist(),
    }
    Path(path).write_text(json.dumps(content), encoding="utf-8")


def load_panel(path: str | os.PathLike[str]) -> FuturesPanel:
    """Read a panel that `save_panel` wrote. The file and its data are fully checked."""
    try:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        raise InvalidDataError(f"{path} is not a JSON file") from None
    if not isinstance(content, dict):
        raise InvalidDataError(f"{path} does not contain a JSON object")
    _check_header(content)
    return FuturesPanel(
        series=tuple(_strings(content.get("series"), "series")),
        dates=_file_dates(content.get("dates")),
        prices=_file_prices(content.get("prices")),
    )


def _check_header(content: dict[str, Any]) -> None:
    if content.get("format") != _FILE_FORMAT:
        raise InvalidDataError(f'the file format must be "{_FILE_FORMAT}"')
    version = content.get("version")
    if isinstance(version, bool) or version != _FILE_VERSION:
        raise InvalidDataError(f"the file version must be {_FILE_VERSION}, got {version!r}")


def _strings(values: Any, field: str) -> list[str]:
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise InvalidDataError(f'"{field}" must be a list of strings')
    return values


def _file_dates(values: Any) -> np.ndarray[tuple[int], np.dtype[np.datetime64]]:
    texts = _strings(values, "dates")
    try:
        days = [dt.date.fromisoformat(text) for text in texts]
    except ValueError:
        raise InvalidDataError('"dates" must be dates in the form YYYY-MM-DD') from None
    return np.array(days, dtype="datetime64[D]")


def _file_prices(values: Any) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    if not isinstance(values, list) or not all(_is_number_row(row) for row in values):
        raise InvalidDataError('"prices" must be a list of rows of numbers')
    try:
        return np.array(values, dtype=np.float64)
    except ValueError:
        raise InvalidDataError('the rows of "prices" must have the same length') from None


def _is_number_row(row: Any) -> bool:
    return isinstance(row, list) and all(
        isinstance(value, int | float) and not isinstance(value, bool) for value in row
    )
