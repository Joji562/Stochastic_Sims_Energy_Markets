import datetime as dt
import urllib.error
import urllib.parse
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from typing import Self

import numpy as np
import pytest

from stochastic_sims_energy_markets.external.eia import (
    WTI_FUTURES_SERIES,
    EiaRequestError,
    api_key_from_env,
    fetch_futures_panel,
    load_panel,
    save_panel,
)
from stochastic_sims_energy_markets.market import FuturesPanel, InvalidDataError

_PAGE_LENGTH = 5000


def _row(day: str, value: str) -> str:
    """One EIA data row. `value` is JSON text, for example `62`, `"61.5"` or `null`."""
    return f'{{"period": "{day}", "series": "X", "value": {value}}}'


def _page(rows: list[str]) -> bytes:
    return ('{"response": {"total": 1, "data": [' + ",".join(rows) + "]}}").encode()


def _rows_from(start: dt.date, count: int) -> list[str]:
    return [_row((start + dt.timedelta(days=i)).isoformat(), "50.0") for i in range(count)]


class _FakeEia:
    """Returns saved pages by series id and offset, and records each URL."""

    def __init__(self, pages: dict[str, list[bytes]]) -> None:
        self.urls: list[str] = []
        self._pages = pages

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        query = _query(url)
        page_index = int(query["offset"]) // _PAGE_LENGTH
        return self._pages[query["facets[series][]"]][page_index]


def _query(url: str) -> dict[str, str]:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))


# spectra-scenario: eia-futures-loader / Pages are read
def test_pages_are_read() -> None:
    start = dt.date(2000, 1, 1)
    second_page_start = start + dt.timedelta(days=_PAGE_LENGTH)
    fake = _FakeEia(
        {
            "A": [_page(_rows_from(start, _PAGE_LENGTH)), _page(_rows_from(second_page_start, 2))],
            "B": [_page(_rows_from(start, 3))],
        }
    )

    panel = fetch_futures_panel(("A", "B"), api_key="k", opener=fake)

    queries = [_query(url) for url in fake.urls]
    assert [(q["facets[series][]"], q["offset"]) for q in queries] == [
        ("A", "0"),
        ("A", "5000"),
        ("B", "0"),
    ]
    for url, query in zip(fake.urls, queries, strict=True):
        assert url.startswith("https://api.eia.gov/v2/petroleum/pri/fut/data/?")
        assert query["api_key"] == "k"
        assert query["frequency"] == "daily"
        assert query["length"] == "5000"
        assert query["data[0]"] == "value"
        assert query["sort[0][column]"] == "period"
        assert query["sort[0][direction]"] == "asc"
    assert panel.series == ("A", "B")
    assert panel.dates.shape == (3,)


# spectra-scenario: eia-futures-loader / Null values are skipped
def test_null_values_are_skipped() -> None:
    rows = [_row("2019-05-01", '"61.5"'), _row("2019-05-02", "null"), _row("2019-05-03", "62")]
    fake = _FakeEia({"A": [_page(rows)]})

    panel = fetch_futures_panel(("A",), api_key="k", opener=fake)

    np.testing.assert_array_equal(
        panel.dates, np.array(["2019-05-01", "2019-05-03"], dtype="datetime64[D]")
    )
    np.testing.assert_array_equal(panel.column("A"), [61.5, 62.0])


# spectra-scenario: eia-futures-loader / Unexpected response is rejected
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b'{"response": {"total": 0}}', id="no response.data"),
        pytest.param(_page([_row("2019-13-45", "60.0")]), id="period not a date"),
        pytest.param(_page([_row("2019-05-01", '"abc"')]), id="value not a number"),
        pytest.param(_page([_row("2019-05-01", "true")]), id="value is a boolean"),
        pytest.param(b"<html>not json</html>", id="not JSON"),
    ],
)
def test_unexpected_response_is_rejected(body: bytes) -> None:
    fake = _FakeEia({"A": [body]})

    with pytest.raises(EiaRequestError, match="A"):
        fetch_futures_panel(("A",), api_key="k", opener=fake)


# spectra-scenario: eia-futures-loader / Key from the environment
def test_key_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EIA_API_KEY", "secret-1")
    assert api_key_from_env() == "secret-1"

    monkeypatch.setenv("EIA_API_KEY", "")
    with pytest.raises(EiaRequestError, match="EIA_API_KEY"):
        api_key_from_env()

    monkeypatch.delenv("EIA_API_KEY")
    with pytest.raises(EiaRequestError, match="EIA_API_KEY"):
        api_key_from_env()


def _raise_os_error(url: str) -> bytes:
    raise OSError(f"connection failed for {url}")


def _raise_http_error(url: str) -> bytes:
    raise urllib.error.HTTPError(url, 403, f"Forbidden {url}", Message(), None)


# spectra-scenario: eia-futures-loader / Key never in errors
@pytest.mark.parametrize("opener", [_raise_os_error, _raise_http_error])
def test_key_never_in_errors(opener: Callable[[str], bytes]) -> None:
    with pytest.raises(EiaRequestError) as caught:
        fetch_futures_panel(("A",), api_key="secret-1", opener=opener)

    error = caught.value
    assert "secret-1" not in str(error)
    assert "A" in str(error)
    assert error.__cause__ is None
    assert error.__suppress_context__
    if opener is _raise_http_error:
        assert "403" in str(error)


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def test_default_opener_uses_urlopen_with_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    def fake_urlopen(url: str, *, timeout: float) -> _FakeResponse:
        timeouts.append(timeout)
        return _FakeResponse(_page([_row("2019-05-01", "60.0")]))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    panel = fetch_futures_panel(("A",), api_key="k")

    assert timeouts == [60]
    np.testing.assert_array_equal(panel.column("A"), [60.0])


def test_wti_series_ids() -> None:
    assert WTI_FUTURES_SERIES == ("RCLC1", "RCLC2", "RCLC3", "RCLC4")


_SAMPLE = Path(__file__).parent.parent / "data" / "eia_wti_2019_05.json"


# spectra-scenario: eia-futures-loader / Round trip
def test_round_trip(tmp_path: Path) -> None:
    panel = FuturesPanel(
        series=("A", "B"),
        dates=np.array(["2019-05-01", "2019-05-02"], dtype="datetime64[D]"),
        prices=np.array([[60.123456789, 61.0], [62.0, 63.5]]),
    )
    path = tmp_path / "panel.json"

    save_panel(panel, path)
    loaded = load_panel(path)

    assert loaded.series == panel.series
    np.testing.assert_array_equal(loaded.dates, panel.dates)
    np.testing.assert_array_equal(loaded.prices, panel.prices)


# spectra-scenario: eia-futures-loader / Saved WTI sample loads
def test_saved_wti_sample_loads() -> None:
    panel = load_panel(_SAMPLE)

    assert panel.series == WTI_FUTURES_SERIES
    assert panel.dates.shape == (23,)
    assert panel.dates[0] == np.datetime64("2019-05-01")
    assert panel.dates[-1] == np.datetime64("2019-05-31")
    assert panel.column("RCLC1")[0] == 63.6
    assert panel.column("RCLC1")[-1] == 53.5


_GOOD = '"series": ["A"], "dates": ["2019-05-01"], "prices": [[60.0]]'


# spectra-scenario: eia-futures-loader / Bad file is rejected
@pytest.mark.parametrize(
    "text",
    [
        pytest.param("not json {", id="not JSON"),
        pytest.param('{"format": "other", "version": 1, ' + _GOOD + "}", id="other format"),
        pytest.param('{"format": "futures-panel", "version": 2, ' + _GOOD + "}", id="version 2"),
        pytest.param(
            '{"format": "futures-panel", "version": 1, "series": ["A"], '
            '"dates": ["2019-05-01"], "prices": [["60.0"]]}',
            id="price is a string",
        ),
        pytest.param(
            '{"format": "futures-panel", "version": 1, "series": ["A"], '
            '"dates": ["2019-05-01"], "prices": [[-1.0]]}',
            id="price not positive",
        ),
        pytest.param('{"format": "futures-panel", "version": 1}', id="fields missing"),
        pytest.param("[1, 2]", id="not an object"),
        pytest.param(
            '{"format": "futures-panel", "version": 1, "series": ["A"], "dates": [], "prices": []}',
            id="no dates",
        ),
    ],
)
def test_bad_file_is_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(InvalidDataError) as caught:
        load_panel(path)

    assert "same length" not in str(caught.value)
