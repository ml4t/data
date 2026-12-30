"""Offline tests for Polymarket price history.

``fixtures/polymarket/data_api_v2_prices_history.json`` holds responses recorded from the Data API
on 2026-12-30. Requests are answered from these recordings only, and the CLOB endpoint that the
Data API replaces answers its recorded HTTP 410.
"""

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from ml4t.data.core.exceptions import DataNotAvailableError, DataValidationError
from ml4t.data.providers import polymarket
from ml4t.data.providers.polymarket import PolymarketProvider

FIXTURES = Path(__file__).parent / "fixtures" / "polymarket"
PRICES = json.loads((FIXTURES / "data_api_v2_prices_history.json").read_text())
# Traded 2026-05-06 to 2026-06-04 and resolved No: every stored sample is twelve hours apart.
ARCHIVED_TOKEN = PRICES["tokens"]["microstrategy-sells-any-bitcoin-by-may-31-2026"]
# Traded 2026-11-28 to 2026-12-06 and resolved to this token. When recorded, its hourly samples
# were still held and its one-minute samples had expired.
RECENT_TOKEN = PRICES["tokens"]["nba-bos-det-2026-12-05"]
# Traded until minutes before it was recorded, eight hours after the newest sample of its
# three-hour series.
LIVE_TOKEN = PRICES["tokens"]["bitcoin-above-50k-on-december-30-2026"]
DAY = 86_400
DEC_4 = 1796342400  # 2026-12-04T00:00Z


@pytest.fixture
def provider():
    provider = PolymarketProvider(rate_limit=(10_000, 1.0))
    yield provider
    provider.close()


@pytest.fixture
def use_transport():
    """Answer a provider's requests from a handler and return the list that records them."""

    def install(provider, handler):
        requests: list[httpx.Request] = []

        def recording(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return handler(request)

        provider.session.close()
        provider.session = httpx.Client(transport=httpx.MockTransport(recording))
        return requests

    return install


def _recorded_prices(request: httpx.Request) -> httpx.Response:
    """Replay the recorded response of exactly this request, and the CLOB's HTTP 410."""
    if request.url.host == "clob.polymarket.com":
        retired = PRICES["clob_retired"]
        return httpx.Response(retired["status"], json=retired["response"])
    assert (request.url.host, request.url.path) == ("data-api.polymarket.com", "/v2/prices-history")
    params = dict(request.url.params)
    for recording in PRICES["responses"]:
        if recording["params"] == params:
            return httpx.Response(recording["status"], json=recording["response"])
    raise AssertionError(f"no recording of {params}")


def _recorded_points(token_id: str, **params: str) -> list[dict[str, Any]]:
    for recording in PRICES["responses"]:
        if recording["params"] == {"token_id": token_id, "limit": "10000", **params}:
            return recording["response"]["data"]
    raise AssertionError(f"no recording of {params}")


def _price_at(seconds: int) -> float:
    return seconds % 7919 / 7919


def _continuous_prices(origin: int):
    """Serve a market traded every second from ``origin`` on and resolved at 1.0 later.

    Follows the live server: a bucket cut by the window's start is priced from the remainder,
    one cut by its end is replaced by the settlement point, and longer windows are refused.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        bucket = int(params["bucket_seconds"])
        if params.get("interval") == "max":
            start, end = origin, origin + 60 * DAY
        else:
            start, end = max(int(params["start"]), origin), int(params["end"])
            if end - int(params["start"]) > 15 * DAY:
                return httpx.Response(400, json={"error": "must span at most 15 days"})
        last = end - end % bucket
        data = [
            {"timestamp": t, "price": _price_at(max(t, start)), "resolution_seconds": bucket}
            for t in range(start - start % bucket, last, bucket)
        ]
        if data:
            data.append({"timestamp": last, "price": 1.0, "resolution_seconds": 0})
        return httpx.Response(
            200, json={"data": data, "pagination": {"has_more": False, "next_cursor": None}}
        )

    return handler


@pytest.fixture
def recording_time(monkeypatch):
    """Set the provider's clock to the moment the live market was recorded."""
    monkeypatch.setattr(
        polymarket, "time", SimpleNamespace(time=lambda: PRICES["live_recorded_at"])
    )


@pytest.mark.usefixtures("recording_time")
class TestFetchOhlcvPastRanges:
    @pytest.fixture
    def new_york_time(self, monkeypatch):
        """Run in a non-UTC local zone so naive-datetime conversions shift the range."""
        if not hasattr(time, "tzset"):
            pytest.skip("time.tzset is unavailable on Windows")
        monkeypatch.setenv("TZ", "America/New_York")
        time.tzset()
        yield
        monkeypatch.undo()
        time.tzset()

    def test_daily_bars_of_an_archived_market(self, provider, use_transport):
        """Prevents: requests to the retired CLOB endpoint, whose recorded answer is HTTP 410."""
        requests = use_transport(provider, _recorded_prices)

        bars = provider.fetch_ohlcv(ARCHIVED_TOKEN, "2026-01-01", "2026-06-30")

        samples = _recorded_points(ARCHIVED_TOKEN, interval="max", bucket_seconds="10800")[:-1]
        assert bars["volume"].sum() == len(samples) == 57
        assert bars.height == 30  # 2026-05-06, first sampled at 12:00, to 2026-06-04
        assert bars["timestamp"][0] == datetime(2026, 5, 6, tzinfo=UTC)
        assert bars["close"][-1] == samples[-1]["price"] > 0  # not the settlement price 0
        assert len(requests) == 1

    def test_daily_bars_of_a_recent_market(self, provider, use_transport):
        """Prevents: a daily bar opened, closed or bounded by another day's samples."""
        use_transport(provider, _recorded_prices)

        bars = provider.fetch_ohlcv(RECENT_TOKEN, "2026-12-04", "2026-12-04")

        prices = [
            point["price"]
            for point in _recorded_points(RECENT_TOKEN, interval="max", bucket_seconds="10800")
            if DEC_4 <= point["timestamp"] < DEC_4 + DAY
        ]
        assert len(prices) == 8
        assert bars.select("open", "high", "low", "close", "volume").rows() == [
            (prices[0], max(prices), min(prices), prices[-1], 8.0)
        ]

    def test_newest_bar_is_not_cut_at_the_delayed_series(self, provider, use_transport):
        """Prevents: the newest samples missing until the server's three-hour series catches up.

        That series ended at 09:00 when the market was recorded at 17:18.
        """
        requests = use_transport(provider, _recorded_prices)

        bars = provider.fetch_ohlcv(LIVE_TOKEN, "2026-12-30", "2026-12-31")

        # Stored samples until 09:00, then the first five-minute ones after 12:00 and 15:00.
        assert bars.select("close", "volume").rows() == [(0.0595, 6.0)]
        assert len(requests) == 2

    def test_pages_are_followed_to_the_end(self, provider, use_transport, monkeypatch):
        """Prevents: long histories cut at the page size without an error."""
        monkeypatch.setattr(provider, "PRICE_HISTORY_PAGE_SIZE", 25)
        points = _recorded_points(ARCHIVED_TOKEN, interval="max", bucket_seconds="10800")

        def paged(request: httpx.Request) -> httpx.Response:
            first = int(request.url.params.get("cursor", 0))
            last = first + int(request.url.params["limit"])
            more = last < len(points)
            pagination = {"has_more": more, "next_cursor": str(last) if more else None}
            return httpx.Response(200, json={"data": points[first:last], "pagination": pagination})

        requests = use_transport(provider, paged)

        bars = provider.fetch_ohlcv(ARCHIVED_TOKEN, "2026-01-01", "2026-06-30")

        assert len(requests) == 3
        assert bars["volume"].sum() == 57

    def test_six_hour_bars_need_samples_within_six_hours(self, provider, use_transport):
        """Prevents: a six-hour panel with every other bar missing before 2026-07-06."""
        use_transport(provider, _recorded_prices)

        with pytest.raises(DataNotAvailableError, match="request daily bars or a later start"):
            provider.fetch_ohlcv(ARCHIVED_TOKEN, "2026-05-01", "2026-06-30", frequency="6h")
        bars = provider.fetch_ohlcv(RECENT_TOKEN, "2026-12-04", "2026-12-04", frequency="6h")
        assert bars["volume"].to_list() == [2.0] * 4

    def test_both_outcomes_report_the_expired_resolution(self, provider, use_transport):
        """Prevents: the reason being replaced by a generic "no data for either outcome"."""
        use_transport(provider, _recorded_prices)
        provider._market_cache["slug:nba-bos-det"] = {"clobTokenIds": [RECENT_TOKEN, RECENT_TOKEN]}

        with pytest.raises(DataNotAvailableError, match="no longer holds at this resolution"):
            provider.fetch_both_outcomes("nba-bos-det", "2026-12-04", "2026-12-04", "minute")

    @pytest.mark.usefixtures("new_york_time")
    def test_dates_are_utc_days_whatever_the_local_zone(self, provider, use_transport):
        """Prevents: YYYY-MM-DD bounds read in the machine's local zone, shifting the window."""
        requests = use_transport(provider, _recorded_prices)

        bars = provider.fetch_ohlcv(RECENT_TOKEN, "2026-12-04", "2026-12-04", frequency="hourly")

        assert bars.height == 24
        assert int(requests[-1].url.params["start"]) == DEC_4

    @pytest.mark.parametrize(("hours", "complete"), [(-1, True), (0, True), (1, False)])
    def test_expiry_is_judged_at_the_first_returned_bucket(
        self, provider, use_transport, hours, complete
    ):
        """Prevents: an error for a complete panel whose first bucket is the oldest surviving
        sample, and a shortened panel when that sample is one hour later."""
        permanent = _continuous_prices(DEC_4 - 40 * DAY)
        recent = _continuous_prices(DEC_4 + hours * 3600)
        use_transport(
            provider,
            lambda request: (permanent if "interval" in request.url.params else recent)(request),
        )

        if complete:
            bars = provider.fetch_ohlcv(RECENT_TOKEN, "2026-12-04", "2026-12-04", "hourly")
            assert bars.height == 24
        else:
            with pytest.raises(DataNotAvailableError, match="no longer holds at this resolution"):
                provider.fetch_ohlcv(RECENT_TOKEN, "2026-12-04", "2026-12-04", "hourly")

    @pytest.mark.parametrize("listed", [DEC_4 - 90 * DAY, DEC_4 - 40 * DAY])
    def test_expired_hourly_samples_raise(self, provider, use_transport, listed):
        """Prevents: an hourly panel that starts after the requested start without an error, for
        a token with older history and one that starts there."""
        permanent = _continuous_prices(listed)
        recent = _continuous_prices(DEC_4 - 40 * DAY + 2 * 3600)
        use_transport(
            provider,
            lambda request: (permanent if "interval" in request.url.params else recent)(request),
        )

        with pytest.raises(DataNotAvailableError, match="no longer holds at this resolution"):
            provider.fetch_ohlcv(RECENT_TOKEN, "2026-10-25", "2026-11-04", frequency="hourly")
        kept = provider.fetch_ohlcv(RECENT_TOKEN, "2026-10-26", "2026-11-20", frequency="hourly")
        assert kept.height == 26 * 24

    def test_malformed_point_raises(self, provider, use_transport):
        """Prevents: a point without a price being stored as a valid sample."""
        page = {
            "data": [{"timestamp": 1, "resolution_seconds": 60}],
            "pagination": {"has_more": False, "next_cursor": None},
        }
        use_transport(provider, lambda _: httpx.Response(200, json=page))

        with pytest.raises(DataValidationError, match="Malformed price point"):
            provider.fetch_ohlcv(RECENT_TOKEN, "2026-12-04", "2026-12-04")
