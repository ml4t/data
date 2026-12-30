"""Offline tests for Polymarket resolved-market listing, price history and trades.

The fixtures under ``fixtures/polymarket/`` are responses recorded from the Gamma keyset listing
and the data-API trades endpoint on 2026-10-08, and from the data-API v2 price history on
2026-12-30, with long text fields of the listing trimmed. The fake servers below implement the
behaviour verified against the live endpoints on those days: ``/markets/keyset`` pages by
``after_cursor`` (any other name returns page 1 again), and ``/trades`` returns trades newest
first with inclusive ``start``/``end`` bounds. Price-history requests are answered from the
recordings only, and the CLOB endpoint they replace answers its recorded HTTP 410. Trade fixtures
are translated to the v2 field casing; ``test_polymarket_v2.py`` additionally exercises captured
live v2 envelopes and cursors.
"""

from __future__ import annotations

import copy
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import polars as pl
import pytest

from ml4t.data.core.exceptions import DataNotAvailableError, DataValidationError, NetworkError
from ml4t.data.providers import polymarket
from ml4t.data.providers.polymarket import (
    CANDLE_SCHEMA,
    MARKET_SCHEMA,
    POLYMARKET_TRADE_SCHEMA,
    PolymarketProvider,
)

FIXTURES = Path(__file__).parent / "fixtures" / "polymarket"
KEYSET = json.loads((FIXTURES / "gamma_keyset_closed.json").read_text())["pages"]
KEYSET_ACTIVE = json.loads((FIXTURES / "gamma_keyset_active.json").read_text())["pages"]
_V2_FIELDS = {
    "transactionHash": "transaction_hash",
    "asset": "token_id",
    "proxyWallet": "proxy_wallet",
    "conditionId": "condition_id",
    "outcomeIndex": "outcome_index",
}
TRADES = [
    {_V2_FIELDS.get(key, key): value for key, value in trade.items()}
    for trade in json.loads((FIXTURES / "data_api_trades.json").read_text())["trades"]
]
PRICES = json.loads((FIXTURES / "data_api_v2_prices_history.json").read_text())
CURSOR = KEYSET[0]["next_cursor"]
CONDITION_ID = "0x8ee2f1640386310eb5e7ffa596ba9335f2d324e303d21b0dfea6998874445791"
# Traded 2026-05-06 to 2026-06-04 and resolved No: every stored sample is twelve hours apart.
ARCHIVED_TOKEN = PRICES["tokens"]["microstrategy-sells-any-bitcoin-by-may-31-2026"]
# Traded 2026-11-28 to 2026-12-06 and resolved to this token. When recorded, its hourly samples
# were still held and its one-minute samples had expired.
RECENT_TOKEN = PRICES["tokens"]["nba-bos-det-2026-12-05"]
# Traded until minutes before it was recorded, eight hours after the newest sample of its
# three-hour series.
LIVE_TOKEN = PRICES["tokens"]["bitcoin-above-50k-on-december-30-2026"]
UNKNOWN_TOKEN = "1" * 20
DAY = 86_400
DEC_4 = 1796342400  # 2026-12-04T00:00Z


class CallLimitExceeded(AssertionError):
    """Raised by a fake server when a client keeps requesting past any sane page count."""


def _keyset_server(pages: list[dict[str, Any]], max_calls: int = 20):
    """Serve ``pages`` by ``after_cursor``; unknown or missing cursors get page 1, like Gamma."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] > max_calls:
            raise CallLimitExceeded(f"more than {max_calls} keyset requests")
        assert request.url.path == "/markets/keyset"
        cursor = request.url.params.get("after_cursor")
        page = pages[1] if cursor == CURSOR and len(pages) > 1 else pages[0]
        return httpx.Response(200, json=page)

    return handler


@pytest.fixture
def provider():
    provider = PolymarketProvider(rate_limit=(10_000, 1.0))
    yield provider
    provider.close()


def _by_id(frame: pl.DataFrame, market_id: str) -> dict[str, Any]:
    return frame.filter(pl.col("market_id") == market_id).row(0, named=True)


class TestMarketListing:
    def test_keyset_pagination_passes_cursor_as_after_cursor(self, provider, use_transport):
        """Prevents: sending the cursor under another name, which Gamma ignores (page 1 again)."""
        requests = use_transport(provider, _keyset_server(KEYSET))

        markets = provider.fetch_markets()

        assert markets.height == 7
        assert markets["market_id"].n_unique() == 7
        assert requests[0].url.params.get("after_cursor") is None
        assert requests[1].url.params["after_cursor"] == CURSOR
        assert len(requests) == 2

    def test_repeated_cursor_raises_instead_of_looping(self, provider, use_transport):
        """Prevents: an endless loop when the server keeps answering page 1 and its cursor."""
        stuck = [KEYSET[0]]  # the server ignores the cursor and always returns page 1
        use_transport(provider, _keyset_server(stuck, max_calls=5))

        with pytest.raises(DataValidationError, match="cursor repeated"):
            list(provider.iter_markets())

    def test_filters_are_sent_and_reapplied_on_the_client(self, provider, use_transport):
        """Prevents: rows outside the volume or end-date window leaking if Gamma ignores them."""
        requests = use_transport(provider, _keyset_server(KEYSET))

        markets = provider.fetch_markets(
            min_volume=1_000_000, end_date_min="2025-01-01", end_date_max="2025-12-31T23:59:59Z"
        )

        params = requests[0].url.params
        assert params["closed"] == "true"
        assert params["include_tag"] == "true"
        assert float(params["volume_num_min"]) == 1_000_000
        assert params["end_date_min"] == "2025-01-01T00:00:00Z"
        assert params["end_date_max"] == "2025-12-31T23:59:59Z"
        # The fake server ignores the filters; the client must drop the 2024 and low-volume rows.
        assert sorted(markets["market_id"].to_list()) == ["516719", "516723", "516926"]
        assert (markets["volume"] >= 1_000_000).all()

    def test_outcomes_map_by_position_not_label(self, provider, use_transport):
        """Prevents: team-name markets losing their result, and 50/50 resolutions not void."""
        use_transport(provider, _keyset_server(KEYSET))

        markets = provider.fetch_markets()

        party = _by_id(markets, "240613")  # ["Democratic", "Republican"], Republican won
        assert (party["yes_outcome"], party["no_outcome"]) == ("Democratic", "Republican")
        assert party["result"] == "no"
        assert party["settlement_value"] == 0.0
        baby = _by_id(markets, "501517")  # ["Boy", "Girl"], Boy won
        assert (baby["yes_outcome"], baby["result"], baby["settlement_value"]) == (
            "Boy",
            "yes",
            1.0,
        )
        boden = _by_id(markets, "500853")  # Trump vs. Boden, resolved 50/50
        assert boden["result"] == "void"
        assert boden["settlement_value"] == 0.5
        assert boden["outcome_prices"] == [0.5, 0.5]
        ceasefire = _by_id(markets, "516719")
        tokens = json.loads(KEYSET[1]["markets"][0]["clobTokenIds"])
        assert (ceasefire["yes_token_id"], ceasefire["no_token_id"]) == tuple(tokens)
        assert ceasefire["result"] == "no"

    def test_settlement_time_is_closed_time(self, provider, use_transport):
        """Prevents: settlement time read from the scheduled endDate instead of closedTime."""
        use_transport(provider, _keyset_server(KEYSET))

        markets = provider.fetch_markets()

        nomination = _by_id(markets, "240379")  # closed in July, scheduled end in September
        assert nomination["settlement_ts"] == datetime(2024, 7, 18, 0, 10, 37, 491895, tzinfo=UTC)
        assert nomination["close_time"] == datetime(2024, 9, 10, tzinfo=UTC)
        assert markets["settlement_ts"].null_count() == 0
        assert markets.schema["settlement_ts"] == MARKET_SCHEMA["settlement_ts"]

    def test_open_market_is_unresolved(self, provider, use_transport):
        """Prevents: last-trade prices of a market still trading being read as a resolution."""
        requests = use_transport(provider, _keyset_server(KEYSET_ACTIVE))

        markets = provider.fetch_markets(closed=False)

        assert requests[0].url.params["closed"] == "false"
        row = markets.row(0, named=True)
        assert row["closed"] is False
        assert row["outcome_prices"] == [0.0265, 0.9735]
        assert (row["result"], row["settlement_value"], row["settlement_ts"]) == (None, None, None)

    def test_tags_fees_and_neg_risk_columns(self, provider, use_transport):
        """Prevents: topic tags or fee terms going missing (category is null on recent markets)."""
        use_transport(provider, _keyset_server(KEYSET))

        markets = provider.fetch_markets()

        fees = _by_id(markets, "516926")
        assert fees["fees_enabled"] is True
        assert fees["fee_type"] == "finance_prices_fees"
        assert (fees["maker_base_fee"], fees["taker_base_fee"]) == (1000.0, 1000.0)
        assert json.loads(fees["fee_schedule"])["rate"] == 0.04
        assert "Crypto" in fees["tags"]
        assert fees["category"] is None
        fed = _by_id(markets, "516723")
        assert fed["neg_risk"] is True
        assert fed["neg_risk_market_id"].startswith("0x")
        assert fed["event_slug"] == "how-many-fed-rate-cuts-in-2025"
        assert _by_id(markets, "240379")["category"] == "US-current-affairs"

    def test_market_frames_keep_one_schema_across_chunks(self, provider, use_transport):
        """Prevents: per-chunk schema inference (all-null columns as Null) breaking concat."""
        use_transport(provider, _keyset_server(KEYSET))

        frames = list(provider.iter_market_frames(chunk_size=3))

        assert [frame.height for frame in frames] == [3, 3, 1]
        assert all(frame.schema == pl.Schema(MARKET_SCHEMA) for frame in frames)
        assert pl.concat(frames).height == 7

    def test_empty_listing_returns_typed_empty_frame(self, provider, use_transport):
        """Prevents: an untyped empty frame when no market matches the filters."""
        empty = [{"$schema": KEYSET[0]["$schema"], "markets": []}]
        use_transport(provider, _keyset_server(empty))

        markets = provider.fetch_markets(min_volume=1e12)

        assert markets.is_empty()
        assert markets.schema == pl.Schema(MARKET_SCHEMA)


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
class TestCandles:
    @pytest.mark.parametrize("offset", [0, 1234])
    def test_long_ranges_are_split_into_15_day_windows(self, provider, use_transport, offset):
        """Prevents: one request over 15 days (HTTP 400), or a sample lost or changed between
        windows, which happens when a window begins or ends inside an hour."""
        requests = use_transport(provider, _continuous_prices(DEC_4 - 90 * DAY))
        start = DEC_4 - 90 * DAY + offset
        end = start + 41 * DAY

        candles = provider.fetch_candles(RECENT_TOKEN, start, end, fidelity_minutes=60)

        hours = [t for t in range(DEC_4 - 90 * DAY, end + 1 - 3599, 3600) if t >= start]
        assert candles["timestamp"].dt.epoch("s").to_list() == hours
        assert candles["price"].to_list() == [_price_at(t) for t in hours]
        windows = [r for r in requests if "interval" not in r.url.params][1:]
        assert len(windows) == 3

    def test_recorded_samples_parse_to_sorted_utc_prices(self, provider, use_transport):
        """Prevents: seconds read as milliseconds, naive timestamps or points outside the range."""
        use_transport(provider, _recorded_prices)

        candles = provider.fetch_candles(RECENT_TOKEN, DEC_4, DEC_4 + DAY - 1)

        recorded = _recorded_points(
            RECENT_TOKEN, start=str(DEC_4), end=str(DEC_4 + DAY), bucket_seconds="3600"
        )[:24]
        assert candles.schema == pl.Schema(CANDLE_SCHEMA)
        assert candles["timestamp"].to_list() == [
            datetime.fromtimestamp(point["timestamp"], UTC) for point in recorded
        ]
        assert candles["price"].to_list() == [point["price"] for point in recorded]
        assert set(candles["token_id"].to_list()) == {RECENT_TOKEN}

    def test_settlement_price_is_not_a_sample(self, provider, use_transport):
        """Prevents: the outcome entering past prices.

        The range ends on 2026-12-04 at 16:20, two days before the market resolved, and the
        server still closes the window with the settlement price 1.0.
        """
        window = _recorded_points(
            RECENT_TOKEN, start=str(DEC_4), end=str(DEC_4 + 16 * 3600), bucket_seconds="3600"
        )
        assert (window[-1]["price"], window[-1]["resolution_seconds"]) == (1.0, 0)
        use_transport(provider, _recorded_prices)

        candles = provider.fetch_candles(RECENT_TOKEN, DEC_4, DEC_4 + 16 * 3600 + 1200)

        assert candles["price"].to_list() == [point["price"] for point in window[:-1]]

    @pytest.mark.parametrize(("fidelity", "hours"), [(60, 16), (180, 15), (720, 12)])
    def test_no_price_from_after_the_end(self, provider, use_transport, fidelity, hours):
        """Prevents: look-ahead through the bucket that ``end`` cuts, whose first price may
        have been observed after ``end``."""
        use_transport(provider, _recorded_prices)

        candles = provider.fetch_candles(
            RECENT_TOKEN, DEC_4, DEC_4 + 16 * 3600 + 1200, fidelity_minutes=fidelity
        )

        ends = candles["timestamp"].dt.epoch("s") + fidelity * 60
        assert ends.max() == DEC_4 + hours * 3600

    @pytest.mark.parametrize(
        ("start", "end"), [(0, DAY - 1), (1, 3 * 3600 - 1)], ids=["day", "inside three hours"]
    )
    def test_expired_resolution_raises(self, provider, use_transport, start, end):
        """Prevents: an empty or shortened frame where the one-minute samples have expired."""
        use_transport(provider, _recorded_prices)

        with pytest.raises(DataNotAvailableError, match="no longer holds at this resolution"):
            provider.fetch_candles(RECENT_TOKEN, DEC_4 + start, DEC_4 + end, fidelity_minutes=1)

    @pytest.mark.parametrize("listed", [DEC_4 - 90 * DAY, DEC_4 - 40 * DAY])
    def test_expiry_inside_the_first_three_hours_raises(self, provider, use_transport, listed):
        """Prevents: a range that lost its first hours, because later samples of the same
        three-hour bucket still exist. The token has older history, or starts there."""
        permanent = _continuous_prices(listed)
        recent = _continuous_prices(DEC_4 - 40 * DAY + 2 * 3600)
        use_transport(
            provider,
            lambda request: (permanent if "interval" in request.url.params else recent)(request),
        )

        with pytest.raises(DataNotAvailableError, match="no longer holds at this resolution"):
            provider.fetch_candles(RECENT_TOKEN, DEC_4 - 40 * DAY, DEC_4 - 30 * DAY)

    @pytest.mark.parametrize(("offset", "complete"), [(-60, False), (0, True), (60, True)])
    @pytest.mark.parametrize("cutoff", [3 * 3600, 3600 + 60 * 7], ids=["at", "inside"])
    def test_expiry_is_judged_at_the_first_returned_bucket(
        self, provider, use_transport, cutoff, offset, complete
    ):
        """Prevents: an error for a complete range that starts at the oldest surviving sample or
        after it, and a shortened range that starts one minute before it. The oldest sample
        lies at the start of a stored three-hour sample or inside its hours."""
        oldest = DEC_4 - 8 * DAY + cutoff
        permanent = _continuous_prices(DEC_4 - 60 * DAY)
        recent = _continuous_prices(oldest)
        use_transport(
            provider,
            lambda request: (permanent if "interval" in request.url.params else recent)(request),
        )
        start = oldest + offset

        if complete:
            candles = provider.fetch_candles(RECENT_TOKEN, start, start + 1199, 1)
            assert candles["timestamp"].dt.epoch("s").to_list() == [
                start + 60 * minute for minute in range(20)
            ]
        else:
            with pytest.raises(DataNotAvailableError, match="no longer holds"):
                provider.fetch_candles(RECENT_TOKEN, start, start + 1199, 1)

    def test_expiry_is_judged_after_the_start_is_aligned(self, provider, use_transport):
        """Prevents: an error for a start at 02:30 when the first hourly bucket, 03:00, is the
        oldest surviving sample and the first of the next stored three-hour sample."""
        oldest = DEC_4 + 3 * 3600
        permanent = _continuous_prices(DEC_4 - 40 * DAY)
        recent = _continuous_prices(oldest)
        use_transport(
            provider,
            lambda request: (permanent if "interval" in request.url.params else recent)(request),
        )

        candles = provider.fetch_candles(RECENT_TOKEN, oldest - 1800, oldest + 7199, 60)

        assert candles["timestamp"].dt.epoch("s").to_list() == [oldest, oldest + 3600]

    @pytest.mark.parametrize("day", ["2026-12-03", "2026-12-05"], ids=["expired", "retained"])
    def test_range_without_a_complete_bucket_is_empty(self, provider, use_transport, day):
        """Prevents: an ordered range inside one second refused as reversed or as expired, and a
        reversed one accepted, because both bounds were rounded before they were compared."""
        permanent = _continuous_prices(DEC_4 - 40 * DAY)
        recent = _continuous_prices(DEC_4)
        use_transport(
            provider,
            lambda request: (permanent if "interval" in request.url.params else recent)(request),
        )
        early, late = f"{day}T00:00:00.250Z", f"{day}T00:00:00.750Z"

        candles = provider.fetch_candles(RECENT_TOKEN, early, late, fidelity_minutes=1)

        assert candles.is_empty()
        assert candles.schema == pl.Schema(CANDLE_SCHEMA)
        with pytest.raises(DataValidationError, match="end >= start"):
            provider.fetch_candles(RECENT_TOKEN, late, early, fidelity_minutes=1)

    def test_no_price_from_before_a_fractional_start(self, provider, use_transport):
        """Prevents: a bucket that began half a second before ``start``."""
        use_transport(provider, _continuous_prices(DEC_4 - DAY))

        candles = provider.fetch_candles(
            RECENT_TOKEN, "2026-12-04T12:00:00.500Z", "2026-12-04T15:59:59Z"
        )

        assert candles["timestamp"][0] == datetime(2026, 12, 4, 13, tzinfo=UTC)

    def test_partly_expired_range_raises(self, provider, use_transport):
        """Prevents: a panel that starts weeks after the requested start without an error."""
        permanent = _continuous_prices(DEC_4 - 90 * DAY)
        recent = _continuous_prices(DEC_4 - 30 * DAY)
        use_transport(
            provider,
            lambda request: (permanent if "interval" in request.url.params else recent)(request),
        )

        with pytest.raises(DataNotAvailableError, match="from 2026-09-05T00:00:00Z that"):
            provider.fetch_candles(RECENT_TOKEN, DEC_4 - 90 * DAY, DEC_4 - 40 * DAY)
        kept = provider.fetch_candles(RECENT_TOKEN, DEC_4 - 29 * DAY, DEC_4 - 28 * DAY)
        assert kept.height == 24

    def test_archive_spacing_wider_than_step_raises(self, provider, use_transport):
        """Prevents: twelve-hourly samples returned as if they were the three-hourly history."""
        use_transport(provider, _recorded_prices)

        with pytest.raises(DataNotAvailableError, match="10800-second"):
            provider.fetch_candles(ARCHIVED_TOKEN, "2026-05-06", "2026-06-04", 180)
        with pytest.raises(DataNotAvailableError, match="no longer holds"):
            provider.fetch_candles(ARCHIVED_TOKEN, "2026-05-10T01:00", "2026-05-10T11:00", 60)

    @pytest.mark.parametrize("fidelity", [0, 45, 240, 1441])
    def test_steps_that_do_not_fit_the_samples_are_rejected(
        self, provider, use_transport, fidelity
    ):
        """Prevents: buckets whose price is not the first one observed in them, such as 21:00
        for a four-hour bucket that starts at 20:00."""
        requests = use_transport(provider, _recorded_prices)

        with pytest.raises(DataValidationError, match="must be one of"):
            provider.fetch_candles(RECENT_TOKEN, DEC_4, DEC_4 + DAY, fidelity_minutes=fidelity)
        assert requests == []

    def test_window_too_long_surfaces_as_error(self, provider, use_transport, monkeypatch):
        """Prevents: a widened window constant silently passing; the server's 400 must surface."""
        use_transport(provider, _continuous_prices(DEC_4))
        monkeypatch.setattr(provider, "PRICE_HISTORY_MAX_WINDOW_SECONDS", 16 * DAY)

        with pytest.raises(NetworkError, match="at most 15 days"):
            provider.fetch_candles(RECENT_TOKEN, DEC_4, DEC_4 + 30 * DAY)

    def test_unknown_token_returns_typed_empty_frame(self, provider, use_transport):
        """Prevents: an untyped frame for unknown tokens (the API answers 200 and [])."""
        use_transport(provider, _recorded_prices)

        candles = provider.fetch_candles(UNKNOWN_TOKEN, "2026-06-01", "2026-06-02", 180)

        assert candles.is_empty()
        assert candles.schema == pl.Schema(CANDLE_SCHEMA)

    def test_malformed_point_raises(self, provider, use_transport):
        """Prevents: a point without a price being stored as a valid sample."""
        page = {
            "data": [{"timestamp": 1, "resolution_seconds": 60}],
            "pagination": {"has_more": False, "next_cursor": None},
        }
        use_transport(provider, lambda _: httpx.Response(200, json=page))

        with pytest.raises(DataValidationError, match="Malformed price point"):
            provider.fetch_candles(RECENT_TOKEN, 0, DAY)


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


def _trades_server(trades: list[dict[str, Any]], ignore_cursor: bool = False):
    """Serve recorded trades with opaque cursors and deliberately ignored time bounds."""
    ordered = sorted(trades, key=lambda trade: -trade["timestamp"])
    cursors = {f"page-{i}": i for i in range(1, len(ordered) + 1)}
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls > 50:
            raise CallLimitExceeded("more than 50 trade requests")
        assert request.url.path == "/v2/trades"
        params = request.url.params
        assert params["condition"] == CONDITION_ID
        assert "market" not in params and "offset" not in params
        limit = int(params["limit"])
        first = 0 if ignore_cursor else cursors.get(params.get("cursor"), 0)
        rows = ordered[first : first + limit]
        more = first + limit < len(ordered)
        return httpx.Response(
            200,
            json={
                "data": rows,
                "pagination": {
                    "has_more": more,
                    "next_cursor": f"page-{first + limit}" if more else None,
                },
            },
        )

    return handler


class TestTrades:
    def test_yes_price_and_taker_side_from_outcome_and_side(self, provider, use_transport):
        """Prevents: a NO-token price reported as the YES price, or the taker side inverted."""
        use_transport(provider, _trades_server(TRADES))

        trades = provider.fetch_trades(CONDITION_ID)

        assert trades.schema == pl.Schema(POLYMARKET_TRADE_SCHEMA)
        assert trades.height == len(TRADES)
        sell_no = trades.filter((pl.col("outcome_index") == 1) & (pl.col("side") == "SELL"))
        assert not sell_no.is_empty()
        row = sell_no.row(0, named=True)
        assert row["price"] == pytest.approx(1.0 - row["outcome_price"])
        assert row["taker_side"] == "yes"
        buy_yes = trades.filter((pl.col("outcome_index") == 0) & (pl.col("side") == "BUY"))
        assert (buy_yes["price"] == buy_yes["outcome_price"]).all()
        assert (buy_yes["taker_side"] == "yes").all()
        assert trades["timestamp"].is_sorted()
        assert trades["ticker"].unique().to_list() == [CONDITION_ID]

    def test_cursors_reach_deep_history_without_offset_windows(self, provider, use_transport):
        """Prevents: lost or duplicated trades when following more than one cursor."""
        requests = use_transport(provider, _trades_server(TRADES))

        trades = provider.fetch_trades(CONDITION_ID, page_size=4)

        assert trades.height == len(TRADES)
        assert trades["trade_id"].n_unique() == len(TRADES)
        assert len(requests) == (len(TRADES) + 3) // 4

    def test_start_and_end_are_sent_and_enforced(self, provider, use_transport):
        """Prevents: trades outside the requested window, or bounds not passed to the API."""
        requests = use_transport(provider, _trades_server(TRADES))
        start, end = 1767245799, 1767245803

        trades = provider.fetch_trades(CONDITION_ID, start=start, end=end)

        assert requests[0].url.params["start"] == str(start)
        assert requests[0].url.params["end"] == str(end)
        inside = [trade for trade in TRADES if start <= trade["timestamp"] <= end]
        assert trades.height == len(inside) == 18

    def test_repeated_page_raises_instead_of_looping(self, provider, use_transport):
        """Prevents: an endless loop when the server ignores cursor and repeats one page."""
        use_transport(provider, _trades_server(TRADES, ignore_cursor=True))

        with pytest.raises(DataValidationError, match="cursor repeated"):
            provider.fetch_trades(CONDITION_ID, page_size=4)

    def test_same_second_fills_can_cross_many_pages(self, provider, use_transport):
        """Prevents: the old offset-window cap discarding dense same-second fills."""
        same_second = []
        for index in range(12):
            trade = copy.deepcopy(TRADES[6])
            trade["transaction_hash"] = f"0x{index:064x}"
            same_second.append(trade)
        use_transport(provider, _trades_server(same_second))

        assert provider.fetch_trades(CONDITION_ID, page_size=2).height == 12

    def test_malformed_trade_raises(self, provider, use_transport):
        """Prevents: a trade with an unknown outcome index being priced as YES or NO."""
        bad = dict(TRADES[0], outcome_index=999)
        use_transport(provider, _trades_server([bad]))

        with pytest.raises(DataValidationError, match="outcome_index"):
            provider.fetch_trades(CONDITION_ID)
