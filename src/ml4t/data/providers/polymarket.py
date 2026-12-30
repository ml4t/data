"""Polymarket prediction market data provider.

Polymarket is the largest prediction market by volume, operating on Polygon blockchain.
The Data API provides historical prices for all markets.

API Documentation:
- Price history: https://docs.polymarket.com/api-reference/markets/get-a-tokens-price-history
- Gamma Markets: https://docs.polymarket.com/developers/gamma-markets-api/get-markets

Rate Limits:
- Gamma API: ~30 requests per minute (estimated)

Market Structure:
- Each market has YES and NO outcome tokens
- Condition ID: Unique market identifier (0x...)
- Slug: Human-readable URL slug
- Token IDs: Separate tokens for YES and NO outcomes

Price Interpretation:
- Prices are probabilities (0.00 to 1.00)
- YES + NO prices should sum to ~1.00 (minus spread)

Example:
    >>> from ml4t.data.providers.polymarket import PolymarketProvider
    >>> provider = PolymarketProvider()  # No auth required
    >>> data = provider.fetch_ohlcv("will-bitcoin-exceed-100k-2025", "2024-01-01", "2024-12-31")
    >>> markets = provider.list_markets(active=True)
    >>> provider.close()
"""

import json
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from math import isfinite
from typing import Any, ClassVar

import httpx
import polars as pl
import structlog

from ml4t.data.core.exceptions import (
    DataNotAvailableError,
    DataValidationError,
    NetworkError,
    RateLimitError,
    SymbolNotFoundError,
)
from ml4t.data.providers.base import BaseProvider

logger = structlog.get_logger()


def _iso_utc(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class PolymarketProvider(BaseProvider):
    """Polymarket prediction market data provider.

    Provides access to Polymarket prediction market data with support for:
    - Price history with OHLC aggregation
    - Market listing and search
    - Symbol resolution (slug/condition_id → token_id)
    - Both YES and NO outcome tokens

    Prices represent probabilities (0.00 to 1.00):
    - 0.65 means 65% implied probability of event occurring
    - YES + NO prices should sum to ~1.00

    Rate Limits:
    - ~30 requests per minute (conservative)
    """

    # Conservative rate limit: 30 req/min
    DEFAULT_RATE_LIMIT: ClassVar[tuple[int, float]] = (30, 60.0)
    MARKET_PAGE_SIZE: ClassVar[int] = 500
    MAX_MARKET_SCAN: ClassVar[int] = 5000

    # API base URLs
    GAMMA_URL: ClassVar[str] = "https://gamma-api.polymarket.com"
    DATA_API_URL: ClassVar[str] = "https://data-api.polymarket.com"

    # GET /v2/prices-history rejects a start..end span longer than 15 days and buckets
    # outside 60..86400 seconds (HTTP 400), and returns at most 10,000 points per page.
    PRICE_HISTORY_MAX_WINDOW_SECONDS: ClassVar[int] = 15 * 86_400
    PRICE_HISTORY_PAGE_SIZE: ClassVar[int] = 10_000

    # Buckets of three hours and more are kept permanently; finer ones expire after weeks.
    PERMANENT_BUCKET_SECONDS: ClassVar[int] = 10_800
    # Before 2026-07-06T00:00Z the permanent series holds one point per twelve hours, also
    # when three-hour buckets are requested (measured 2026-12-30).
    ARCHIVE_SPACING_SECONDS: ClassVar[int] = 43_200
    ARCHIVE_SPACING_UNTIL: ClassVar[int] = 1_783_296_000
    # The permanent series trails the market by hours (8.3 measured 2026-12-30), so its newest
    # buckets are filled from five-minute samples.
    RECENT_BUCKET_SECONDS: ClassVar[int] = 300
    RECENT_WINDOW_SECONDS: ClassVar[int] = 7 * 86_400
    # Buckets of every size are counted from this instant (2000-01-03T00:00Z).
    BUCKET_ORIGIN: ClassVar[int] = 946_857_600

    # Map common frequency names to Polymarket interval values
    INTERVAL_MAP: ClassVar[dict[str, str]] = {
        "1m": "1m",
        "minute": "1m",
        "1h": "1h",
        "hourly": "1h",
        "hour": "1h",
        "6h": "6h",
        "1d": "1d",
        "daily": "1d",
        "day": "1d",
        "1w": "1w",
        "weekly": "1w",
        "week": "1w",
        "max": "max",
    }

    # Bar length in seconds for each interval ("max" yields daily bars)
    BAR_SECONDS: ClassVar[dict[str, int]] = {
        "1m": 60,
        "1h": 3_600,
        "6h": 21_600,
        "1d": 86_400,
        "1w": 604_800,
        "max": 86_400,
    }

    def __init__(
        self,
        rate_limit: tuple[int, float] | None = None,
    ):
        """Initialize Polymarket provider.

        Args:
            rate_limit: Optional custom rate limit (calls, period_seconds)
        """
        super().__init__(rate_limit=rate_limit or self.DEFAULT_RATE_LIMIT)

        # Cache for symbol resolution (slug/condition_id → market data)
        self._market_cache: dict[str, dict[str, Any]] = {}

        self.logger.info("Initialized Polymarket provider")

    @property
    def name(self) -> str:
        """Return provider name."""
        return "polymarket"

    def _is_token_id(self, symbol: str) -> bool:
        """Check if symbol is a token ID (long numeric string).

        Args:
            symbol: Symbol to check

        Returns:
            True if symbol appears to be a token ID
        """
        return symbol.isdigit() and len(symbol) > 15

    def _is_condition_id(self, symbol: str) -> bool:
        """Check if symbol is a condition ID (starts with 0x).

        Args:
            symbol: Symbol to check

        Returns:
            True if symbol appears to be a condition ID
        """
        return symbol.startswith("0x")

    def _get_market_by_slug(self, slug: str) -> dict[str, Any]:
        """Get market data by slug from Gamma API.

        Args:
            slug: Human-readable market slug (e.g., "will-bitcoin-exceed-100k-2025")

        Returns:
            Market dictionary with tokens, condition_id, etc.

        Raises:
            SymbolNotFoundError: If market not found
        """
        # Check cache first
        cache_key = f"slug:{slug}"
        if cache_key in self._market_cache:
            return self._market_cache[cache_key]

        try:
            endpoint = f"{self.GAMMA_URL}/markets/slug/{slug}"
            self._acquire_rate_limit()
            response = self.session.get(endpoint)

            if response.status_code == 429:
                raise RateLimitError(provider="polymarket", retry_after=60.0)
            if response.status_code == 200:
                market = response.json()
                if isinstance(market, dict) and market.get("slug"):
                    self._market_cache[cache_key] = market
                    condition_id = market.get("conditionId") or market.get("condition_id")
                    if condition_id:
                        self._market_cache[f"condition:{condition_id}"] = market
                    return market
            elif response.status_code != 404:
                raise NetworkError(
                    provider="polymarket",
                    message=f"HTTP {response.status_code}: {response.text[:200]}",
                )

            normalized_slug = slug.strip().lower()
            for active, closed in ((True, False), (None, None)):
                offset = 0
                while offset < self.MAX_MARKET_SCAN:
                    markets = self.list_markets(
                        active=active,
                        closed=closed,
                        limit=self.MARKET_PAGE_SIZE,
                        offset=offset,
                    )
                    if not markets:
                        break

                    for market in markets:
                        market_slug = str(market.get("slug", "")).strip().lower()
                        if market_slug == normalized_slug:
                            self._market_cache[cache_key] = market
                            condition_id = market.get("conditionId") or market.get("condition_id")
                            if condition_id:
                                self._market_cache[f"condition:{condition_id}"] = market
                            return market

                    if len(markets) < self.MARKET_PAGE_SIZE:
                        break

                    offset += len(markets)

            raise SymbolNotFoundError(
                provider="polymarket",
                symbol=slug,
                details={"type": "slug"},
            )

        except (RateLimitError, NetworkError, SymbolNotFoundError):
            raise
        except Exception as err:
            raise NetworkError(
                provider="polymarket",
                message=f"Failed to get market by slug: {slug}",
            ) from err

    def _get_market_by_condition(self, condition_id: str) -> dict[str, Any]:
        """Get market data by condition ID from Gamma API.

        Args:
            condition_id: Market condition ID (0x...)

        Returns:
            Market dictionary with tokens, slug, etc.

        Raises:
            SymbolNotFoundError: If market not found
        """
        # Check cache first
        cache_key = f"condition:{condition_id}"
        if cache_key in self._market_cache:
            return self._market_cache[cache_key]

        try:
            for active, closed in ((True, False), (None, None)):
                offset = 0
                while offset < self.MAX_MARKET_SCAN:
                    markets = self.list_markets(
                        active=active,
                        closed=closed,
                        limit=self.MARKET_PAGE_SIZE,
                        offset=offset,
                    )
                    if not markets:
                        break

                    for market in markets:
                        market_condition = market.get("conditionId") or market.get("condition_id")
                        if market_condition == condition_id:
                            self._market_cache[cache_key] = market
                            market_slug = market.get("slug")
                            if market_slug:
                                self._market_cache[f"slug:{market_slug}"] = market
                            return market

                    if len(markets) < self.MARKET_PAGE_SIZE:
                        break

                    offset += len(markets)

            raise SymbolNotFoundError(
                provider="polymarket",
                symbol=condition_id,
                details={"type": "condition_id"},
            )

        except (RateLimitError, NetworkError, SymbolNotFoundError):
            raise
        except Exception as err:
            raise NetworkError(
                provider="polymarket",
                message=f"Failed to get market by condition ID: {condition_id}",
            ) from err

    def resolve_symbol(self, symbol: str, outcome: str = "yes") -> str:
        """Resolve various symbol formats to token_id.

        Accepts:
        - Token ID directly: "12345678901234567890"
        - Condition ID: "0xabcd1234..."
        - Slug: "will-bitcoin-exceed-100k-2025"

        Args:
            symbol: Symbol in any supported format
            outcome: Outcome to get token for ("yes" or "no")

        Returns:
            Token ID for the specified outcome

        Raises:
            SymbolNotFoundError: If symbol not found or outcome not available
            DataValidationError: If outcome is invalid
        """
        outcome = outcome.lower()
        if outcome not in ("yes", "no"):
            raise DataValidationError(
                provider="polymarket",
                message=f"Invalid outcome '{outcome}'. Must be 'yes' or 'no'",
                field="outcome",
                value=outcome,
            )

        # Already a token ID
        if self._is_token_id(symbol):
            return symbol

        # Get market data
        if self._is_condition_id(symbol):
            market = self._get_market_by_condition(symbol)
        else:
            market = self._get_market_by_slug(symbol)

        # Extract token_id for requested outcome
        # Try clobTokenIds first (new API format) - string array [YES_id, NO_id]
        # Note: API returns this as a JSON string, not a list
        clob_ids_raw = market.get("clobTokenIds", [])
        clob_ids = []
        if isinstance(clob_ids_raw, str) and clob_ids_raw:
            try:
                clob_ids = json.loads(clob_ids_raw)
            except json.JSONDecodeError:
                pass
        elif isinstance(clob_ids_raw, list):
            clob_ids = clob_ids_raw

        if clob_ids and len(clob_ids) >= 2:
            if outcome == "yes":
                return clob_ids[0]
            elif outcome == "no":
                return clob_ids[1]

        # Fall back to tokens array (legacy format) - array of {outcome, token_id}
        tokens = market.get("tokens", [])
        for token in tokens:
            token_outcome = token.get("outcome", "").lower()
            if token_outcome == outcome:
                return token.get("token_id", "")

        raise SymbolNotFoundError(
            provider="polymarket",
            symbol=symbol,
            details={"outcome": outcome, "clobTokenIds": clob_ids, "tokens": tokens},
        )

    def _request_json(
        self, url: str, *, resource: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """GET a JSON object, with HTTP and transport failures as provider errors."""
        self._acquire_rate_limit()
        try:
            response = self.session.get(url, params=params)
        except httpx.HTTPError as err:
            raise NetworkError(
                provider="polymarket", message=f"Request failed for {resource}: {err}"
            ) from err
        if response.status_code == 429:
            raise RateLimitError(provider="polymarket", retry_after=60.0)
        if response.status_code != 200:
            raise NetworkError(
                provider="polymarket",
                message=f"HTTP {response.status_code} for {resource}: {response.text[:200]}",
            )
        try:
            payload = response.json()
        except ValueError as err:
            raise DataValidationError(
                provider="polymarket", message=f"Malformed JSON response for {resource}"
            ) from err
        if not isinstance(payload, dict):
            raise DataValidationError(
                provider="polymarket", message=f"Expected a JSON object for {resource}"
            )
        return payload

    def _iter_v2_pages(
        self, path: str, *, resource: str, params: dict[str, Any]
    ) -> Iterator[list[Any]]:
        """Yield the ``data`` list of each page of a cursor-paginated Data API v2 resource.

        Short or empty pages can still carry a continuation cursor, so only the envelope
        ends the walk.

        Raises:
            DataValidationError: Malformed envelope or a repeated cursor.
        """
        request_params = dict(params)
        seen_cursors: set[str] = set()
        while True:
            payload = self._request_json(
                f"{self.DATA_API_URL}{path}", resource=resource, params=request_params
            )
            rows, pagination = payload.get("data"), payload.get("pagination")
            if not isinstance(rows, list) or not isinstance(pagination, dict):
                raise DataValidationError(
                    provider="polymarket", message=f"Expected v2 data/pagination for {resource}"
                )
            has_more, cursor = pagination.get("has_more"), pagination.get("next_cursor")
            if (
                not isinstance(has_more, bool)
                or (has_more and (not isinstance(cursor, str) or not cursor))
                or (not has_more and cursor is not None)
            ):
                raise DataValidationError(
                    provider="polymarket", message=f"Malformed v2 pagination for {resource}"
                )
            if cursor is not None and cursor in seen_cursors:
                raise DataValidationError(
                    provider="polymarket", message=f"Page cursor repeated for {resource}"
                )
            yield rows
            if not has_more:
                return
            seen_cursors.add(cursor)
            request_params["cursor"] = cursor

    def _request_price_points(
        self, token_id: str, bucket_seconds: int, window: dict[str, Any]
    ) -> dict[int, float]:
        """Return bucket start -> price for one ``GET /v2/prices-history`` window.

        A bucket's price is the first observation inside it. The server closes a window with
        one extra point of ``resolution_seconds`` 0. For a resolved market that point is the
        settlement price, and the server stamps it inside whatever window was requested, also
        one that ended months before the resolution. It is dropped, so that no past price is
        the outcome.
        """
        resource = f"price history for token {token_id}"
        params = {
            "token_id": token_id,
            "bucket_seconds": bucket_seconds,
            "limit": self.PRICE_HISTORY_PAGE_SIZE,
            **window,
        }
        points: dict[int, float] = {}
        for page in self._iter_v2_pages("/v2/prices-history", resource=resource, params=params):
            for point in page:
                try:
                    timestamp, price = point["timestamp"], point["price"]
                    resolution = point["resolution_seconds"]
                    if any(isinstance(value, bool) for value in (timestamp, price, resolution)):
                        raise ValueError("boolean field")
                    seconds, value = int(timestamp), float(price)
                    if seconds != timestamp or not isfinite(value):
                        raise ValueError("non-integer timestamp or non-finite price")
                    bucketed = int(resolution) > 0
                except (KeyError, TypeError, ValueError) as err:
                    raise DataValidationError(
                        provider="polymarket",
                        message=f"Malformed price point for {resource}: {point!r}",
                        field="data",
                    ) from err
                if bucketed:
                    points[seconds] = value
        return points

    def _fetch_price_points(
        self,
        token_id: str,
        start_seconds: int,
        end_seconds: int,
        bucket_seconds: int,
        spacing_seconds: int,
    ) -> list[tuple[int, float]]:
        """Return the sorted (bucket start, price) samples of one token in a closed range.

        Args:
            token_id: Outcome token id.
            start_seconds: Range start (Unix seconds), inclusive.
            end_seconds: Range end (Unix seconds), inclusive.
            bucket_seconds: Requested sampling step.
            spacing_seconds: Widest distance between samples the caller can use.

        Raises:
            DataNotAvailableError: Polymarket holds history of the token in the range, but not
                at the requested resolution back to its first sample.
        """
        start_seconds = self._next_bucket(start_seconds, bucket_seconds)
        history = self._request_price_points(
            token_id, self.PERMANENT_BUCKET_SECONDS, {"interval": "max"}
        )
        width = self.PERMANENT_BUCKET_SECONDS
        first = min(
            (t for t in history if t <= end_seconds and t + self._spacing_at(t) > start_seconds),
            default=None,
        )
        if first is not None and not (
            self._has_fine_samples(token_id, history, first, start_seconds, bucket_seconds)
            if bucket_seconds < width
            else self._spacing_at(first) <= max(spacing_seconds, width)
        ):
            raise self._resolution_unavailable(
                token_id, start_seconds, end_seconds, spacing_seconds, first
            )
        if bucket_seconds < width:
            points = self._request_price_windows(
                token_id, bucket_seconds, start_seconds, end_seconds
            )
            return sorted(points.items())

        history |= self._fetch_recent_points(
            token_id, max(start_seconds, max(history, default=0) + width), end_seconds
        )
        return sorted(
            (t, price)
            for t, price in self._first_per_bucket(history, bucket_seconds).items()
            if start_seconds <= t and t + bucket_seconds <= end_seconds + 1
        )

    def _next_bucket(self, seconds: int, bucket_seconds: int) -> int:
        """Return the start of the first bucket that does not begin before ``seconds``."""
        return seconds + (self.BUCKET_ORIGIN - seconds) % bucket_seconds

    def _spacing_at(self, seconds: int) -> int:
        """Return the distance between permanent samples at a time."""
        if seconds < self.ARCHIVE_SPACING_UNTIL:
            return self.ARCHIVE_SPACING_SECONDS
        return self.PERMANENT_BUCKET_SECONDS

    def _has_fine_samples(
        self,
        token_id: str,
        history: dict[int, float],
        first: int,
        start_seconds: int,
        bucket_seconds: int,
    ) -> bool:
        """Return whether the finer samples are complete from the bucket at ``start_seconds`` on.

        ``first`` is the permanent sample whose hours hold the first bucket of the range. The
        server deletes samples oldest first and in whole hours or days, so one that survives in
        or before that bucket proves the rest complete. Where the token has no sample in the
        three hours before ``first``, the first fine price has to equal the permanent one, which
        is the first price observed. That comparison misses one case: samples that expired in
        the first three hours after a listing or a pause in trading, followed by the same price.
        """
        if first < self.ARCHIVE_SPACING_UNTIL:
            return False
        width = self.PERMANENT_BUCKET_SECONDS
        start = first - width if first - width in history else first
        samples = self._request_price_windows(token_id, bucket_seconds, start, first + width - 1)
        if any(t <= max(first, start_seconds) for t in samples):
            return True
        return start == first and bool(samples) and samples[min(samples)] == history[first]

    def _request_price_windows(
        self, token_id: str, bucket_seconds: int, start_seconds: int, end_seconds: int
    ) -> dict[int, float]:
        """Return the buckets that lie inside a closed range, in windows of at most 15 days.

        A bucket that ends after the range is left out, because its price may have been
        observed after ``end_seconds``. Windows begin and end on bucket boundaries: the server
        prices a bucket that a window cuts at its start from the remainder only, and replaces
        the one cut at its end with the settlement price.
        """
        width = self.PRICE_HISTORY_MAX_WINDOW_SECONDS // bucket_seconds * bucket_seconds
        first = self._next_bucket(start_seconds, bucket_seconds)
        stop = end_seconds + 1 - (end_seconds + 1 - self.BUCKET_ORIGIN) % bucket_seconds
        points: dict[int, float] = {}
        for window_start in range(first, stop, width):
            points |= self._request_price_points(
                token_id,
                bucket_seconds,
                {"start": window_start, "end": min(window_start + width, stop)},
            )
        return {t: p for t, p in points.items() if first <= t < stop}

    def _fetch_recent_points(
        self, token_id: str, start_seconds: int, end_seconds: int
    ) -> dict[int, float]:
        """Return the three-hour samples that the permanent series does not contain yet.

        The first five-minute sample of three hours is the price the permanent series later
        stores for them. Only the last seven days are requested, which exceeds the delay.
        """
        now = int(time.time())
        window_start = max(start_seconds, now - self.RECENT_WINDOW_SECONDS)
        window_end = min(end_seconds, now)
        if window_start > window_end:
            return {}
        samples = self._request_price_windows(
            token_id, self.RECENT_BUCKET_SECONDS, window_start, window_end
        )
        points = self._first_per_bucket(samples, self.PERMANENT_BUCKET_SECONDS)
        return {t: p for t, p in points.items() if t >= window_start}

    @staticmethod
    def _first_per_bucket(points: dict[int, float], bucket_seconds: int) -> dict[int, float]:
        """Return the first price in each UTC bucket, keyed by the bucket's start."""
        first: dict[int, float] = {}
        for seconds in sorted(points):
            first.setdefault(seconds - seconds % bucket_seconds, points[seconds])
        return first

    def _resolution_unavailable(
        self,
        token_id: str,
        start_seconds: int,
        end_seconds: int,
        step_seconds: int,
        first_seconds: int,
    ) -> DataNotAvailableError:
        """Build the error for a range that is stored only at a coarser resolution."""
        return DataNotAvailableError(
            provider="polymarket",
            symbol=f"token {token_id}",
            start=_iso_utc(start_seconds),
            end=_iso_utc(end_seconds),
            frequency=f"{step_seconds}-second",
            reason=(
                f"the token has history from {_iso_utc(first_seconds)} that Polymarket no longer "
                "holds at this resolution; request daily bars or a later start"
            ),
        )

    def _aggregate_to_ohlc(
        self,
        price_data: list[dict[str, Any]],
        symbol: str,
        target_interval: str,
    ) -> pl.DataFrame:
        """Aggregate price-only data to OHLC format.

        A bar is stamped with the start of its interval, also when it holds a single price.

        Args:
            price_data: List of {t: timestamp, p: price} dictionaries
            symbol: Symbol name for labeling
            target_interval: Target interval (daily, hourly, etc.)

        Returns:
            Polars DataFrame with OHLCV schema
        """
        if not price_data:
            return self._create_empty_dataframe()

        try:
            # Convert to DataFrame
            df = pl.DataFrame(price_data)

            # Rename columns: t → timestamp, p → price
            if "t" in df.columns:
                df = df.rename({"t": "timestamp_raw", "p": "price"})
            elif "timestamp" in df.columns and "p" in df.columns:
                df = df.rename({"timestamp": "timestamp_raw", "p": "price"})

            # Convert timestamp from unix seconds
            df = df.with_columns(
                pl.from_epoch("timestamp_raw", time_unit="s")
                .dt.replace_time_zone("UTC")
                .alias("timestamp"),
                pl.col("price").cast(pl.Float64),
            )

            # Determine aggregation period
            period_map = {
                "1m": "1m",
                "minute": "1m",
                "1h": "1h",
                "hourly": "1h",
                "hour": "1h",
                "6h": "6h",
                "1d": "1d",
                "daily": "1d",
                "day": "1d",
                "1w": "1w",
                "weekly": "1w",
                "week": "1w",
            }
            period = period_map.get(target_interval.lower(), "1d")

            df_ohlc = (
                df.sort("timestamp")
                .group_by_dynamic("timestamp", every=period)
                .agg(
                    [
                        pl.col("price").first().alias("open"),
                        pl.col("price").max().alias("high"),
                        pl.col("price").min().alias("low"),
                        pl.col("price").last().alias("close"),
                        pl.len().alias("volume"),  # Count of price points as proxy for volume
                    ]
                )
            )

            # Add symbol
            df_ohlc = df_ohlc.with_columns(
                [
                    pl.lit(symbol.upper()).alias("symbol"),
                    pl.col("volume").cast(pl.Float64),
                ]
            )

            # Select final schema
            df_ohlc = df_ohlc.select(
                ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
            )

            # Sort and deduplicate
            df_ohlc = df_ohlc.sort("timestamp").unique(subset=["timestamp"], maintain_order=True)

            return df_ohlc

        except Exception as err:
            raise DataValidationError(
                provider="polymarket",
                message=f"Failed to aggregate price data for {symbol}",
            ) from err

    def _validate_response(self, df: pl.DataFrame) -> pl.DataFrame:
        """Override base validation for prediction market data.

        Prediction market data may have:
        - Identical OHLC values (when only price is available)
        - Low volume (count-based proxy)

        Args:
            df: DataFrame to validate

        Returns:
            Validated DataFrame
        """
        # Handle empty responses
        if df.is_empty():
            self.logger.info(
                "Provider returned empty DataFrame - no data available for requested range"
            )
            return df

        # Check required columns exist
        required_columns = ["timestamp", "open", "high", "low", "close", "volume"]
        for col in required_columns:
            if col not in df.columns:
                raise DataValidationError(self.name, f"Missing required column: {col}")

        # For prediction markets, we accept:
        # 1. Standard OHLC invariants (high >= low, etc.)
        # 2. OR identical values (all price = same)
        # Check if all values are identical (price-only scenario)
        identical_ohlc = (
            (df["open"] == df["close"]) & (df["high"] == df["close"]) & (df["low"] == df["close"])
        )

        if not identical_ohlc.all():
            # Standard OHLC data - validate normally
            invalid_ohlc = (
                (df["high"] < df["low"])
                | (df["high"] < df["open"])
                | (df["high"] < df["close"])
                | (df["low"] > df["open"])
                | (df["low"] > df["close"])
            )

            if invalid_ohlc.any():
                n_invalid = invalid_ohlc.sum()
                raise DataValidationError(
                    self.name, f"Found {n_invalid} rows with invalid OHLC relationships"
                )

        # Sort and deduplicate
        df = df.sort("timestamp").unique(subset=["timestamp"], maintain_order=True)

        return df

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str,
        end: str,
        frequency: str = "daily",
        outcome: str = "yes",
    ) -> pl.DataFrame:
        """Fetch OHLCV data for a Polymarket market.

        Prices represent probabilities (0.00 to 1.00):
        - 0.65 means 65% implied probability of event occurring

        Bars are built from price samples, and volume counts the samples in the bar; it is not
        traded volume. Minute and hourly bars use one-minute and one-hour samples, which
        Polymarket deletes after weeks. Six-hour, daily and weekly bars use its permanent
        three-hour samples, which are twelve hours apart before 2026-07-06: a daily bar then
        rests on two samples (00:00 and 12:00 UTC) instead of eight.

        Args:
            symbol: Market identifier (slug, condition_id, or token_id)
                    Examples:
                    - "will-bitcoin-exceed-100k-2025" (slug)
                    - "0xabcd..." (condition_id)
                    - "12345678901234567890" (token_id)
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            frequency: Data frequency (minute, hourly, daily, weekly)
            outcome: Outcome to fetch ("yes" or "no"), ignored if symbol is token_id

        Returns:
            Polars DataFrame with OHLCV data

        Raises:
            DataNotAvailableError: The market traded in the range before the oldest sample
                fine enough for ``frequency``. No shortened panel is returned.

        Example:
            >>> provider = PolymarketProvider()
            >>> # Daily data by slug
            >>> data = provider.fetch_ohlcv(
            ...     "will-bitcoin-exceed-100k-2025",
            ...     "2024-01-01", "2024-12-31"
            ... )
            >>>
            >>> # Hourly data for NO outcome (recent weeks only)
            >>> data = provider.fetch_ohlcv(
            ...     "will-bitcoin-exceed-100k-2025",
            ...     "2026-12-01", "2026-12-14",
            ...     frequency="hourly",
            ...     outcome="no"
            ... )
        """
        self.logger.info(
            f"Fetching {frequency} OHLCV",
            symbol=symbol,
            start=start,
            end=end,
            outcome=outcome,
        )

        # Validate inputs
        self._validate_inputs(symbol, start, end, frequency)

        # Map frequency to interval
        interval = self.INTERVAL_MAP.get(frequency.lower())
        if interval is None:
            raise DataValidationError(
                provider="polymarket",
                message=f"Unsupported frequency '{frequency}'. "
                f"Supported: {list(self.INTERVAL_MAP.keys())}",
                field="frequency",
                value=frequency,
            )

        # Resolve symbol to token_id
        if self._is_token_id(symbol):
            token_id = symbol
            display_symbol = symbol[:8] + "..."
        else:
            token_id = self.resolve_symbol(symbol, outcome)
            display_symbol = f"{symbol}:{outcome.upper()}"

        bar_seconds = self.BAR_SECONDS[interval]
        points = self._fetch_price_points(
            token_id,
            int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=UTC).timestamp()),
            int(datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=UTC).timestamp()) + 86_399,
            bucket_seconds=min(bar_seconds, self.PERMANENT_BUCKET_SECONDS),
            spacing_seconds=bar_seconds,
        )

        # Aggregate to OHLC
        df = self._aggregate_to_ohlc(
            [{"t": seconds, "p": price} for seconds, price in points], display_symbol, frequency
        )

        df = self._validate_ohlcv(df, self.name, display_symbol)

        self.logger.info(f"Fetched {len(df)} records", symbol=display_symbol)

        return df

    def fetch_both_outcomes(
        self,
        symbol: str,
        start: str,
        end: str,
        frequency: str = "daily",
    ) -> pl.DataFrame:
        """Fetch OHLCV data for both YES and NO outcomes.

        Returns a DataFrame with data for both outcomes, useful for
        analyzing the spread and arbitrage opportunities.

        Args:
            symbol: Market identifier (slug or condition_id, not token_id)
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            frequency: Data frequency (minute, hourly, daily, weekly)

        Returns:
            Long-format DataFrame with symbol column containing outcome suffix
            (e.g., "WILL-BITCOIN-EXCEED-100K-2025:YES")

        Example:
            >>> provider = PolymarketProvider()
            >>> df = provider.fetch_both_outcomes(
            ...     "will-bitcoin-exceed-100k-2025",
            ...     "2024-01-01", "2024-12-31"
            ... )
        """
        if self._is_token_id(symbol):
            raise DataValidationError(
                provider="polymarket",
                message="Cannot fetch both outcomes from token_id. Use slug or condition_id.",
                field="symbol",
                value=symbol,
            )

        dataframes = []
        for outcome in ["yes", "no"]:
            try:
                df = self.fetch_ohlcv(symbol, start, end, frequency, outcome)
                if not df.is_empty():
                    dataframes.append(df)
            except SymbolNotFoundError as err:
                self.logger.warning(f"No data for {outcome} outcome: {err}")

        if not dataframes:
            raise DataNotAvailableError(
                provider="polymarket",
                symbol=symbol,
                start=start,
                end=end,
                details={"error": "No data available for either outcome"},
            )

        return pl.concat(dataframes).sort(["timestamp", "symbol"])

    def list_markets(
        self,
        active: bool | None = True,
        closed: bool | None = None,
        category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List available markets from Gamma API.

        Args:
            active: Filter for active markets (True/False/None for all)
            closed: Filter for closed markets (True/False/None for all)
            category: Filter by category (e.g., "Politics", "Crypto", "Sports")
            limit: Maximum number of markets to return
            offset: Pagination offset

        Returns:
            List of market dictionaries containing:
            - id: Condition ID
            - question: The prediction question
            - slug: URL slug
            - tokens: List of {token_id, outcome, price}
            - volume: Total trading volume
            - liquidity: Current liquidity
            - startDate, endDate: Market dates
            - category: Market category

        Example:
            >>> provider = PolymarketProvider()
            >>> # Get active crypto markets
            >>> markets = provider.list_markets(active=True, category="Crypto")
            >>> for m in markets:
            ...     print(f"{m['slug']}: {m['question'][:50]}")
        """
        endpoint = f"{self.GAMMA_URL}/markets"
        if active is True and closed is None:
            closed = False

        params: dict[str, Any] = {
            "limit": min(limit, 1000),
            "offset": offset,
            "order": "volume24hr",
            "ascending": "false",
        }

        if active is not None:
            params["active"] = str(active).lower()
        if closed is not None:
            params["closed"] = str(closed).lower()

        self._acquire_rate_limit()

        try:
            response = self.session.get(endpoint, params=params)

            if response.status_code == 429:
                raise RateLimitError(provider="polymarket", retry_after=60.0)
            if response.status_code != 200:
                raise NetworkError(
                    provider="polymarket",
                    message=f"HTTP {response.status_code}: {response.text[:200]}",
                )

            markets = response.json()

            # Filter by category if specified (API may not support this directly)
            if category and isinstance(markets, list):
                markets = [m for m in markets if m.get("category", "").lower() == category.lower()]

            return markets if isinstance(markets, list) else []

        except (RateLimitError, NetworkError):
            raise
        except Exception as err:
            raise NetworkError(
                provider="polymarket",
                message="Failed to list markets",
            ) from err

    def search_markets(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        """Search markets by question text.

        Args:
            query: Search query string
            limit: Maximum number of results

        Returns:
            List of markets matching the query

        Example:
            >>> provider = PolymarketProvider()
            >>> markets = provider.search_markets("bitcoin")
            >>> for m in markets:
            ...     print(m['question'][:60])
        """
        # Gamma API doesn't have a search endpoint, so we fetch and filter
        # This is less efficient but works for basic searches
        all_markets = self.list_markets(active=True, limit=1000)

        query_lower = query.lower()
        results = []
        for market in all_markets:
            question = market.get("question", "").lower()
            slug = market.get("slug", "").lower()
            if query_lower in question or query_lower in slug:
                results.append(market)
                if len(results) >= limit:
                    break

        return results

    def get_market_metadata(self, symbol: str) -> dict[str, Any]:
        """Get detailed metadata for a market.

        Args:
            symbol: Market identifier (slug or condition_id)

        Returns:
            Market dictionary with all metadata

        Example:
            >>> provider = PolymarketProvider()
            >>> meta = provider.get_market_metadata("will-bitcoin-exceed-100k-2025")
            >>> print(f"Question: {meta['question']}")
            >>> print(f"Volume: ${meta.get('volume', 0):,.2f}")
        """
        if self._is_token_id(symbol):
            raise DataValidationError(
                provider="polymarket",
                message="Cannot get metadata from token_id. Use slug or condition_id.",
                field="symbol",
                value=symbol,
            )

        if self._is_condition_id(symbol):
            return self._get_market_by_condition(symbol)
        else:
            return self._get_market_by_slug(symbol)

    def get_token_prices(self, symbol: str) -> dict[str, float]:
        """Get current prices for both YES and NO tokens.

        Args:
            symbol: Market identifier (slug or condition_id)

        Returns:
            Dictionary with "yes" and "no" prices

        Example:
            >>> provider = PolymarketProvider()
            >>> prices = provider.get_token_prices("will-bitcoin-exceed-100k-2025")
            >>> print(f"YES: {prices['yes']:.2%}, NO: {prices['no']:.2%}")
        """
        market = self.get_market_metadata(symbol)
        prices: dict[str, float] = {}

        # Try new API format: outcomes + outcomePrices arrays
        outcomes_raw = market.get("outcomes", [])
        prices_raw = market.get("outcomePrices", [])

        # Parse JSON strings if needed
        outcomes = json.loads(outcomes_raw) if isinstance(outcomes_raw, str) else outcomes_raw or []
        outcome_prices = json.loads(prices_raw) if isinstance(prices_raw, str) else prices_raw or []

        if outcomes and outcome_prices and len(outcomes) == len(outcome_prices):
            for outcome, price in zip(outcomes, outcome_prices):
                outcome_lower = outcome.lower() if isinstance(outcome, str) else ""
                if outcome_lower in ("yes", "no"):
                    try:
                        prices[outcome_lower] = float(price)
                    except (ValueError, TypeError):
                        pass

        # Fall back to tokens array (legacy format)
        if not prices:
            tokens = market.get("tokens", []) or []
            for token in tokens:
                outcome = token.get("outcome", "").lower()
                price = token.get("price", 0.0)
                if outcome in ("yes", "no"):
                    prices[outcome] = float(price)

        return prices

    def close(self) -> None:
        """Close HTTP client and clear caches."""
        self._market_cache.clear()
        if hasattr(self, "session"):
            self.session.close()
            self._log_close_event("Closed Polymarket API client")
