# Polymarket Provider

Polymarket is the largest prediction market by volume, operating on the Polygon blockchain. This provider fetches historical probability data for prediction markets.

## Overview

| Feature | Value |
|---------|-------|
| **Asset Class** | Prediction Markets |
| **Data Type** | Probability prices (0.00 - 1.00) |
| **Authentication** | None required (public data) |
| **Rate Limit** | ~30 requests/minute |
| **Free Tier** | Unlimited |

## Quick Start

```python
from ml4t.data.providers.polymarket import PolymarketProvider

provider = PolymarketProvider()

# Fetch daily probability data
df = provider.fetch_ohlcv(
    "us-recession-in-2025",
    "2025-12-01",
    "2025-12-07",
    outcome="yes"
)

print(df)
# shape: (7, 7), first and last row
# ┌─────────────────────────┬──────────────────────────┬───────┬───────┬────────┬────────┬────────┐
# │ timestamp               ┆ symbol                   ┆ open  ┆ high  ┆ low    ┆ close  ┆ volume │
# │ datetime[μs, UTC]       ┆ str                      ┆ f64   ┆ f64   ┆ f64    ┆ f64    ┆ f64    │
# ╞═════════════════════════╪══════════════════════════╪═══════╪═══════╪════════╪════════╪════════╡
# │ 2025-12-01 00:00:00 UTC ┆ US-RECESSION-IN-2025:YES ┆ 0.023 ┆ 0.023 ┆ 0.0185 ┆ 0.0185 ┆ 2.0    │
# │ 2025-12-07 00:00:00 UTC ┆ US-RECESSION-IN-2025:YES ┆ 0.022 ┆ 0.022 ┆ 0.015  ┆ 0.015  ┆ 2.0    │
# └─────────────────────────┴──────────────────────────┴───────┴───────┴────────┴────────┴────────┘

provider.close()
```

## Price Interpretation

Prices represent **implied probabilities** (0.00 to 1.00):
- `0.65` = 65% implied probability of event occurring
- YES + NO prices should sum to ~1.00 (minus spread)

**Note**: Volume counts the price samples in a bar. It is not traded volume.

## Symbol Formats

The provider accepts multiple symbol formats:

| Format | Example | Description |
|--------|---------|-------------|
| **Slug** | `us-recession-in-2025` | Human-readable URL slug (recommended) |
| **Condition ID** | `0xabcd1234...` | Blockchain condition identifier |
| **Token ID** | `104173557214744...` | Direct CLOB token ID |

```python
# All of these work:
df = provider.fetch_ohlcv("us-recession-in-2025", start, end)
df = provider.fetch_ohlcv("0x1234...", start, end)
df = provider.fetch_ohlcv("104173557214744...", start, end)
```

## API Methods

### fetch_ohlcv()

Fetch OHLCV data for a single outcome.

```python
df = provider.fetch_ohlcv(
    symbol="us-recession-in-2025",  # slug, condition_id, or token_id
    start="2025-01-01",
    end="2025-12-31",
    frequency="daily",              # minute, hourly, 6h, daily, weekly
    outcome="yes"                   # "yes" or "no"
)
```

### fetch_both_outcomes()

Fetch data for both YES and NO outcomes in a single call.

```python
df = provider.fetch_both_outcomes(
    "us-recession-in-2025",
    "2025-12-01",
    "2025-12-07",
    frequency="daily"
)

# Returns long-format DataFrame with both outcomes
# symbol column contains: "US-RECESSION-IN-2025:YES" and "US-RECESSION-IN-2025:NO"
```

### get_token_prices()

Get current prices for both outcomes.

```python
prices = provider.get_token_prices("us-recession-in-2025")
print(f"YES: {prices['yes']:.2%}")  # YES: 1.55%
print(f"NO: {prices['no']:.2%}")    # NO: 98.45%
print(f"Sum: {prices['yes'] + prices['no']:.2%}")  # Sum: 100.00%
```

### list_markets()

List available markets with filtering.

```python
# List active, non-closed markets
markets = provider.list_markets(
    active=True,
    closed=False,  # Important: closed=True returns resolved markets
    limit=20
)

for m in markets:
    print(f"{m['slug']}: {m['question'][:50]}")
```

### search_markets()

Search markets by question text.

```python
markets = provider.search_markets("bitcoin", limit=10)
for m in markets:
    print(m['question'])
```

### resolve_symbol()

Resolve a slug or condition ID to a token ID.

```python
yes_token = provider.resolve_symbol("us-recession-in-2025", "yes")
no_token = provider.resolve_symbol("us-recession-in-2025", "no")
```

### get_market_metadata()

Get detailed metadata for a market.

```python
meta = provider.get_market_metadata("us-recession-in-2025")
print(f"Question: {meta['question']}")
print(f"Volume: ${meta.get('volume', 0):,.2f}")
print(f"End Date: {meta.get('endDate')}")
```

## Resolved Markets and Outcomes

`fetch_markets()` enumerates every market matching the filters through Gamma's
`GET /markets/keyset`, which pages by cursor (`GET /markets` refuses offsets above 2000). Pages
hold at most 100 markets, in ascending Gamma id order. The server applies `closed`, the minimum
lifetime volume and the scheduled end-date window; the provider applies them again on the client.

```python
from ml4t.data.providers import PolymarketProvider

provider = PolymarketProvider()

resolved = provider.fetch_markets(
    min_volume=100_000, end_date_min="2025-01-01", end_date_max="2025-12-31T23:59:59Z"
)
print(resolved.select("ticker", "question", "yes_outcome", "result", "settlement_ts"))

for frame in provider.iter_market_frames(chunk_size=50_000, min_volume=10_000):
    ...  # write each frame out before the next pages are requested
provider.close()
```

Gamma markets are binary, and their outcome labels, CLOB token ids and final prices share one
order. The first outcome is treated as the YES side whatever its label: in a "Trump vs. Boden"
market `yes_outcome` is "Trump", and `result == "yes"` means the first outcome won.

| Column | Meaning |
|--------|---------|
| `ticker` | Condition id (the identifier `fetch_trades` takes) |
| `market_id`, `slug`, `question` | Gamma id, URL slug and question text |
| `event_slug`, `event_title` | The market's event |
| `category`, `tags` | Gamma category (mostly null on recent markets) and tag labels |
| `yes_outcome`, `no_outcome`, `yes_token_id`, `no_token_id` | First and second outcome labels and their CLOB tokens (the identifiers `fetch_candles` takes) |
| `closed`, `open_time`, `close_time` | Closed flag, `startDate` and scheduled `endDate` (UTC) |
| `result` | `yes` for final prices `[1, 0]`, `no` for `[0, 1]`, `void` for a 50/50 resolution, `other` for a UMA-resolved market with other prices, null otherwise |
| `settlement_value` | Final payout of the first outcome token |
| `settlement_ts` | `closedTime`, else `umaEndDate` (UTC); null while unresolved |
| `uma_resolution_status`, `outcome_prices` | Raw UMA status and final or current prices |
| `volume` | Lifetime volume in USDC |
| `neg_risk`, `neg_risk_market_id` | Negative-risk (mutually exclusive outcomes) grouping |
| `fees_enabled`, `fee_type`, `maker_base_fee`, `taker_base_fee`, `fee_schedule` | Gamma's raw fee fields; `fee_schedule` as JSON text |

Closed markets carry final prices even while their UMA status is still `proposed`; keep rows with
`uma_resolution_status == "resolved"` to exclude resolutions that could still be disputed.
`settlement_ts` often precedes `close_time`, because many markets resolve before their scheduled
end. Gamma timestamps that cannot be parsed (`umaEndDate` is `"NOW*()"` on some 2024 markets) are
null. `iter_markets()` yields the raw Gamma dictionaries instead.

## Price History

`fetch_candles(token_id, start, end, fidelity_minutes=60)` returns `timestamp` (UTC), `token_id`
and `price`, one row per price sample. A sample is the first price observed in its time bucket,
stamped at the start of the bucket, so it is known only once the bucket has ended. Buckets that
reach beyond `start` or `end` are left out. `fidelity_minutes` is 1, 2, 3, 4, 5, 10, 15, 20, 30,
60, 90, 180, 360, 720 or 1440: for other steps the API returns a later price of the bucket as its
first. A bucket without an observation has no row. Samples are not OHLC bars. `fetch_ohlcv()`
builds its bars from the same samples, so its `volume` counts samples and is not traded volume.

Both methods read the Data API's `GET /v2/prices-history`. Polymarket deletes fine samples after a
while and keeps only coarse ones permanently:

| Sampling step | Kept for (measured 2026-12-30) |
|---------------|--------------------------------|
| 1 minute | at least 7 days, gone after 10 |
| 5 minutes | at least 60 days, gone after 70 |
| 30 minutes, 1 hour | at least 85 days, gone after 95 |
| 3 hours and more | permanently; 12 hours apart before 2026-07-06 |

The API answers a request for deleted samples with HTTP 200 and an empty or shortened list. The
provider compares the range with the permanent series and raises `DataNotAvailableError` when the
token traded before the oldest sample of the requested step. An unknown token, or a range without
trading, returns an empty frame.

One gap cannot be detected, because the API reports neither the first trade nor its retention. If
samples expired within the first three hours after a listing or a pause in trading, and the oldest
remaining price equals the first one, up to three hours at the start of the range are missing
without an error.

For resolved markets the API ends every window with the settlement price, including windows that
end before the resolution. The provider removes this point; `fetch_markets()` returns the result.

```python
market = resolved.row(0, named=True)
end = market["settlement_ts"]
prices = provider.fetch_candles(
    market["yes_token_id"], end.timestamp() - 30 * 86_400, end, fidelity_minutes=720
)
```

## Trade History

`fetch_trades(condition_id, start=None, end=None)` reads the data API's
`GET /v2/trades?condition=<condition id>`, which returns taker trades newest first in a
`data`/`pagination` envelope. The provider follows opaque cursors, including after short or empty
pages, and clamps `page_size` to 1-1000. Market history is limited to the server's rolling
three-year window. The server ignores `start`/`end` for market requests, so the provider enforces
these inclusive Unix-second bounds locally; older requested history is not guaranteed available.
`max_pages` limits requests for sampling and does not guarantee full coverage.

`iter_trades()` yields raw snake_case v2 dictionaries. `fetch_trades()` preserves the normalized
columns below and the existing trade identifiers. See Polymarket's
[Data API migration](https://docs.polymarket.com/migrate/data-api-v1-to-v2) guide.

| Column | Meaning |
|--------|---------|
| `trade_id` | Hash of transaction, token, wallet, side, size, price and time (the API has no trade id) |
| `ticker`, `timestamp` | Condition id and trade time (UTC, whole seconds) |
| `price` | YES price: the traded token's price, or one minus it for the second outcome |
| `count` | Shares |
| `taker_side` | `yes` when the taker bought the first outcome or sold the second, else `no` |
| `is_block_trade` | Always false |
| `outcome`, `outcome_index`, `side`, `outcome_price` | Traded outcome label and index, taker `BUY`/`SELL`, and the traded token's price |
| `asset`, `proxy_wallet`, `transaction_hash` | Token id, taker wallet and on-chain transaction |

## Supported Frequencies

| Frequency | Samples per bar | Available for |
|-----------|-----------------|---------------|
| `minute` / `1m` | 1 (1-minute samples) | The last 7 days |
| `hourly` / `1h` | 1 (1-hour samples) | The last 85 days |
| `6h` | 2 (3-hour samples) | From 2026-07-06 |
| `daily` / `1d` | 8 (3-hour samples); 2 before 2026-07-06, at 00:00 and 12:00 UTC | All history |
| `weekly` / `1w` | 56 (3-hour samples); 14 before 2026-07-06 | All history |

The high and low of a bar are the highest and lowest sample, and its close is the last sample: for
a full day the price at 21:00 UTC, or at 12:00 UTC before 2026-07-06. A range that starts earlier
than the table allows raises `DataNotAvailableError` if the market traded then.

## API Limitations

### Date Range Limits

The API rejects explicit price-history windows longer than 15 days with HTTP 400. For minute and
hourly samples the provider sends one request per 15 days. Coarser samples of a token's whole
history take one request, plus one for the newest hours, which the permanent series receives late.

### Closed Markets

`list_markets()` returns one page of the offset listing, which stops at offset 2000. Use
`fetch_markets()` or `iter_market_frames()` to enumerate closed markets.

## Example Use Cases

### Event-Driven Strategy Signals

```python
from ml4t.data.providers.polymarket import PolymarketProvider

provider = PolymarketProvider()

# Track recession probability as a macro indicator
df = provider.fetch_ohlcv("us-recession-in-2025", "2025-01-01", "2025-12-07")

# Use as a regime indicator
recession_prob = df['close'].to_list()[-1]
if recession_prob > 0.30:
    print("High recession probability - reduce risk exposure")
```

### Multi-Market Analysis

```python
markets_of_interest = [
    "fed-rate-hike-in-2025",
    "us-recession-in-2025",
    "tether-insolvent-in-2025",
]

import polars as pl

all_data = []
for slug in markets_of_interest:
    try:
        df = provider.fetch_ohlcv(slug, "2025-12-01", "2025-12-07", outcome="yes")
        all_data.append(df)
    except Exception as e:
        print(f"Skipping {slug}: {e}")

combined = pl.concat(all_data)
print(combined.group_by("symbol").agg(pl.col("close").last()))
```

## API Documentation Links

- **Price History**: https://docs.polymarket.com/api-reference/markets/get-a-tokens-price-history
- **Gamma Markets API**: https://docs.polymarket.com/developers/gamma-markets-api/get-markets
- **Data API Trades**: https://docs.polymarket.com/api-reference/core/get-trades-for-a-user-or-markets
- **py-clob-client**: https://github.com/Polymarket/py-clob-client

## Technical Notes

### API Response Format

The Gamma API returns token IDs in a JSON string format:

```json
{
  "clobTokenIds": "[\"token1\", \"token2\"]",
  "outcomes": "[\"Yes\", \"No\"]",
  "outcomePrices": "[\"0.015\", \"0.985\"]"
}
```

The provider automatically parses these JSON strings and maps:
- Index 0 → YES outcome
- Index 1 → NO outcome

### Rate Limiting

The provider includes built-in rate limiting (30 req/min). For bulk operations, reuse the provider instance:

```python
provider = PolymarketProvider()  # Create once

for market in markets:
    df = provider.fetch_ohlcv(market['slug'], start, end)  # Rate-limited automatically

provider.close()  # Close when done
```

## Changelog

See [Prediction-Market Data Sources](prediction_markets.md) for source and market-mechanism
comparisons.

### 2026-12-30
- Moved price history to `GET /v2/prices-history`; Polymarket retired the CLOB endpoint (HTTP 410)
- Six-hour, daily and weekly bars are built from three-hour samples (twelve-hour before 2026-07-06)
- `fetch_ohlcv()` and `fetch_candles()` raise when the requested resolution has been deleted for the
  start of the range

### 2026-10-08
- Added `fetch_markets()`, `iter_markets()` and `iter_market_frames()` for resolved markets with normalized outcomes
- Added `fetch_candles()` for windowed price history of resolved markets and `fetch_trades()`
- Fixed `fetch_ohlcv()` returning no rows for past ranges and reading dates in the local time zone

### 2025-12-07
- Fixed token resolution for new API format (`clobTokenIds` JSON string)
- Fixed `get_token_prices()` to use `outcomes`/`outcomePrices` arrays
- Updated tests for better market selection (filter `closed=False`)
