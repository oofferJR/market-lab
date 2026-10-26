"""Hyperliquid perpetuals (on-chain order book, 24/7). Data: lab.data.hyperliquid_dl.

Bars
  1m  standard bars_1m layout (asset_class=hyperliquid). Only the last 5000 minutes are served by
      the API, so 1m history starts when the downloader first ran and has holes if it was not run
      for > ~3 days.
  1h / 4h  hyperliquid/candles.parquet (1h ~ 208 days deep, 4h since mid 2024), index = bar open.
  1d  hyperliquid/candles.parquet interval 1d: UTC days (00:00-24:00 UTC). Indexed by that UTC
      DATE at midnight New York, like the other venues' daily bars. The bar really runs from
      19:00/20:00 ET the day before to 19:00/20:00 ET on the date (DST), so
      extra daily_open = -5h (the EARLIEST possible open, so an event is never matched to a bar
      that opened before it) and daily_close = +20h (the LATEST possible close = when the bar
      is surely known). Caveat: the close
      is ~3-4 h after the US 16:00 close, so do not use an hl daily close as if known at 16:00
      for a US-market signal on the same date.

Cost model (round trip, fraction of price), deliberately conservative:
  fees      base tier taker 0.045% per side (docs: Trading > Fees, tier 0, no staking discount)
            -> 0.09% round trip. Copy trades must cross the spread, so taker on both legs.
  spread+impact per side = SAFETY x max(floor, hs0 x sqrt(max(Q/Q0, 1)))
            hs0 = (impact_ask - impact_bid) / (2 x mid) from the latest metaAndAssetCtxs snapshot:
            the half-spread to fill Q0 = the impact notional (20k USDC BTC/ETH, 6k others).
            Larger orders scale with sqrt(size), the usual empirical impact law.
            floor: 0.5 bp BTC/ETH, 1.5 bp coins with > $50M daily volume, 5 bp otherwise.
            SAFETY = 1.5. No snapshot yet -> 1 bp BTC/ETH, 8 bp others.
  Not included: funding (path dependent; lab.alpha.whales adds it to gross_ret) and the extra
  slippage of trading right after a whale has swept the book (the next-bar-open entry already
  pays the price move; the book may also be thinner than the snapshot).
"""
from __future__ import annotations

import math
from functools import lru_cache

import duckdb
import pandas as pd

from lab import config
from lab.alpha.venues import Venue, register
from lab.alpha.venues import _lake as L

HL = config.LAKE / "hyperliquid"
TAKER_FEE = 0.00045
SAFETY = 1.5
MAJORS = ("BTC", "ETH")


def _candles_path():
    return HL / "candles.parquet"


def _q(sql: str, params=None) -> pd.DataFrame:
    return duckdb.connect().execute(sql, params or []).df()


def candles(symbol: str, interval: str, start=None, end=None) -> pd.DataFrame:
    """Raw candles table rows (index = bar open ts, NY) for 1h / 4h / 1d."""
    p = _candles_path()
    if not p.exists():
        return pd.DataFrame()
    w, prm = ["coin = ?", "interval = ?"], [symbol, interval]
    if start is not None:
        w.append("ts >= ?"); prm.append(pd.Timestamp(start, tz=config.TZ) if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start))
    if end is not None:
        w.append("ts < ?"); prm.append(pd.Timestamp(end, tz=config.TZ) if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end))
    df = _q(f"select ts, date, open, high, low, close, volume, trades from read_parquet('{p.as_posix()}') "
            f"where {' and '.join(w)} order by ts", prm)
    if df.empty:
        return df
    t = pd.to_datetime(df.pop("ts"))
    t = t.dt.tz_localize("UTC").dt.tz_convert(config.TZ) if t.dt.tz is None else t.dt.tz_convert(config.TZ)
    df.index = pd.DatetimeIndex(t, name="ts")
    return df[~df.index.duplicated(keep="last")].sort_index()


def _bars(symbol, start=None, end=None, freq="1d"):
    if freq == "1m":
        return L.bars_1m("hyperliquid", symbol, start, end)
    if freq in ("1h", "4h"):
        return candles(symbol, freq, start, end)
    d = candles(symbol, "1d")
    if d.empty:
        return d
    d.index = pd.DatetimeIndex(pd.to_datetime(d.pop("date")).dt.tz_localize(config.TZ), name="ts")
    if start is not None:
        d = d[d.index >= pd.Timestamp(start, tz=config.TZ)]
    if end is not None:
        d = d[d.index < pd.Timestamp(end, tz=config.TZ)]
    return d[["open", "high", "low", "close", "volume", "trades"]]


def _assets():
    out = set(L.symbols("hyperliquid")) if L.has("bars_1m") else set()
    p = _candles_path()
    if p.exists():
        out |= {r[0] for r in duckdb.connect().execute(
            f"select distinct coin from read_parquet('{p.as_posix()}')").fetchall()}
    return sorted(out)


@lru_cache(maxsize=1)
def _ctx_table() -> pd.DataFrame:
    p = HL / "asset_ctxs.parquet"
    if not p.exists():
        return pd.DataFrame()
    return _q(f"""select coin, mark_px, mid_px, impact_bid, impact_ask, impact_notional, day_ntl_vlm
                  from read_parquet('{p.as_posix()}')
                  qualify row_number() over (partition by coin order by fetched_at desc) = 1""").set_index("coin")


def half_spread(symbol: str, side_notional_usd: float = 10_000) -> float:
    """Per-side spread + impact estimate (fraction), see module docstring."""
    ctx = _ctx_table()
    major = symbol in MAJORS
    if ctx.empty or symbol not in ctx.index:
        return SAFETY * (0.0001 if major else 0.0008)
    r = ctx.loc[symbol]
    vol = r["day_ntl_vlm"] if r["day_ntl_vlm"] == r["day_ntl_vlm"] else 0.0
    floor = 0.00005 if major else (0.00015 if vol > 50e6 else 0.0005)
    mid = r["mid_px"] if r["mid_px"] == r["mid_px"] and r["mid_px"] else r["mark_px"]
    hs0 = floor
    if r["impact_bid"] == r["impact_bid"] and r["impact_ask"] == r["impact_ask"] and mid:
        hs0 = max(0.0, (r["impact_ask"] - r["impact_bid"]) / (2 * mid))
    q0 = r["impact_notional"] or 6_000.0
    return SAFETY * max(floor, hs0 * math.sqrt(max(side_notional_usd / q0, 1.0)))


def _cost(symbol, price=None, side_notional_usd=10_000):
    return 2 * TAKER_FEE + 2 * half_spread(symbol, side_notional_usd)


register(Venue(
    prefix="hl",
    description="Hyperliquid perpetuals (BTC, ETH, SOL, HYPE, 150+ alts): 1m bars (accumulating, last 5000 min per fetch), "
                "1h/4h candles, 1d UTC-day candles for every perp; plus funding, OI snapshots and whale wallet fills "
                "(lab.alpha.whales)",
    bars=_bars, assets=_assets, cost=_cost, freqs=("1m", "1h", "4h", "1d"), hours="24/7",
    notes="1m history only exists from the first download on (API serves 5000 candles); 1h ~208d, 4h since 2024-07. "
          "1d bars are UTC days indexed by date (close ~19:00/20:00 ET, after the US close). Pre-2023 1d rows with "
          "trades=0 are oracle back-fills, not traded prices. Perp returns exclude funding (hourly, see "
          "hyperliquid/funding.parquet); cost = 2x0.045% taker + spread/impact from the latest book snapshot (conservative).",
    extra={"daily_open": "-5h", "daily_close": "20h", "tradable": True},
))
