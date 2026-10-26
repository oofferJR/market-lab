"""US listed options (OPRA via Massive flat files; lab/data/options_dl.py).

Symbol = OCC ticker without Massive's "O:" prefix, e.g. opt:SPXW250117C05900000
(root SPXW, expiry 2025-01-17, call, strike 5900). Multiplier 100 for every root here.

Cost model (aggs are trade prints; there are no quotes, so the spread is MODELLED):
  spread(und, price)   = max(min_tick(und, price), k(und) * price)
      min_tick: SPX/SPXW/NDX/RUT/VIX family: 0.05 under $3, 0.10 from $3 (Cboe rule);
                SPY/QQQ/IWM: 0.01 at every price (penny program); other roots 0.01 under $3
                else 0.05.
      k:        index family 3% (0DTE SPXW: ATM widths are typically $0.10-0.30 on a $3-10
                premium, i.e. 2-5%); SPY/QQQ/IWM 2%; single names 5%.
      A fill crosses half the modelled spread: sell at bid = print - spread/2, buy at ask =
      print + spread/2. Far-OTM strikes hit the min-tick floor, which is the honest worst
      case: a $0.10 SPXW wing costs 25% of premium per side.
  fees per contract per side: index family $1.00 (Cboe SPX/SPXW exchange fee + ORF + OCC +
      broker, typical retail $0.6-1.2), equity/ETF options $0.65. Cash settlement at expiry
      is free.
  cost(symbol, price) = round trip = 2 * (spread/2 + fee/100) / price   (fraction of premium).
Staleness (used by lab.alpha.options): a leg whose last print is N minutes old is filled N/10
half-spreads worse, capped at 3 extra half-spreads.
"""
from __future__ import annotations

import re

import pandas as pd

from lab import config
from lab.alpha.venues import Venue, register

MULT = 100
INDEX_ROOTS = {"SPX", "SPXW", "SPXPM", "NDX", "NDXP", "RUT", "RUTW", "VIX", "VIXW", "DJX", "OEX", "XEO"}
PENNY_ALL = {"SPY", "QQQ", "IWM"}
K_SPREAD = {"index": 0.03, "etf": 0.02, "other": 0.05}
FEE = {"index": 1.00, "etf": 0.65, "other": 0.65}
STALE_UNIT_MIN = 10.0            # each 10 minutes of staleness = one more half-spread ...
STALE_CAP = 3.0                  # ... up to three
TICKER = re.compile(r"^(?:O:)?(?P<und>[A-Z.]+?)(?P<exp>\d{6})(?P<cp>[CP])(?P<k>\d{8})$")


def parse_ticker(sym: str) -> dict:
    m = TICKER.match(sym)
    if not m:
        raise ValueError(f"not an OCC option ticker: {sym!r} (want e.g. SPXW250117C05900000)")
    return {"und": m["und"], "expiry": pd.Timestamp(pd.to_datetime(m["exp"], format="%y%m%d")),
            "cp": m["cp"], "strike": int(m["k"]) / 1000}


def kind(und: str) -> str:
    return "index" if und in INDEX_ROOTS else "etf" if und in PENNY_ALL else "other"


def min_tick(und: str, price: float) -> float:
    k = kind(und)
    if k == "index":
        return 0.05 if price < 3 else 0.10
    if k == "etf":
        return 0.01
    return 0.01 if price < 3 else 0.05


def spread(und: str, price: float, k: float | None = None) -> float:
    k = K_SPREAD[kind(und)] if k is None else k
    return max(min_tick(und, price), k * max(price, 0.0))


def half_spread(und: str, price: float, k: float | None = None) -> float:
    return spread(und, price, k) / 2


def fee(und: str) -> float:
    return FEE[kind(und)]


def stale_penalty(und: str, price: float, stale_min: float, k: float | None = None) -> float:
    return half_spread(und, price, k) * min(max(stale_min, 0.0) / STALE_UNIT_MIN, STALE_CAP)


def fill(und: str, price: float, side: str, stale_min: float = 0.0, k: float | None = None) -> float:
    """Pessimistic fill per share from the last print: side 'sell' -> model bid, 'buy' -> model ask."""
    adj = half_spread(und, price, k) + stale_penalty(und, price, stale_min, k)
    if side == "sell":
        return max(price - adj, 0.0)
    return max(price + adj, min_tick(und, price))


def _cost(symbol, price, side_notional_usd=10_000):
    und = parse_ticker(symbol)["und"] if TICKER.match(symbol) else symbol
    if not price or price <= 0:
        return 1.0
    return 2 * (half_spread(und, price) + fee(und) / MULT) / price


# ---------------------------------------------------------------- lake readers
def _files(kind_: str, und: str) -> list[str]:
    return sorted(p.as_posix() for p in (config.OPTIONS / kind_ / f"und={und}").glob("year=*.parquet"))


def _q(sql, params=()):
    import duckdb
    return duckdb.connect().execute(sql, list(params)).df()


def _bars(symbol, start=None, end=None, freq="1d"):
    info = parse_ticker(symbol)
    tk = symbol.removeprefix("O:")
    files = _files("minute" if freq == "1m" else "day", info["und"])
    if not files:
        return pd.DataFrame()
    col = "ts" if freq == "1m" else "date"
    cc = "cast(ts as timestamptz)" if freq == "1m" else "date"
    w, p = ["ticker = ?"], [tk]
    if start is not None:
        w.append(f"{cc} >= ?"); p.append(pd.Timestamp(start).tz_localize(None) if col == "date" else _aware(start))
    if end is not None:
        w.append(f"{cc} < ?"); p.append(pd.Timestamp(end).tz_localize(None) if col == "date" else _aware(end))
    df = _q(f"select {col}, open, high, low, close, volume from read_parquet({files!r}) "
            f"where {' and '.join(w)} order by {col}", p)
    if df.empty:
        return df
    if freq == "1m":
        t = pd.to_datetime(df.pop("ts"))
        t = t.dt.tz_localize("UTC") if t.dt.tz is None else t
        idx = t.dt.tz_convert(config.TZ)
    else:
        idx = (pd.to_datetime(df.pop("date")) + pd.Timedelta(hours=16)).dt.tz_localize(config.TZ)
    df.index = pd.DatetimeIndex(idx, name="ts")
    return df[~df.index.duplicated(keep="last")].sort_index()


def _aware(x):
    t = pd.Timestamp(x)
    return t.tz_localize(config.TZ) if t.tzinfo is None else t


def underlyings() -> list[str]:
    return sorted(p.name.split("=", 1)[1] for p in (config.OPTIONS / "day").glob("und=*")) \
        if (config.OPTIONS / "day").exists() else []


def _assets() -> list[str]:
    """Contracts that traded on the latest stored session (the live chain), every underlying.
    Older/expired contracts are still readable by ticker; listing them all would be millions."""
    out = []
    for u in underlyings():
        f = _files("day", u)
        if f:
            out += _q(f"select distinct ticker from read_parquet({f!r}) where date = "
                      f"(select max(date) from read_parquet({f!r}))")["ticker"].tolist()
    return sorted(out)


register(Venue(
    prefix="opt",
    description="US listed options (OPRA, Massive flat files): SPX/SPXW/SPY/QQQ/IWM by default; 1m for "
                "near-dated near-the-money contracts, daily for every contract. Symbol = OCC ticker.",
    bars=_bars, assets=_assets, cost=_cost, freqs=("1m", "1d"), hours="rth",
    notes="Bars are TRADE prints, not quotes or marks: a minute with no trade has no bar and an illiquid "
          "strike's last price can be hours old (stale), so marks and stops are noisy. No bid/ask: the "
          "spread is modelled (see module doc) and fills are pessimistic (sell at model bid, buy at model "
          "ask, + staleness penalty). Minute table only keeps expiries <= dte_max business days and strikes "
          "within +-moneyness of the forward (options_dl defaults 2 and 5%); the band is chosen with that "
          "day's close, so do not study far-OTM strikes from it. Daily bars include post-close prints "
          "(available next session). SPX (AM, monthly) settles on the opening print; SPXW is PM-settled. "
          "Path strategies (short straddles/condors): lab.alpha.options.short_premium.",
    extra={"parse_ticker": parse_ticker, "fill": fill, "spread": spread, "fee": fee,
           "underlyings": underlyings, "multiplier": MULT}))
