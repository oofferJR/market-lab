"""Venue registry: how the research engine reads ANY market in the lake.

An asset is addressed as "<venue>:<symbol>", e.g. fut:ES, stk:AAPL, cry:BTCUSDT, hl:BTC,
dex:solana/<pool>, pm:kalshi/KXFED-25DEC-T4.50, fred:DGS10, opt:SPXW250117C05900000.
Each venue module in this package calls `register(Venue(...))` at import. Adding a new
market = one connector in lab/data/ + one small file here; every signal, test and tool
then works on it unchanged.

Contract for `bars(symbol, start, end, freq)`:
  * returns a DataFrame indexed by bar OPEN time `ts` (tz-aware America/New_York), sorted,
    unique, with at least `close` (and `open`, `high`, `low`, `volume` when they exist;
    for markets without trades, e.g. FRED or prediction-market probabilities, open=high=
    low=close is fine).
  * a bar's values are known at its close (ts + bar length). Series published later than
    that (macro releases, filings) must be indexed by when they became AVAILABLE, not by
    the period they describe.
  * freq is "1m" or "1d". Daily bars are indexed by the session DATE (midnight New York,
    tz-aware); `extra["daily_open"]` / `extra["daily_close"]` give the session's open and
    close as offsets from that midnight (defaults by `hours`: rth/cme 09:30-16:00 because
    the lake's daily futures are built from the US session; 24/7 = 16:00 the day before to
    16:00). Return what exists; don't resample 1m->1d unless the venue has no daily table.
  * read via DuckDB with filters (lab.lake.connect()); never load all symbols.

`cost(symbol, price, side_notional_usd)` returns the ROUND-TRIP cost as a fraction of price
(fees + half-spread on entry and exit + impact). Be realistic, not optimistic.
"""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd


@dataclass
class Venue:
    prefix: str                                   # "fut"
    description: str                              # one line the agent reads
    bars: Callable[..., pd.DataFrame]             # (symbol, start=None, end=None, freq="1d") -> DataFrame
    assets: Callable[[], list[str]]               # symbols available in the lake right now
    cost: Callable[..., float]                    # (symbol, price, side_notional_usd=10_000) -> round-trip fraction
    freqs: tuple[str, ...] = ("1d",)
    hours: str = "24/7"                           # "rth" (US session), "cme" (23h), "24/7"
    notes: str = ""                               # point-in-time caveats, survivorship, etc.
    extra: dict = field(default_factory=dict)


DEFAULT_SESSION = {"rth": ("9h30m", "16h"), "cme": ("9h30m", "16h"), "24/7": ("-8h", "16h")}


def session_offsets(v: Venue) -> tuple[pd.Timedelta, pd.Timedelta]:
    o, c = DEFAULT_SESSION.get(v.hours, ("9h30m", "16h"))
    return pd.Timedelta(v.extra.get("daily_open", o)), pd.Timedelta(v.extra.get("daily_close", c))


REGISTRY: dict[str, Venue] = {}


def register(v: Venue) -> Venue:
    REGISTRY[v.prefix] = v
    return v


def load_all() -> dict[str, Venue]:
    for m in pkgutil.iter_modules(__path__):
        if not m.name.startswith("_"):
            importlib.import_module(f"{__name__}.{m.name}")
    return REGISTRY


def split(asset: str) -> tuple[Venue, str]:
    load_all()
    if ":" not in asset:
        raise ValueError(f"asset must look like 'venue:symbol' (venues: {sorted(REGISTRY)}); got {asset!r}")
    p, s = asset.split(":", 1)
    if p not in REGISTRY:
        raise ValueError(f"unknown venue {p!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[p], s
